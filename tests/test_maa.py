"""Unit tests — mock provider only, no network or API cost."""
import json

from maa import orchestrate
from maa.llm import LLMClient
from maa.tasks import extract_pred, gold_answer, is_correct
from maa.tools import calculate, run_tool_calls


# ---- tools ---------------------------------------------------------------- #
def test_calculator_math_and_safety():
    assert calculate("2+3*4") == "14"
    assert calculate("16 - 3 - 4") == "9"
    assert calculate("9*2") == "18"
    assert calculate("7//2") == "3"
    assert calculate("__import__('os')").startswith("ERROR")
    assert calculate("x+1").startswith("ERROR")


def test_run_tool_calls():
    out, n = run_tool_calls("so <calc>2+2</calc> and <calc>10/2</calc>")
    assert n == 2 and "<calc>2+2=4</calc>" in out and "<calc>10/2=5</calc>" in out


# ---- grading -------------------------------------------------------------- #
def test_grading():
    assert gold_answer("blah\n#### 18") == 18
    assert extract_pred("therefore The answer is 18") == 18
    assert extract_pred("we get $1,200 total") == 1200
    assert extract_pred("no numbers here") is None
    assert is_correct(18.0, 18) and not is_correct(17.0, 18)


# ---- llm client / cache --------------------------------------------------- #
def test_mock_usage_and_cache(tmp_path, monkeypatch):
    import maa.config as cfg
    monkeypatch.setattr(cfg, "CACHE", tmp_path)
    c = LLMClient(provider="mock", model="mock-1",
                  mock_fn=lambda msgs, sys: "The answer is 42")
    r1 = c.chat([{"role": "user", "content": "q"}], tag="a")
    assert r1["text"] == "The answer is 42" and r1["usage"].completion_tokens == 4
    assert len(list(tmp_path.glob("*.json"))) == 1          # cached to disk
    # identical call is served from cache: changing mock_fn must NOT change output
    c.mock_fn = lambda msgs, sys: "DIFFERENT"
    r2 = c.chat([{"role": "user", "content": "q"}], tag="a")
    assert r2["text"] == "The answer is 42"                 # cache hit, no re-dispatch
    r3 = c.chat([{"role": "user", "content": "q"}], tag="b")
    assert r3["text"] == "DIFFERENT"                        # new tag -> fresh call


# ---- orchestration patterns ---------------------------------------------- #
def _scripted(answers):
    """Return a mock_fn that pops scripted replies; branches solver vs critic."""
    state = {"i": 0}

    def fn(messages, system):
        if system and "critic" in system.lower():
            return answers.get("critic_pop", lambda: "APPROVE")()
        out = answers["solver"][min(state["i"], len(answers["solver"]) - 1)]
        state["i"] += 1
        return out
    return fn


def test_single():
    c = LLMClient(provider="mock", use_cache=False,
                  mock_fn=lambda m, s: "steps... The answer is 7")
    res = orchestrate.single(c, "q")
    assert res.pred == 7 and res.transcript[0]["agent"] == "solver"


def test_self_consistency_majority():
    seq = ["The answer is 7", "The answer is 7", "The answer is 9"]
    state = {"i": 0}

    def fn(m, s):
        out = seq[state["i"] % len(seq)]
        state["i"] += 1
        return out
    c = LLMClient(provider="mock", use_cache=False, mock_fn=fn)
    res = orchestrate.self_consistency(c, "q", k=3)
    assert res.pred == 7 and res.meta["agreement"] == 2 / 3


def test_debate_structure_and_vote():
    state = {"i": 0}
    seq = ["The answer is 3", "The answer is 5", "The answer is 5", "The answer is 5"]

    def fn(m, s):
        out = seq[min(state["i"], len(seq) - 1)]
        state["i"] += 1
        return out
    c = LLMClient(provider="mock", use_cache=False, mock_fn=fn)
    res = orchestrate.debate(c, "q", n_agents=2, rounds=2)
    assert len(res.transcript) == 4            # 2 agents x 2 rounds
    assert res.pred == 5


def test_solver_critic_approve_then_revise():
    # critic rejects once (returns an issue) then approves; solver revises
    crit = {"i": 0}

    def fn(messages, system):
        if system and "critic" in system.lower():
            crit["i"] += 1
            return "APPROVE" if crit["i"] >= 2 else "Error: step 2 is wrong."
        # solver: first draft wrong, revision right
        return "The answer is 10" if "previous solution" not in messages[0]["content"] \
            else "The answer is 12"
    c = LLMClient(provider="mock", use_cache=False, mock_fn=fn)
    res = orchestrate.solver_critic(c, "q", max_rounds=2)
    assert res.meta["revisions"] == 1 and res.meta["approved"] is True
    assert res.pred == 12


# ---- eval loop ------------------------------------------------------------ #
def test_eval_runs_on_mock(tmp_path, monkeypatch):
    import maa.config as cfg
    monkeypatch.setattr(cfg, "RESULTS", tmp_path)
    monkeypatch.setattr(cfg, "CACHE", tmp_path)
    from maa.eval import run
    res = run(methods=["single", "self_consistency"], n=2, workers=1, max_usd=1.0,
              verbose=False)
    assert set(res["systems"]) == {"single", "self_consistency"}
    assert res["systems"]["single"]["n"] == 2
    assert res["meta"]["total_usd"] == 0.0        # mock is free
    assert json.loads((tmp_path / "results.json").read_text())["systems"]
