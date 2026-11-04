"""The HumanEval+ smoke executor: a correct solution passes, a wrong one fails. CPU only."""
from actreg2 import evalplus_smoke as E

TOY = {"task_id": "Toy/0", "entry_point": "add",
       "prompt": 'def add(a: int, b: int) -> int:\n    """Return a + b."""\n',
       "test": "def check(candidate):\n"
               "    for a, b in [(1, 2), (-3, 3), (10**9, 1)]:\n"
               "        assert candidate(a, b) == a + b\n"}


def test_correct_solution_passes():
    assert E.execute(E.program(TOY, "    return a + b\n"))["pass"]


def test_incorrect_solution_fails():
    res = E.execute(E.program(TOY, "    return a - b\n"))
    assert not res["pass"] and "AssertionError" in res["error"]


def test_hanging_solution_times_out():
    res = E.execute(E.program(TOY, "    while True:\n        pass\n"), timeout=3)
    assert not res["pass"] and res["error"] == "timeout"


def test_truncate_cuts_at_the_first_top_level_stop():
    raw = "    return a + b\n\n\ndef unrelated():\n    pass\n"
    assert E.truncate(raw) == "    return a + b\n\n"
    assert E.execute(E.program(TOY, E.truncate(raw)))["pass"]
    assert E.truncate("    # comment\n    return a + b") == "    # comment\n    return a + b"
