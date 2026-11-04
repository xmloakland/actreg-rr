"""The ClassEval-derived bench builder: merging, LCOM4, oracle, split. CPU only, no data."""
import json
import os
import re

import pytest

from actreg2 import classeval_build as CB
from actreg2 import classeval_merge as CM
from actreg2 import codeutil as U

COUNTER_SRC = '''class Counter:

    def __init__(self, start):
        self.count = start

    def inc(self):
        self.count += 1
        return self.count

    def get(self):
        return self.count
'''
COUNTER_TEST = '''import unittest

class CounterTestInc(unittest.TestCase):
    def test_inc(self):
        c = Counter(5)
        self.assertEqual(c.inc(), 6)

    def test_get(self):
        c = Counter(start=1)
        self.assertEqual(c.get(), 1)

if __name__ == '__main__':
    unittest.main()
'''
SHELF_SRC = '''import math


class Shelf:

    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)
        return len(self.items)

    def root(self):
        return math.sqrt(len(self.items))
'''
SHELF_TEST = '''import unittest

class ShelfTestPut(unittest.TestCase):
    def test_put(self):
        s = Shelf()
        self.assertEqual(s.put("a"), 1)
        self.assertEqual(s.root(), 1.0)
        self.assertTrue(isinstance(s, Shelf))
'''
SPLIT_SRC = '''class Split:

    def __init__(self):
        self.a = 0
        self.b = []

    def bump(self):
        self.a += 1
        return self.a

    def add(self, x):
        self.b.append(x)
        return self.b
'''
SPLIT_TEST = '''import unittest

class SplitTest(unittest.TestCase):
    def test_both(self):
        s = Split()
        self.assertEqual(s.bump(), 1)
        self.assertEqual(s.add(3), [3])
'''


def _row(tid, name, src, test, tclasses):
    return {"task_id": tid, "class_name": name, "solution_code": src, "test": test,
            "test_classes": tclasses}


ROWS = [_row("ClassEval_901", "Counter", COUNTER_SRC, COUNTER_TEST, ["CounterTestInc"]),
        _row("ClassEval_902", "Shelf", SHELF_SRC, SHELF_TEST, ["ShelfTestPut"]),
        _row("ClassEval_903", "Split", SPLIT_SRC, SPLIT_TEST, ["SplitTest"])]


def _ntok(s):
    return len(s) // 4


def test_merged_class_passes_its_union_suite_and_has_lcom4_two():
    a, b = CM.parse_row(ROWS[0]), CM.parse_row(ROWS[1])
    assert not a.reason and not b.reason and CM.collision(a, b) == ""
    name = "CounterShelf"
    src = CM.merged_source(a, b, name)
    test, err = CM.merged_test(a, b, name)
    assert err == ""
    assert not re.search(r"(Counter|Shelf)", test)        # every reference renamed
    assert "CounterShelf(start=5)" in test                       # positional -> keyword
    assert U.run_behavior_test(src, test)["pass"]
    assert U.lcom4(src) == 2


def test_union_suite_fails_when_a_merged_method_is_broken():
    a, b = CM.parse_row(ROWS[0]), CM.parse_row(ROWS[1])
    src = CM.merged_source(a, b, "CounterShelf").replace("self.count += 1", "self.count += 2")
    test, _ = CM.merged_test(a, b, "CounterShelf")
    assert not U.run_behavior_test(src, test)["pass"]


def test_pair_whose_constructor_computes_on_a_none_default_is_rejected():
    computing = dict(ROWS[0], solution_code=COUNTER_SRC.replace("= start" + chr(10),
                                                                "= start * 2" + chr(10)))
    task, why = CB.try_merge(CM.parse_row(computing), CM.parse_row(ROWS[1]), _ntok)
    assert task is None and "fails the union suite" in why


def test_natural_task_runs_its_suite_in_the_sandbox():
    src, test = CM.natural_task_parts(ROWS[2])
    assert U.lcom4(src) == 2
    assert U.run_behavior_test(src, test)["pass"]
    assert not U.run_behavior_test(src.replace("return self.a", "return 0"), test)["pass"]


def test_suite_with_no_tests_does_not_pass():
    assert not U.run_behavior_test("x = 1", CM.wrap_test("import unittest", []))["pass"]


def test_member_collision_blocks_a_merge():
    clash = _row("ClassEval_904", "Other", SPLIT_SRC.replace("Split", "Other"),
                 SPLIT_TEST.replace("Split", "Other"), ["OtherTest"])
    assert "collide" in CM.collision(CM.parse_row(ROWS[2]), CM.parse_row(clash))


def test_build_end_to_end_on_toy_rows():
    tasks, excluded, _ = CB.build(ROWS, _ntok, workers=2)
    got = sorted((t["kind"], frozenset(t["provenance"])) for t in tasks)
    assert got == [("merged", frozenset({"ClassEval_901", "ClassEval_902"})),
                   ("natural", frozenset({"ClassEval_903"}))]
    assert not excluded
    for t in tasks:
        assert t["clusters_lcom4"] >= 2
        assert U.run_behavior_test(t["source"], t["test"])["pass"]


def test_pairing_is_deterministic_and_each_class_used_once():
    infos = [CM.parse_row(r) for r in ROWS[:2]]
    t1, _, _ = CB.pair_pool(infos, _ntok, seed=7)
    t2, _, _ = CB.pair_pool(list(reversed(infos)), _ntok, seed=7)
    assert [t["id"] for t in t1] == [t["id"] for t in t2] and len(t1) == 1


def _fake_tasks():
    return ([{"id": "ce_nat_%d" % i, "kind": "natural"} for i in range(12)]
            + [{"id": "ce_mrg_%d_%d" % (i, i + 50), "kind": "merged"} for i in range(15)])


def test_split_is_deterministic_and_smoke_is_disjoint_from_heldout():
    s1, s2 = CB.split(_fake_tasks(), seed=11), CB.split(list(reversed(_fake_tasks())), seed=11)
    assert s1 == s2
    smoke = {k for k, v in s1.items() if v == "smoke"}
    assert len(smoke) == 2 * CB.SMOKE_PER_KIND
    assert not smoke & {k for k, v in s1.items() if v == "heldout"}
    assert CB.split(_fake_tasks(), seed=12) != s1


MANIFEST = os.path.join(CB.OUT_DIR, "manifest.json")


@pytest.mark.skipif(not os.path.exists(MANIFEST), reason="bench not built on this machine")
def test_stored_manifest_has_no_heldout_id_in_smoke():
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    smoke = [r for r in man["tasks"] if r["split"] == "smoke"]
    held = {r["id"] for r in man["tasks"] if r["split"] == "heldout"}
    assert len(smoke) == 2 * CB.SMOKE_PER_KIND and not {r["id"] for r in smoke} & held
    used = [p for r in man["tasks"] for p in r["provenance"]]
    assert len(used) == len(set(used))                 # each ClassEval class in one task only
    assert all(r["clusters_lcom4"] >= 2 for r in man["tasks"])
    ids = {r["id"]: r["split"] for r in man["tasks"]}
    assert CB.split([{"id": r["id"], "kind": r["kind"]} for r in man["tasks"]],
                    seed=man["build"]["seed"]) == ids
