"""Run via runtime/python/python.exe -B -m unittest discover -s tests -p test_plan.py."""
from copy import deepcopy
from itertools import permutations
from random import Random
import unittest

from algorithms.optimization.plan import build_plan, _match


def shot(sid, seconds=2, role="main", event="进球", people=(), feature=(), exclude=False):
    return {
        "id": sid, "start": 0, "end": seconds, "role": role,
        "event": event, "people": list(people), "feature": list(feature), "exclude": exclude,
    }


class PlanTests(unittest.TestCase):
    def test_keep_order_and_inputs(self):
        data = [shot("z"), shot("c", role="alt"), shot("a", people=["p1"], event="")]
        old = deepcopy(data)
        plan = build_plan(data, [], {})
        self.assertEqual([s["use"] for s in plan], ["z", "a"])
        self.assertTrue(all(s["action"] == "keep" for s in plan))
        self.assertEqual(data, old)
        self.assertEqual(build_plan([], [], {}), [])

    def test_event_and_people_are_hard_constraints(self):
        data = [
            shot("main", people=["p1", "p2"]),
            shot("false", role="alt", event="另一球"),
            shot("face", role="alt", people=["p1"]),
            shot("disabled", role="alt", exclude=True),
            shot("right", seconds=3, role="alt", people=["p2"], event=" 进球 "),
        ]
        row = build_plan(data, ["p1"], {})[0]
        self.assertEqual(row["action"], "replace")
        self.assertEqual(row["use"], "right")
        self.assertEqual(row["candidates"], [{"id": "right", "score": 67}])
        self.assertEqual(build_plan(data[:-1], ["p1"], {})[0]["action"], "skip")

    def test_unlabeled_cannot_substitute(self):
        data = [shot("m", event=" ", exclude=True), shot("a", event="", role="alt")]
        result = build_plan(data, [], {})[0]
        self.assertIsNone(result["use"])
        self.assertEqual(result["candidates"], [])
        self.assertIn("标签", result["reason"])
        with self.assertRaisesRegex(ValueError, "非空"):
            build_plan(data, [], {"m": "a"})

    def test_joint_assignment_beats_greedy(self):
        data = [shot("m1", 3, exclude=True), shot("m2", 4, exclude=True),
                shot("a1", 4, "alt"), shot("a2", 2, "alt")]
        plan = build_plan(data, [], {})
        self.assertEqual(plan[0]["candidates"][0]["id"], "a1")
        self.assertEqual([s["use"] for s in plan], ["a2", "a1"])
        self.assertEqual([s["use"] for s in build_plan(data[:-1], [], {})], [None, "a1"])

    def test_continuity_counts_when_neighbor_is_manually_replaced(self):
        data = [shot("m", exclude=True), shot("n", exclude=True), shot("keep", feature=[0, 1]),
                shot("red", role="alt", feature=[1, 0]),
                shot("blue", role="alt", feature=[0, 2]),
                shot("pin", role="alt", feature=[0, 1])]
        plan = build_plan(data, [], {"m": "pin"})
        self.assertEqual([s["use"] for s in plan], ["pin", "blue", "keep"])
        self.assertEqual([a["id"] for a in plan[1]["candidates"]], ["blue", "red"])
        self.assertEqual(plan[1]["candidates"][0]["score"], 100)

    def test_lock_and_skip_precedence(self):
        data = [shot("m1", 3, exclude=True), shot("m2", 4, exclude=True),
                shot("a1", 4, "alt"), shot("a2", 2, "alt")]
        plan = build_plan(data, [], {"m1": "a1", "m2": "skip"})
        self.assertEqual([s["use"] for s in plan], ["a1", None])
        self.assertIn("手动", plan[1]["reason"])
        self.assertEqual(plan[1]["candidates"], [{"id": "a2", "score": 50}])

    def test_reject_invalid_overrides(self):
        data = [
            shot("keep"), shot("m1", people=["p"]), shot("m2", exclude=True),
            shot("good", role="alt"), shot("bad", role="alt", people=["p"]),
            shot("other", role="alt", event="不同场次"), shot("disabled", role="alt", exclude=True),
        ]
        for override in (
            {"keep": "skip"}, {"m1": "bad"}, {"m1": "other"}, {"m1": "disabled"},
            {"m1": "missing"}, {"missing": "skip"}, {"m1": "keep"}, {"m1": None},
            {"m1": "good", "m2": "good"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                build_plan(data, ["p"], override)

    def test_reject_ambiguous_ids_missing_people_and_invalid_durations(self):
        for data in ([shot("a"), shot("a", role="alt")], [shot("skip")],
                     [shot("a", 0)], [shot("a", float("inf"))], [dict(shot("a"), people=None)]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                build_plan(data, [], {})

    def test_assignment_agrees_with_exhaustive_search(self):
        rng = Random(2026)
        for n in range(1, 6):
            for m in range(1, 6):
                rows = [f"m{i}" for i in range(n)]
                cols = [f"a{i}" for i in range(m)]
                for _ in range(8):
                    scores = {r: {c: rng.randrange(101) for c in cols} for r in rows}
                    chosen = _match(rows, cols, scores)
                    self.assertEqual(len(chosen), min(n, m))
                    self.assertEqual(len(set(chosen.values())), len(chosen))
                    total = sum(scores[r][c] for r, c in chosen.items())
                    if n <= m:
                        best = max(sum(scores[r][c] for r, c in zip(rows, p)) for p in permutations(cols, n))
                    else:
                        best = max(sum(scores[r][c] for r, c in zip(p, cols)) for p in permutations(rows, m))
                    self.assertEqual(total, best)


if __name__ == "__main__":
    unittest.main()
