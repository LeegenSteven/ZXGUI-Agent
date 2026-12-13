"""Offline regression checks. Run via unittest discovery from the repository root."""

import ast
import json
import unittest
from collections import Counter
from copy import deepcopy
from datetime import date

import generate as gen


class TaskBankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = gen.specs()
        cls.cases = gen.expand(cls.groups)

    def test_seed_coverage_and_counts(self):
        seeds = gen.read_json(gen.ROOT.parent / "tasks.json")
        self.assertEqual([g["seed_id"] for g in self.groups], [s["id"] for s in seeds])
        self.assertEqual(len(self.groups), 10)
        self.assertTrue(all(len(g["templates"]) == 4 for g in self.groups))
        counts = Counter((r["template_id"], r["split"]) for r in self.cases)
        self.assertEqual(len(counts), 80)
        for (_, split), n in counts.items():
            self.assertEqual(n, 4 if split == "dev" else 2)
        for field in ("id", "instruction"):
            self.assertEqual(len({r[field] for r in self.cases}), 240)

    def test_apps_and_runner_contract(self):
        # Read the public mapping without importing ADB, the API client or Pillow.
        module = ast.parse((gen.ROOT.parents[1] / "device_controller.py").read_text(encoding="utf-8"))
        app_map = next(ast.literal_eval(n.value) for n in module.body
                       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "APP_PACKAGE_MAP")
        for r in self.cases:
            self.assertTrue(set(r["app"].split(",")) <= set(app_map), r["id"])
            self.assertGreaterEqual(len(r["checks"]), 2)
            self.assertNotRegex(r["instruction"] + r["precondition"] + "".join(r["checks"]), r"[{}]")
        minimal = json.loads(gen.dump(self.cases))
        self.assertTrue(all(set(r) == {"id", "instruction", "app", "max_steps"} for r in minimal))
        self.assertEqual(json.loads(gen.dump(self.cases, annotated=True)), self.cases)

    def test_explicit_modes_and_matching(self):
        self.assertEqual(Counter(r["mode"] for r in self.cases),
                         {"browse": 210, "draft": 6, "account": 24})
        restricted = {"C04": "draft", "K03": "account", "K04": "account",
                      "X03": "account", "X04": "account"}
        for r in self.cases:
            self.assertEqual(r["mode"], restricted.get(r["template_id"], "browse"))
        rows = gen.select(self.cases, "dev", "browse", ["F01", "F02"], "football")
        self.assertEqual([r["id"] for r in rows], ["F01_football", "F02_football"])
        for ids in (["C04"], ["K03"], ["F01", "bad"]):
            with self.assertRaises(ValueError):
                gen.select(self.cases, "dev", "browse", ids)

    def test_linked_parameters_and_disjoint_material(self):
        for g in self.groups:
            samples = {s: {v[g["split_key"]] for v in g["variants"] if v["split"] == s}
                       for s in gen.SPLITS}
            self.assertTrue(samples["dev"].isdisjoint(samples["holdout"]))
        for v in self.groups[4]["variants"]:
            self.assertEqual(len({v[k] for k in ("origin", "via", "other", "destination")}), 4)
        for v in self.groups[9]["templates"][-1]["variants"]:
            self.assertEqual(v["last"] - v["first"] + 1, v["count"])
        g = deepcopy(self.groups[0])
        g["variants"][1]["split"] = "holdout"
        with self.assertRaisesRegex(ValueError, "同一素材"):
            gen.expand([g])

    def test_hotel_dates(self):
        v = {"key": "leap", "start_in": 1, "nights": 2}
        self.assertEqual(gen.parameters(v, date(2028, 2, 28))["checkin"], "2028-02-29")
        self.assertEqual(gen.parameters(v, date(2028, 2, 28))["checkout"], "2028-03-02")
        with self.assertRaises(ValueError):
            gen.parameters(dict(v, nights=0))
        cases = gen.expand(self.groups, date(2026, 12, 25))
        case = gen.select(cases, "dev", "browse", ["H01"], "lijiang")[0]
        self.assertIn("2027-01-08", case["instruction"])
        self.assertIn("2027-01-10", case["checks"][0])

    def test_bad_specs_are_rejected(self):
        for mutate in ("missing", "id", "instruction", "range"):
            g = deepcopy(self.groups[-1])
            if mutate == "missing":
                del g["variants"][0]["artist"]
            elif mutate == "id":
                g["templates"][1]["id"] = g["templates"][0]["id"]
            elif mutate == "instruction":
                g["templates"][1]["instruction"] = g["templates"][0]["instruction"]
            else:
                g["templates"][-1]["variants"][0]["last"] = 9
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                gen.expand([g])

    def test_committed_files_match_specs(self):
        for path, content in gen.snapshots(self.groups, self.cases):
            with self.subTest(path=path.name):
                self.assertEqual(path.read_text(encoding="utf-8"), content, "Run generate.py --build")


if __name__ == "__main__":
    unittest.main()
