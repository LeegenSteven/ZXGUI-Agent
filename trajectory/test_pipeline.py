"""Run with python -B -m unittest trajectory.test_pipeline. No ADB or API requests."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from agent_base import AgentInput, AgentOutput, UsageInfo
from device_controller import DeviceController
from .audit import audit, inspect_log, sample
from .collect import collect, create_plan, make_agent, run_one
from .common import action_issue, load, read_plan, save, trials
from .report import compare, report
from .review import run_id


class StubAgent:
    api_key = "fixture"
    model_id = "fixture"

    def __init__(self, sequence=None):
        self.sequence = sequence or [("CLICK", {"point": [400, 200]}), ("COMPLETE", {})]

    def reset(self):
        self.calls = []

    def act(self, data):
        self.calls.append(data)
        action, params = self.sequence[len(self.calls) - 1]
        return AgentOutput(action, params, "private output", UsageInfo(2, 3, 5))


class StubDevice:
    screen_width, screen_height = 30, 64

    def __init__(self):
        self.n = 0
        self.actions = []

    def connect(self):
        return True

    def restore_ime(self):
        self.restored = True

    def press_home(self):
        return True

    def screenshot(self):
        self.n += 1
        im = Image.new("RGB", (30, 64), "white")
        im.putpixel((0, 1), (0, 0, self.n))
        return im

    def execute(self, action, params):
        self.actions.append(action)
        return True, None


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        self.enter = redirect_stdout(io.StringIO())
        self.enter.__enter__()
        self.addCleanup(self.enter.__exit__, None, None, None)
        self.plan = create_plan(self.root, template=["F01"], as_of=date(2027, 1, 1))
        self.key, self.case = next(trials(self.plan))

    def setup_run(self, name="v1"):
        out = self.root / name
        meta = dict(plan=self.plan["digest"], model="mock", environment="offline",
                    resolution=[30, 64], policy=name)
        save(out / "run.json", meta)
        return out

    def record(self, out, key=None, case=None, agent=None, device=None, budget=100):
        return run_one(out / (key or self.key), case or self.case,
                       agent or StubAgent(), device or StubDevice(), budget, sleep=lambda _: None)

    def test_plan_freezes_240_with_correct_coverage(self):
        for split, count in (("dev", 160), ("holdout", 80)):
            plan = create_plan(self.root / split, split, "all", rounds=2)
            self.assertEqual(len(list(trials(plan))), count * 2)
            self.assertEqual(len({c["id"] for _, c in trials(plan)}), count)
        self.plan["study"]["cases"][0]["instruction"] = "changed"
        save(self.root / "plan.json", self.plan)
        with self.assertRaises(ValueError):
            read_plan(self.root)
        with self.assertRaises(FileExistsError):
            create_plan(self.root)

    def test_dry_run_does_not_connect_and_writes_require_ack(self):
        args = SimpleNamespace(root=self.root, run="v1", limit=1, execute=False)
        with patch("trajectory.collect.DeviceController") as device:
            collect(args)
            device.assert_not_called()
            args.root = self.root / "sensitive"
            create_plan(args.root, mode="account")
            args.execute = True
            args.token_budget, args.environment = 100, "offline"
            args.allow_writes, args.batch = False, False
            with self.assertRaises(ValueError):
                collect(args)
            device.assert_not_called()

    def test_real_collect_path_with_stubbed_external_boundaries(self):
        args = SimpleNamespace(root=self.root, run="v1", policy="baseline", limit=1,
                               token_budget=100, environment="offline", batch=True,
                               execute=True, serial=None, allow_writes=False)
        device = StubDevice()
        with patch("trajectory.collect.DeviceController", return_value=device), \
                patch("trajectory.collect.make_agent", return_value=StubAgent()), \
                patch.dict("sys.modules", openai=object()), \
                patch("trajectory.collect.run_one", side_effect=lambda *a: run_one(*a, sleep=lambda _: None)):
            collect(args)
            collect(args)
            self.assertTrue(device.restored)
            self.assertEqual(len(list((self.root / "v1").glob("r*/*/data.json"))), 2)
            args.environment = "different"
            with self.assertRaises(ValueError):
                collect(args)

    def test_application_acknowledges_device_failure(self):
        device = DeviceController()
        with patch.object(device, "tap", return_value=False):
            self.assertFalse(device.execute("CLICK", {"point": [300, 400]})[0])

    def test_controlled_policy_changes(self):
        a, b, c = map(make_agent, ("baseline", "verify", "no-repair"))
        self.assertTrue(a.ENABLE_TARGET_BOX_REPAIR)
        self.assertFalse(c.ENABLE_TARGET_BOX_REPAIR)
        self.assertEqual(a._build_system_prompt("task"), c._build_system_prompt("task"))
        self.assertTrue(b._build_system_prompt("task").startswith(a._build_system_prompt("task")))

    def test_record_repair_and_recovery_without_model_text(self):
        agent = make_agent("baseline")
        response = "TargetBox: [100,100,300,300]\nAction: click(point='<point>700 800</point>')"
        with patch.object(agent, "_call_llm", return_value=(response, None)):
            for i in range(1, 4):
                out = agent.act(AgentInput("task", Image.new("RGB", (600, 1000)), i))
                self.assertEqual(agent.events["point_repair"]["corrected"], [200, 200])
            self.assertTrue(agent.events["forced_recovery"])
            self.assertEqual(out.action, "SCROLL")

    def test_terminal_is_not_transition_and_no_raw_response(self):
        out = self.setup_run()
        agent = StubAgent()
        data = self.record(out, agent=agent)
        self.assertNotIn("private output", json.dumps(data))
        self.assertNotIn("checks", vars(agent.calls[0]))
        self.assertEqual(data["execution"]["tokens"], 10)
        self.assertEqual(data["steps"][0]["after"], data["steps"][1]["screenshot"])
        a = audit(self.root, "v1")
        self.assertEqual(a["counts"]["steps"], {"accepted": 1, "terminal": 1})
        self.assertEqual(a["counts"]["states"], {"logged": 1, "missing": 3})
        self.assertTrue((out / "review.html").is_file())
        with self.assertRaises(FileExistsError):
            self.record(out)

    def test_limit_gets_final_frame(self):
        out = self.setup_run()
        d = self.record(out, case=dict(self.case, max_steps=1))
        self.assertEqual(d["execution"]["exit_reason"], "max_steps_reached")
        self.assertTrue((out / self.key / d["steps"][0]["after"]).exists())
        self.assertEqual(audit(self.root, "v1")["counts"]["steps"], {"accepted": 1})

    def test_invalid_and_out_of_scope_actions_not_dispatched(self):
        for action, params in [("CLICK", {"point": [-1, 10]}), ("OPEN", {"app_name": "其他应用"})]:
            d = StubDevice()
            out = self.setup_run(action)
            data = self.record(out, agent=StubAgent([(action, params)]), device=d)
            self.assertEqual(data["execution"]["exit_reason"], "invalid_action")
            self.assertEqual(d.actions, [])
            self.assertEqual(audit(self.root, action)["counts"]["steps"], {"rejected": 1})
        for action, params in [("WAIT", {"seconds": float("nan")}), ("TYPE", {"text": ""}),
                               ("DRAG", {"start_point": [0, 0], "end_point": [0, 0]}),
                               ("CLICK", {"point": [True, 500]}), ("BOGUS", {})]:
            self.assertTrue(action_issue(action, params))

    def test_failed_execution_budget_and_image_corruption(self):
        d = StubDevice()
        out = self.setup_run()
        with patch.object(d, "execute", return_value=(False, "failure")):
            self.record(out, device=d)
        self.assertIn("execution_error", audit(self.root, "v1")["rows"][0]["flags"])
        (out / self.key / "step_002.png").write_bytes(b"broken png")
        r = audit(self.root, "v1")["rows"][0]
        self.assertTrue({"bad_before", "bad_after"} <= set(r["flags"]))
        d = StubDevice()
        data = self.record(self.setup_run("v2"), device=d, budget=4)
        self.assertEqual(data["execution"]["exit_reason"], "token_exceeded")
        self.assertFalse(d.actions)

    def test_legacy_pairing_dedup_and_bad_records(self):
        out = self.setup_run()
        data = self.record(out)
        del data["steps"][0]["after"]
        seen = {}
        def check():
            return inspect_log(out / self.key, self.key, self.case, data, seen)["steps"][0]
        self.assertEqual(check()["status"], "accepted")
        self.assertEqual(check()["status"], "duplicate")
        data["steps"][1]["step"] = 4
        self.assertIn("non_adjacent", check()["errors"])
        data["steps"][0]["screenshot"] = "../unexpected.png"
        self.assertIn("bad_before", check()["errors"])
        keys = [k for k, _ in trials(self.plan)]
        save(out / keys[1] / "data.json", "{")
        save(out / keys[2] / "blocked.json", {"reason": "unavailable"})
        save(out / keys[3] / "data.json", dict(data, case_id="wrong"))
        self.assertEqual(audit(self.root, "v1")["counts"]["states"],
                         {"logged": 1, "invalid": 2, "blocked": 1})

    def test_stratification_is_reproducible_and_holdout_is_census(self):
        rows = [dict(state="logged", key=str(i), case=dict(template_id=str(i//10), mode="browse"),
                     flags=[] if i else ["unchanged"]) for i in range(20)]
        sample(rows, "dev", 7, 0.2)
        selected = {r["key"] for r in rows if r["selection"]}
        self.assertIn("0", selected)
        self.assertEqual(len(selected), 5)
        rows.reverse()
        sample(rows, "dev", 7, 0.2)
        self.assertEqual({r["key"] for r in rows if r["selection"]}, selected)
        sample(rows, "holdout", 7, 0.2)
        self.assertTrue(all(r["selection"] == "full" for r in rows))

    def adjudicate(self, name, verdicts):
        out = self.setup_run(name)
        for k, c in trials(self.plan):
            self.record(out, k, c)
        a = audit(self.root, name)
        labels = {}
        for r, v in zip(a["rows"], verdicts):
            failed = v == "fail"
            labels[r["key"]] = dict(verdict=v, evidence=[1, 2], note="synthetic", digest=r["digest"],
                                    spot=dict(step=r["spot"], result="aligned"),
                                    checks=["yes", "no" if failed else "yes"],
                                    first=2 if failed else None, error="premature" if failed else "")
        path = out / "test-labels.json"
        save(path, dict(run_id=run_id(a), labels=labels))
        return path, report(self.root, name, [path])

    def test_human_verdict_and_pairing(self):
        _, r = self.adjudicate("v1", ["fail", "pass", "pass", "blocked"])
        self.assertEqual(r["summary"]["spot_checks"], {"aligned": 4})
        steps = (self.root / "v1" / "reviewed_steps.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual([json.loads(s)["step"] for s in steps], [1] * 4)
        self.assertEqual(r["summary"]["false_completion"]["denominator"], 3)
        self.assertEqual(r["summary"]["false_completion"]["numerator"], 1)
        self.assertEqual(len(load(self.root / "v1" / "regression.json")), 1)
        self.adjudicate("v2", ["pass", "pass", "fail", "pass"])
        result = compare(self.root, "v1", "v2")
        self.assertEqual(result["matched"], 3)
        self.assertEqual(len(result["regressed"]), 1)
        self.assertEqual(result["gained"], [self.key])
        self.assertEqual(result["delta_pp"], 0)

    def test_stale_conflicting_and_invalid_labels_are_rejected(self):
        path, _ = self.adjudicate("v1", ["pass"])
        for field, value in (("checks", ["no", "yes"]), ("evidence", [99]), ("spot", {"step": 2, "result": "aligned"}), ("digest", "stale")):
            obj = load(path)
            obj["labels"][self.key][field] = value
            save(path.parent / "bad.json", obj)
            with self.assertRaises(ValueError):
                report(self.root, "v1", [path.parent / "bad.json"])
        obj = load(path)
        obj["labels"][self.key]["note"] = "conflict"
        save(path.parent / "bad.json", obj)
        with self.assertRaises(ValueError):
            report(self.root, "v1", [path, path.parent / "bad.json"])


if __name__ == "__main__":
    unittest.main()
