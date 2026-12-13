"""Opt-in live collector. Importing this module does not connect a device."""
import hashlib
import subprocess
import time
from dataclasses import asdict
from datetime import date, datetime, timezone

from agent import Agent
from agent_base import AgentInput
from device_controller import DeviceController
from tasks.expanded import generate

from .common import ROOT, action_issue, fingerprint, identifier, load, read_plan, save, trials

POLICIES = ("baseline", "verify", "no-repair")
VERIFY = """
在选择 COMPLETE 之前，重新对照原指令核验最终页面、约束条件及禁止操作。
需要先改再撤销时，区分当前应保留和应取消的条件。要求停在预览或草稿时，禁止继续提交。
若缺少证据，只执行一个能核对结果且不重复提交的动作。不要仅凭先前计划宣布完成。
"""


class TrackedAgent(Agent):
    """Capture interventions without persisting the model's free-form output."""
    def act(self, input_data):
        self.events = {}
        return super().act(input_data)

    def _repair_click_coordinates(self, raw_output, parsed):
        fixed = super()._repair_click_coordinates(raw_output, parsed)
        if parsed != fixed:
            self.events["point_repair"] = {
                "original": parsed["parameters"]["point"], "corrected": fixed["parameters"]["point"]
            }
        return fixed

    def _forced_recovery_action(self):
        self.events["forced_recovery"] = True
        return super()._forced_recovery_action()

    def _recover_action_from_raw(self, raw_output):
        self.events["parse_fallback"] = True
        return super()._recover_action_from_raw(raw_output)


class VerifyAgent(TrackedAgent):
    def _build_system_prompt(self, instruction):
        return super()._build_system_prompt(instruction) + VERIFY


def make_agent(policy):
    agent = VerifyAgent() if policy == "verify" else TrackedAgent()
    if policy == "no-repair":
        agent.ENABLE_TARGET_BOX_REPAIR = False
    return agent


def create_plan(root, split="dev", mode="browse", template=None, variant=None,
                rounds=1, seed=2026, as_of=None, case_ids=None):
    if not 1 <= rounds <= 100:
        raise ValueError("--rounds 必须在 1 到 100 之间")
    as_of = as_of or date.today()
    rows = generate.expand(generate.specs(), as_of)
    cases = [c for c in rows if c["split"] == split and (mode == "all" or mode == c["mode"])
             and (not template or c["template_id"] in template)
             and (not variant or c["variant"] == variant)
             and (not case_ids or c["id"] in case_ids)]
    if (not cases or set(template or ()) - {c["template_id"] for c in cases}
            or set(case_ids or ()) - {c["id"] for c in cases}):
        raise ValueError("用例未匹配，请核对模板、素材、分组和模式")
    study = dict(split=split, seed=seed, rounds=rounds, as_of=as_of.isoformat(), cases=cases)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", dict(study=study, digest=fingerprint(study)))
    print(f"{len(cases)} 条实例 × {rounds} 轮，单策略最多 {sum(c['max_steps'] for c in cases)*rounds} 次决策")
    return read_plan(root)


def now():
    return datetime.now(timezone.utc).isoformat()


def run_one(folder, case, agent, device, token_budget, sleep=time.sleep):
    """One decision per screenshot. The next input is also the preceding action's result."""
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "data.json"
    steps = []
    execution = dict(total_steps=0, exit_reason="interrupted", errors=[], tokens=0)
    data = dict(case_id=case["id"], instruction=case["instruction"], max_steps=case["max_steps"],
                started_at=now(), execution=execution, steps=steps)
    save(path, data)
    stage = "device_error"
    try:
        agent.reset()
        if not device.press_home():
            raise RuntimeError("HOME failed")
        sleep(2)
        for n in range(1, case["max_steps"] + 2):
            stage = "device_error"
            frame = device.screenshot()
            filename = f"step_{n:03d}.png"
            frame.save(folder / filename, "PNG")
            if steps:
                steps[-1]["after"] = filename
                save(path, data)
            if n > case["max_steps"]:
                execution["exit_reason"] = "max_steps_reached"
                break
            stage = "agent_error"
            start = time.monotonic()
            output = agent.act(AgentInput(instruction=case["instruction"], current_image=frame, step_count=n))
            elapsed = round((time.monotonic() - start) * 1000)
            usage = asdict(output.usage) if output.usage else {}
            execution["tokens"] += usage.get("total_tokens", 0)
            action, params = output.action, output.parameters
            row = dict(step=n, action=action, params=params, screenshot=filename,
                       decision_ms=elapsed, usage=usage, execution_error=None,
                       events=getattr(agent, "events", {}),
                       empty_response=not bool(output.raw_output), dispatched=False)
            steps.append(row)
            execution["total_steps"] = n
            issue = action_issue(action, params)
            if action == "OPEN" and not issue and params["app_name"] not in case["app"].split(","):
                issue = "unexpected_app"
            if issue or execution["tokens"] >= token_budget:
                row["execution_error"] = issue or "token_exceeded"
                execution["exit_reason"] = "invalid_action" if issue else "token_exceeded"
                break
            if action == "COMPLETE":
                execution["exit_reason"] = "agent_completed"
                break
            if len(steps) >= 3 and all(s["empty_response"] for s in steps[-3:]):
                row["execution_error"] = "empty_response"
                execution["exit_reason"] = "model_error"
                break
            # Preserve the intent on interruption, without claiming it was executed.
            save(path, data)
            stage = "device_error"
            ok, _ = device.execute(action, params)
            row["dispatched"] = bool(ok)
            if not ok:
                row["execution_error"] = "device_execute_failed"
                execution["errors"].append(f"step {n}: device_execute_failed")
            save(path, data)
            sleep(1)
    except Exception as exc:
        execution["exit_reason"] = stage
        execution["errors"].append(type(exc).__name__)
    finally:
        data["finished_at"] = now()
        save(path, data)
    return data


def provenance(agent, device, environment, policy, digest):
    files = ["agent.py", "agent_base.py", "device_controller.py", "utils/action_parser.py",
             "trajectory/collect.py", "trajectory/common.py"]
    code = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(plan=digest, policy=policy, model=agent.model_id, environment=environment,
                resolution=[device.screen_width, device.screen_height], code=code, commit=commit)


def collect(args):
    plan = read_plan(args.root)
    out = args.root / identifier(args.run)
    todo = [(key, c) for key, c in trials(plan) if not (out / key).exists()]
    print(f"计划 {plan['study']['split']}，剩余 {len(todo)} 次，本批上限 {args.limit} 次。")
    if not todo or not args.execute:
        print("未连接设备。")
        return
    if not args.environment or args.limit < 1 or args.token_budget < 1:
        raise ValueError("执行时需提供 --environment 及正数预算")
    if any(c["mode"] != "browse" for _, c in todo[:args.limit]) and (not args.allow_writes or args.batch):
        raise ValueError("草稿和账号写入需要 --allow-writes，并逐条检查环境，不能启用 --batch")
    agent = make_agent(args.policy)
    if not agent.api_key:
        raise ValueError("请在本机配置 VLM_API_KEY，不要把它写入任务文件")
    import openai  # noqa: F401  fail before reaching the device if the dependency is missing
    device = DeviceController(serial=args.serial)
    budget = args.token_budget
    try:
        device.connect()
        meta = provenance(agent, device, args.environment, args.policy, plan["digest"])
        meta_file = out / "run.json"
        if meta_file.exists():
            if load(meta_file) != meta:
                raise ValueError("本批次模型、设备配置或代码已变化，请指定新的运行名")
        else:
            save(meta_file, meta)
        for key, case in todo[:args.limit]:
            print(key, case["instruction"], "\n", case["precondition"])
            if not args.batch:
                ans = input("确认已重置环境，输入 y 执行，b 记录环境阻塞，其他键退出 > ").strip()
                if ans == "b":
                    save(out / key / "blocked.json", {"reason": input("请记录阻塞原因 > ").strip()})
                    continue
                if ans != "y":
                    break
            data = run_one(out / key, case, agent, device, budget)
            budget -= data["execution"]["tokens"]
            reason = data["execution"]["exit_reason"]
            print(key, reason, "剩余 token 预算", budget)
            if reason in {"device_error", "agent_error", "model_error", "token_exceeded"} or budget <= 0:
                break
    finally:
        device.restore_ime()
