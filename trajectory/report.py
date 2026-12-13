"""Human-grounded error summaries and comparisons on the same trial keys."""

import json
from collections import Counter, defaultdict
from statistics import mean

from .common import identifier, load, save
from .review import ERRORS, run_id

DECIDED = {"pass", "fail"}


def validate(row, label):
    problem = f"标注与轨迹或证据不一致 {row['key']}"
    if not isinstance(label, dict) or row["state"] != "logged" or label.get("digest") != row["digest"]:
        raise ValueError(problem)
    spot = label.get("spot")
    if spot and (not isinstance(spot, dict) or spot.get("step") != row["spot"] or row["spot"] is None
                 or spot.get("result") not in ("aligned", "reject", "unclear")):
        raise ValueError(problem)
    verdict, checks = label.get("verdict"), label.get("checks")
    evidence = label.get("evidence")
    steps = {s["step"] for s in row["steps"]}
    images = {s["step"] for s in row["steps"] if s["before"] or s["after"]}

    def valid(step):
        return type(step) is int and step in steps

    if (verdict not in ("pass", "fail", "blocked", "unclear")
            or not isinstance(checks, list) or len(checks) != len(row["case"]["checks"])
            or not all(c in ("yes", "no", "unknown") for c in checks)
            or not isinstance(evidence, list) or not all(map(valid, evidence))
            or (verdict in DECIDED and (not evidence or not images.intersection(evidence)))
            or (verdict != "pass" and not str(label.get("note") or "").strip())):
        raise ValueError(problem)
    if verdict == "pass" and any(c != "yes" for c in checks):
        raise ValueError(problem)
    if verdict == "fail" and ("no" not in checks or label.get("error") not in ERRORS
                              or not valid(label.get("first"))):
        raise ValueError(problem)


def merge_labels(audit, paths):
    rows = {r["key"]: r for r in audit["rows"]}
    labels = {}
    for path in paths:
        payload = load(path)
        if payload.get("run_id") != run_id(audit) or not isinstance(payload.get("labels"), dict):
            raise ValueError(f"不是本次运行的标注 {path}")
        for key, value in payload["labels"].items():
            if key not in rows:
                raise ValueError(f"未知轨迹 {key}")
            validate(rows[key], value)
            if key in labels and labels[key] != value:
                raise ValueError(f"人工标注冲突，请先复查 {key}")
            labels[key] = value
    return labels


def metric(a, b):
    return {"numerator": a, "denominator": b, "value": a / b if b else None}


def fmt(m):
    if not m["denominator"]:
        return "暂无可判定样本"
    return f"{m['numerator']}/{m['denominator']} ({m['value']:.1%})"


def describe(rows):
    verdicts = Counter(r["verdict"] for r in rows)
    stopped = [r for r in rows if r["claimed"] and r["verdict"] in DECIDED]
    decided = verdicts["pass"] + verdicts["fail"]
    return dict(planned=len(rows), verdicts=dict(verdicts),
                reviewed_success=metric(verdicts["pass"], decided),
                false_completion=metric(sum(r["verdict"] == "fail" for r in stopped), len(stopped)),
                errors=dict(Counter(r["error"] for r in rows if r["verdict"] == "fail")))


def report(root, run, paths):
    out = root / identifier(run)
    audit = load(out / "audit.json")
    labels = merge_labels(audit, paths)
    rows = []
    groups = {k: defaultdict(list) for k in ("template_id", "app", "mode")}
    failed, regression = defaultdict(list), {}
    spots = []
    for r in audit["rows"]:
        label = labels.get(r["key"], {})
        verdict = label.get("verdict", "unreviewed" if r["state"] == "logged" else r["state"])
        case = r["case"]
        if label.get("spot"):
            step = r["steps"][r["spot"] - 1]
            spots.append(dict(step, alignment=label["spot"]["result"], case_id=case["id"],
                              verdict=verdict, note=label.get("note")))
        record = dict(key=r["key"], case_id=case["id"], verdict=verdict, decisions=len(r["steps"]),
                      claimed=r["exit"] == "agent_completed", exit=r["exit"],
                      error=label.get("error"), first=label.get("first"), evidence=label.get("evidence", []),
                      selected=bool(r["selection"]), tokens=r.get("tokens"))
        rows.append(record)
        for field, bucket in groups.items():
            bucket[case[field]].append(record)
        if verdict == "fail":
            failed[record["error"]].append(record)
            if audit["split"] == "dev":
                regression[case["id"]] = case
    summary = describe(rows)
    summary["spot_checks"] = dict(Counter(s["alignment"] for s in spots))
    save(out / "reviewed_steps.jsonl", "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in spots))
    selected = [r for r in rows if r["selected"]]
    summary["queue_coverage"] = metric(sum(r["key"] in labels for r in selected), len(selected))
    summary["groups"] = {k: {name: describe(items) for name, items in sorted(b.items())}
                         for k, b in groups.items()}
    summary["coverage"] = metric(len(labels), len(rows))
    result = dict(run=run, audit_id=audit["audit_id"], meta=audit["meta"], split=audit["split"],
                  summary=summary, counts=audit["counts"], rows=rows)
    save(out / "report.json", result)
    if audit["split"] == "dev":
        save(out / "regression.json", list(regression.values()))
    lines = [
        f"# 轨迹复盘 · {run}", "",
        f"已标注 {fmt(summary['coverage'])}，抽检队列完成 {fmt(summary['queue_coverage'])}。",
        f"已判定样本通过率 {fmt(summary['reviewed_success'])}。"
        f"已判定的自报完成中实际失败 {fmt(summary['false_completion'])}。",
        "",
        "优先抽检异常会改变样本构成。以上比率仅描述已判定样本，不能从抽检子集直接推算整体成功率。",
        "", "## 覆盖情况", "",
        " · ".join(f"{k} {v}" for k, v in sorted(summary["verdicts"].items())), "",
        "步级记录　" + " · ".join(f"{k} {v}" for k, v in audit["counts"]["steps"].items()), "",
        f"实际抽检的动作对 {len(spots)} 条，其中对齐 {summary['spot_checks'].get('aligned', 0)} 条，"
        f"错配 {summary['spot_checks'].get('reject', 0)} 条，存疑 {summary['spot_checks'].get('unclear', 0)} 条。",
        "", "## 首个错误与复核依据", "",
    ]
    if not failed:
        lines.append("暂无人工确认的失败记录。")
    for code, failures in sorted(failed.items(), key=lambda x: -len(x[1])):
        title, suggestion = ERRORS[code]
        refs = "、".join(f"`{r['key']}` 第 {r['first']} 步" for r in failures)
        lines += [f"### {title}（{len(failures)} 次）", "", refs, ""]
        if audit["split"] == "dev":
            lines += [f"建议验证　{suggestion}", ""]
    for field, title in (("template_id", "模板"), ("app", "应用组合"), ("mode", "执行类型")):
        lines += ["", f"## 按{title}统计", "", "| 分组 | 计划 | 人工通过 / 可判定 | 误报 / 已判定自报完成 |",
                  "|---|---:|---:|---:|"]
        for name, stats in summary["groups"][field].items():
            lines.append(f"| {name} | {stats['planned']} | {fmt(stats['reviewed_success'])} | "
                         f"{fmt(stats['false_completion'])} |")
    save(out / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    return result


def compare(root, left, right):
    def load_report(name):
        folder = root / identifier(name)
        r = load(folder / "report.json")
        if r["audit_id"] != load(folder / "audit.json")["audit_id"]:
            raise ValueError("审核数据已更新，请重新生成报告")
        return r

    a, b = load_report(left), load_report(right)
    if left == right or any(a["meta"][k] != b["meta"][k]
                            for k in ("plan", "model", "environment", "resolution")):
        raise ValueError("需要同一计划、模型与设备环境下的两个不同运行名")
    controls = {r["key"]: r for r in a["rows"]}
    candidates = {r["key"]: r for r in b["rows"]}
    if controls.keys() != candidates.keys():
        raise ValueError("两份报告的任务与轮次不一致")
    pairs, excluded, wins, losses, cost = [], [], [], [], []
    for key, x in controls.items():
        y = candidates[key]
        if x["verdict"] not in DECIDED or y["verdict"] not in DECIDED:
            excluded.append(dict(key=key, left=x["verdict"], right=y["verdict"]))
            continue
        pairs.append((x, y))
        if x["verdict"] != y["verdict"]:
            (wins if y["verdict"] == "pass" else losses).append(key)
        elif x["verdict"] == "pass":
            cost.append(y["decisions"] - x["decisions"])
    both = len(pairs)
    before, after = (describe([p[i] for p in pairs]) for i in (0, 1))
    diff = round(100 * (len(wins) - len(losses)) / both, 2) if both else None
    result = dict(left=left, right=right, plan=a["meta"]["plan"], matched=both,
                  excluded=excluded, gained=wins, regressed=losses, before=before, after=after,
                  delta_pp=diff, both_pass=len(cost), mean_step_delta=mean(cost) if cost else None)
    basename = f"compare_{left}_vs_{right}"
    save(root / (basename + ".json"), result)
    lines = [f"# 配对复测 · {left} → {right}", "",
             f"可判定配对 {both}/{len(controls)}，未纳入 {len(excluded)} 对。仅统计两版均可判定的相同任务和轮次。",
             f"通过率 {fmt(before['reviewed_success'])} → {fmt(after['reviewed_success'])}。",
             f"自报完成误报率 {fmt(before['false_completion'])} → {fmt(after['false_completion'])}。"]
    if both:
        lines += [f"通过率变化 {diff:+.2f} 个百分点。", "",
                  f"转为通过（{len(wins)}）　" + "、".join(wins),
                  f"转为失败（{len(losses)}）　" + "、".join(losses)]
    if cost:
        lines.append(f"共同通过的 {len(cost)} 对平均决策步数变化 {mean(cost):+.2f} 步。")
    if excluded:
        lines.append("存在未配对记录。请查看 JSON 中的 excluded，检查缺失、阻塞和抽检覆盖。")
    save(root / (basename + ".md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return result
