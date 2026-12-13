"""Instantiate the competition-derived GUI cases locally. No ADB or model calls."""

import argparse
import json
import re
from datetime import date, timedelta
from pathlib import Path
from string import Formatter

ROOT = Path(__file__).resolve().parent
MODES = {"browse": "浏览或播放", "draft": "草稿", "account": "测试账号写入"}
SPLITS = ("dev", "holdout")
RUNNER_FIELDS = ("id", "instruction", "app", "max_steps")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def specs():
    return [read_json(p) for p in sorted((ROOT / "specs").glob("*.json"))]


def parameters(variant, as_of=None):
    """Use linked parameter rows, especially for artists, dates and waypoints."""
    p = dict(variant)
    if "start_in" in p:
        start, nights = p["start_in"], p["nights"]
        if start <= 0 or nights <= 0:
            raise ValueError(f"入住偏移和晚数须为正数，见 {p['key']}")
        for key, offset in (("checkin", start), ("checkout", start + nights)):
            p[key] = (as_of + timedelta(days=offset)).isoformat() if as_of else f"{offset} 天后"
    if "first" in p and (p["first"] < 1 or p["last"] - p["first"] + 1 != p["count"]):
        raise ValueError(f"榜单名次范围与曲目数量不符，见 {p['key']}")
    return p


def variant_rows(group, task, as_of):
    # A template can use a different source, e.g. chart positions instead of albums.
    split_key = task.get("split_key", group["split_key"])
    split_by_value = {}
    for variant in task.get("variants", group["variants"]):
        p = parameters(variant, as_of)
        if p["split"] not in SPLITS or not re.fullmatch(r"[a-z0-9_]+", p["key"]):
            raise ValueError(f"无效的分组或素材标识 {task['id']} {p['key']}")
        value = p[split_key]
        if split_by_value.setdefault(value, p["split"]) != p["split"]:
            raise ValueError(f"同一素材跨开发集与留出集 {task['id']} {value}")
        yield p


def expand(groups, as_of=None):
    """Return annotated cases. The input instruction never includes the rubric."""
    seeds = {s["id"] for s in read_json(ROOT.parent / "tasks.json")}
    templates, ids, instructions = set(), set(), set()
    cases = []
    for group in groups:
        seed = group["seed_id"]
        if seed not in seeds:
            raise ValueError(f"未知赛题 {seed}")
        for task in group["templates"]:
            tid = task["id"]
            rows = list(variant_rows(group, task, as_of))
            if tid in templates or not re.fullmatch(r"[A-Z]+[0-9]+", tid):
                raise ValueError(f"模板标识非法或重复 {tid}")
            templates.add(tid)
            if task["mode"] not in MODES or not 1 <= task["max_steps"] <= 100:
                raise ValueError(f"无效的执行类型或步数 {tid}")
            if {p["split"] for p in rows} != set(SPLITS) or not task["checks"]:
                raise ValueError(f"缺少开发集、留出集或验收条件 {tid}")
            for p in rows:
                cid = f"{tid}_{p['key']}"
                try:
                    instruction = task["instruction"].format_map(p)
                    app = group["app"].format_map(p)
                    checks = [s.format_map(p) for s in task["checks"]]
                    req = task.get("requires", "").format_map(p)
                except KeyError as exc:
                    raise ValueError(f"{cid} 缺少参数 {exc}") from exc
                if cid in ids or instruction in instructions:
                    raise ValueError(f"实例标识或指令重复 {cid}")
                ids.add(cid)
                instructions.add(instruction)
                cases.append(dict(
                    id=cid, instruction=instruction, app=app, max_steps=task["max_steps"],
                    seed_id=seed, template_id=tid, variant=p["key"], split=p["split"],
                    mode=task["mode"], precondition=group["precondition"] + req, checks=checks,
                ))
    return cases


def select(cases, split, mode, template_ids=None, variant=None):
    selected = [c for c in cases if c["split"] == split and c["mode"] == mode
                and (not template_ids or c["template_id"] in template_ids)
                and (not variant or c["variant"] == variant)]
    missing = set(template_ids or []) - {c["template_id"] for c in selected}
    if missing or not selected:
        raise ValueError(f"未匹配到指定任务 {sorted(missing)}，请检查模板、素材、--split 和 --mode")
    return selected


def dump(cases, annotated=False):
    if not annotated:
        cases = [{k: c[k] for k in RUNNER_FIELDS} for c in cases]
    return json.dumps(cases, ensure_ascii=False, indent=2) + "\n"


def catalog(groups, cases):
    template_ids = {c["template_id"] for c in cases}
    seeds = {s["id"]: s["instruction"] for s in read_json(ROOT.parent / "tasks.json")}
    lines = [
        "# 任务模板与实例",
        "",
        f"按原始任务顺序列出 {len(template_ids)} 个模板、{len(cases)} 条候选指令。"
        "每个模板展示一条开发集实例和一条留出集实例，验收说明针对第一条。所有实例均待真机验证。",
        "",
        "修改 [specs](specs) 中的参数行或模板后，用 `python tasks/expanded/generate.py --build` 更新本页和任务文件。"
        "分组和复测方法见[使用说明](README.md)。",
        "",
    ]
    for i, g in enumerate(groups, 1):
        seed = g["seed_id"]
        lines += [
            f'<a id="group-{i:02d}"></a>',
            "",
            f"## {i:02d}　{g['title']}",
            "",
            f"原题 `{seed}`　{seeds[seed]}",
            "",
            f"**准备**　{g['precondition']}",
            "",
        ]
        for t in g["templates"]:
            tid = t["id"]
            subset = [c for c in cases if c["template_id"] == tid]
            a = next(c for c in subset if c["split"] == "dev")
            b = next(c for c in reversed(subset) if c["split"] == "holdout")
            slots = dict.fromkeys(k for _, k, _, _ in Formatter().parse(t["instruction"]) if k)
            fields = "、".join(f"`{k}`" for k in slots)
            lines += [
                f"### {tid}　{t['name']}",
                "",
                f"{MODES[t['mode']]} · {len(subset)} 条实例 · 最多 {t['max_steps']} 步 · 可变参数 {fields}",
                "",
                f"- **开发集**　`{a['id']}`　{a['instruction']}",
                f"- **留出集**　`{b['id']}`　{b['instruction']}",
                f"- **验收**　{''.join(a['checks'])}",
            ]
            if t.get("requires"):
                lines.append(f"- **前提**　{a['precondition'][len(g['precondition']):]}")
            lines.append("")
    return "\n".join(lines)


def snapshots(groups, cases):
    yield ROOT / "CATALOG.md", catalog(groups, cases)
    for mode in MODES:
        for split in SPLITS:
            yield ROOT / "cases" / f"{mode}_{split}.json", dump(select(cases, split, mode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--build", action="store_true", help="更新仓库内的目录和 6 个任务文件")
    target.add_argument("--out", type=Path, help="导出筛选后的任务 JSON")
    parser.add_argument("--template", nargs="+", help="一个或多个模板编号，如 F01 F02")
    parser.add_argument("--variant", help="仅生成指定素材，如 football")
    parser.add_argument("--split", choices=SPLITS, help="默认 dev")
    parser.add_argument("--mode", choices=MODES, help="默认 browse")
    parser.add_argument("--as-of", type=date.fromisoformat, help="酒店相对日期转换基准 YYYY-MM-DD")
    parser.add_argument("--annotated", action="store_true", help="附带来源、准备条件和人工验收规则")
    args = parser.parse_args()
    if args.build and any((args.template, args.variant, args.split, args.mode, args.as_of, args.annotated)):
        parser.error("--build 生成完整固定快照，筛选或标注请用 --out")
    groups = specs()
    try:
        cases = expand(groups, args.as_of)
        if args.build:
            for path, content in snapshots(groups, cases):
                path.parent.mkdir(exist_ok=True)
                path.write_text(content, encoding="utf-8")
            print(f"{len(groups)} 个原题，{len(set(c['template_id'] for c in cases))} 个模板，{len(cases)} 条候选实例")
        else:
            rows = select(cases, args.split or "dev", args.mode or "browse", args.template, args.variant)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(dump(rows, args.annotated), encoding="utf-8")
            print(f"{len(rows)} 条候选实例 → {args.out}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
