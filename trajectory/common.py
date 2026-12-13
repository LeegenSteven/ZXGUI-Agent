import hashlib
import json
import math
import os
import re
from pathlib import Path

from agent_base import VALID_ACTIONS

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return path.read_text(encoding="utf-8-sig")


def load(path):
    def reject_constant(value):
        raise ValueError("non_finite_number")

    return json.loads(read(path), parse_constant=reject_constant)


def save(path, data):
    """Atomically replace generated artifacts, including step-level checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def fingerprint(data):
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError(f"不合法的标识 {value!r}")
    return value


def action_issue(action, params):
    """Same validation at execution time and during offline filtering."""
    if not isinstance(action, str) or action not in VALID_ACTIONS or not isinstance(params, dict):
        return "invalid_action"

    def number(v):
        return type(v) in (int, float) and math.isfinite(v)

    def point(p):
        return isinstance(p, list) and len(p) == 2 and all(number(x) and 0 <= x <= 1000 for x in p)

    if action in {"CLICK", "LONG_PRESS", "DOUBLE_CLICK"} and not point(params.get("point")):
        return "invalid_point"
    if action in {"SCROLL", "DRAG"}:
        a, b = params.get("start_point"), params.get("end_point")
        if not point(a) or not point(b) or a == b:
            return "invalid_swipe"
    if action == "TYPE" and (not isinstance(params.get("text"), str) or not params["text"]):
        return "empty_input"
    if action == "OPEN" and (not isinstance(params.get("app_name"), str) or not params["app_name"].strip()):
        return "missing_app"
    if action == "WAIT":
        sec = params.get("seconds")
        if not number(sec) or not 0 < sec <= 60:
            return "invalid_wait"
    if action == "LONG_PRESS":
        ms = params.get("duration", 1000)
        if not number(ms) or not 0 < ms <= 10000:
            return "invalid_duration"
    return None


def read_plan(root):
    plan = load(root / "plan.json")
    if plan["digest"] != fingerprint(plan["study"]):
        raise ValueError("计划内容已发生变化，请重新生成独立的实验目录")
    return plan


def trials(plan):
    for rnd in range(1, plan["study"]["rounds"] + 1):
        for case in plan["study"]["cases"]:
            yield f"r{rnd:02d}/{identifier(case['id'])}", case
