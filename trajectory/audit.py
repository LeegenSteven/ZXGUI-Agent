"""Offline validation. A usable transition is not a successful task."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict

from PIL import Image

from .common import action_issue, fingerprint, identifier, load, read_plan, save, trials


def frame_info(folder, name, cache):
    if not isinstance(name, str) or not re.fullmatch(r"step_[0-9]+\.png", name):
        return None
    if name not in cache:
        path = folder / name
        cache[name] = None
        try:
            if path.is_symlink():
                return None
            with Image.open(path, formats=["PNG"]) as im:
                im.load()
                rgb = im.convert("RGB")
                # Include dimensions, ignore PNG metadata and compression differences.
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                blank = all(lo == hi for lo, hi in rgb.getextrema())
                cache[name] = (digest, blank)
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            pass
    return cache[name]


def inspect_log(folder, key, case, data, seen):
    """Accept both the original runner's implicit next frame and explicit after frames."""
    if not isinstance(data, dict) or (data.get("case_id"), data.get("instruction")) != (
            case["id"], case["instruction"]):
        raise ValueError("case_mismatch")
    steps, execution = data.get("steps"), data.get("execution")
    if (not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps)
            or not isinstance(execution, dict) or not isinstance(execution.get("exit_reason"), str)):
        raise ValueError("bad_schema")
    flags, rows, frames = set(), [], {}
    stop = execution["exit_reason"]
    if stop != "agent_completed":
        flags.add(stop or "unknown_exit")
    if not steps:
        flags.add("empty_log")
    if len(steps) != execution.get("total_steps") or len(steps) > case["max_steps"]:
        flags.add("count_mismatch")
    if execution.get("errors"):
        flags.add("runner_error")
    if bool(steps and steps[-1].get("action") == "COMPLETE") != (stop == "agent_completed"):
        flags.add("terminal_mismatch")
    terminal = False
    previous = None
    repeats = 0
    for i, s in enumerate(steps, 1):
        errors, alerts = [], []
        events = s.get("events", {})
        if not isinstance(events, dict):
            events = {}
        alerts.extend(k for k in ("forced_recovery", "parse_fallback") if events.get(k))
        action = s.get("action")
        params = s.get("params")
        issue = action_issue(action, params)
        if issue:
            errors.append(issue)
        if type(s.get("step")) is not int or s["step"] != i:
            errors.append("bad_sequence")
        if terminal:
            errors.append("after_stop")
        if s.get("execution_error"):
            errors.append("execution_error")
        if s.get("empty_response") or ("raw_output" in s and not s["raw_output"]):
            errors.append("empty_response")
        if action == "OPEN" and not issue and params["app_name"] not in case["app"].split(","):
            alerts.append("unexpected_app")
        before = s.get("screenshot")
        a = frame_info(folder, before, frames)
        if not a:
            errors.append("bad_before")
        elif int(before[5:-4]) != i:
            errors.append("frame_number")
        elif a[1]:
            alerts.append("uniform_frame")
        after, b = None, None
        if action == "COMPLETE":
            terminal = True
            if i != len(steps):
                errors.append("early_terminal_record")
        else:
            if i == len(steps) and not s.get("after") and s.get("dispatched"):
                alerts.append("incomplete_capture")
            if s.get("dispatched") is False:
                errors.append("not_dispatched")
            nxt = steps[i] if i < len(steps) else None
            if nxt is not None and nxt.get("step") != i + 1:
                errors.append("non_adjacent")
            after = s.get("after", nxt.get("screenshot") if nxt is not None else None)
            if nxt is not None and after != nxt.get("screenshot"):
                errors.append("frame_mismatch")
            b = frame_info(folder, after, frames)
            if not b or before == after:
                errors.append("bad_after")
            elif int(after[5:-4]) != i + 1:
                errors.append("frame_number")
            elif b[1]:
                alerts.append("uniform_frame")
            if a and b and a[0] == b[0] and action != "WAIT":
                alerts.append("unchanged")
            signature = fingerprint([action, params])
            repeats = repeats + 1 if previous == signature else 1
            if repeats >= 3 and action != "WAIT":
                alerts.append("repeated_action")
            previous = signature
        status = "rejected" if errors else "terminal" if terminal else "accepted"
        row = dict(trial=key, step=i, action=action, params=params, events=events, before=before if a else None,
                   after=after if b else None, status=status, errors=errors,
                   alerts=list(dict.fromkeys(alerts)), decision_ms=s.get("decision_ms"))
        if status == "accepted":
            sig = fingerprint([case["id"], a[0], action, params, b[0]])
            if sig in seen:
                row.update(status="duplicate", duplicate_of=seen[sig])
            else:
                seen[sig] = [key, i]
        flags.update(errors + alerts)
        rows.append(row)
    return dict(state="logged", exit=stop, flags=sorted(flags), steps=rows,
                tokens=execution.get("tokens"), digest=fingerprint([data, frames]))


def inspect_trial(out, key, case, seen):
    folder = out / key
    result = dict(key=key, case=case, steps=[], flags=[], exit=None)
    if not folder.exists():
        return dict(result, state="missing")
    try:
        if (folder / "blocked.json").exists():
            return dict(result, state="blocked", reason=load(folder / "blocked.json")["reason"])
        data = load(folder / "data.json")
        result.update(inspect_log(folder, key, case, data, seen))
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
        result.update(state="invalid", flags=["unreadable_log"])
    except ValueError as exc:
        result.update(state="invalid", flags=[str(exc)])
    return result


def sample(rows, split, seed, rate, full=False):
    """Census problematic runs. Within each remaining template take a stable sample."""
    if not 0 < rate <= 1:
        raise ValueError("--rate 必须在 (0, 1] 内")
    groups = defaultdict(list)
    for r in rows:
        r["selection"] = ""
        candidates = [s["step"] for s in r.get("steps", []) if s["status"] == "accepted"]
        r["spot"] = min(candidates, key=lambda n: fingerprint([seed, r["key"], n]), default=None)
        if r["state"] != "logged":
            continue
        if full or split == "holdout":
            r["selection"] = "full"
        elif r["case"]["mode"] != "browse" or r["flags"]:
            r["selection"] = "priority"
        else:
            groups[r["case"]["template_id"]].append(r)
    for group in groups.values():
        group.sort(key=lambda r: fingerprint([seed, r["key"]]))
        for r in group[:math.ceil(rate * len(group))]:
            r["selection"] = "sample"


def audit(root, run, rate=0.2, full=False):
    plan = read_plan(root)
    out = root / identifier(run)
    meta = load(out / "run.json")
    if meta["plan"] != plan["digest"]:
        raise ValueError("运行与任务计划不匹配")
    seen = {}
    rows = [inspect_trial(out, key, case, seen) for key, case in trials(plan)]
    study = plan["study"]
    sample(rows, study["split"], study["seed"], rate, full)
    audit_id = fingerprint([run, meta, rate, full, rows])
    counts = dict(planned=len(rows), states=dict(Counter(r["state"] for r in rows)),
                  selection=dict(Counter(r["selection"] for r in rows if r["selection"])),
                  steps=dict(Counter(s["status"] for r in rows for s in r["steps"])),
                  events=dict(Counter(k for r in rows for s in r["steps"] for k in s["events"])),
                  exit_reasons=dict(Counter(r["exit"] for r in rows if r["exit"])),
                  flags=dict(Counter(flag for r in rows for flag in r["flags"])))
    for status in ("accepted", "rejected", "duplicate", "terminal"):
        lines = (json.dumps(dict(s, case_id=r["case"]["id"], template_id=r["case"]["template_id"]),
                            ensure_ascii=False) + "\n" for r in rows for s in r["steps"] if s["status"] == status)
        save(out / f"{status}.jsonl", "".join(lines))
    record = dict(audit_id=audit_id, run=run, meta=meta, counts=counts, split=study["split"],
                  rate=rate, seed=study["seed"], rows=rows)
    save(out / "audit.json", record)
    from .review import render
    render(out, record)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return record
