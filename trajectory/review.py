"""Create a self-contained local review sheet, without embedding raw model responses."""
import json
from pathlib import Path

from .common import fingerprint, read, save

ERRORS = {
    "grounding": ("控件定位错误", "对照点击坐标与目标框。用 no-repair 和 baseline 比较坐标修正的影响。"),
    "wrong_entity": ("选错对象或版本", "同时校验名称、作者、版本和排名，记录首次选错的候选。"),
    "constraint": ("漏条件或错误重置", "按保留、撤销和新增拆分条件，更新后逐项复查。"),
    "premature": ("过早结束", "在开发集比较 verify 与 baseline 的完成误报和超步率。"),
    "memory": ("跨页面信息遗失", "在离开来源页前保存名称和顺序，切换后重新核对。"),
    "count": ("遗漏、重复或计数错误", "只对目标清单中已确认的新条目计数，按唯一标识去重。"),
    "loop": ("重复操作未恢复", "对照前后图，检查重复触发条件和返回或滚动后的恢复效果。"),
    "input": ("输入或提交错误", "分别确认输入框焦点、实际文本和提交后的结果页。"),
    "planning": ("顺序或路径错误", "标出最早偏离目标的子任务，拆成可独立重跑的短任务。"),
    "other": ("其他任务错误", "回看证据步骤，先补充可验证的错误定义。"),
}


def run_id(audit):
    return fingerprint([audit["run"], audit["meta"]])


def render(out, audit):
    rows = [r for r in audit["rows"] if r["state"] == "logged"]
    rows.sort(key=lambda r: (not bool(r["selection"]), not bool(r["flags"]), r["key"]))
    payload = dict(run=audit["run"], run_id=run_id(audit), rows=rows,
                   errors={k: v[0] for k, v in ERRORS.items()})
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = read(Path(__file__).with_name("review.html")).replace("/*REVIEW_DATA*/", data)
    save(out / "review.html", html)
