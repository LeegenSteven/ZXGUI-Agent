"""Run from the repository root with python -m trajectory."""
import argparse
from datetime import date
from pathlib import Path

from .audit import audit
from .collect import POLICIES, collect, create_plan
from .report import compare, report


def main():
    parser = argparse.ArgumentParser(description="ZXGUI 真机轨迹与复核工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def command(name, help_text, run=True):
        item = sub.add_parser(name, help=help_text)
        item.add_argument("root", type=Path, help="本地实验目录，建议放在 runs 下")
        if run:
            item.add_argument("run", help="策略运行名，例如 v1")
        return item

    p = command("plan", "冻结用例、日期、分组与轮次", False)
    p.add_argument("--split", choices=("dev", "holdout"), default="dev")
    p.add_argument("--mode", choices=("all", "browse", "draft", "account"), default="browse")
    p.add_argument("--template", nargs="+")
    p.add_argument("--variant")
    p.add_argument("--case-id", nargs="+")
    p.add_argument("--as-of", type=date.fromisoformat)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=2026)
    c = command("collect", "查看剩余用例，加 --execute 才会连接设备")
    c.add_argument("--policy", choices=POLICIES, default="baseline")
    c.add_argument("--environment", help="设备、系统和 App 版本的实验标签")
    c.add_argument("--serial")
    c.add_argument("--execute", action="store_true")
    c.add_argument("--batch", action="store_true", help="仅浏览任务可跳过逐条确认")
    c.add_argument("--allow-writes", action="store_true", help="允许逐条确认草稿和测试账号写入")
    c.add_argument("--limit", type=int, default=1)
    c.add_argument("--token-budget", type=int, default=2560000)
    a = command("audit", "过滤动作、抽检并生成离线复核页")
    a.add_argument("--rate", type=float, default=0.2)
    a.add_argument("--all", action="store_true", dest="full")
    r = command("report", "汇总人工结论与失败用例")
    r.add_argument("--labels", type=Path, nargs="+", required=True)
    b = command("compare", "相同任务与轮次的配对比较", False)
    b.add_argument("left")
    b.add_argument("right")
    args = parser.parse_args()
    try:
        if args.cmd == "plan":
            create_plan(args.root, args.split, args.mode, args.template, args.variant,
                        args.rounds, args.seed, args.as_of, args.case_id)
        elif args.cmd == "collect":
            collect(args)
        elif args.cmd == "audit":
            audit(args.root, args.run, args.rate, args.full)
        elif args.cmd == "report":
            report(args.root, args.run, args.labels)
        else:
            compare(args.root, args.left, args.right)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
