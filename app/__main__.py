"""Entry point.

    python -m app                       interactive desktop application (demo layout)
    python -m app --scene layout.json   open a saved layout
    python -m app --scene layout.json --report out/     batch mode: no window, writes the report
    python -m app --demo layout.json    write the demo layout to a file
"""
from __future__ import annotations

import argparse
import sys

from . import __doc__ as _doc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sensor-coverage-studio", description=_doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", metavar="FILE", help="要打开的场景文件 (JSON)")
    parser.add_argument("--report", metavar="DIR", help="批处理模式：评估 --scene 并把报告写入该目录，不启动界面")
    parser.add_argument("--res", type=float, metavar="M", help="批处理模式的网格分辨率（米）")
    parser.add_argument("--demo", metavar="FILE", help="把内置示例场景写成 JSON 后退出")
    parser.add_argument("--no-views", action="store_true", help="批处理模式不生成 PNG 视图")
    parser.add_argument("--selftest", metavar="DIR", help=argparse.SUPPRESS)
    return parser


def run_batch(args) -> int:
    from .evaluate import compute_metrics, evaluate
    from .io_report import export_report, load_scene, summary_text
    from .model import validate_scene

    scene = load_scene(args.scene)
    for problem in validate_scene(scene):
        print(f"警告: {problem}", file=sys.stderr)
    result = evaluate(scene, args.res)
    for warning in result.warnings:
        print(f"警告: {warning}", file=sys.stderr)
    paths = export_report(result, scene, args.report, views=() if args.no_views else ("top", "near", "iso"))
    print(summary_text(compute_metrics(result, scene)))
    for path in paths:
        print(f"已写出 {path}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo:
        from .io_report import save_scene
        from .model import default_scene

        save_scene(default_scene(), args.demo)
        print(f"已写出示例场景 {args.demo}")
        return 0
    if args.report:
        if not args.scene:
            raise SystemExit("--report 需要同时指定 --scene")
        return run_batch(args)

    from .ui import run_gui

    return run_gui(args.scene, selftest_dir=args.selftest)


if __name__ == "__main__":
    sys.exit(main())
