"""Command line entry point for batch scans and the desktop UI."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from skyscope import __version__
from skyscope.config import AppConfig, load_config
from skyscope.pipeline import ScanResult, run_scan


def _ensure_cli_console() -> None:
    """Attach or allocate a console for CLI mode in a windowed PyInstaller build."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        attached = bool(kernel.AttachConsole(ctypes.c_uint(-1).value))
        if not attached:
            kernel.AllocConsole()
        try:
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            sys.stdin = open("CONIN$", encoding="utf-8", errors="replace")
            return
        except OSError:
            pass
    sys.stdout = sys.stdout or open(os.devnull, "w", encoding="utf-8")
    sys.stderr = sys.stderr or open(os.devnull, "w", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skyscope",
        description="Offline, streaming analysis of night-sky image sequences.",
    )
    parser.add_argument("--version", action="version", version=f"SkyScope {__version__}")
    commands = parser.add_subparsers(dest="command")

    scan = commands.add_parser("scan", help="analyze a file or folder of images")
    scan.add_argument("path", type=Path, help="folder or single image file")
    scan.add_argument("--out", required=True, type=Path, help="report/checkpoint output folder")
    scan.add_argument("--config", type=Path, help="optional JSON settings file")
    scan.add_argument("--z-threshold", type=float, help="override the robust z-score threshold")
    alignment = scan.add_mutually_exclusive_group()
    alignment.add_argument("--align", dest="align_frames", action="store_true")
    alignment.add_argument("--no-align", dest="align_frames", action="store_false")
    scan.set_defaults(align_frames=None)
    scan.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume from a compatible checkpoint (default: enabled)",
    )
    scan.add_argument(
        "--backend",
        choices=("auto", "cpu", "cuda"),
        help="compute backend (default: CUDA when available, otherwise CPU)",
    )

    commands.add_parser("gui", help="open the desktop interface")
    return parser


def _effective_config(args: argparse.Namespace) -> AppConfig:
    config = load_config(args.config) if args.config else AppConfig()
    changes = {}
    if args.z_threshold is not None:
        changes["z_threshold"] = args.z_threshold
    if args.align_frames is not None:
        changes["align_frames"] = args.align_frames
    if args.backend is not None:
        changes["compute_backend"] = args.backend
    return replace(config, **changes) if changes else config


def _run_cli_scan(args: argparse.Namespace) -> int:
    settings = _effective_config(args)
    stop_event = threading.Event()
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop_event.set())
    last_print = 0.0

    def show_progress(current: int, total: int) -> None:
        nonlocal last_print
        now = time.monotonic()
        if current >= total or now - last_print >= 0.5:
            percent = 100.0 * current / max(total, 1)
            print(f"\r{current:,}/{total:,} кадров ({percent:5.1f}%)", end="", flush=True)
            last_print = now

    try:
        result: ScanResult = run_scan(
            args.path,
            args.out,
            config=settings,
            resume=args.resume,
            stop_event=stop_event,
            on_progress=show_progress,
        )
    finally:
        signal.signal(signal.SIGINT, old_handler)
        print()

    if result.already_complete:
        print(f"Сканирование уже завершено. Отчёт: {result.report_path}")
    elif result.stopped:
        print(
            f"Остановлено на кадре {result.processed_frames:,}; "
            f"чекпоинт сохранён. Отчёт: {result.report_path}"
        )
    else:
        print(
            f"Готово: {result.processed_frames:,} кадров, {result.event_count:,} событий. "
            f"Отчёт: {result.report_path}"
        )
    return 130 if result.stopped else 0


def main(argv: list[str] | None = None) -> int:
    effective_argv = sys.argv[1:] if argv is None else argv
    if effective_argv and effective_argv[0] != "gui":
        _ensure_cli_console()
    parser = _build_parser()
    args = parser.parse_args(effective_argv)
    if args.command == "scan":
        try:
            return _run_cli_scan(args)
        except Exception as exc:
            print(f"SkyScope: {exc}", file=sys.stderr)
            return 2
    if args.command in (None, "gui"):
        try:
            from skyscope.gui.main_window import run_gui

            return run_gui()
        except Exception as exc:
            _ensure_cli_console()
            print(f"Не удалось запустить GUI: {exc}", file=sys.stderr)
            return 2
    parser.print_help()
    return 2
