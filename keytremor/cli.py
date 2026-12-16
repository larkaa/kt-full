"""Command-line entry point. Each subcommand dispatches to its own module."""

import argparse
import importlib
import sys

COMMANDS = {
    "record": "record an IMU + keystroke session",
    "train": "train an attack model on recorded sessions",
    "play": "the browser game: it guesses what you type from the motion sensor",
    "live": "live keystroke inference TUI",
    "eval": "evaluate attack models and defenses",
    "shield": "run a haptic countermeasure (noise, burst, decoy, sync)",
    "costs": "measure a shield mode's loudness, CPU, battery and duty cycle",
    "stop": "kill any running haptic helper",
    "whoreads": "list or watch processes reading the IMU",
    "leakcheck": "measure how much a setup leaks",
    "phase0": "Phase 0 feasibility analysis",
    "ablation": "gyro ablation and paper-style within-session score",
    "coverage": "report which key classes a typing corpus actually trains",
    "learn-layout": "rebuild the keycode->character table from a recorded session",
}

# Subcommand name -> module. `learn-layout` cannot be a module name.
MODULES = {"learn-layout": "learn_layout"}

# Commands whose module provides add_args(parser) and main(args).
WITH_ARGS = {"play", "record", "phase0", "whoreads", "train", "eval", "live", "leakcheck", "shield", "costs",
             "ablation", "coverage", "learn-layout"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keytremor", description=__doc__)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name in WITH_ARGS:
            importlib.import_module(f"keytremor.{MODULES.get(name, name)}").add_args(p)
    return parser


def not_implemented(args: argparse.Namespace) -> int:
    print(f"keytremor {args.command}: not implemented yet", file=sys.stderr)
    return 2


def dispatch(args: argparse.Namespace) -> int:
    if args.command == "stop":
        from keytremor import stop

        return stop.main()
    if args.command in WITH_ARGS:
        from keytremor import notice

        notice.show(args.command)
        return importlib.import_module(f"keytremor.{MODULES.get(args.command, args.command)}").main(args)
    return not_implemented(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return dispatch(args)


if __name__ == "__main__":
    sys.exit(main())
