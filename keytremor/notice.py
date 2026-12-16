"""Responsible-use notice printed before the commands that capture or decode typing."""

import sys

# Only the commands that record keystrokes or infer them: the analysis and defense commands
# work on existing files or read no typing, so a notice there would just be noise.
CAPTURE_COMMANDS = frozenset({"record", "play", "live", "leakcheck"})

NOTICE = (
    "keytremor: research and education only. Use it on your own typing, on a Mac you own or are\n"
    "authorized to test. You are responsible for complying with the law. No warranty: see DISCLAIMER.md."
)


def show(command: str) -> None:
    # stderr, so piped output of a command stays machine-readable
    if command in CAPTURE_COMMANDS:
        print(NOTICE, file=sys.stderr)
