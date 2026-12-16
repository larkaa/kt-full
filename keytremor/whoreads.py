"""`keytremor whoreads`: which processes hold the SPU motion sensors open.

Reads the IORegistry with plain `ioreg` (no root needed). Every open
IOKit user client carries an `IOUserClientCreator = "pid N, name"`
property, so each client under an `AppleSPUHIDDevice` names a process
that has that sensor open. See docs/whoreads-notes.md.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

IOREG_CMD = ["ioreg", "-l", "-w0", "-r", "-c", "AppleSPUHIDDevice"]
VENDOR_PAGE = 0xFF00
# Only the usages this project has confirmed (kt-imu); others are printed as numbers.
SENSORS = {3: "accel", 9: "gyro"}
# Clients these system daemons open at boot on this machine (see notes). Matched by
# executable path: the name in IOUserClientCreator is chosen by the process itself.
SYSTEM_PROCS = {
    "WindowServer": "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer",
    "locationd": "/usr/libexec/locationd",
}

HEADER = re.compile(r"^(?P<prefix>[ |]*)\+-o (?P<name>\S+)\s+<class (?P<cls>[^,]+), id (?P<id>0x[0-9a-f]+)")
PROP = re.compile(r'^[ |]*"(?P<key>[^"]+)" = (?P<val>.*)$')
CREATOR = re.compile(r'^"pid (?P<pid>\d+), (?P<proc>.*)"$')


@dataclass(frozen=True)
class Client:
    pid: int
    process: str
    client_class: str
    client_id: str
    device_id: str
    usage_page: int
    usage: int

    @property
    def sensor(self) -> str:
        if self.usage_page == VENDOR_PAGE and self.usage in SENSORS:
            return SENSORS[self.usage]
        return f"usage {self.usage_page:#06x}/{self.usage}"

    @property
    def system(self) -> bool:
        path = SYSTEM_PROCS.get(self.process)
        return path is not None and exe_path(self.pid) == path


@lru_cache(maxsize=256)
def exe_path(pid: int) -> str:
    """Executable path of a live process, or "" if it is gone or hidden from us."""
    r = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def _int(value: str | None) -> int:
    try:
        return int(value or "-1")
    except ValueError:
        return -1


def parse_nodes(text: str) -> list[dict]:
    """Flatten ioreg tree text into nodes with depth, class, id and props."""
    nodes: list[dict] = []
    for line in text.splitlines():
        m = HEADER.match(line)
        if m:
            depth = len(m["prefix"]) // 2
            nodes.append({"depth": depth, "cls": m["cls"], "id": m["id"], "props": {}})
            continue
        p = PROP.match(line)
        if p and nodes:
            nodes[-1]["props"][p["key"]] = p["val"].strip()
    return nodes


def parse(text: str) -> list[Client]:
    """Every user client under an AppleSPUHIDDevice, with its owner process."""
    clients: list[Client] = []
    stack: list[dict] = []
    for node in parse_nodes(text):
        del stack[node["depth"]:]
        stack.append(node)
        creator = CREATOR.match(node["props"].get("IOUserClientCreator", ""))
        device = next((n for n in reversed(stack) if n["cls"] == "AppleSPUHIDDevice"), None)
        if not creator or device is None:
            continue
        clients.append(Client(
            pid=int(creator["pid"]),
            process=creator["proc"],
            client_class=node["cls"],
            client_id=node["id"],
            device_id=device["id"],
            usage_page=_int(device["props"].get("PrimaryUsagePage")),
            usage=_int(device["props"].get("PrimaryUsage")),
        ))
    return clients


def snapshot() -> list[Client]:
    out = subprocess.run(IOREG_CMD, capture_output=True, text=True, check=True).stdout
    return parse(out)


def select(clients: list[Client], show_all: bool) -> list[Client]:
    if show_all:
        return clients
    return [c for c in clients if c.sensor in SENSORS.values()]


def format_row(c: Client) -> str:
    tag = "system" if c.system else "OTHER"
    return f"{c.sensor:<18} pid {c.pid:<7} {c.process:<24} {c.client_class:<30} {tag}"


def notify(message: str) -> None:
    script = f"display notification {json.dumps(message)} with title \"keytremor whoreads\""
    subprocess.run(["osascript", "-e", script], capture_output=True, check=False)


def diff(old: set[Client], new: set[Client]) -> tuple[set[Client], set[Client]]:
    return new - old, old - new


def watch(args: argparse.Namespace) -> int:
    seen = set(select(snapshot(), args.all))
    for c in sorted(seen, key=lambda c: c.pid):
        print(f"present  {format_row(c)}", flush=True)
    try:
        while True:
            time.sleep(args.interval)
            now = set(select(snapshot(), args.all))
            opened, closed = diff(seen, now)
            stamp = time.strftime("%H:%M:%S")
            for c in sorted(opened, key=lambda c: c.pid):
                print(f"{stamp} OPENED {format_row(c)}", flush=True)
                if args.notify and not c.system:
                    notify(f"{c.process} (pid {c.pid}) opened the {c.sensor}")
            for c in sorted(closed, key=lambda c: c.pid):
                print(f"{stamp} closed {format_row(c)}", flush=True)
            seen = now
    except KeyboardInterrupt:
        return 0


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--all", action="store_true", help="include every SPU device, not just accel/gyro")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.add_argument("--watch", action="store_true", help="poll and report clients that open or close")
    p.add_argument("--interval", type=float, default=2.0, help="watch poll period in seconds")
    p.add_argument("--notify", action="store_true", help="with --watch: macOS notification for non-system clients")


def main(args: argparse.Namespace) -> int:
    if args.watch:
        return watch(args)
    clients = select(snapshot(), args.all)
    if args.json:
        rows = [asdict(c) | {"sensor": c.sensor, "system": c.system} for c in clients]
        print(json.dumps(rows, indent=2))
        return 0
    for c in clients:
        print(format_row(c))
    if not any(not c.system for c in clients):
        print("no non-system reader of the motion sensors", file=sys.stderr)
    return 0
