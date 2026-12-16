"""Run independent model fits in worker processes.

Eval trains a few hundred small models (candidates × inner/outer folds × learning-curve
fractions). Measured on the MacBook Air M5:
- the GPU (MPS) work is compute-bound: 2-4 processes sharing the GPU finish a batch of CNN fits
  no faster than one process, so GPU fits go to ONE lane (KT_GPU_JOBS, default 1);
- CPU fits (gradient boosting, kNN, and every net when torch has no GPU, e.g. on Windows/Linux
  CPU builds) scale with the cores, so they go to a pool of KT_JOBS processes (default: all
  cores, minus the GPU lanes when there is a GPU);
- the two lanes run at the same time.
KT_JOBS=1 runs everything inline in this process, in order (what the tests use).

Workers are spawned (fork is unsafe with MPS/Accelerate). The shared windows are NOT pickled
into them (that broke on Windows for large arrays): each spec's x / y are written once as .npy
under features.cache_dir() / "shared" (content-hashed), and workers np.load them with
mmap_mode="r". Each worker gets its share of CPU threads (torch + OpenMP/BLAS). Tasks are
submitted longest-first (cost hint) and results come back in task order, so the output does not
depend on KT_JOBS (every fit seeds its own RNGs).
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SHARED = None


@dataclass
class XY:
    """What a worker needs from a Windows: the signal and the labels."""
    x: np.ndarray
    y: np.ndarray


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def has_gpu() -> bool:
    import torch

    return torch.backends.mps.is_available() or torch.cuda.is_available()


def gpu_jobs() -> int:
    return max(1, _env_int("KT_GPU_JOBS", 1)) if has_gpu() else 0


def n_jobs() -> int:
    """Total worker budget (KT_JOBS, default and cap: the CPU count)."""
    cpus = os.cpu_count() or 1
    return max(1, min(_env_int("KT_JOBS", cpus), cpus))


def threads_per_job(jobs: int) -> int:
    return max(1, (os.cpu_count() or 1) // max(jobs, 1))


def share(ws: dict, root: Path) -> dict:
    """{key: Windows} → {key: (x.npy, y.npy)} under root, named by a hash of the content."""
    out = {}
    for key, w in ws.items():
        x, y = np.ascontiguousarray(w.x, np.float32), np.ascontiguousarray(w.y, np.int64)
        h = hashlib.sha1(x.tobytes())
        h.update(y.tobytes())
        h.update(str(x.shape).encode())
        d = Path(root) / h.hexdigest()[:20]
        if not (d / "y.npy").exists():
            tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "x.npy", x)
            np.save(tmp / "y.npy", y)
            try:
                os.replace(tmp, d)
            except OSError:  # same content already written by another run
                for f in tmp.iterdir():
                    f.unlink()
                tmp.rmdir()
        out[key] = (str(d / "x.npy"), str(d / "y.npy"))
    return out


def _init(paths: dict, threads: int) -> None:
    global _SHARED
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(threads)
    threadpool_limits(threads)
    _SHARED = {k: XY(np.load(x, mmap_mode="r"), np.load(y)) for k, (x, y) in paths.items()}


def _call(fn, task):
    return fn(task, _SHARED)


class Progress:
    """Prints "fits done/total, elapsed, ETA" to stderr at most every `every` seconds (and at the
    end), so a long eval is never silent. ETA assumes the remaining fits cost what the done ones did."""

    def __init__(self, total: int, label: str = "fits", every: float = 30.0, out=None):
        self.total, self.label, self.every = total, label, every
        self.out = out or sys.stderr
        self.done = 0
        self.t0 = self.last = time.monotonic()

    def step(self) -> None:
        self.done += 1
        now = time.monotonic()
        if now - self.last >= self.every or self.done == self.total:
            self.last = now
            print(self.line(now), file=self.out, flush=True)

    def line(self, now: float | None = None) -> str:
        el = (now or time.monotonic()) - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else float("nan")
        return f"  {self.label} {self.done}/{self.total}, {el / 60:.1f} min elapsed, ETA {eta / 60:.1f} min"


class Runner:
    """with Runner(ws) as r: results = r.map(fn, tasks, cost=..., lane=...)

    ws: {key: Windows}. fn(task, shared) must be a module-level function (pickled by name) and
    may only use shared[key].x / .y. lane(task) -> "gpu" | "cpu" (default "cpu")."""

    def __init__(self, ws: dict, jobs: int | None = None):
        self.ws = ws
        self.jobs = jobs or n_jobs()
        self.pools: dict[str, ProcessPoolExecutor] = {}
        self.paths = None

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc) -> None:
        for p in self.pools.values():
            p.shutdown(cancel_futures=True)
        self.pools = {}

    def _pool(self, lane: str) -> ProcessPoolExecutor:
        if lane not in self.pools:
            if self.paths is None:
                from keytremor import features

                self.paths = share(self.ws, features.cache_dir() / "shared")
            gpu = gpu_jobs()
            size = min(gpu, self.jobs) if lane == "gpu" else max(1, self.jobs - gpu)
            threads = 2 if lane == "gpu" else threads_per_job(size)
            self.pools[lane] = ProcessPoolExecutor(size, mp_context=mp.get_context("spawn"),
                                                   initializer=_init, initargs=(self.paths, threads))
        return self.pools[lane]

    def map(self, fn, tasks: list, cost=None, lane=None, label: str = "fits") -> list:
        prog = Progress(len(tasks), label)
        if self.jobs <= 1:
            out = []
            for t in tasks:
                out.append(fn(t, self.ws))
                prog.step()
            return out
        order = sorted(range(len(tasks)), key=lambda i: -cost(tasks[i])) if cost else range(len(tasks))
        use_gpu = gpu_jobs() > 0
        futures = {}
        for i in order:
            name = "gpu" if use_gpu and lane is not None and lane(tasks[i]) == "gpu" else "cpu"
            futures[i] = self._pool(name).submit(_call, fn, tasks[i])
        for _ in as_completed(futures.values()):
            prog.step()
        return [futures[i].result() for i in range(len(tasks))]
