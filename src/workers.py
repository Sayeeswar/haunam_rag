"""Worker processes for multi-part questions: one part per process.

A question with several parts (pipeline.split_question) gets one process per part,
each doing that part's search and draft. A one-part question stays in the app's own
process. The pool is started once (app.py caches it) and kept: every worker loads its
own Retriever (FAISS index, graph, BM25, the BGE model and the cross-encoder) when it
starts, so a question never waits for models to load.

Resources (plan_workers):
  CPU     one core is left for the app; the rest is shared out, each worker gets
          (cores - 1) // workers torch threads (OMP/MKL threads set to match), so the
          workers don't fight over the same cores.
  memory  each worker holds its own copy of the models, about WORKER_MEMORY_GB. Python
          cannot reserve or cap memory per process, so the number of workers is
          budgeted instead: at most MEMORY_SHARE of the machine's RAM, minus what the
          app's own process uses (about one worker's worth).

    workers, threads = plan_workers()
    pool = make_pool(workers, threads)
    part = pool.submit(run_part, "What is chitta?", 6, {}, candidates).result()
"""
from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

log = logging.getLogger("workers")

MAX_PROCESS_WORKERS = 4      # = prompting.MAX_PARTS: one process per part at most
WORKER_MEMORY_GB = 2.5       # BGE ~0.45 + reranker ~1.1 + index/graph/BM25 + torch/Python
MEMORY_SHARE = 0.6           # share of the machine's RAM the app + workers may use

_RETRIEVER = None            # the worker's own Retriever (set by _init_worker)


# ------------------------------------------------------------------ planning


def total_memory_gb() -> float | None:
    """Available memory limit in GB (None if it can't be read)."""
    try:
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / 1024 ** 3
            return None
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
        limit = _cgroup_memory_gb()
        return min(physical, limit) if limit is not None else physical
    except (AttributeError, ValueError, OSError):
        return None


def _cgroup_memory_gb() -> float | None:
    """Read Linux container memory limits when present (host RAM can be much larger)."""
    paths = (Path("/sys/fs/cgroup/memory.max"),
             Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    for path in paths:
        try:
            raw = path.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if raw == "max":
            continue
        try:
            limit = int(raw)
        except ValueError:
            continue
        if 0 < limit < 1 << 60:
            return limit / 1024 ** 3
    return None


def plan_workers(cores: int | None = None, memory_gb: float | None = None) -> tuple[int, int]:
    """(worker processes, torch threads per worker) for this machine."""
    cores = cores or os.cpu_count() or 1
    memory_gb = total_memory_gb() if memory_gb is None else memory_gb
    by_cpu = max(1, cores - 1)                       # one core left for the app
    if memory_gb is None:
        by_memory = 2                                # unknown RAM: stay modest
    else:                                            # the app itself ~ one worker's worth
        by_memory = int((memory_gb * MEMORY_SHARE - WORKER_MEMORY_GB) // WORKER_MEMORY_GB)
    workers = max(0, min(MAX_PROCESS_WORKERS, by_cpu, by_memory))
    if workers == 0:
        return 0, max(1, cores - 1)
    threads = max(1, (cores - 1) // workers)
    return workers, threads


# ------------------------------------------------------------------ the pool


def _limit_threads(threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    torch.set_num_threads(threads)


def _init_worker(threads: int, load: bool) -> None:
    """Runs once in each new worker process."""
    _limit_threads(threads)   # before the models load, so they use only these threads
    if not load:
        return
    import llm
    llm.load_env()            # the API key for the drafts (also inherited from the app)
    global _RETRIEVER
    from retrieve import Retriever
    _RETRIEVER = Retriever()
    _RETRIEVER.embed("warm up")                              # load BGE now
    _RETRIEVER.reranker.predict([("warm up", "warm up")])    # and the cross-encoder


def make_pool(workers: int, threads: int, load: bool = True) -> ProcessPoolExecutor:
    """A pool of `workers` processes, each limited to `threads` CPU threads.

    "spawn" on every platform: fresh processes that import only what they need (never
    the Streamlit app), as Windows does anyway.
    """
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init_worker, initargs=(threads, load))


def start(pool: ProcessPoolExecutor, workers: int) -> None:
    """Start all workers now (each loads its models), instead of on the first question."""
    list(pool.map(worker_info, [0.5] * workers))


# ------------------------------------------------------------------ jobs (run in a worker)


def worker_info(sleep: float = 0.0) -> dict:
    """This worker's process id and CPU threads (for tests and the start-up check)."""
    import torch
    time.sleep(sleep)
    return {"pid": os.getpid(), "torch_threads": torch.get_num_threads(),
            "omp": os.environ.get("OMP_NUM_THREADS"), "loaded": _RETRIEVER is not None}


def run_part(question: str, k: int, search_options: dict, candidates: list):
    """One part of a question: search, then draft. Returns a pipeline.Part."""
    import pipeline
    import prompting
    part = pipeline.Part(question)
    try:
        results = _RETRIEVER.retrieve(question, k=k, **search_options)
        part.sources = [prompting.source_from_result(r) for r in results]
    except Exception as err:   # noqa: BLE001
        part.error = f"search failed: {type(err).__name__}: {err}"
        return part
    pipeline.draft_one(part, candidates)
    return part
