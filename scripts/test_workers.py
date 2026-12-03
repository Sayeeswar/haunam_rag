"""Worker processes for multi-part questions (src/workers.py), with real processes.

Offline: the models load from the local Hugging Face cache (HF_HUB_OFFLINE=1), and the
draft step gets no LLM candidates, so no API call is made.
Run: .venv/Scripts/python.exe -X utf8 scripts/test_workers.py [--no-load]
  --no-load  skip the test that loads the real models in two workers (~5 GB, ~1 min)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pipeline  # noqa: E402
import workers  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, name: str) -> None:
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def main() -> int:
    # ------------------------------------------------------------ planning
    check(workers.plan_workers(cores=16, memory_gb=32) == (4, 3), "16 cores, 32 GB: 4 workers x 3 threads")
    check(workers.plan_workers(cores=8, memory_gb=16) == (2, 3),
          "8 cores, 16 GB: memory allows 2 workers (16*0.6=9.6 GB, app 2.5, 2.5 each)")
    check(workers.plan_workers(cores=2, memory_gb=64) == (1, 1), "2 cores: 1 worker, 1 thread")
    check(workers.plan_workers(cores=8, memory_gb=4) == (0, 7),
          "container with too little RAM: no extra worker processes")
    check(workers.plan_workers(cores=8, memory_gb=None)[0] == 2 or workers.total_memory_gb() is not None,
          "unknown RAM: 2 workers")
    mem = workers.total_memory_gb()
    plan = workers.plan_workers()
    print(f"  this machine: {os.cpu_count()} cores, {mem and round(mem, 1)} GB RAM -> "
          f"{plan[0]} workers x {plan[1]} threads")
    check(mem is not None and mem > 1, "RAM read from the system")

    # ------------------------------------------------------------ real processes, no models
    n, threads = 2, 2
    pool = workers.make_pool(n, threads, load=False)
    try:
        t0 = time.perf_counter()
        infos = list(pool.map(workers.worker_info, [1.0] * n))
        took = time.perf_counter() - t0
    finally:
        pool.shutdown()
    pids = {i["pid"] for i in infos}
    print(f"  workers: {infos} ({took:.1f}s)")
    check(len(pids) == n and os.getpid() not in pids, "each job in its own process, not the app's")
    check(all(i["torch_threads"] == threads and i["omp"] == str(threads) for i in infos),
          f"each worker limited to {threads} CPU threads (torch + OMP)")

    # ------------------------------------------------------------ real search in workers
    if "--no-load" in sys.argv:
        print("  (skipped the model-loading test)")
    else:
        pool = workers.make_pool(2, max(1, ((os.cpu_count() or 2) - 1) // 2))
        try:
            t0 = time.perf_counter()
            workers.start(pool, 2)
            print(f"  2 workers loaded their models in {time.perf_counter() - t0:.0f}s")
            infos = list(pool.map(workers.worker_info, [0.5, 0.5]))
            check(all(i["loaded"] for i in infos), "every worker has its own Retriever loaded")
            parts = pipeline.run_parts_in_processes(
                pool, ["What is the dharma of Chitta?", "Does everything happen by prarabda?"],
                8, {}, candidates=[])
        finally:
            pool.shutdown()
        for p in parts:
            print(f"  {p.question}: {[s['ref_id'] for s in p.sources]} | error: {p.error}")
        check([p.question for p in parts] == ["What is the dharma of Chitta?",
                                              "Does everything happen by prarabda?"],
              "parts come back in question order")
        check(len(parts[0].sources) == 6 and parts[0].sources[0]["ref_id"] == "q243",
              "worker's search: 6 passages, Q243 first for chitta")
        check(any(s["ref_id"] == "q015" for s in parts[1].sources), "worker's search: Q15 for prarabda")
        check(all(p.draft is None and p.error for p in parts), "no candidates: no draft, no API call")

    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
