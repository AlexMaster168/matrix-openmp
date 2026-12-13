"""OpenMP-версія (numba prange на шарі 'omp') з оцінкою накладних витрат.

Метрики для кожного розміру N і кількості потоків p:
  T1        - час послідовного ядра
  Tp        - час паралельного ядра на p потоках
  S = T1/Tp - прискорення,   E = S/p - ефективність
  T_ov = Tp - T1/p           - накладні витрати (усе, що понад ідеальний поділ)
  T_fj                       - вартість fork/join порожнього паралельного регіону

Запуск:  python omp_matmul.py --sizes 256 512 1024 --threads 1 2 4 8 16
"""
import argparse
import json
import time

import numpy as np
from numba import get_num_threads, set_num_threads, threading_layer

from kernels import (empty_parallel_region, make_matrices, matmul_omp,
                     matmul_seq, warmup)


def best_time(fn, repeats):
    """Мінімальний час із repeats запусків (найменш зашумлена оцінка)."""
    fn()  # прогрів (частота CPU, кеші, page faults)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def forkjoin_cost(repeats=2000):
    """Середній час одного входу/виходу в паралельний регіон."""
    out = np.zeros(get_num_threads())
    empty_parallel_region(out)
    t0 = time.perf_counter()
    for _ in range(repeats):
        empty_parallel_region(out)
    return (time.perf_counter() - t0) / repeats


def paired_times(run_seq, run_par, repeats):
    """T1 і Tp вимірюються по черзі (seq, par, seq, par, ...), щоб обидва
    потрапляли в однакові умови (частота CPU, температура, фонове
    навантаження). Повертає мінімуми."""
    run_seq()
    run_par()  # прогрів
    ts, tp = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_seq()
        ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        run_par()
        tp.append(time.perf_counter() - t0)
    return min(ts), min(tp)


def run(sizes, threads, repeats):
    warmup()
    max_threads = get_num_threads()
    threads = [t for t in threads if t <= max_threads]
    results = {"layer": threading_layer(), "max_threads": max_threads,
               "runs": []}

    for n in sizes:
        A, B = make_matrices(n)
        C = np.zeros((n, n))
        ref = A @ B

        def run_seq():
            C[:] = 0
            matmul_seq(A, B, C)

        for p in threads:
            set_num_threads(p)

            def run_par():
                C[:] = 0
                matmul_omp(A, B, C)
            t1, tp = paired_times(run_seq, run_par, repeats)
            ok = bool(np.allclose(C, ref))
            tfj = forkjoin_cost()
            row = {
                "n": n, "p": p, "t_seq": t1, "t_par": tp,
                "speedup": t1 / tp, "efficiency": t1 / tp / p,
                "overhead": tp - t1 / p,
                "overhead_pct": (tp - t1 / p) / tp * 100,
                "forkjoin": tfj, "correct": ok,
            }
            results["runs"].append(row)
            print(f"[OMP] N={n:5d} p={p:2d}  Tp={tp:8.4f}s  S={row['speedup']:5.2f}"
                  f"  E={row['efficiency']:5.2f}  T_ov={row['overhead']*1e3:8.2f}ms"
                  f"  fork/join={tfj*1e6:6.1f}us  ok={ok}")
        set_num_threads(max_threads)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(args.sizes, args.threads, args.repeats)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
