"""MPI-версія (mpi4py): стрічкове розбиття за рядками.

Схема:
  0. rank 0 генерує A, B
  1. Scatterv - кожен процес отримує свою смугу рядків A
  2. Bcast    - кожен процес отримує всю B
  3. локальне множення (те саме послідовне ядро, що й у бенчмарку)
  4. Gatherv  - збирання смуг C на rank 0

Кожна фаза міряється окремо (MPI.Wtime, з бар'єрами), тому накладні витрати
розкладаються на: розсилку A, розсилку B, збирання C і дисбаланс навантаження.

Запуск:  mpiexec -n 4 python mpi_matmul.py --sizes 256 512 1024 --out res.json
"""
import argparse
import json
import time

import numpy as np
from mpi4py import MPI

from kernels import make_matrices, matmul_seq


def split_rows(n, size):
    """Кількість рядків для кожного процесу (залишок - першим процесам)."""
    base, rem = divmod(n, size)
    return np.array([base + (1 if r < rem else 0) for r in range(size)])


def one_run(comm, n):
    rank, size = comm.Get_rank(), comm.Get_size()
    rows = split_rows(n, size)
    counts = rows * n
    displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
    my_rows = int(rows[rank])

    if rank == 0:
        A, B = make_matrices(n)
        C = np.empty((n, n))
    else:
        A, B, C = None, np.empty((n, n)), None
    A_loc = np.empty((my_rows, n))
    C_loc = np.zeros((my_rows, n))

    comm.Barrier()
    t0 = MPI.Wtime()
    comm.Scatterv([A, counts, displs, MPI.DOUBLE] if rank == 0 else None,
                  A_loc, root=0)
    comm.Barrier()
    t1 = MPI.Wtime()
    comm.Bcast(B, root=0)
    comm.Barrier()
    t2 = MPI.Wtime()

    c0 = MPI.Wtime()
    matmul_seq(A_loc, B, C_loc)
    my_compute = MPI.Wtime() - c0
    comm.Barrier()
    t3 = MPI.Wtime()

    comm.Gatherv(C_loc, [C, counts, displs, MPI.DOUBLE] if rank == 0 else None,
                 root=0)
    comm.Barrier()
    t4 = MPI.Wtime()

    computes = comm.gather(my_compute, root=0)
    if rank != 0:
        return None
    return {
        "scatter_A": t1 - t0,
        "bcast_B": t2 - t1,
        "compute_phase": t3 - t2,          # до бар'єра = час найповільнішого
        "compute_max": max(computes),
        "compute_mean": float(np.mean(computes)),
        "imbalance": max(computes) - float(np.mean(computes)),
        "gather_C": t4 - t3,
        "total": t4 - t0,
        "correct": bool(np.allclose(C, A @ B)),
    }


def seq_on_root(comm, n):
    """Послідовне множення на rank 0 - парний замір T1 в тих самих умовах.
    Інші процеси чекають на Ibarrier зі sleep (а не busy-wait у Barrier),
    щоб не забирати ядра у вимірювання."""
    t = None
    if comm.Get_rank() == 0:
        A, B = make_matrices(n)
        C = np.zeros((n, n))
        t0 = MPI.Wtime()
        matmul_seq(A, B, C)
        t = MPI.Wtime() - t0
    req = comm.Ibarrier()
    while not req.Test():
        time.sleep(0.001)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    # прогрів: компіляція/завантаження ядра з кешу на кожному процесі
    a = np.ones((4, 4))
    matmul_seq(a, a, np.zeros((4, 4)))

    results = {"procs": size, "runs": []}
    for n in args.sizes:
        one_run(comm, min(n, 64))  # прогрів комунікацій
        seq_on_root(comm, n)       # прогрів послідовного ядра
        best, t_seq = None, float("inf")
        for _ in range(args.repeats):
            r = one_run(comm, n)
            ts = seq_on_root(comm, n)
            if rank == 0:
                t_seq = min(t_seq, ts)
                if best is None or r["total"] < best["total"]:
                    best = r
        if rank == 0:
            best.update({"n": n, "p": size, "t_seq": t_seq})
            results["runs"].append(best)
            comm_t = best["scatter_A"] + best["bcast_B"] + best["gather_C"]
            print(f"[MPI] N={n:5d} p={size:2d}  T={best['total']:8.4f}s"
                  f"  compute={best['compute_max']:8.4f}s  comm={comm_t*1e3:8.2f}ms"
                  f"  imbalance={best['imbalance']*1e3:7.2f}ms  ok={best['correct']}",
                  flush=True)

    if rank == 0 and args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
