"""Обчислювальні ядра множення матриць C = A * B.

Однакове ядро (порядок циклів i-k-j, дружній до кешу) використовується
і в послідовній, і в OpenMP-, і в MPI-версії, щоб порівняння було чесним:
різниця в часі = паралелізм + накладні витрати, а не різні алгоритми.

OpenMP: numba компілює prange у паралельний цикл на шарі потоків 'omp'
(на Windows це vcomp з MSVC, на Linux - libgomp / Intel OpenMP).
"""
import numpy as np
from numba import config, njit, prange

# Шар потоків треба обрати ДО першого запуску паралельної функції
config.THREADING_LAYER = "omp"


@njit(cache=True, fastmath=True)
def matmul_seq(A, B, C):
    """Послідовне множення: C += A @ B (рядки A повністю)."""
    n, m = A.shape
    p = B.shape[1]
    for i in range(n):
        for k in range(m):
            a = A[i, k]
            for j in range(p):
                C[i, j] += a * B[k, j]


@njit(parallel=True, cache=True, fastmath=True)
def matmul_omp(A, B, C):
    """Паралельне множення: рядки C розподіляються між потоками OpenMP
    (аналог #pragma omp parallel for schedule(static))."""
    n, m = A.shape
    p = B.shape[1]
    for i in prange(n):
        for k in range(m):
            a = A[i, k]
            for j in range(p):
                C[i, j] += a * B[k, j]


@njit(parallel=True, cache=True)
def empty_parallel_region(out):
    """Майже порожній паралельний регіон - для оцінки вартості fork/join."""
    for i in prange(out.shape[0]):
        out[i] = i


def make_matrices(n, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    B = rng.random((n, n))
    return A, B


def warmup():
    """Компіляція всіх ядер (результат кешується на диск)."""
    A, B = make_matrices(8)
    C = np.zeros((8, 8))
    matmul_seq(A, B, C)
    C[:] = 0
    matmul_omp(A, B, C)
    empty_parallel_region(np.zeros(16))
