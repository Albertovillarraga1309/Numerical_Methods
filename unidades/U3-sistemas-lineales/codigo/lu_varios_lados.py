"""Unidad 3 · Sistemas lineales · Muchos lados derechos con la misma matriz.

Compara resolver m sistemas [A]{x} = {b_j} repitiendo la eliminación con
factorizar una vez (scipy.linalg.lu_factor) y sustituir m veces (lu_solve).
"""
import time

import numpy as np
from scipy.linalg import lu_factor, lu_solve

rng = np.random.default_rng(3)
n, m = 1000, 100
A = rng.random((n, n)) + n * np.eye(n)
B = rng.random((n, m))

t0 = time.perf_counter()
X1 = np.column_stack([np.linalg.solve(A, B[:, j]) for j in range(m)])
t_gauss = time.perf_counter() - t0

t0 = time.perf_counter()
fact = lu_factor(A)                       # ~ n^3/3 multiplicaciones, una vez
X2 = np.column_stack([lu_solve(fact, B[:, j]) for j in range(m)])   # ~ n^2 cada una
t_lu = time.perf_counter() - t0

print(f"n = {n}, m = {m} lados derechos")
print(f"Eliminación completa m veces: {t_gauss * 1000:8.1f} ms")
print(f"LU una vez + m sustituciones: {t_lu * 1000:8.1f} ms")
print("Máxima diferencia entre soluciones:", np.max(np.abs(X1 - X2)))
