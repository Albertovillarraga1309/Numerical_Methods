"""Unidad 3 · Sistemas lineales · Costo de la eliminación de Gauss.

Reproduce la tabla 9.1 de Chapra y Canale (2015) con las fórmulas de la
sección 9.2.1 y mide el tiempo de numpy.linalg.solve para varios n.
"""
import time

import numpy as np

print("    n   eliminación   sustitución       total      2n^3/3   % eliminación")
for n in (10, 100, 1000):
    elim = sum((n - k) * (n + 1 - k) + (n - k) * (n + 2 - k) for k in range(1, n))
    sust = n * n                      # n(n-1)/2 sumas + n(n+1)/2 multiplicaciones
    total = elim + sust
    print(f"{n:5d}  {elim:12.4g}  {sust:12.4g}  {total:10.4g}  {2 * n**3 / 3:10.4g}"
          f"  {elim / total * 100:8.2f}")

print("\n    n   tiempo de np.linalg.solve (ms)")
rng = np.random.default_rng(1)
for n in (500, 1000, 2000):
    A, b = rng.random((n, n)), rng.random(n)
    t0 = time.perf_counter()
    for _ in range(3):
        np.linalg.solve(A, b)
    print(f"{n:5d}   {(time.perf_counter() - t0) / 3 * 1000:8.1f}")
