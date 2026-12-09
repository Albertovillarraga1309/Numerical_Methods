"""Unidad 3 · Sistemas lineales · Algoritmo de Thomas para sistemas tridiagonales.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 11.1.
"""
import numpy as np


def thomas(e, f, g, r):
    """e: subdiagonal (e[0] no se usa), f: diagonal, g: superdiagonal (g[-1] no se usa),
    r: lado derecho. Devuelve x. Usa O(n) operaciones y no necesita pivoteo
    si la matriz es diagonalmente dominante."""
    e, f, r = (np.asarray(v, dtype=float).copy() for v in (e, f, r))
    n = len(f)
    for k in range(1, n):                         # descomposición LU
        e[k] = e[k] / f[k - 1]
        f[k] = f[k] - e[k] * g[k - 1]
    for k in range(1, n):                         # sustitución hacia adelante
        r[k] = r[k] - e[k] * r[k - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]                         # sustitución hacia atrás
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k] * x[k + 1]) / f[k]
    return x


if __name__ == "__main__":
    e = [0, -1, -1, -1]
    f = [2.04, 2.04, 2.04, 2.04]
    g = [-1, -1, -1, 0]
    r = [40.8, 0.8, 0.8, 200.8]
    T = thomas(e, f, g, r)
    print("T =", np.round(T, 3))
    A = np.diag(f) + np.diag(e[1:], -1) + np.diag(g[:-1], 1)
    print("Con NumPy:", np.round(np.linalg.solve(A, r), 3))
