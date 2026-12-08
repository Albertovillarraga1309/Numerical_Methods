"""Unidad 3 · Sistemas lineales · Descomposición de Cholesky [A] = [L][L]^T.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 11.2.
"""
import math

import numpy as np


def cholesky(A):
    """Para A simétrica y definida positiva. Ecuaciones 11.3 y 11.4 de Chapra y Canale."""
    n = len(A)
    L = np.zeros((n, n))
    for k in range(n):
        for i in range(k):
            L[k, i] = (A[k][i] - L[i, :i] @ L[k, :i]) / L[i, i]
        s = A[k][k] - L[k, :k] @ L[k, :k]
        if s <= 0:
            raise ValueError("La matriz no es definida positiva.")
        L[k, k] = math.sqrt(s)
    return L


if __name__ == "__main__":
    A = np.array([[6, 15, 55], [15, 55, 225], [55, 225, 979]], dtype=float)
    L = cholesky(A)
    np.set_printoptions(precision=4, suppress=True)
    print("[L] =\n", L)
    print("[L][L]^T - [A] =\n", L @ L.T - A)
    print("NumPy:\n", np.linalg.cholesky(A))
