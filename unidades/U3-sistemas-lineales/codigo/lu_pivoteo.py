"""Unidad 3 · Sistemas lineales · Descomposición LU con pivoteo parcial: [P][A] = [L][U].

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: el sistema con a11 = 0 del capítulo 2 (Chapra y Canale, 2015, sección 9.3.1).
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from lu_doolittle import sustitucion_adelante, sustitucion_atras


def lu_pivoteo(A):
    """Devuelve P, L, U con P A = L U (pivoteo parcial por magnitud)."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.zeros((n, n))
    orden = np.arange(n)                          # vector de orden (filas de A)
    for k in range(n - 1):
        p = k + np.argmax(np.abs(U[k:, k]))
        if p != k:                                # intercambia en U, en L y en el orden
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            orden[[k, p]] = orden[[p, k]]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    L += np.eye(n)
    P = np.eye(n)[orden]                          # matriz de permutación
    return P, L, U


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    A = np.array([[0, 2, 3], [4, 6, 7], [2, 1, 6]])
    b = np.array([8, -3, 5])
    P, L, U = lu_pivoteo(A)
    print("[P] =\n", P, "\n[L] =\n", L, "\n[U] =\n", U)
    print("[P][A] - [L][U] =\n", P @ A - L @ U)
    x = sustitucion_atras(U, sustitucion_adelante(L, P @ b))   # L U x = P b
    print("x =", x)
    print("Con SciPy:", lu_solve(lu_factor(A), b))
