"""Unidad 3 · Sistemas lineales · Descomposición LU (Doolittle) sin pivoteo.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplos 10.1 y 10.2.
"""
import numpy as np


def lu_doolittle(A):
    """Factoriza [A] = [L][U] con unos en la diagonal de [L] (eliminación de Gauss)."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]           # el factor de Gauss se guarda en L
            U[i, k:] -= L[i, k] * U[k, k:]
    return L, U


def sustitucion_adelante(L, b):
    """Resuelve [L]{d} = {b} con L triangular inferior."""
    n = len(b)
    d = np.zeros(n)
    for i in range(n):
        d[i] = (b[i] - L[i, :i] @ d[:i]) / L[i, i]
    return d


def sustitucion_atras(U, d):
    """Resuelve [U]{x} = {d} con U triangular superior."""
    n = len(d)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (d[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def lu_resolver(L, U, b):
    return sustitucion_atras(U, sustitucion_adelante(L, b))


if __name__ == "__main__":
    np.set_printoptions(precision=7, suppress=True)
    A = np.array([[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]])
    b = np.array([7.85, -19.3, 71.4])
    L, U = lu_doolittle(A)
    print("[L] =\n", L)
    print("[U] =\n", U)
    print("[L][U] - [A] =\n", L @ U - A)
    d = sustitucion_adelante(L, b)
    print("{d} =", d)
    print("{x} =", sustitucion_atras(U, d))
    # Otro lado derecho con la MISMA factorización: no se repite la eliminación
    print("{x} para b = [20, 50, 15]:", lu_resolver(L, U, np.array([20, 50, 15])))
