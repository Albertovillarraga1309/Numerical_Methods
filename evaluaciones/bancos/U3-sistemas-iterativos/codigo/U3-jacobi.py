# Método de Jacobi con tolerancia en norma infinito (Burden, alg. 7.1)
import numpy as np


def jacobi(A, b, x0=None, tol=1e-3, nmax=100):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    d = np.diag(A)
    if np.any(d == 0):
        raise ValueError("Cero en la diagonal: reordene")
    R = A - np.diag(d)                 # parte fuera de la diagonal
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    for k in range(1, nmax + 1):
        xn = (b - R @ x) / d           # usa solo la iteración anterior
        dif = np.max(np.abs(xn - x))
        print(f"{k:3d}", np.round(xn, 4), f"dif = {dif:.1e}")
        x = xn
        if dif < tol:
            return x, k
    print("No convergió")
    return x, nmax


A = [[10, -1, 0], [-1, 10, -2], [0, -2, 10]]
b = [9, 7, 6]
x, k = jacobi(A, b, tol=1e-3)
print("x =", np.round(x, 4), "en", k, "iteraciones")
