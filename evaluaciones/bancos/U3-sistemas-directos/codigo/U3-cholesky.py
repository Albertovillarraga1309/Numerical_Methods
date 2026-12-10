# Descomposición de Cholesky [A] = [L][L]^T (Chapra, fig. 11.3)
import numpy as np


def cholesky(A):
    A = np.array(A, dtype=float)
    n = len(A)
    L = np.zeros((n, n))
    for k in range(n):
        for i in range(k):
            s = A[k, i] - L[i, :i] @ L[k, :i]
            L[k, i] = s / L[i, i]
        s = A[k, k] - L[k, :k] @ L[k, :k]
        if s <= 0:
            raise ValueError("La matriz no es definida positiva")
        L[k, k] = np.sqrt(s)
    return L


# Ejemplo 11.2 de Chapra
A = [[6, 15, 55], [15, 55, 225], [55, 225, 979]]
L = cholesky(A)
print("L =")
print(np.round(L, 4))
print("L L^T - A =", np.max(np.abs(L @ L.T - np.array(A))))
