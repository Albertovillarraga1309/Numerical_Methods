# Eliminación de Gauss con pivoteo parcial
import numpy as np


def gauss_pivoteo(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))   # fila del pivote
        if A[p, k] == 0:
            raise ValueError("Matriz singular")
        if p != k:                            # intercambio de filas
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] = A[i, k:] - m * A[k, k:]
            b[i] = b[i] - m * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


A = [[1, 2, -1], [5, 2, 2], [-3, 5, -1]]
b = [2, 9, 1]
x = gauss_pivoteo(A, b)
print("x =", x)
print("numpy:", np.linalg.solve(A, b))
