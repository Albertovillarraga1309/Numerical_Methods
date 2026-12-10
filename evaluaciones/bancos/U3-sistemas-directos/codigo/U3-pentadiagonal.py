# Solución de un sistema pentadiagonal sin pivoteo.
# Se recorre solo la banda: cada paso elimina dos filas por debajo
# del pivote y cada fila tiene a lo sumo dos elementos a la derecha.
import numpy as np


def pentadiagonal(A, r):
    A = np.array(A, dtype=float)
    r = np.array(r, dtype=float)
    n = len(r)
    for k in range(n - 1):
        for i in range(k + 1, min(k + 3, n)):      # dos filas abajo
            m = A[i, k] / A[k, k]
            for j in range(k, min(k + 3, n)):      # banda superior
                A[i, j] = A[i, j] - m * A[k, j]
            r[i] = r[i] - m * r[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = r[i]
        for j in range(i + 1, min(i + 3, n)):
            s = s - A[i, j] * x[j]
        x[i] = s / A[i, i]
    return x


A = [[8, -2, -1, 0, 0],
     [-2, 9, -4, -1, 0],
     [-1, -3, 7, -1, -2],
     [0, -4, -2, 12, -5],
     [0, 0, -7, -3, 15]]
r = [5, 2, 1, 1, 5]
x = pentadiagonal(A, r)
print("x =", np.round(x, 6))
print("numpy:", np.round(np.linalg.solve(A, r), 6))
