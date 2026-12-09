"""Unidad 3 · Sistemas lineales · Método de Gauss-Jordan.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 9.12.
"""
import numpy as np


def gauss_jordan(A, b):
    """Reduce [A|b] a [I|x] con pivoteo parcial. Devuelve x."""
    M = np.column_stack([A, b]).astype(float)     # matriz aumentada
    n = len(b)
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))       # pivoteo parcial
        M[[k, p]] = M[[p, k]]
        M[k] = M[k] / M[k, k]                     # normaliza la fila pivote
        for i in range(n):
            if i != k:                            # elimina arriba Y abajo
                M[i] = M[i] - M[i, k] * M[k]
    return M[:, -1]


if __name__ == "__main__":
    A = np.array([[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]])
    b = np.array([7.85, -19.3, 71.4])
    print("x =", gauss_jordan(A, b))
