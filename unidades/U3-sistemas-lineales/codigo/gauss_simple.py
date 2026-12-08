"""Unidad 3 · Sistemas lineales · Eliminación de Gauss simple (sin pivoteo).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 9.5.
"""
import numpy as np


def eliminacion_adelante(A, b):
    """Lleva [A|b] a forma triangular superior. Devuelve copias modificadas."""
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    for k in range(n - 1):                    # fila pivote k
        for i in range(k + 1, n):             # filas debajo del pivote
            factor = A[i, k] / A[k, k]        # falla si A[k, k] = 0
            A[i, k:] = A[i, k:] - factor * A[k, k:]
            b[i] = b[i] - factor * b[k]
    return A, b


def sustitucion_atras(U, d):
    """Resuelve [U]{x} = {d} con U triangular superior."""
    n = len(d)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):            # de la última fila a la primera
        suma = U[i, i + 1:] @ x[i + 1:]
        x[i] = (d[i] - suma) / U[i, i]
    return x


def gauss_simple(A, b):
    U, d = eliminacion_adelante(A, b)
    return sustitucion_atras(U, d)


if __name__ == "__main__":
    A = np.array([[3, -0.1, -0.2],
                  [0.1, 7, -0.3],
                  [0.3, -0.2, 10]])
    b = np.array([7.85, -19.3, 71.4])
    U, d = eliminacion_adelante(A, b)
    np.set_printoptions(precision=6, suppress=True)
    print("Matriz triangular [U]:\n", U)
    print("Lado derecho modificado {d}:", d)
    x = sustitucion_atras(U, d)
    print("Solución x =", x)
    print("Residuo b - A x =", b - A @ x)
