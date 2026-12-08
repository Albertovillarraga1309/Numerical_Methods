"""Unidad 3 · Sistemas lineales · Eliminación de Gauss con pivoteo parcial.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Sigue la figura 9.6 de Chapra y Canale (2015): el pivote se escoge con los
valores escalados |a_ik| / s_i, pero se opera con los coeficientes originales.
"""
import numpy as np


def gauss_pivoteo(A, b, tol=1e-12):
    """Resuelve [A]{x} = {b}. Devuelve (x, determinante, intercambios)."""
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    s = np.max(np.abs(A), axis=1)             # mayor coeficiente de cada fila
    intercambios = 0
    for k in range(n - 1):
        # 1) Pivoteo parcial: fila con el mayor |a_ik| / s_i desde k hacia abajo
        p = k + np.argmax(np.abs(A[k:, k]) / s[k:])
        if p != k:
            A[[k, p]], b[[k, p]], s[[k, p]] = A[[p, k]], b[[p, k]], s[[p, k]]
            intercambios += 1
        if abs(A[k, k]) / s[k] < tol:
            raise ValueError("Pivote casi nulo: el sistema es singular.")
        # 2) Eliminación de la columna k debajo del pivote
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]
    if abs(A[n - 1, n - 1]) / s[n - 1] < tol:
        raise ValueError("Pivote casi nulo: el sistema es singular.")
    # 3) Sustitución hacia atrás
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    det = (-1) ** intercambios * np.prod(np.diag(A))   # cuadro 9.1
    return x, det, intercambios


if __name__ == "__main__":
    # Sistema con a11 = 0 (Chapra y Canale, 2015, sección 9.3.1)
    A = np.array([[0, 2, 3], [4, 6, 7], [2, 1, 6]])
    b = np.array([8, -3, 5])
    x, det, p = gauss_pivoteo(A, b)
    print("Sistema con a11 = 0:  x =", np.round(x, 6), " det =", round(det, 6),
          " intercambios =", p)

    # Tres paracaidistas unidos por cuerdas (ejemplo 9.11): incógnitas a, T, R
    A = np.array([[70, 1, 0], [60, -1, 1], [40, 0, -1]])
    b = np.array([636.7, 518.6, 307.4])
    x, det, p = gauss_pivoteo(A, b)
    print("Paracaidistas: a = %.4f m/s^2, T = %.4f N, R = %.4f N" % tuple(x))
