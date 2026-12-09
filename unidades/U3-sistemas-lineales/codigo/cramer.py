"""Unidad 3 · Sistemas lineales · Determinantes y regla de Cramer.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 9.3.
"""
import numpy as np


def det_cofactores(A):
    """Determinante por expansión de cofactores sobre la primera fila.
    Devuelve (determinante, número de multiplicaciones realizadas)."""
    n = len(A)
    if n == 1:
        return A[0][0], 0
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0], 2
    D, mult = 0.0, 0
    for j in range(n):
        menor = [fila[:j] + fila[j + 1:] for fila in A[1:]]   # quita fila 0 y columna j
        Dm, m = det_cofactores(menor)
        D += (-1) ** j * A[0][j] * Dm
        mult += m + 1
    return D, mult


def cramer(A, b):
    """Solución de [A]{x} = {b} por la regla de Cramer: x_i = D_i / D."""
    D, _ = det_cofactores(A)
    if D == 0:
        raise ValueError("D = 0: el sistema es singular.")
    x = []
    for i in range(len(A)):
        Ai = [fila[:i] + [b[k]] + fila[i + 1:] for k, fila in enumerate(A)]  # columna i <- b
        Di, _ = det_cofactores(Ai)
        x.append(Di / D)
    return x, D


if __name__ == "__main__":
    A = [[0.3, 0.52, 1.0],
         [0.5, 1.0, 1.9],
         [0.1, 0.3, 0.5]]
    b = [-0.01, 0.67, -0.44]
    x, D = cramer(A, b)
    print(f"D = {D:.4f}")
    print("x =", [round(v, 4) for v in x])
    print("Con NumPy:", np.round(np.linalg.solve(A, b), 4))

    # Costo de la expansión de cofactores frente a la eliminación de Gauss
    # (multiplicaciones y divisiones; Chapra y Canale, 2015, sección 9.2.1)
    print("\n  n   det. por cofactores   Gauss completo")
    for n in range(2, 11):
        M = np.random.default_rng(0).random((n, n)).tolist()
        _, mult = det_cofactores(M)
        gauss = sum((n - k) * (n + 2 - k) for k in range(1, n)) + n * (n + 1) // 2
        print(f"{n:3d}   {mult:19d}   {gauss:14d}")
