# Búsqueda en tabla con interpolación de Lagrange (Chapra, problema 18.22)
import numpy as np


def lagrange(x, y, xi):
    """Polinomio de Lagrange que pasa por todos los puntos (x, y), evaluado en xi."""
    total = 0.0
    for i in range(len(x)):
        L = 1.0
        for j in range(len(x)):
            if j != i:
                L *= (xi - x[j]) / (x[i] - x[j])
        total += y[i] * L
    return total


def buscar_tabla(x, y, xi):
    """Cúbica con el intervalo de xi en el centro; cuadrática en los extremos."""
    if xi < x[0] or xi > x[-1]:
        raise ValueError(f"x = {xi} está fuera de la tabla [{x[0]}, {x[-1]}]")
    k = min(max(np.searchsorted(x, xi) - 1, 0), len(x) - 2)   # intervalo [x_k, x_k+1]
    if k == 0:
        idx = [0, 1, 2]                   # primer intervalo: cuadrática
    elif k == len(x) - 2:
        idx = [k - 1, k, k + 1]           # último intervalo: cuadrática
    else:
        idx = [k - 1, k, k + 1, k + 2]    # intervalo central de una cúbica
    return lagrange(x[idx], y[idx], xi)


x = np.arange(1, 11, dtype=float)
y = np.log(x)
for xi in [1.5, 4.5, 7.25, 9.5]:
    v = buscar_tabla(x, y, xi)
    e = abs(v - np.log(xi))
    print(f"ln({xi}) ~ {v:.6f}   exacto = {np.log(xi):.6f}   error = {e:.2e}")
try:
    buscar_tabla(x, y, 12)
except ValueError as e:
    print("Error:", e)
