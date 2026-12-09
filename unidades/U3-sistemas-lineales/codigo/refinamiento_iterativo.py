"""Unidad 3 · Sistemas lineales · Refinamiento iterativo.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio: la LU se calcula en precisión simple (float32, unas 7 cifras) y el
residuo {E} = {b} - [A]{x} en doble precisión, como pide Chapra y Canale (2015, p. 235).
"""
import numpy as np
from scipy.linalg import hilbert, lu_factor, lu_solve


def refinar(A, b, iteraciones=5):
    """Resuelve con una LU en float32 y corrige con residuos en float64 (ecs. 10.29-10.31)."""
    lu32 = lu_factor(A.astype(np.float32))           # factorización barata, una sola vez
    x = lu_solve(lu32, b.astype(np.float32)).astype(np.float64)
    historia = [x.copy()]
    for _ in range(iteraciones):
        E = b - A @ x                                 # residuo en doble precisión
        dx = lu_solve(lu32, E.astype(np.float32))     # [A]{dx} = {E} con la misma LU
        x = x + dx                                    # x = x~ + dx  (ec. 10.29)
        historia.append(x.copy())
    return x, historia


if __name__ == "__main__":
    n = 5
    A = hilbert(n)
    x_exacta = np.ones(n)
    b = A @ x_exacta
    print(f"Hilbert {n}x{n}: Cond_inf = {np.linalg.cond(A, np.inf):.2e}")
    x, historia = refinar(A, b)
    for k, xk in enumerate(historia):
        err = np.max(np.abs(xk - x_exacta))
        print(f"paso {k}: x1 = {xk[0]:.10f}, x5 = {xk[-1]:.10f}, error máx. = {err:.2e}")
