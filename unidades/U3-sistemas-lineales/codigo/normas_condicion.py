"""Unidad 3 · Sistemas lineales · Normas y número de condición.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplos 9.6 y 10.4 (matriz de Hilbert de 3 x 3).
"""
import numpy as np


def norma_inf(A):
    """Norma renglón-suma: máximo de las sumas de |a_ij| por fila (ec. 10.25)."""
    return np.max(np.sum(np.abs(A), axis=1))


def norma_vec_inf(x):
    """Norma vector-uniforme: el mayor |x_i|."""
    return np.max(np.abs(x))


def escalar_filas(A):
    """Divide cada fila entre su elemento de mayor valor absoluto (máximo = 1)."""
    return A / np.max(np.abs(A), axis=1, keepdims=True)


def cond_inf(A):
    """Cond[A] = ||A|| ||A^-1|| con la norma renglón-suma (ec. 10.26)."""
    return norma_inf(A) * norma_inf(np.linalg.inv(A))


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    # Ejemplo 10.4: Hilbert de 3 x 3, escalada por filas
    H = np.array([[1 / (i + j + 1) for j in range(3)] for i in range(3)])
    Hs = escalar_filas(H)
    print("Hilbert escalada:\n", Hs)
    print("Sumas por fila:", np.sum(np.abs(Hs), axis=1))
    print("Inversa de la escalada:\n", np.linalg.inv(Hs))
    print(f"||A||inf = {norma_inf(Hs):.4f}, ||A^-1||inf = {norma_inf(np.linalg.inv(Hs)):.4f}")
    print(f"Cond[A] = {cond_inf(Hs):.1f}")
    print(f"Con NumPy: cond(Hs, inf) = {np.linalg.cond(Hs, np.inf):.1f}, "
          f"cond(H, 2) = {np.linalg.cond(H):.1f}")
    # Ejemplo 9.6: sistema mal condicionado de 2 x 2
    A = np.array([[1.0, 2.0], [1.1, 2.0]])
    b = np.array([10.0, 10.4])
    x = np.linalg.solve(A, b)
    A2 = np.array([[1.0, 2.0], [1.05, 2.0]])
    x2 = np.linalg.solve(A2, b)
    dA = norma_inf(A2 - A) / norma_inf(A)
    dx = norma_vec_inf(x2 - x) / norma_vec_inf(x2)
    print(f"\nEj. 9.6: x = {x}, con a21 = 1.05: x = {x2}")
    print(f"Cond = {cond_inf(A):.1f}; cambio relativo en [A] = {dA:.4f}, en {{x}} = {dx:.4f}")
    print(f"Cota Cond*dA = {cond_inf(A) * dA:.4f} >= {dx:.4f}")
    print("Residuo de x = [8, 1] en el sistema original:", b - A @ np.array([8.0, 1.0]))
