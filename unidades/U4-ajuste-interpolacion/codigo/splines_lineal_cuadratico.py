"""Unidad 4 · Splines · Trazadores lineales y cuadráticos.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: tabla 18.1 y ejemplos 18.8 y 18.9 de Chapra y Canale (2015).
"""
import numpy as np


def spline_lineal(x, y, xx):
    """Busca el intervalo [x_i, x_i+1] que contiene xx y usa la recta (18.27)."""
    i = np.searchsorted(x, xx) - 1           # índice del intervalo
    i = min(max(i, 0), len(x) - 2)           # xx = x_0 o xx = x_n
    m = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return y[i] + m * (xx - x[i])


def spline_cuadratico(x, y):
    """Coeficientes (a_i, b_i, c_i) de f_i(x) = a_i x^2 + b_i x + c_i, con a_1 = 0 (18.29-18.34)."""
    n = len(x) - 1                           # número de intervalos
    A = np.zeros((3 * n, 3 * n)); b = np.zeros(3 * n); k = 0
    for i in range(n):                       # cada tramo pasa por sus dos extremos
        for xp, yp in ((x[i], y[i]), (x[i + 1], y[i + 1])):
            A[k, 3 * i:3 * i + 3] = [xp**2, xp, 1]; b[k] = yp; k += 1
    for i in range(1, n):                    # primeras derivadas iguales en x_i
        A[k, 3 * i - 3:3 * i + 3] = [2 * x[i], 1, 0, -2 * x[i], -1, 0]; k += 1
    A[k, 0] = 1                              # a_1 = 0 (segunda derivada nula en x_0)
    return np.linalg.solve(A, b).reshape(n, 3)


if __name__ == "__main__":
    x = np.array([3.0, 4.5, 7.0, 9.0])
    y = np.array([2.5, 1.0, 2.5, 0.5])
    print("Ejemplo 18.8: spline lineal, f(5) =", round(spline_lineal(x, y, 5.0), 4))
    coef = np.round(spline_cuadratico(x, y), 10) + 0.0   # + 0.0 evita "-0.00"
    print("Ejemplo 18.9: coeficientes (a, b, c) por tramo")
    for i, (a, bb, c) in enumerate(coef, start=1):
        print(f"  tramo {i}: a = {a:6.2f}  b = {bb:6.2f}  c = {c:7.2f}")
    a, bb, c = coef[1]                       # x = 5 está en el tramo 2
    print("f2(5) =", round(a * 25 + bb * 5 + c, 4))
