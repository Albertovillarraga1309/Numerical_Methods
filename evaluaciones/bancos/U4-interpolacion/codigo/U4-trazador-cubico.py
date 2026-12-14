# Trazador cúbico natural (Chapra, fig. 18.18; problemas 18.23 y 18.24)
import numpy as np
from scipy.interpolate import CubicSpline


def trazador_natural(x, y):
    """Segundas derivadas d2 con f''(x0) = f''(xn) = 0 (ec. 18.37 y Thomas)."""
    n = len(x) - 1
    h = np.diff(x)
    e = np.zeros(n - 1); f = np.zeros(n - 1); g = np.zeros(n - 1); r = np.zeros(n - 1)
    for i in range(1, n):                       # una ecuación por nodo interior
        e[i - 1] = h[i - 1]
        f[i - 1] = 2 * (h[i - 1] + h[i])
        g[i - 1] = h[i]
        r[i - 1] = 6 / h[i] * (y[i + 1] - y[i]) + 6 / h[i - 1] * (y[i - 1] - y[i])
    for k in range(1, n - 1):                   # algoritmo de Thomas
        m = e[k] / f[k - 1]
        f[k] -= m * g[k - 1]
        r[k] -= m * r[k - 1]
    d2 = np.zeros(n + 1)
    d2[n - 1] = r[-1] / f[-1]
    for k in range(n - 3, -1, -1):
        d2[k + 1] = (r[k] - g[k] * d2[k + 2]) / f[k]
    return d2


def evaluar(x, y, d2, xi):
    """Ecuación 18.36 en el intervalo [x_{i-1}, x_i] que contiene xi."""
    i = min(max(np.searchsorted(x, xi), 1), len(x) - 1)
    h = x[i] - x[i - 1]
    return (d2[i - 1] / (6 * h) * (x[i] - xi)**3
            + d2[i] / (6 * h) * (xi - x[i - 1])**3
            + (y[i - 1] / h - d2[i - 1] * h / 6) * (x[i] - xi)
            + (y[i] / h - d2[i] * h / 6) * (xi - x[i - 1]))


casos = {"Ejemplo 18.10": ([3, 4.5, 7, 9], [2.5, 1, 2.5, 0.5], 5.0),
         "Problema 18.5": ([1.6, 2, 2.5, 3.2, 4, 4.5], [2, 8, 14, 15, 8, 2], 2.25),
         "Problema 18.6": ([1, 2, 3, 5, 7, 8], [3, 6, 19, 99, 291, 444], 2.25)}
for nombre, (x, y, xi) in casos.items():
    x, y = np.array(x, float), np.array(y, float)
    d2 = trazador_natural(x, y)
    s = CubicSpline(x, y, bc_type="natural")
    v = evaluar(x, y, d2, xi)
    print(f"{nombre}: f({xi}) = {v:.6f}   SciPy: {float(s(xi)):.6f}")
