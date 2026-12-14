# Polinomio de interpolación de Newton en diferencias divididas
# (Chapra, fig. 18.7; problemas 18.17 y 18.19)
import numpy as np


def newton_interp(x, y, xi):
    """Estimaciones de grado 0..n en xi y error aproximado de cada una."""
    n = len(x) - 1
    fdd = np.zeros((n + 1, n + 1))
    fdd[:, 0] = y
    for j in range(1, n + 1):                     # tabla de diferencias divididas
        for i in range(n - j + 1):
            fdd[i, j] = (fdd[i + 1, j - 1] - fdd[i, j - 1]) / (x[i + j] - x[i])
    yint = np.zeros(n + 1)
    ea = np.zeros(n)
    xterm = 1.0
    yint[0] = fdd[0, 0]
    for orden in range(1, n + 1):
        xterm *= (xi - x[orden - 1])
        yint2 = yint[orden - 1] + fdd[0, orden] * xterm
        ea[orden - 1] = yint2 - yint[orden - 1]   # error del grado anterior
        yint[orden] = yint2
    return yint, ea


# Problemas 18.1 a 18.3: log10(10) con x = 8, 9, 11, 12 (ordenados por cercanía a 10)
x = np.array([9, 11, 8, 12], dtype=float)
y = np.log10(x)
yint, ea = newton_interp(x, y, 10.0)
for n in range(len(x)):
    err = "" if n == len(x) - 1 else f"   error aprox. = {ea[n]:.7f}"
    et = abs(1 - yint[n]) * 100
    print(f"grado {n}: f(10) = {yint[n]:.7f}   et = {et:.4f} %{err}")
