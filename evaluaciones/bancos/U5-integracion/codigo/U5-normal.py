# Probabilidad de la distribución normal con Simpson 1/3 y n creciente
# (Burden, ejercicio 20 del conjunto 4.4)
import math
import numpy as np


def simpson13(f, a, b, n):
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


def normal(x, sigma=1.0):
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


tol = 1e-5
for k in [1, 2, 3]:                       # intervalos [-k sigma, k sigma]
    n = 2
    I_ant = simpson13(normal, -k, k, n)
    while True:          # duplica n hasta que dos valores difieran < tol
        n *= 2
        I = simpson13(normal, -k, k, n)
        if abs(I - I_ant) < tol:
            break
        I_ant = I
    exacta = math.erf(k / math.sqrt(2))
    print(f"[-{k}s, {k}s]: n = {n:3d}  I = {I:.6f}  exacta = {exacta:.6f}"
          f"  error = {abs(I - exacta):.1e}")
