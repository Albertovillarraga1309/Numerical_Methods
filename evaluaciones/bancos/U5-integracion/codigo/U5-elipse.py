# Longitud de la elipse 4x^2 + 9y^2 = 36
# (Burden, ejercicio 21 del conjunto 4.4)
# Parametrización: x = 3 cos t, y = 2 sin t, 0 <= t <= 2 pi
# L = integral de sqrt(x'(t)^2 + y'(t)^2)
#   = integral de sqrt(9 sin^2 t + 4 cos^2 t)
import numpy as np
from scipy.integrate import quad


def simpson13(f, a, b, n):
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


rapidez = lambda t: np.sqrt(9 * np.sin(t)**2 + 4 * np.cos(t)**2)
n, tol = 2, 1e-6
# por simetría: 4 veces el primer cuadrante
L_ant = 4 * simpson13(rapidez, 0, np.pi / 2, n)
print("  n        L")
while True:
    n *= 2
    L = 4 * simpson13(rapidez, 0, np.pi / 2, n)
    print(f"{n:3d}  {L:.8f}")
    if abs(L - L_ant) < tol:
        break
    L_ant = L
print(f"Longitud = {L:.6f}")
print(f"quad     = {quad(rapidez, 0, 2 * np.pi)[0]:.6f}")
