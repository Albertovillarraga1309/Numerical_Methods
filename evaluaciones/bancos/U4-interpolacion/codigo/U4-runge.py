# Función de Runge: polinomio de interpolación frente a trazador cúbico
# (Chapra, problema 18.26)
import numpy as np
from scipy.interpolate import CubicSpline


def f(x):
    return 1 / (1 + 25 * x**2)


def newton_grados(x, y, xi):
    """Estimaciones de Newton de grado 0..n en xi."""
    n = len(x) - 1
    F = np.zeros((n + 1, n + 1)); F[:, 0] = y
    for j in range(1, n + 1):
        for i in range(n - j + 1):
            F[i, j] = (F[i + 1, j - 1] - F[i, j - 1]) / (x[i + j] - x[i])
    est, term = [F[0, 0]], 1.0
    for k in range(1, n + 1):
        term *= xi - x[k - 1]
        est.append(est[-1] + F[0, k] * term)
    return est


x5 = np.array([-1, -0.5, 0, 0.5, 1.0])
# c) f(0.8) con Newton de grado 1 a 4; puntos ordenados por cercanía a 0.8
orden = np.array([1, 0.5, 0, -0.5, -1.0])
est = newton_grados(orden, f(orden), 0.8)
print(f"f(0.8) exacto = {f(0.8):.6f}")
for k in range(1, 5):
    print(f"  Newton grado {k}: {est[k]:.6f}")
# b) y d) máximo error en [-1, 1] del polinomio de grado 4 y del trazador natural
xx = np.linspace(-1, 1, 2001)
p4 = np.polyfit(x5, f(x5), 4)
s = CubicSpline(x5, f(x5), bc_type="natural")
e4 = np.max(abs(np.polyval(p4, xx) - f(xx)))
print(f"Error máximo, polinomio de grado 4: {e4:.4f}")
print(f"Error máximo, trazador natural:     {np.max(np.abs(s(xx) - f(xx))):.4f}")
# Con 11 puntos el polinomio empeora y el trazador mejora
x11 = np.linspace(-1, 1, 11)
p10 = np.polyfit(x11, f(x11), 10)
s11 = CubicSpline(x11, f(x11), bc_type="natural")
print(f"11 puntos: polinomio {np.max(np.abs(np.polyval(p10, xx) - f(xx))):.4f}"
      f"   trazador {np.max(np.abs(s11(xx) - f(xx))):.4f}")
