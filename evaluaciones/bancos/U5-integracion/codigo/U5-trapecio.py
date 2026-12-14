# Regla del trapecio de aplicación múltiple
# (Chapra, fig. 21.9; problema 21.16)
import numpy as np


def trapecio(f, a, b, n):
    """Integral de f en [a, b] con n segmentos iguales."""
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h / 2 * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])


f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
exacta = 1.640533          # valor analítico de la integral de 0 a 0.8
print(" n        I        Et       et (%)")
anterior = None
for n in [1, 2, 4, 8, 16, 32, 64]:
    I = trapecio(f, 0, 0.8, n)
    Et = exacta - I
    razon = ""
    if anterior is not None:
        razon = f"   Et(n/2)/Et(n) = {anterior / Et:5.2f}"
    print(f"{n:3d}  {I:9.6f}  {Et:9.6f}  {abs(Et) / exacta * 100:8.4f}{razon}")
    anterior = Et
# Comprobación con NumPy
x = np.linspace(0, 0.8, 65)
print("np.trapezoid con n = 64:", round(float(np.trapezoid(f(x), x)), 6))
