# Reglas de Simpson de aplicación múltiple
# (Chapra, fig. 21.13c; problema 21.17)
# Si n es par usa solo 1/3; si n es impar usa 1/3 en los primeros n-3 segmentos
# y 3/8 en los tres últimos.
import numpy as np
from scipy.integrate import simpson


def simpson13(y, h):
    """Simpson 1/3 sobre los valores y (número par de segmentos)."""
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


def simpson38(y, h):
    """Simpson 3/8 sobre cuatro valores (tres segmentos)."""
    return 3 * h / 8 * (y[0] + 3 * y[1] + 3 * y[2] + y[3])


def simpson_multiple(f, a, b, n):
    if n < 2:
        raise ValueError("Simpson necesita al menos 2 segmentos")
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    if n % 2 == 0:
        return simpson13(y, h)
    if n == 3:
        return simpson38(y, h)
    return simpson13(y[:n - 2], h) + simpson38(y[n - 3:], h)


f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
exacta = 1.640533
print(" n        I        et (%)")
for n in range(2, 11):
    I = simpson_multiple(f, 0, 0.8, n)
    print(f"{n:3d}  {I:9.6f}  {abs(exacta - I) / exacta * 100:8.4f}")
x = np.linspace(0, 0.8, 5)
print("scipy simpson con n = 4:", round(float(simpson(f(x), x=x)), 6))
