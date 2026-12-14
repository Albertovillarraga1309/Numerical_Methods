# Método de Euler para y' = f(x, y)   (Chapra, fig. 25.7; problemas 25.11 y 25.12)
import numpy as np


def euler(f, x0, y0, xf, h):
    """Integra y' = f(x, y) desde x0 hasta xf con paso h.
    Devuelve los arreglos x, y con todos los nodos."""
    if h <= 0 or xf <= x0:
        raise ValueError("se requiere h > 0 y xf > x0")
    n = round((xf - x0) / h)          # número de pasos
    if abs(x0 + n * h - xf) > 1e-9:
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + f(x[i], y[i]) * h   # pendiente al inicio del intervalo
    return x, y


# Ejemplo 25.1: polinomio
f = lambda x, y: -2 * x**3 + 12 * x**2 - 20 * x + 8.5
exacta = lambda x: -0.5 * x**4 + 4 * x**3 - 10 * x**2 + 8.5 * x + 1
x, y = euler(f, 0, 1, 4, 0.5)
print("Ejemplo 25.1 (h = 0.5)")
print("  x    verdadero    Euler    et global (%)")
for xi, yi in zip(x, y):
    yv = exacta(xi)
    print(f"{xi:4.1f}  {yv:9.5f}  {yi:9.5f}  {(yv - yi) / yv * 100:8.1f}")

# Ejemplo 1.2: paracaidista, dv/dt = g - (c/m) v
g, m, c = 9.81, 68.1, 12.5
t, v = euler(lambda t, v: g - c / m * v, 0, 0, 12, 2)
print("\nEjemplo 1.2 (h = 2 s)")
print("  t     v Euler   v exacta (m/s)")
for ti, vi in zip(t, v):
    print(f"{ti:4.0f}  {vi:8.2f}  {g * m / c * (1 - np.exp(-c / m * ti)):8.2f}")
