# RK4 para sistemas de EDO (Chapra, problema 25.15; ejemplo 25.10)
import numpy as np

def rk4(f, x0, y0, xf, h):
    """Runge-Kutta clásico de cuarto orden (Chapra, ec. 25.40).
    y0 puede ser un número (una EDO) o una lista/arreglo (sistema).
    Devuelve los nodos x y una matriz y con una fila por nodo."""
    if h <= 0 or xf <= x0:
        raise ValueError("se requiere h > 0 y xf > x0")
    n = round((xf - x0) / h)
    if abs(x0 + n * h - xf) > 1e-9:
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, np.size(y0)))
    y[0] = y0
    for i in range(n):
        k1 = np.asarray(f(x[i], y[i]))                       # inicio
        k2 = np.asarray(f(x[i] + h / 2, y[i] + k1 * h / 2))  # punto medio, con k1
        k3 = np.asarray(f(x[i] + h / 2, y[i] + k2 * h / 2))  # punto medio, con k2
        k4 = np.asarray(f(x[i] + h, y[i] + k3 * h))          # final, con k3
        y[i + 1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
    return x, y


def f(x, y):
    """Sistema del ejemplo 25.9: dy1/dx = -0.5 y1,  dy2/dx = 4 - 0.3 y2 - 0.1 y1."""
    y1, y2 = y
    return [-0.5 * y1, 4 - 0.3 * y2 - 0.1 * y1]


x, y = rk4(f, 0, [4, 6], 2, 0.5)
print("   x        y1          y2")
for xi, (a, b) in zip(x, y):
    print(f"{xi:4.1f}  {a:10.6f}  {b:10.6f}")

# Comprobación: y1 tiene solución exacta 4 e^(-0.5 x)
print("y1 exacta en x = 2:", round(4 * np.exp(-1.0), 6))
