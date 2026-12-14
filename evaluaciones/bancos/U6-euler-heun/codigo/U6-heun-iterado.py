# Método de Heun con corrector iterativo (Chapra, sección 25.2.1; problema 25.13)
import numpy as np


def heun(f, x0, y0, xf, h, iter_max=1, es=0.0):
    """Heun: predictor de Euler y corrector trapecial.
    iter_max: número máximo de aplicaciones del corrector.
    es: tolerancia (%) para detener las iteraciones del corrector (0 = no usarla)."""
    n = round((xf - x0) / h)
    x = x0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(x[i], y[i])
        y_nuevo = y[i] + k1 * h                     # predictor
        for _ in range(iter_max):                   # corrector
            y_ant = y_nuevo
            y_nuevo = y[i] + (k1 + f(x[i + 1], y_ant)) / 2 * h
            if es > 0 and abs((y_nuevo - y_ant) / y_nuevo) * 100 <= es:
                break
        y[i + 1] = y_nuevo
    return x, y


f = lambda x, y: 4 * np.exp(0.8 * x) - 0.5 * y
exacta = lambda x: 4 / 1.3 * (np.exp(0.8 * x) - np.exp(-0.5 * x)) + 2 * np.exp(-0.5 * x)
x, y1 = heun(f, 0, 2, 4, 1, iter_max=1)
_, y15 = heun(f, 0, 2, 4, 1, iter_max=15)
print("Tabla 25.2: y' = 4 e^(0.8x) - 0.5 y, y(0) = 2, h = 1")
print(" x   verdadero    Heun 1 iter  |et|%    Heun 15 iter  |et|%")
for xi, a, b in zip(x, y1, y15):
    yv = exacta(xi)
    print(f"{xi:2.0f}  {yv:11.7f}  {a:11.7f}  {abs((yv - a) / yv) * 100:5.2f}"
          f"  {b:11.7f}  {abs((yv - b) / yv) * 100:5.2f}")
