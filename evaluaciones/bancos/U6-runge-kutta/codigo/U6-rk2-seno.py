# Métodos de Runge-Kutta de segundo orden (Chapra, problema 25.5)
#   dy/dt = y sen^3(t),  y(0) = 1,  0 <= t <= 3,  h = 0.1
import numpy as np


def rk2(f, t0, y0, tf, h, a2):
    """RK de segundo orden: a2 = 1/2 Heun, a2 = 1 punto medio, a2 = 2/3 Ralston."""
    a1, p = 1 - a2, 1 / (2 * a2)
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + p * h, y[i] + p * k1 * h)
        y[i + 1] = y[i] + (a1 * k1 + a2 * k2) * h
    return t, y


f = lambda t, y: y * np.sin(t)**3
exacta = lambda t: np.exp(-np.cos(t) + np.cos(t)**3 / 3 + 2 / 3)
metodos = {"Heun": 1 / 2, "Punto medio": 1, "Ralston": 2 / 3}
res = {m: rk2(f, 0, 1, 3, 0.1, a2) for m, a2 in metodos.items()}
t = res["Heun"][0]
print("  t     Heun      P. medio   Ralston    exacta")
for i in range(0, len(t), 5):
    print(f"{t[i]:4.1f}" + "".join(f"  {res[m][1][i]:9.6f}" for m in metodos)
          + f"  {exacta(t[i]):9.6f}")
for m in metodos:
    print(f"{m:12s} máximo |error| = {np.max(abs(res[m][1] - exacta(t))):.2e}")
