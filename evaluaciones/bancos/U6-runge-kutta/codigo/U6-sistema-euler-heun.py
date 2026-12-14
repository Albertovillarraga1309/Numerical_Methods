# EDO de segundo orden con Euler y Heun (Chapra, problema 25.3)
#   y'' - 0.5 t + y = 0,  y(0) = 2,  y'(0) = 0   ->   y' = z,  z' = 0.5 t - y
import numpy as np


def f(t, u):
    y, z = u
    return np.array([z, 0.5 * t - y])


def euler(f, t0, u0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    u = np.zeros((n + 1, len(u0)))
    u[0] = u0
    for i in range(n):
        u[i + 1] = u[i] + h * f(t[i], u[i])
    return t, u


def heun(f, t0, u0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    u = np.zeros((n + 1, len(u0)))
    u[0] = u0
    for i in range(n):
        k1 = f(t[i], u[i])
        k2 = f(t[i + 1], u[i] + h * k1)       # predictor de Euler para todo el vector
        u[i + 1] = u[i] + h * (k1 + k2) / 2
    return t, u


exacta = lambda t: 0.5 * t + 2 * np.cos(t) - 0.5 * np.sin(t)
t, ue = euler(f, 0, [2, 0], 4, 0.1)
_, uh = heun(f, 0, [2, 0], 4, 0.1)
print("  t     y Euler    y Heun     exacta")
for i in range(0, len(t), 5):
    print(f"{t[i]:4.1f}  {ue[i, 0]:9.5f}  {uh[i, 0]:9.5f}  {exacta(t[i]):9.5f}")
print(f"Máximo |error|: Euler {np.max(abs(ue[:, 0] - exacta(t))):.4f},"
      f" Heun {np.max(abs(uh[:, 0] - exacta(t))):.5f}")
