"""Unidad 6 · Sistema de dos EDO con Euler y con RK4.

Chapra y Canale (2015), ejemplos 25.9 (Euler) y 25.10 (RK4):
dy1/dx = -0.5 y1,  dy2/dx = 4 - 0.3 y2 - 0.1 y1,  y1(0) = 4, y2(0) = 6, h = 0.5 hasta x = 2.
"""
import numpy as np
from euler import euler
from runge_kutta import rk4


def f(x, y):
    """y es el vector [y1, y2]; devuelve el vector de pendientes [f1, f2]."""
    y1, y2 = y
    return np.array([-0.5 * y1, 4 - 0.3 * y2 - 0.1 * y1])


def euler_sistema(f, x0, y0, xf, h):
    """Euler para sistemas: la misma fórmula, con vectores."""
    n = int(round((xf - x0) / h))
    x = x0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + f(x[i], y[i]) * h
    return x, y


if __name__ == "__main__":
    y0 = np.array([4.0, 6.0])
    x, ye = euler_sistema(f, 0, y0, 2, 0.5)
    _, yr = rk4(f, 0, y0, 2, 0.5)
    print("   x     y1 Euler    y2 Euler      y1 RK4      y2 RK4")
    for i in range(len(x)):
        print(f"{x[i]:4.1f}  {ye[i, 0]:10.6f}  {ye[i, 1]:10.6f}  {yr[i, 0]:10.6f}  {yr[i, 1]:10.6f}")

    # Primer paso de RK4 detallado
    h = 0.5
    k1 = f(0, y0)
    k2 = f(h / 2, y0 + k1 * h / 2)
    k3 = f(h / 2, y0 + k2 * h / 2)
    k4 = f(h, y0 + k3 * h)
    for nombre, k in [("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)]:
        print(f"{nombre} = [{k[0]:10.6f}, {k[1]:10.6f}]")
    print("y1(2) exacta =", f"{4 * np.exp(-1):.6f}")
