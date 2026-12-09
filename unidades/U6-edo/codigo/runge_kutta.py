"""Unidad 6 · Métodos de Runge-Kutta de segundo y cuarto orden (una EDO o un sistema).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Chapra y Canale (2015), sección 25.3: ecs. 25.30 a 25.38 (RK2) y 25.40 (RK4); figura 25.17.
"""
import numpy as np
from heun_punto_medio import nodos


def rk2(f, x0, y0, xf, h, a2=0.5):
    """RK de segundo orden: a2 = 1/2 Heun, a2 = 1 punto medio, a2 = 2/3 Ralston."""
    a1, p = 1 - a2, 1 / (2 * a2)          # ecs. 25.34 y 25.35 (p1 = q11 = p)
    x = nodos(x0, xf, h)
    y = np.zeros((len(x), np.size(y0)))
    y[0] = y0
    for i in range(len(x) - 1):
        k1 = np.asarray(f(x[i], y[i]))
        k2 = np.asarray(f(x[i] + p * h, y[i] + p * k1 * h))
        y[i + 1] = y[i] + (a1 * k1 + a2 * k2) * h
    return x, y.squeeze()


def rk4(f, x0, y0, xf, h):
    """RK clásico de cuarto orden (ec. 25.40). y0 puede ser un número o un vector (sistema)."""
    x = nodos(x0, xf, h)
    y = np.zeros((len(x), np.size(y0)))
    y[0] = y0
    for i in range(len(x) - 1):
        k1 = np.asarray(f(x[i], y[i]))                      # pendiente al inicio
        k2 = np.asarray(f(x[i] + h / 2, y[i] + k1 * h / 2))   # en el punto medio, con k1
        k3 = np.asarray(f(x[i] + h / 2, y[i] + k2 * h / 2))   # en el punto medio, con k2
        k4 = np.asarray(f(x[i] + h, y[i] + k3 * h))           # al final, con k3
        y[i + 1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
    return x, y.squeeze()


if __name__ == "__main__":
    from euler import f as f_pol, y_exacta as y_pol
    from heun_punto_medio import f as f_exp, y_exacta as y_exp

    # Ejemplo 25.6: tres versiones de RK2 con h = 0.5
    print("Ejemplo 25.6 (h = 0.5)")
    print("   x  verdadero      Heun  |et|%   P. medio  |et|%    Ralston  |et|%")
    x, yh = rk2(f_pol, 0, 1, 4, 0.5, a2=1 / 2)
    _, ym = rk2(f_pol, 0, 1, 4, 0.5, a2=1)
    _, yr = rk2(f_pol, 0, 1, 4, 0.5, a2=2 / 3)
    for i in range(len(x)):
        yv = y_pol(x[i])
        e = [abs((yv - a[i]) / yv) * 100 for a in (yh, ym, yr)]
        print(f"{x[i]:4.1f}  {yv:9.5f}  {yh[i]:8.5f}  {e[0]:5.1f}  {ym[i]:9.6f}  {e[1]:5.1f}"
              f"  {yr[i]:9.6f}  {e[2]:5.1f}")

    # Ejemplo 25.7: RK4
    x, y = rk4(f_pol, 0, 1, 4, 0.5)
    print("\nEjemplo 25.7a: RK4, h = 0.5, máximo |error| en [0, 4] =", f"{np.max(abs(y - y_pol(x))):.2e}")
    h = 0.5
    k1 = f_exp(0, 2)
    k2 = f_exp(h / 2, 2 + k1 * h / 2)
    k3 = f_exp(h / 2, 2 + k2 * h / 2)
    k4 = f_exp(h, 2 + k3 * h)
    phi = (k1 + 2 * k2 + 2 * k3 + k4) / 6
    print(f"Ejemplo 25.7b: k1 = {k1:.6f}, k2 = {k2:.6f}, k3 = {k3:.6f}, k4 = {k4:.6f}")
    print(f"  phi = {phi:.6f};  y(0.5) = {2 + phi * h:.6f};  exacta = {y_exp(0.5):.6f}")
