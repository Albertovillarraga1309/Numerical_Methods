"""Unidad 6 · EDO · Método de Euler para y' = f(x, y), y(x0) = y0.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 25.1 y tabla 25.1.
"""
import numpy as np


def euler(f, x0, y0, xf, h):
    """Integra y' = f(x, y) desde x0 hasta xf con paso h (ecuación 25.2 de Chapra).

    Devuelve los arreglos x (nodos) y y (aproximaciones).
    """
    n = int(round((xf - x0) / h))      # número de pasos
    if abs(x0 + n * h - xf) > 1e-9 * max(1.0, abs(xf)):
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)       # x_i = x0 + i h: no se acumula x = x + h
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        pendiente = f(x[i], y[i])       # pendiente al inicio del intervalo
        y[i + 1] = y[i] + pendiente * h  # nuevo = anterior + pendiente * paso
    return x, y


# ----- Ejemplo 25.1: y' = -2x^3 + 12x^2 - 20x + 8.5, y(0) = 1 -----
def f(x, y):
    return -2 * x**3 + 12 * x**2 - 20 * x + 8.5


def y_exacta(x):
    return -0.5 * x**4 + 4 * x**3 - 10 * x**2 + 8.5 * x + 1


if __name__ == "__main__":
    h = 0.5
    x, y = euler(f, 0.0, 1.0, 4.0, h)
    yv = y_exacta(x)
    print("   x   y verdadero   y Euler   e global (%)   e local (%)")
    for i in range(len(x)):
        if i == 0:
            print(f"{x[i]:4.1f}  {yv[i]:10.5f}  {y[i]:9.5f}")
            continue
        # error local: un solo paso de Euler que parte del valor VERDADERO anterior
        y_local = yv[i - 1] + f(x[i - 1], yv[i - 1]) * h
        e_glob = (yv[i] - y[i]) / yv[i] * 100
        e_loc = (yv[i] - y_local) / yv[i] * 100
        print(f"{x[i]:4.1f}  {yv[i]:10.5f}  {y[i]:9.5f}  {e_glob:12.1f}  {e_loc:11.1f}")
