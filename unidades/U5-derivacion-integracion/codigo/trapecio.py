"""Unidad 5 · Integración numérica · Regla del trapecio simple y de aplicación múltiple.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplos 21.1 y 21.2 y tabla 21.1.
"""
import numpy as np


def trapecio_simple(f, a, b):
    """Una sola aplicación: I = (b - a) [f(a) + f(b)] / 2."""
    return (b - a) * (f(a) + f(b)) / 2


def trapecio_compuesto(f, a, b, n):
    """n segmentos iguales, h = (b - a)/n (ecuación 21.9 de Chapra)."""
    x = np.linspace(a, b, n + 1)              # n + 1 nodos x0, ..., xn
    y = f(x)
    h = (b - a) / n
    return h / 2 * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])


def trapecio_datos(x, y):
    """Datos tabulados, espaciados o no: suma de trapecios de cada segmento."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)


def f(x):
    return 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5


def d2f(x):                                    # segunda derivada de f
    return -400 + 4050*x - 10800*x**2 + 8000*x**3


if __name__ == "__main__":
    a, b, exacto = 0.0, 0.8, 1.640533333333333  # integral analítica = 1.6405333...
    # Promedio de f'' en [a, b]: [f'(b) - f'(a)] / (b - a)
    df = lambda x: 25 - 400*x + 2025*x**2 - 3600*x**3 + 2000*x**4
    d2f_prom = (df(b) - df(a)) / (b - a)
    print(f"Promedio de f'' en [0, 0.8] = {d2f_prom:.4f}")

    I1 = trapecio_simple(f, a, b)
    Ea = -(b - a)**3 / 12 * d2f_prom
    print(f"Trapecio simple: I = {I1:.6f}, Et = {exacto - I1:.6f}, "
          f"et = {100*(exacto - I1)/exacto:.1f} %, Ea = {Ea:.4f}")

    print(" n       h         I       et (%)    Ea (21.13)")
    for n in range(2, 11):
        I = trapecio_compuesto(f, a, b, n)
        Ea = -(b - a)**3 / (12 * n**2) * d2f_prom
        print(f"{n:2d}  {(b - a)/n:.4f}  {I:.4f}  {100*(exacto - I)/exacto:7.1f}   {Ea:8.4f}")
