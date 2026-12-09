"""Unidad 5 · Integración numérica · Reglas de Simpson 1/3 y 3/8 (simples y de aplicación múltiple).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplos 21.4, 21.5 y 21.6.
"""
import numpy as np
from trapecio import f


def simpson13(y0, y1, y2, h):
    """Una aplicación de Simpson 1/3 sobre dos segmentos de ancho h."""
    return h / 3 * (y0 + 4*y1 + y2)


def simpson38(y0, y1, y2, y3, h):
    """Una aplicación de Simpson 3/8 sobre tres segmentos de ancho h."""
    return 3 * h / 8 * (y0 + 3*y1 + 3*y2 + y3)


def simpson13_compuesto(y, h):
    """Simpson 1/3 de aplicación múltiple; len(y) - 1 segmentos (debe ser par)."""
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 necesita un número par de segmentos")
    return h / 3 * (y[0] + 4*np.sum(y[1:-1:2]) + 2*np.sum(y[2:-1:2]) + y[-1])


def simpson(f, a, b, n):
    """Cualquier n >= 2: si n es impar, 3/8 en los tres últimos segmentos (figura 21.13d)."""
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    if n % 2 == 0:
        return simpson13_compuesto(y, h)
    I38 = simpson38(y[-4], y[-3], y[-2], y[-1], h)
    return I38 if n == 3 else simpson13_compuesto(y[:-3], h) + I38


if __name__ == "__main__":
    a, b, exacto = 0.0, 0.8, 1.640533333333333
    d4f_prom = -2400.0          # f''''(x) = -21600 + 48000 x; su promedio en [0, 0.8] es -2400
    h = (b - a) / 2
    I = simpson13(f(0.0), f(0.4), f(0.8), h)
    print(f"Simpson 1/3 simple:   I = {I:.6f}  Et = {exacto - I:.7f}  "
          f"Ea = {-(b - a)**5 / 2880 * d4f_prom:.7f}")
    I = simpson(f, a, b, 4)
    print(f"Simpson 1/3, n = 4:   I = {I:.6f}  Et = {exacto - I:.6f}  "
          f"Ea = {-(b - a)**5 / (180 * 4**4) * d4f_prom:.6f}")
    I = simpson(f, a, b, 3)
    print(f"Simpson 3/8 simple:   I = {I:.6f}  Et = {exacto - I:.7f}  "
          f"Ea = {-(b - a)**5 / 6480 * d4f_prom:.7f}")
    I = simpson(f, a, b, 5)
    print(f"1/3 + 3/8, n = 5:     I = {I:.6f}  Et = {exacto - I:.6f}  "
          f"et = {100*(exacto - I)/exacto:.2f} %")
    print(" n   Simpson     et (%)")
    for n in [2, 3, 4, 5, 6, 8, 10, 20]:
        I = simpson(f, a, b, n)
        print(f"{n:2d}  {I:.6f}  {100*(exacto - I)/exacto:9.4f}")
