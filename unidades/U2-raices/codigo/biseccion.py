"""Unidad 2 · Raíces de ecuaciones · Método de bisección.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: paracaidista (Chapra y Canale, 2015, ejemplos 5.3 y 5.4).
"""
import math


def biseccion(f, xl, xu, es=0.001, max_iter=100):
    """Raíz de f en [xl, xu]. es: error aproximado admisible en %.
    Devuelve (raíz, iteraciones, último error aproximado en %)."""
    fl, fu = f(xl), f(xu)
    if fl == 0:
        return xl, 0, 0.0
    if fu == 0:
        return xu, 0, 0.0
    if fl * fu > 0:
        raise ValueError("El intervalo no encierra una raiz.")
    xr_anterior, ea = None, None
    for i in range(1, max_iter + 1):
        xr = (xl + xu) / 2                    # punto medio
        fr = f(xr)
        if xr_anterior is not None and xr != 0:
            ea = abs((xr - xr_anterior) / xr) * 100
        if fr == 0:                           # raíz exacta
            return xr, i, 0.0
        if ea is not None and ea < es:        # criterio de parada
            return xr, i, ea
        if fl * fr < 0:                       # la raíz está en [xl, xr]
            xu, fu = xr, fr
        else:                                 # la raíz está en [xr, xu]
            xl, fl = xr, fr
        xr_anterior = xr
    return xr, max_iter, ea


def f(c):
    """Paracaidista: m = 68.1 kg, v = 40 m/s en t = 10 s, g = 9.81 m/s^2."""
    return 668.06 / c * (1 - math.exp(-0.146843 * c)) - 40


if __name__ == "__main__":
    raiz, iteraciones, error = biseccion(f, 12, 16, es=0.5)
    print("Raiz aproximada =", raiz)
    print("Iteraciones =", iteraciones)
    print(f"Error aproximado = {error:.4f} %")
