"""Unidad 2 · Raíces de ecuaciones · Método de bisección.

Mismo código que aparece en las diapositivas (las diapositivas lo leen de este archivo).
Referencia del ejemplo: paracaidista, Chapra y Canale.
"""
import math


def biseccion(f, xl, xu, es=0.001, max_iter=100):
    fl = f(xl)
    fu = f(xu)
    if fl == 0:
        return xl, 0, 0.0
    if fu == 0:
        return xu, 0, 0.0
    if fl * fu > 0:
        raise ValueError(
            "El intervalo no encierra una raiz." )
    xr_anterior = None
    for i in range(1, max_iter + 1):
        xr = (xl + xu) / 2
        fr = f(xr)
        if xr_anterior is None:
            ea = None
        elif xr != 0:
            ea = abs(
                (xr - xr_anterior) / xr
            ) * 100
        else:
            ea = float("inf")
        if fr == 0:
            return xr, i, 0.0
        if ea is not None and ea < es:
            return xr, i, ea
        if fl * fr < 0:
            xu = xr
            fu = fr
        else:
            xl = xr
            fl = fr
        xr_anterior = xr
    return xr, max_iter, ea


def f(c):
    return (668.06 / c
        * (1 - math.exp(-0.146843 * c))
        - 40)


if __name__ == "__main__":
    raiz, iteraciones, error = biseccion(f,12,16,es=0.5)
    print("Raiz aproximada =", raiz)
    print("Iteraciones =", iteraciones)
    print("Error aproximado =", error, "%")
