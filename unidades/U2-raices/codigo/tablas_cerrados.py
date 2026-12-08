"""Unidad 2 · Guía, capítulo 2 · Tablas de los métodos cerrados.

Imprime, iteración por iteración, la bisección y la falsa posición del
paracaidista (Chapra y Canale, ejemplos 5.4 y 5.5) y compara los métodos
en el circuito RLC de las diapositivas.
"""
import math

from biseccion import biseccion
from falsa_posicion import falsa_posicion


def paracaidista(c):
    return 668.06 / c * (1 - math.exp(-0.146843 * c)) - 40


def tabla(f, xl, xu, n, metodo, x_verdadera):
    """Imprime n iteraciones de bisección o falsa posición."""
    print(f"{'i':>2} {'xl':>9} {'xu':>9} {'xr':>9} {'f(xr)':>10} {'ea (%)':>8} {'et (%)':>9}")
    fl, fu, xr_ant = f(xl), f(xu), None
    for i in range(1, n + 1):
        if metodo == "biseccion":
            xr = (xl + xu) / 2
        else:
            xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr)
        ea = "--" if xr_ant is None else f"{abs((xr - xr_ant) / xr) * 100:.3g}"
        et = abs((x_verdadera - xr) / x_verdadera) * 100
        print(f"{i:2d} {xl:9.4f} {xu:9.4f} {xr:9.4f} {fr:10.3e} {ea:>8} {et:9.4g}")
        if fl * fr < 0:
            xu, fu = xr, fr
        else:
            xl, fl = xr, fr
        xr_ant = xr


def rlc(R):
    """q(0.05)/q0 - 0.01 para L = 5 H, C = 1e-4 F (solución completa)."""
    alfa, wd, t = R / 10, math.sqrt(2000 - 0.01 * R**2), 0.05
    return math.exp(-alfa * t) * (math.cos(wd * t) + alfa / wd * math.sin(wd * t)) - 0.01


if __name__ == "__main__":
    c_verdadera = biseccion(paracaidista, 12, 16, es=1e-12)[0]   # 14.80111
    print(f"Raiz de referencia: {c_verdadera:.6f}")
    print("Ejemplo 2.1: biseccion, paracaidista")
    tabla(paracaidista, 12, 16, 6, "biseccion", c_verdadera)
    print("\nEjemplo 2.3: falsa posicion, paracaidista")
    tabla(paracaidista, 12, 16, 5, "falsa", c_verdadera)
    print("\nEjemplo 2.5: circuito RLC con es = 0.0001 %")
    for nombre, metodo in [("Biseccion", biseccion), ("Falsa posicion", falsa_posicion)]:
        R, it, ea = metodo(rlc, 0, 400, es=0.0001)
        print(f"{nombre:15s} R = {R:.4f} ohm  iteraciones = {it}  q/q0 = {rlc(R) + 0.01:.6f}")
