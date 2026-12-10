"""Verificacion de los ejercicios nuevos de la Unidad 2 (raices).

Los programas de los ejercicios de codigo estan en bancos/U2-*/codigo/ y
se verificaron ejecutandolos. Este script comprueba los valores de los
ejercicios tomados de Burden y Faires (9.a ed.) y de Chapra y Canale (7.a ed.).
"""
import cmath
import math

import numpy as np


def bis(f, a, b, n):
    """Biseccion con n iteraciones; devuelve la lista de p_n."""
    fa, ps = f(a), []
    for _ in range(n):
        p = a + (b - a) / 2
        ps.append(p)
        if fa * f(p) > 0:
            a, fa = p, f(p)
        else:
            b = p
    return ps


print("== Metodos cerrados (Burden 2.1)")
print("2.1.1  p1..p3:", bis(lambda x: math.sqrt(x) - math.cos(x), 0, 1, 3))
g = lambda x: 3 * (x + 1) * (x - 0.5) * (x - 1)
print("2.1.2a p1..p3:", bis(g, -2, 1.5, 3))
print("2.1.2b p1..p3:", bis(g, -1.25, 2.5, 3))
print("2.1.13 p14 =", bis(lambda x: x * x - 3, 1, 2, 14)[-1])
n = math.ceil(math.log2(3 / 1e-3))
print("2.1.15 n =", n, " p_n =", bis(lambda x: x**3 + x - 4, 1, 4, n)[-1])
f12 = lambda x: (x + 2) * (x + 1) * x * (x - 1)**3 * (x - 2)
for I in [(-3, 2.5), (-2.5, 3), (-1.75, 1.5), (-1.5, 1.75)]:
    print("2.1.12", I, "->", round(bis(f12, *I, 60)[-1], 6))
V = lambda h: 10 * (0.5 * math.pi - math.asin(h) - h * math.sqrt(1 - h * h)) - 12.4
print("2.1.19 h7 =", bis(V, 0, 1, 7)[-1], " h =", bis(V, 0, 1, 50)[-1])

print("== Metodos abiertos (Burden 2.2 y 2.4)")
gs = {"a": lambda p: (20 * p + 21 / p**2) / 21,
      "b": lambda p: p - (p**3 - 21) / (3 * p**2),
      "c": lambda p: p - (p**4 - 21 * p) / (p**2 - 21),
      "d": lambda p: (21 / p) ** 0.5}
for k, gk in gs.items():
    p = 1.0
    for _ in range(7):
        p = gk(p)
    print("2.2.3", k, "p7 =", p)
g = lambda x: math.pi + 0.5 * math.sin(x / 2)
p = math.pi
for i in range(1, 5):
    p = g(p)
    print("2.2.7 p%d = %.6f" % (i, p))
f = lambda x: (x - math.exp(-x))**2
df = lambda x: 2 * (x - math.exp(-x)) * (1 + math.exp(-x))
d2 = lambda x: 2 * (1 + math.exp(-x))**2 - 2 * (x - math.exp(-x)) * math.exp(-x)
for nombre, paso in [("Newton", lambda x: x - f(x) / df(x)),
                     ("modificado", lambda x: x - f(x) * df(x)
                      / (df(x)**2 - f(x) * d2(x)))]:
    x, k = 0.5, 0
    while True:
        k += 1
        xn = paso(x)
        if abs(xn - x) < 1e-5:
            break
        x = xn
    print("2.4.1a/3a", nombre, k, "iteraciones:", xn)

print("== Polinomios (Burden 2.6, Chapra 7)")
print("2.6.1a raices:", np.roots([1, -2, 0, -5]))
print("2.6.2c raices:", np.roots([1, 1, 3, 2, 2]))
print("2.6.6  raices:", np.roots([10, -8.3, 2.295, -0.21141]))
print("2.6.9  raices:", np.roots([600, -550, 200, -20, -1]))
print("7.5    a:", np.roots([0.7, -4, 6.2, -2]))
print("7.5    b:", np.roots([-3.704, 16.3, -21.97, 9.34]))
print("7.19   num:", np.roots([1, 9, 26, 24]),
      "den:", np.roots([1, 5, 77, 153, 90]))
