"""Unidad 2 · Raíces de polinomios (profundización).

Evalúa un polinomio con el esquema de Horner, deflaciona una raíz
conocida con división sintética y compara con numpy.roots.
Polinomio de ejemplo: f(x) = x^3 - 13x - 12 = (x + 3)(x + 1)(x - 4).
"""
import numpy as np


def horner(a, x):
    """a = [a_n, ..., a_1, a_0] (grado mayor primero, como numpy)."""
    p = a[0]
    for coef in a[1:]:
        p = p * x + coef
    return p


def deflacion(a, t):
    """Divide el polinomio entre (x - t); devuelve cociente y residuo."""
    b = [a[0]]
    for coef in a[1:]:
        b.append(coef + t * b[-1])
    return b[:-1], b[-1]


if __name__ == "__main__":
    a = [1, 0, -13, -12]
    print("f(4.5) con Horner =", horner(a, 4.5))
    cociente, residuo = deflacion(a, 4)
    print("Cociente al dividir entre (x - 4):", cociente, " residuo:", residuo)
    print("Raices del cociente:", np.roots(cociente))
    print("numpy.roots del polinomio completo:", np.roots(a))
