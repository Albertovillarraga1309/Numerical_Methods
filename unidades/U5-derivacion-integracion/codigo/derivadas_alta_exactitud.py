"""Unidad 5 · Derivación numérica · Fórmulas de diferencias finitas de distinta exactitud.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplos 4.4 y 23.1 (figuras 23.1 a 23.3).
"""
import math


def adelante_h1(f, x, h):          # O(h)
    return (f(x + h) - f(x)) / h


def adelante_h2(f, x, h):          # O(h^2), ecuación 23.5
    return (-f(x + 2*h) + 4*f(x + h) - 3*f(x)) / (2*h)


def atras_h1(f, x, h):             # O(h)
    return (f(x) - f(x - h)) / h


def atras_h2(f, x, h):             # O(h^2)
    return (3*f(x) - 4*f(x - h) + f(x - 2*h)) / (2*h)


def centrada_h2(f, x, h):          # O(h^2)
    return (f(x + h) - f(x - h)) / (2*h)


def centrada_h4(f, x, h):          # O(h^4)
    return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12*h)


def segunda_centrada_h2(f, x, h):  # O(h^2)
    return (f(x + h) - 2*f(x) + f(x - h)) / h**2


def f(x):
    return -0.1*x**4 - 0.15*x**3 - 0.5*x**2 - 0.25*x + 1.2


if __name__ == "__main__":
    x, h, exacta = 0.5, 0.25, -0.9125
    for xi in [0, 0.25, 0.5, 0.75, 1.0]:
        print(f"f({xi:4.2f}) = {f(xi):.7f}")
    formulas = [("Adelante O(h)", adelante_h1), ("Atrás O(h)", atras_h1),
                ("Centrada O(h^2)", centrada_h2), ("Adelante O(h^2)", adelante_h2),
                ("Atrás O(h^2)", atras_h2), ("Centrada O(h^4)", centrada_h4)]
    print(f"\nf'(0.5) exacta = {exacta}, h = {h}")
    for nombre, D in formulas:
        d = D(f, x, h)
        et = 100*(exacta - d)/exacta
        print(f"{nombre:16s} {d:10.6f}   et = {abs(et) if abs(et) < 5e-3 else et:6.2f} %")
    print("\nError absoluto al dividir h entre 2 (orden observado p):")
    print("   h      adelante O(h^2)   p     centrada O(h^2)   p")
    previo = None
    for h in [0.5, 0.25, 0.125, 0.0625]:
        e1, e2 = abs(adelante_h2(f, x, h) - exacta), abs(centrada_h2(f, x, h) - exacta)
        if previo:
            p1, p2 = math.log2(previo[0] / e1), math.log2(previo[1] / e2)
            print(f"{h:7.4f}   {e1:12.6f}  {p1:5.2f}   {e2:12.6f}  {p2:5.2f}")
        else:
            print(f"{h:7.4f}   {e1:12.6f}     --   {e2:12.6f}     --")
        previo = (e1, e2)
