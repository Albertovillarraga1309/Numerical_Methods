"""Unidad 6 · Error de truncamiento local de Euler con la serie de Taylor.

Ejemplo: Chapra y Canale (2015), ejemplo 25.2. Primer paso del ejemplo 25.1 (x0 = 0, h = 0.5).
"""
from math import factorial


def f1(x):  # f'(x, y): derivada de la EDO = segunda derivada de la solución
    return -6 * x**2 + 24 * x - 20


def f2(x):  # f''(x, y)
    return -12 * x + 24


def f3(x):  # f'''(x, y)
    return -12.0


x0, h = 0.0, 0.5
terminos = [f1(x0) / factorial(2) * h**2,
            f2(x0) / factorial(3) * h**3,
            f3(x0) / factorial(4) * h**4]
for k, t in enumerate(terminos, start=2):
    print(f"E_t,{k} = {t:9.5f}")
print(f"E_t = suma = {sum(terminos):.5f}   (error del primer paso de Euler: 3.21875 - 5.25 = -2.03125)")
