"""Unidad 2 · Raíces de ecuaciones · Búsqueda incremental.

Recorre [a, b] en n subintervalos iguales y devuelve los subintervalos
donde f cambia de signo. Sirve para escoger los valores iniciales de los
demás métodos. Si el paso es grande, dos raíces cercanas pueden quedar
dentro del mismo subintervalo y pasar inadvertidas.
"""
import math


def busqueda_incremental(f, a, b, n):
    h = (b - a) / n
    intervalos = []
    x1, f1 = a, f(a)
    for k in range(1, n + 1):
        x2 = a + k * h
        f2 = f(x2)
        if f1 * f2 <= 0:          # cambio de signo (o raíz exacta en un extremo)
            intervalos.append((x1, x2))
        x1, f1 = x2, f2
    return intervalos


if __name__ == "__main__":
    # Ejemplo 2 de las diapositivas: f(x) = sin(10x) + cos(3x) en [0, 5]
    def f(x):
        return math.sin(10 * x) + math.cos(3 * x)

    for n in (50, 100, 500):
        intervalos = busqueda_incremental(f, 0, 5, n)
        print(f"n = {n:3d} (paso {5 / n:.3f}): {len(intervalos)} cambios de signo")
    print("Con n = 500, cambios de signo entre 4.2 y 4.3:")
    for xl, xu in busqueda_incremental(f, 0, 5, 500):
        if 4.2 <= xl <= 4.3:
            print(f"   [{xl:.2f}, {xu:.2f}]")
