# Unidad U2-raices · Tablas del capítulo 4 de la guía (Newton-Raphson)
# Ejecutar:  python tablas_newton.py

import math


def tabla_newton(f, df, x0, raiz, n, ancho=12):
    """Imprime n iteraciones de Newton con et y la razón E_{i+1}/E_i^2."""
    print(f"{'i':>3} {'x_i':>{ancho + 4}} {'et (%)':>10} {'E_i+1/E_i^2':>12}")
    x = x0
    e_ant = raiz - x
    print(f"{0:3d} {x:{ancho + 4}.{ancho}f} {abs(e_ant / raiz) * 100:10.3g}")
    for i in range(1, n + 1):
        x = x - f(x) / df(x)
        e = raiz - x
        razon = e / e_ant**2 if e_ant != 0 else float("nan")
        print(f"{i:3d} {x:{ancho + 4}.{ancho}f} {abs(e / raiz) * 100:10.3g} {razon:12.5f}")
        e_ant = e
        if e == 0:
            break
    return x


if __name__ == "__main__":
    # Ejemplo 4.1 y 4.2: f(x) = exp(-x) - x, x0 = 0 (Chapra y Canale, ejemplos 6.3 y 6.4)
    raiz = 0.5671432904097838
    f = lambda x: math.exp(-x) - x
    df = lambda x: -math.exp(-x) - 1
    print("Ejemplo 4.1: f(x) = exp(-x) - x, x0 = 0")
    tabla_newton(f, df, 0.0, raiz, 4)
    d2 = math.exp(-raiz)
    print(f"-f''(xr)/(2 f'(xr)) = {-d2 / (2 * df(raiz)):.5f}\n")

    # Ejemplo 4.3: x^10 - 1 con x0 = 0.5 (Chapra y Canale, ejemplo 6.5) y con x0 = 1.5
    f = lambda x: x**10 - 1
    df = lambda x: 10 * x**9
    for x0 in (0.5, 1.5):
        x, it = x0, 0
        print(f"Ejemplo 4.3: x^10 - 1, x0 = {x0}")
        while abs(x - 1) > 1e-10 and it < 100:
            x = x - f(x) / df(x)
            it += 1
            if it <= 5:
                print(f"   {it:2d} {x:.6f}")
        print(f"   llega a |x - 1| < 1e-10 en {it} iteraciones\n")

    # Ejemplo 4.5: diodo con Newton, comparación con el punto fijo del capítulo 3
    Vs, R, Is, n, VT = 5.0, 1000.0, 1e-12, 1.0, 0.02585
    f = lambda V: Is * (math.exp(V / (n * VT)) - 1) - (Vs - V) / R
    df = lambda V: Is / (n * VT) * math.exp(V / (n * VT)) + 1 / R
    for V0 in (0.7, 0.0):
        V, it = V0, 0
        print(f"Ejemplo 4.5: diodo, V0 = {V0} V")
        while True:
            V_nuevo = V - f(V) / df(V)
            it += 1
            ea = abs((V_nuevo - V) / V_nuevo) * 100
            if it <= 4 or ea < 1e-6:
                print(f"   {it:3d} V = {V_nuevo:.9f}  ea = {ea:.3e} %  f = {f(V_nuevo):.3e} A")
            V = V_nuevo
            if ea < 1e-6 or it >= 500:
                break
        print(f"   iteraciones = {it}\n")
