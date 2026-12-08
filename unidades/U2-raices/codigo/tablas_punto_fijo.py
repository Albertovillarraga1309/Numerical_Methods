# Unidad U2-raices · Tablas del capítulo 3 de la guía (iteración de punto fijo)
# Ejecutar:  python tablas_punto_fijo.py

import math


def tabla_punto_fijo(g, x0, raiz, n):
    """Imprime n iteraciones x_{i+1} = g(x_i) con ea, et y la razón E_{i+1}/E_i."""
    print(f"{'i':>2} {'x_i':>12} {'ea (%)':>10} {'et (%)':>10} {'E_i+1/E_i':>10}")
    x = x0
    e_ant = raiz - x
    print(f"{0:2d} {x:12.6f} {'':>10} {abs(e_ant / raiz) * 100:10.4g}")
    for i in range(1, n + 1):
        x_nuevo = g(x)
        ea = abs((x_nuevo - x) / x_nuevo) * 100 if x_nuevo != 0 else float("nan")
        e = raiz - x_nuevo
        razon = e / e_ant if e_ant != 0 else float("nan")
        print(f"{i:2d} {x_nuevo:12.6f} {ea:10.4g} {abs(e / raiz) * 100:10.4g} {razon:10.4f}")
        x, e_ant = x_nuevo, e
        if abs(x) > 1e6:
            print("   ... diverge")
            break


if __name__ == "__main__":
    # Ejemplo 3.1: x = exp(-x), x0 = 0 (Chapra y Canale, ejemplo 6.1)
    raiz = 0.5671432904097838          # x = W(1), raíz de exp(-x) - x
    print("Ejemplo 3.1: g(x) = exp(-x), x0 = 0")
    tabla_punto_fijo(lambda x: math.exp(-x), 0.0, raiz, 10)
    print(f"g'(raiz) = {-math.exp(-raiz):.4f}\n")

    # Ejemplo 3.2: x^2 - x - 1 = 0 con tres despejes, x0 = 1.5
    phi = (1 + math.sqrt(5)) / 2
    despejes = {
        "g1(x) = sqrt(x + 1)": (lambda x: math.sqrt(x + 1), 1 / (2 * math.sqrt(phi + 1))),
        "g2(x) = x^2 - 1": (lambda x: x * x - 1, 2 * phi),
        "g3(x) = 1 + 1/x": (lambda x: 1 + 1 / x, -1 / phi ** 2),
    }
    for nombre, (g, dg) in despejes.items():
        print(f"Ejemplo 3.2: {nombre}, x0 = 1.5,  g'(raiz) = {dg:.4f}")
        tabla_punto_fijo(g, 1.5, phi, 8)
        print()

    # Ejemplo 3.3: diodo en serie con resistencia (Electrónica)
    Vs, R, Is, n, VT = 5.0, 1000.0, 1e-12, 1.0, 0.02585
    g = lambda V: n * VT * math.log((Vs - V) / (R * Is) + 1)
    V = 0.7
    for i in range(1, 8):
        V_nuevo = g(V)
        print(f"{i:2d} V_D = {V_nuevo:.9f} V  ea = {abs((V_nuevo - V) / V_nuevo) * 100:.3e} %")
        V = V_nuevo
    print(f"I = {(Vs - V) / R * 1000:.6f} mA")
    print(f"g'(V_D) = {-n * VT / (Vs - V + R * Is):.3e}")
