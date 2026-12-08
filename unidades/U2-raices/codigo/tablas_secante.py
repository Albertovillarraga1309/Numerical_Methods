# Unidad U2-raices · Tablas del capítulo 5 de la guía (secante y secante modificada)
# Ejecutar:  python tablas_secante.py

import math

RAIZ = 0.5671432904097838          # raíz de exp(-x) - x


def f(x):
    return math.exp(-x) - x


def tabla_secante(f, xa, xb, n, raiz=None):
    """n iteraciones de la secante; si se da la raíz, imprime et y el orden estimado."""
    errores = []
    for i in range(1, n + 1):
        fa, fb = f(xa), f(xb)
        if fb == fa:
            break
        xc = xb - fb * (xb - xa) / (fb - fa)
        linea = f"{i:3d} {xa:12.6f} {xb:12.6f} {xc:14.9f}"
        if raiz is not None:
            e = abs(raiz - xc)
            errores.append(e)
            linea += f" {e / abs(raiz) * 100:10.3g}"
            if len(errores) >= 3 and errores[-1] > 0:
                p = math.log(errores[-1] / errores[-2]) / math.log(errores[-2] / errores[-3])
                linea += f" {p:8.3f}"
        print(linea)
        xa, xb = xb, xc
        if raiz is not None and errores[-1] < 1e-15:
            break


if __name__ == "__main__":
    print("Ejemplo 5.1: secante, exp(-x) - x, x(-1) = 0, x0 = 1")
    print("  i       x_(i-1)        x_i           x_(i+1)     et (%)   orden p")
    tabla_secante(f, 0.0, 1.0, 6, RAIZ)

    print("\nEjemplo 5.2: ln x, x(-1) = 0.5, x0 = 5")
    try:
        tabla_secante(math.log, 0.5, 5.0, 3)
    except ValueError as err:
        print("   error de Python:", err)

    print("\nEjemplo 5.3: secante modificada, exp(-x) - x, x0 = 1")
    for d in (0.01, 0.5, 1e-6, 1e-10, 1e-14):
        x, filas = 1.0, []
        for i in range(1, 9):
            h = d * x
            x = x - h * f(x) / (f(x + h) - f(x))
            filas.append(abs(RAIZ - x) / RAIZ * 100)
        print(f"   d = {d:g}: et (%) = " + ", ".join(f"{e:.3g}" for e in filas[:5]))
    x = 1.0
    for i in range(1, 4):
        h = 0.01 * x
        print(f"   d = 0.01  it {i}: x = {x:.6f}, x + dx = {x + h:.6f}, f(x) = {f(x):.6f}, "
              f"f(x + dx) = {f(x + h):.6f}", end="")
        x = x - h * f(x) / (f(x + h) - f(x))
        print(f"  ->  {x:.6f}")

    print("\nEjemplo 5.4: mecanismo de cuatro barras (Freudenstein)")
    a, b, c, d = 40.0, 120.0, 80.0, 100.0           # mm: manivela, acoplador, balancín, bancada
    K1, K2, K3 = d / a, d / c, (a**2 - b**2 + c**2 + d**2) / (2 * a * c)
    print(f"   K1 = {K1}, K2 = {K2}, K3 = {K3}")

    def freudenstein(t2):
        return lambda t4: K1 * math.cos(t4) - K2 * math.cos(t2) + K3 - math.cos(t2 - t4)

    t2 = math.radians(40)
    for g0, g1 in ((50, 60), (250, 270)):
        print(f"   valores iniciales {g0} y {g1} grados:")
        fa = freudenstein(t2)
        xa, xb = math.radians(g0), math.radians(g1)
        for i in range(1, 8):
            xc = xb - fa(xb) * (xb - xa) / (fa(xb) - fa(xa))
            print(f"      {i} theta4 = {math.degrees(xc):.6f} grados")
            if abs(xc - xb) < 1e-12:
                break
            xa, xb = xb, xc
        # comprobación: longitud del acoplador
        p = complex(d + c * math.cos(xc), c * math.sin(xc)) - complex(a * math.cos(t2), a * math.sin(t2))
        print(f"      longitud del acoplador = {abs(p):.9f} mm")

    print("   barrido de theta2 (cada valor parte de la solución anterior):")
    t4_ant, t4 = math.radians(50), math.radians(60)
    for grados in range(0, 361, 45):
        fa = freudenstein(math.radians(grados))
        xa, xb = t4_ant, t4
        for i in range(30):
            if fa(xb) == fa(xa):
                break
            xc = xb - fa(xb) * (xb - xa) / (fa(xb) - fa(xa))
            xa, xb = xb, xc
            if abs(xb - xa) < 1e-12:
                break
        t4_ant, t4 = xb - 1e-3, xb
        print(f"      theta2 = {grados:3d}  theta4 = {math.degrees(xb) % 360:9.4f}  ({i + 1} it)")
