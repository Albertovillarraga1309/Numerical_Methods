# Metodo de Muller: parabola por tres puntos (admite raices complejas)
import cmath

def muller(f, x0, x1, x2, es=1e-4, imax=50):
    """Entradas: f, tres valores iniciales, tolerancia es (%), imax.
    Salidas: raiz aproximada (puede ser compleja) e iteraciones."""
    print(" i                    x3       ea (%)")
    for it in range(1, imax + 1):
        h0, h1 = x1 - x0, x2 - x1
        d0 = (f(x1) - f(x0)) / h0
        d1 = (f(x2) - f(x1)) / h1
        a = (d1 - d0) / (h1 + h0)
        b = a * h1 + d1
        c = f(x2)
        rad = cmath.sqrt(b * b - 4 * a * c)
        # denominador de mayor magnitud para evitar cancelacion
        den = b + rad if abs(b + rad) >= abs(b - rad) else b - rad
        x3 = x2 - 2 * c / den
        ea = abs((x3 - x2) / x3) * 100
        if abs(x3.imag) < 1e-12:
            x3 = x3.real
        print(f"{it:2d} {x3:21.6f} {ea:12.4e}")
        if ea < es:
            break
        x0, x1, x2 = x1, x2, x3
    return x3, it

f = lambda x: x**3 - 13*x - 12
x, it = muller(f, 4.5, 5.5, 5.0)
print(f"raiz = {x}, iteraciones = {it}")
