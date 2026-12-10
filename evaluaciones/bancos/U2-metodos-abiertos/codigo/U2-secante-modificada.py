# Metodo de la secante modificado (perturbacion fraccionaria delta)
import math

def secante_mod(f, x, delta=0.01, es=1e-6, imax=50, x_verdadera=None):
    """Entradas: f, valor inicial x0, perturbacion delta, es (%), imax.
    Salidas: raiz aproximada, error aproximado ea (%), iteraciones."""
    print(" i            xi       ea (%)       et (%)")
    for it in range(1, imax + 1):
        h = delta * x
        den = f(x + h) - f(x)
        if den == 0:
            raise ZeroDivisionError("f(x + delta x) = f(x)")
        x_ant, x = x, x - h * f(x) / den
        ea = abs((x - x_ant) / x) * 100
        et = abs((x_verdadera - x) / x_verdadera) * 100 \
            if x_verdadera else float("nan")
        print(f"{it:2d} {x:13.9f} {ea:12.4e} {et:12.4e}")
        if ea < es:
            break
    return x, ea, it

f = lambda x: math.exp(-x) - x
x, ea, it = secante_mod(f, 1.0, 0.01, x_verdadera=0.56714329040978)
print(f"raiz = {x:.9f}, iteraciones = {it}")
