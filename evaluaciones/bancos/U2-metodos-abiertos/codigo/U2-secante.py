# Metodo de la secante amigable para el usuario
import math

def secante(f, x_ant, x, es=1e-6, imax=50, x_verdadera=None):
    """Entradas: f, valores iniciales x_{-1} y x_0, tolerancia es (%),
    imax. Salidas: raiz, error aproximado ea (%), iteraciones."""
    print(" i            xi       ea (%)       et (%)")
    for it in range(1, imax + 1):
        den = f(x_ant) - f(x)
        if den == 0:                     # secante horizontal
            raise ZeroDivisionError("f(x_{i-1}) = f(x_i)")
        x_ant, x = x, x - f(x) * (x_ant - x) / den
        ea = abs((x - x_ant) / x) * 100
        et = abs((x_verdadera - x) / x_verdadera) * 100 \
            if x_verdadera else float("nan")
        print(f"{it:2d} {x:13.9f} {ea:12.4e} {et:12.4e}")
        if ea < es:
            break
    return x, ea, it

f = lambda x: math.exp(-x) - x
x, ea, it = secante(f, 0.0, 1.0, x_verdadera=0.56714329040978)
print(f"raiz = {x:.9f}, iteraciones = {it}")
