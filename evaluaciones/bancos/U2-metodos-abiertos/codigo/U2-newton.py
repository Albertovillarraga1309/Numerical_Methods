# Newton-Raphson amigable para el usuario
import math

def newton(f, df, x0, es=1e-6, imax=50, x_verdadera=None):
    """Entradas: f, su derivada df, valor inicial x0, tolerancia es (%),
    imax y, si se conoce, la raiz verdadera para calcular et.
    Salidas: raiz aproximada, error aproximado ea (%), iteraciones."""
    x, ea = x0, 100.0
    print(" i            xi       ea (%)       et (%)")
    for it in range(1, imax + 1):
        d = df(x)
        if d == 0:                       # pendiente nula: Newton falla
            raise ZeroDivisionError(f"f'(x) = 0 en x = {x}")
        x_ant, x = x, x - f(x) / d       # ec. de Newton-Raphson
        if x != 0:
            ea = abs((x - x_ant) / x) * 100
        et = abs((x_verdadera - x) / x_verdadera) * 100 \
            if x_verdadera else float("nan")
        print(f"{it:2d} {x:13.9f} {ea:12.4e} {et:12.4e}")
        if ea < es:
            break
    return x, ea, it

f = lambda x: math.exp(-x) - x
df = lambda x: -math.exp(-x) - 1
x, ea, it = newton(f, df, 0.0, x_verdadera=0.56714329040978)
print(f"raiz = {x:.9f}, iteraciones = {it}, f(raiz) = {f(x):.1e}")
