# Falsa posicion amigable (misma estructura que la biseccion)
import math

def falsa_posicion(f, xl, xu, es=0.5, imax=50):
    """Entradas: f, intervalo [xl, xu], tolerancia es (%), imax.
    Salidas: raiz xr, error aproximado ea (%), iteraciones."""
    if f(xl) * f(xu) > 0:
        raise ValueError("f(xl) y f(xu) tienen el mismo signo")
    xr, ea = xl, 100.0
    print(" it         xl         xu         xr    ea (%)")
    for it in range(1, imax + 1):
        xr_ant = xr
        xr = xu - f(xu) * (xl - xu) / (f(xl) - f(xu))   # ec. (5.7)
        if it > 1 and xr != 0:
            ea = abs((xr - xr_ant) / xr) * 100
        print(f"{it:3d} {xl:10.5f} {xu:10.5f} {xr:10.5f} {ea:9.4f}")
        prueba = f(xl) * f(xr)
        if prueba < 0:
            xu = xr
        elif prueba > 0:
            xl = xr
        else:
            ea = 0
        if it > 1 and ea < es:
            break
    return xr, ea, it

f = lambda c: 9.81 * 68.1 / c * (1 - math.exp(-c / 68.1 * 10)) - 40
xr, ea, it = falsa_posicion(f, 12, 16, es=0.01)
print(f"c = {xr:.5f} kg/s, ea = {ea:.5f} %, {it} iteraciones")
print(f"comprobacion: f(c) = {f(xr):.2e}")
