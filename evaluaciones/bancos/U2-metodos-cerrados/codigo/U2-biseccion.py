# Biseccion amigable para el usuario (Chapra y Canale, fig. 5.10)
import math

def biseccion(f, xl, xu, es=0.5, imax=50):
    """Entradas: f, intervalo [xl, xu], tolerancia es (%), imax.
    Salidas: raiz xr, error aproximado ea (%), iteraciones."""
    # 1. Validar que el intervalo encierre una raiz
    if f(xl) * f(xu) > 0:
        raise ValueError("f(xl) y f(xu) tienen el mismo signo")
    xr, ea = xl, 100.0
    print(" it         xl         xu         xr    ea (%)")
    for it in range(1, imax + 1):
        # 2. Nueva estimacion: punto medio
        xr_ant, xr = xr, (xl + xu) / 2
        if it > 1 and xr != 0:
            ea = abs((xr - xr_ant) / xr) * 100
        # 3. Elegir el subintervalo que conserva el cambio de signo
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

# Prueba: paracaidista, m = 68.1 kg, v = 40 m/s en t = 10 s
f = lambda c: 9.81 * 68.1 / c * (1 - math.exp(-c / 68.1 * 10)) - 40
xr, ea, it = biseccion(f, 12, 16, es=0.5)
# 4. Comprobacion: sustituir la raiz en la funcion original
print(f"c = {xr:.4f} kg/s, ea = {ea:.3f} %, {it} iteraciones")
print(f"comprobacion: f(c) = {f(xr):.4f}")
