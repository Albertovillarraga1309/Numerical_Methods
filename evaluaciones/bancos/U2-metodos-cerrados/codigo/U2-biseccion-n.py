# Biseccion con n fijado por la ecuacion n = log2(dx0/Ead)
import math

def biseccion_n(f, xl, xu, Ead):
    if f(xl) * f(xu) > 0:
        raise ValueError("el intervalo no encierra una raiz")
    n = math.ceil(math.log2((xu - xl) / Ead))  # entero siguiente
    for _ in range(n):
        xr = (xl + xu) / 2
        prueba = f(xl) * f(xr)
        if prueba < 0:
            xu = xr
        elif prueba > 0:
            xl = xr
        else:
            break
    # xr es un extremo del intervalo final: error <= ancho final
    return xr, n, xu - xl

f = lambda c: 9.81 * 68.1 / c * (1 - math.exp(-c / 68.1 * 10)) - 40
xr, n, cota = biseccion_n(f, 12, 16, 1e-4)
print(f"n = {n}, c = {xr:.6f}, f(c) = {f(xr):.2e}")
print(f"ancho final (cota del error) = {cota:.2e}")
