# Falsa posicion que minimiza evaluaciones de la funcion
def falsa_posicion_min(f, xl, xu, es=0.01, imax=100):
    fl, fu = f(xl), f(xu); n = 2      # dos evaluaciones iniciales
    xr, ea = xl, 100.0
    for it in range(1, imax + 1):
        xr_ant = xr
        xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr); n += 1            # una evaluacion por iteracion
        if it > 1 and xr != 0:
            ea = abs((xr - xr_ant) / xr) * 100
        prueba = fl * fr
        if prueba < 0:
            xu, fu = xr, fr
        elif prueba > 0:
            xl, fl = xr, fr
        else:
            ea = 0
        if it > 1 and ea < es:
            break
    return xr, ea, it, n

f = lambda x: x**10 - 1
xr, ea, it, n = falsa_posicion_min(f, 0, 1.3, es=0.01)
print(f"xr = {xr:.6f}, ea = {ea:.5f} %")
print(f"iteraciones = {it}, evaluaciones n = {n}")
