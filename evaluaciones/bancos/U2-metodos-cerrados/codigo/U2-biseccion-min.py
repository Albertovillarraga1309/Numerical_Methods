# Biseccion que minimiza evaluaciones de la funcion (Chapra, fig. 5.11)
def biseccion_min(f, xl, xu, es=0.01, imax=100):
    fl = f(xl); n = 1                 # f(xl) se guarda y se reutiliza
    xr, ea = xl, 100.0
    for it in range(1, imax + 1):
        xr_ant, xr = xr, (xl + xu) / 2
        fr = f(xr); n += 1      # una evaluacion por iteracion
        if xr != 0:
            ea = abs((xr - xr_ant) / xr) * 100
        prueba = fl * fr
        if prueba < 0:
            xu = xr
        elif prueba > 0:
            xl, fl = xr, fr           # se reutiliza fr, no se recalcula
        else:
            ea = 0
        if ea < es:
            break
    return xr, ea, it, n

f = lambda x: x**10 - 1
xr, ea, it, n = biseccion_min(f, 0, 1.3, es=0.01)
print(f"xr = {xr:.6f}, ea = {ea:.5f} %")
print(f"iteraciones = {it}, evaluaciones n = {n}")
