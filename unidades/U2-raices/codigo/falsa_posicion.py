# Unidad U2-raices · Método de falsa posición
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def falsa_posicion(f, xl, xu, es=0.001, max_iter=100):
    fl, fu = f(xl), f(xu)
    if fl * fu > 0:
        raise ValueError("No hay cambio de signo")
    xr_anterior = None
    for i in range(1, max_iter+1):
        xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr)
        if i == 1:
            ea = None
        elif xr != 0:
            ea = abs((xr - xr_anterior) / xr) * 100
        else:
            ea = float("inf")
        if fr == 0 or (ea is not None and ea < es):
            return xr, i, ea
        if fl * fr < 0:
            xu, fu = xr, fr
        else:
            xl, fl = xr, fr
        xr_anterior = xr
    return xr, max_iter, ea
