# Unidad U2-raices · Falsa posición modificada
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def falsa_pos_mod(f, xl, xu, es=0.01, imax=50):
    iter = 0
    fl, fu = f(xl), f(xu)
    if fl * fu > 0:
        raise ValueError("No hay cambio de signo")
    il, iu = 0, 0
    xr = xl
    ea = float("inf")
    while True:
        xrold = xr
        xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr)
        iter += 1
        if xr != 0:
            ea = abs((xr - xrold) / xr) * 100
        else:
            ea = float("inf")
        test = fl * fr
        if test < 0:
            xu, fu = xr, fr
            iu, il = 0, il + 1
            if il >= 2: fl /= 2
        elif test > 0:
            xl, fl = xr, fr
            il, iu = 0, iu + 1
            if iu >= 2: fu /= 2
        else:
            ea = 0
        if ea < es or iter >= imax:
            break
    return xr
