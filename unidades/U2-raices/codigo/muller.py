# Unidad U2-raices · Método de Müller
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import cmath
def muller(f, xr, h=0.01, es=0.001, max_iter=100):
    x2 = xr
    x1 = xr + h*xr
    x0 = xr - h*xr
    for i in range(1, max_iter+1):
        h0 = x1 - x0
        h1 = x2 - x1
        d0 = (f(x1) - f(x0)) / h0
        d1 = (f(x2) - f(x1)) / h1
        a = (d1 - d0) / (h1 + h0)
        b = a*h1 + d1
        c = f(x2)
        rad = cmath.sqrt(b*b - 4*a*c)
        if abs(b + rad) > abs(b - rad):
            den = b + rad
        else:
            den = b - rad
        dxr = -2*c / den
        xr = x2 + dxr
        if abs(xr) != 0:
            ea = abs(dxr / xr) * 100
        else:
            ea = float("inf")
        if ea < es:
            return xr, i, ea
        x0, x1, x2 = x1, x2, xr
    return xr, max_iter, ea
