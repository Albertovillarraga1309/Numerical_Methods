# Unidad U2-raices · Método de la secante
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def secante(f, xa, xb, es=1e-5,ftol=1e-10, imax=100):
    ea = float("inf")
    for i in range(imax):
        fa = f(xa)
        fb = f(xb)
        denominador = fb - fa
        if abs(denominador) < 1e-14:
            raise ZeroDivisionError(
                "Pendiente secante casi nula"
            )
        xc = xb - fb * (xb - xa) / denominador
        ea = abs(xc - xb) / max(
            abs(xc), 1e-12
        ) * 100
        if ea < es and abs(f(xc)) < ftol:
            return xc, i + 1, ea
        xa, xb = xb, xc
    return xc, imax, ea
