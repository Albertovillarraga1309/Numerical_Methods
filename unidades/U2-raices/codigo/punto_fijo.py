# Unidad U2-raices · Iteración de punto fijo
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def punto_fijo(g, x0, es=0.001, imax=50):
    for i in range(imax):
        x1 = g(x0)
        denominador = max(abs(x1), 1e-12)
        ea = abs((x1 - x0) / denominador) * 100
        if ea < es:
            return x1, i + 1, ea
        x0 = x1
    return x1, imax, ea
