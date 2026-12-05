# Unidad extra-optimizacion · Búsqueda de la sección dorada
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def seccion_dorada(f, xl, xu, tol=1e-5, imax=100):
    R = (5**0.5 - 1) / 2
    x1 = xl + R * (xu - xl)
    x2 = xu - R * (xu - xl)
    f1, f2 = f(x1), f(x2)

    for i in range(1, imax + 1):
        if abs(xu - xl) <= tol:
            break
        if f2 < f1:              # minimizacion
            xu, x1, f1 = x1, x2, f2
            x2 = xu - R * (xu - xl)
            f2 = f(x2)
        else:
            xl, x2, f2 = x2, x1, f1
            x1 = xl + R * (xu - xl)
            f1 = f(x1)

    xopt = (xl + xu) / 2
    return xopt, f(xopt), i
