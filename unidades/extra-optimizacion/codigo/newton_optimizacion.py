# Unidad extra-optimizacion · Newton para un mínimo unidimensional
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def newton_opt(df, d2f, x0, tol=1e-8, imax=50):
    x = x0
    for i in range(1, imax + 1):
        curvatura = d2f(x)
        if abs(curvatura) < 1e-12:
            raise ValueError("Segunda derivada casi nula")
        x_nuevo = x - df(x) / curvatura
        if abs(x_nuevo - x) <= tol * max(1, abs(x_nuevo)):
            x = x_nuevo
            break
        x = x_nuevo

    if d2f(x) <= 0:
        raise ValueError("El punto no es un minimo local")
    return x, i
