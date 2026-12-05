# Unidad U2-raices · Método de Newton-Raphson
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def newton_raphson(f, df, x0, tol_x=1e-8,tol_f=1e-8,imax=50):
    x = x0
    for i in range(imax):
        derivada = df(x)
        if abs(derivada) < 1e-12:
            raise ValueError(
                "Derivada nula o muy pequena"
            )
        x_new = x - f(x) / derivada
        ea = abs(x_new - x) / max(
            abs(x_new), 1e-12
        ) * 100
        if ea < tol_x and abs(f(x_new)) < tol_f:
            return x_new, i + 1, ea
        x = x_new
    return x, imax, ea
