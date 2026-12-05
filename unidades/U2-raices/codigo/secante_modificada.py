# Unidad U2-raices · Método de la secante modificada
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def secante_modificada(f, x0, d=0.01, es=1e-5, ftol=1e-10, imax=100):
    for i in range(imax):
        fx = f(x0)
        if abs(x0) > 1e-12:
            h = d * x0
        else:
            h = d
        diferencia = f(x0 + h) - fx
        if abs(diferencia) < 1e-14:
            raise ZeroDivisionError(
                "Diferencia funcional casi nula")
        x1 = x0 - fx * h / diferencia
        ea = abs(x1 - x0) / max(
            abs(x1), 1e-12
        ) * 100
        if ea < es and abs(f(x1)) < ftol:
            return x1, i + 1, ea
        x0 = x1
    return x1, imax, ea
