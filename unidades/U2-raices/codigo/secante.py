# Unidad U2-raices · Método de la secante
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def secante(f, xa, xb, es=1e-5, ftol=1e-10, imax=100):
    """xa = x_(i-1), xb = x_i. es en %; ftol: residuo |f| admisible."""
    ea = float("inf")
    for i in range(imax):
        fa, fb = f(xa), f(xb)
        if abs(fb - fa) < 1e-14:
            raise ZeroDivisionError("Pendiente secante casi nula")
        xc = xb - fb * (xb - xa) / (fb - fa)      # fórmula de la secante
        ea = abs(xc - xb) / max(abs(xc), 1e-12) * 100
        if ea < es and abs(f(xc)) < ftol:
            return xc, i + 1, ea
        xa, xb = xb, xc                           # los dos valores más recientes
    return xc, imax, ea


if __name__ == "__main__":
    # Ejemplo de las diapositivas: f(x) = exp(-x) - x, x(-1) = 0, x0 = 1 (Chapra y Canale, ejemplo 6.6)
    import math
    raiz, iteraciones, error = secante(lambda x: math.exp(-x) - x, 0, 1)
    print(f"Raiz aproximada = {raiz:.9f}")
    print(f"Iteraciones = {iteraciones}")
    print(f"Error aproximado = {error:.3e} %")
