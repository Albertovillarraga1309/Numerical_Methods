# Unidad U2-raices · Método de la secante modificada
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def secante_modificada(f, x0, d=0.01, es=1e-5, ftol=1e-10, imax=100):
    """d: perturbación fraccionaria. es en %; ftol: residuo |f| admisible."""
    for i in range(imax):
        fx = f(x0)
        h = d * x0 if abs(x0) > 1e-12 else d      # perturbación absoluta si x0 ≈ 0
        diferencia = f(x0 + h) - fx
        if abs(diferencia) < 1e-14:
            raise ZeroDivisionError("Diferencia funcional casi nula")
        x1 = x0 - fx * h / diferencia
        ea = abs(x1 - x0) / max(abs(x1), 1e-12) * 100
        if ea < es and abs(f(x1)) < ftol:
            return x1, i + 1, ea
        x0 = x1
    return x1, imax, ea


if __name__ == "__main__":
    # Ejemplo 8 de las diapositivas: f(x) = exp(-x) - x, x0 = 1, d = 0.01 (Chapra y Canale, ejemplo 6.8)
    import math
    raiz, iteraciones, error = secante_modificada(lambda x: math.exp(-x) - x, 1, d=0.01)
    print(f"Raiz aproximada = {raiz:.9f}")
    print(f"Iteraciones = {iteraciones}")
    print(f"Error aproximado = {error:.3e} %")
