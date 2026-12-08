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


if __name__ == "__main__":
    # Ejemplo 7 de las diapositivas: x = exp(-x), x0 = 0 (Chapra y Canale, ejemplo 6.1)
    import math
    raiz, iteraciones, error = punto_fijo(lambda x: math.exp(-x), 0, es=0.5)
    print(f"Raiz aproximada = {raiz:.6f}")
    print(f"Iteraciones = {iteraciones}")
    print(f"Error aproximado = {error:.4f} %")
