# Unidad U2-raices · Método de Müller
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import cmath


def muller(f, x0, x1, x2, es=0.001, max_iter=100, mostrar=False):
    """Tres valores iniciales. es en %. Actualización secuencial."""
    for i in range(1, max_iter + 1):
        h0, h1 = x1 - x0, x2 - x1
        d0, d1 = (f(x1) - f(x0)) / h0, (f(x2) - f(x1)) / h1
        a = (d1 - d0) / (h1 + h0)                 # coeficientes de la parábola
        b = a * h1 + d1
        c = f(x2)
        rad = cmath.sqrt(b * b - 4 * a * c)       # admite raíces complejas
        den = b + rad if abs(b + rad) > abs(b - rad) else b - rad
        dxr = -2 * c / den
        xr = x2 + dxr
        ea = abs(dxr / xr) * 100 if xr != 0 else float("inf")
        if mostrar:
            print(f"{i:2d}  xr = {xr.real:.6f}  ea = {ea:.3e} %")
        if ea < es:
            return xr, i, ea
        x0, x1, x2 = x1, x2, xr
    return xr, max_iter, ea


if __name__ == "__main__":
    # Ejemplo 14 de las diapositivas: f(x) = x^3 - 13x - 12 (Chapra y Canale, ejemplo 7.2)
    def f(x):
        return x**3 - 13 * x - 12

    raiz, iteraciones, error = muller(f, 4.5, 5.5, 5, es=0.0001, mostrar=True)
    print(f"Raiz aproximada = {raiz.real:.9f} (parte imaginaria {raiz.imag:.1e})")
