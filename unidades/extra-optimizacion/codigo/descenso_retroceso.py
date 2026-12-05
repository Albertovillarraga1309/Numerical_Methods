# Unidad extra-optimizacion · Descenso del gradiente con retroceso
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import numpy as np

def descenso(f, grad, x0, tol=1e-6, imax=500):
    x = np.array(x0, dtype=float)
    for i in range(1, imax + 1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, f(x), i

        alpha = 1.0
        while f(x - alpha*g) > f(x) - 1e-4*alpha*np.dot(g, g):
            alpha *= 0.5
            if alpha < 1e-12:
                raise RuntimeError("La busqueda lineal fallo")

        x = x - alpha*g
    return x, f(x), imax
