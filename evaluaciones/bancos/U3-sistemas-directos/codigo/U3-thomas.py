# Algoritmo de Thomas para sistemas tridiagonales (Chapra, fig. 11.2)
# e: subdiagonal (e[0] no se usa), f: diagonal, g: superdiagonal
# (g[n-1] no se usa), r: lado derecho.
import numpy as np


def thomas(e, f, g, r):
    n = len(f)
    e, f, g, r = (np.array(v, dtype=float) for v in (e, f, g, r))
    # Descomposición
    for k in range(1, n):
        e[k] = e[k] / f[k - 1]
        f[k] = f[k] - e[k] * g[k - 1]
    # Sustitución hacia adelante
    for k in range(1, n):
        r[k] = r[k] - e[k] * r[k - 1]
    # Sustitución hacia atrás
    x = np.zeros(n)
    x[n - 1] = r[n - 1] / f[n - 1]
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k] * x[k + 1]) / f[k]
    return x


# Ejemplo 11.1 de Chapra: barra calentada
e = [0, -1, -1, -1]
f = [2.04, 2.04, 2.04, 2.04]
g = [-1, -1, -1, 0]
r = [40.8, 0.8, 0.8, 200.8]
T = thomas(e, f, g, r)
print("T =", np.round(T, 3))
