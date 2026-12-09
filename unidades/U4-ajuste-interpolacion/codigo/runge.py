"""Unidad 4 · Interpolación · Fenómeno de Runge y nodos de Chebyshev.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio con la función de Runge f(x) = 1/(1 + 25 x^2) en [-1, 1].
"""
import numpy as np
from lagrange import lagrange


def f(x):
    return 1 / (1 + 25 * x**2)


def nodos_chebyshev(n):
    """n + 1 nodos x_k = cos((2k + 1) pi / (2n + 2)), más densos cerca de los extremos."""
    k = np.arange(n + 1)
    return np.cos((2 * k + 1) * np.pi / (2 * n + 2))


xx = np.linspace(-1, 1, 1001)
print("grado   error máx. equiespaciados   error máx. Chebyshev")
for n in (4, 8, 12, 16, 20):
    xe = np.linspace(-1, 1, n + 1)
    xc = nodos_chebyshev(n)
    ee = max(abs(f(t) - lagrange(xe, f(xe), t)) for t in xx)
    ec = max(abs(f(t) - lagrange(xc, f(xc), t)) for t in xx)
    print(f"{n:4d}   {ee:22.4f}   {ec:20.4f}")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
    for a, nodos, titulo in ((ax[0], np.linspace(-1, 1, 11), "a) 11 puntos equiespaciados"),
                             (ax[1], nodos_chebyshev(10), "b) 11 nodos de Chebyshev")):
        a.plot(xx, f(xx), "k-", lw=2, label="$f(x)$")
        a.plot(xx, [lagrange(nodos, f(nodos), t) for t in xx], "--", label="grado 10")
        a.plot(nodos, f(nodos), "o", color="C1")
        a.set_title(titulo, fontsize=9); a.set_xlabel("$x$"); a.grid(alpha=0.3)
        a.set_ylim(-0.5, 2.0)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("../img/runge.png", dpi=200)
