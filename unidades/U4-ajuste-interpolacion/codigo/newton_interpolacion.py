"""Unidad 4 · Interpolación · Polinomio de Newton en diferencias divididas.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplos 18.1 a 18.5 de Chapra y Canale (2015), f(x) = ln x.
"""
import numpy as np


def diferencias_divididas(x, y):
    """fdd[i, j] = f[x_i, ..., x_{i+j}] (fig. 18.5); la fila 0 son b0, ..., bn."""
    x = np.asarray(x, float)
    n = len(x)
    fdd = np.zeros((n, n))
    fdd[:, 0] = y
    for j in range(1, n):                        # orden de la diferencia
        for i in range(n - j):
            fdd[i, j] = (fdd[i + 1, j - 1] - fdd[i, j - 1]) / (x[i + j] - x[i])
    return fdd


def newton_int(x, y, xi):
    """Valores en xi de los grados 0..n-1 y sus errores estimados (fig. 18.7)."""
    b = diferencias_divididas(x, y)[0]           # coeficientes b0, ..., b_{n-1}
    n = len(x)
    yint = np.zeros(n)
    ea = np.zeros(n - 1)
    xterm = 1.0
    yint[0] = b[0]
    for orden in range(1, n):
        xterm *= (xi - x[orden - 1])             # (xi - x0)...(xi - x_{orden-1})
        yint[orden] = yint[orden - 1] + b[orden] * xterm
        ea[orden - 1] = yint[orden] - yint[orden - 1]   # ec. 18.19
    return yint, ea


if __name__ == "__main__":
    verdadero = np.log(2)
    # Ejemplos 18.1 a 18.3: lineal, cuadrática y cúbica con x0 = 1, x1 = 4, x2 = 6, x3 = 5
    x = np.array([1, 4, 6, 5], float)
    y = np.log(x)
    fdd = diferencias_divididas(x, y)
    print("b =", np.round(fdd[0], 9))
    yint, ea = newton_int(x, y, 2.0)
    for g in (1, 2, 3):
        et = abs((verdadero - yint[g]) / verdadero) * 100
        print(f"f{g}(2) = {yint[g]:.7f}   ε_t = {et:4.1f} %")
    print(f"Lineal con x0 = 1, x1 = 6: {np.log(6) / 5:.7f}")
    print(f"R2 estimado (ej. 18.4) = {ea[2]:.7f}   error verdadero = {verdadero - yint[2]:.7f}")

    # Ejemplo 18.5: ocho puntos en el orden de la tabla
    x8 = np.array([1, 4, 6, 5, 3, 1.5, 2.5, 3.5])
    yint, ea = newton_int(x8, np.log(x8), 2.0)
    print("grado   f(2)       error estimado")
    for g in range(len(x8)):
        e = f"{ea[g]: .6f}" if g < len(ea) else ""
        print(f"{g:4d}   {yint[g]:.6f}   {e}")

    import matplotlib.pyplot as plt
    xx = np.linspace(0.5, 6.5, 200)
    b = fdd[0]
    f1 = b[0] + b[1] * (xx - 1)
    f2 = f1 + b[2] * (xx - 1) * (xx - 4)
    f3 = f2 + b[3] * (xx - 1) * (xx - 4) * (xx - 6)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(xx, np.log(xx), "k-", lw=2, label=r"$\ln x$")
    for f, et in ((f1, "lineal"), (f2, "cuadrática"), (f3, "cúbica")):
        ax.plot(xx, f, "--", label=et)
    ax.plot(x, y, "o", color="k")
    ax.axvline(2, color="gray", lw=0.8)
    ax.set_xlabel("$x$"); ax.set_ylim(-0.6, 2.2); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig("../img/newton-ln2.png", dpi=200)
