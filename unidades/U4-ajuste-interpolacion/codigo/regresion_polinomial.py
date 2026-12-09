"""Unidad 4 · Ajuste de curvas · Regresión polinomial por ecuaciones normales.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplo 17.5 y tabla 17.4 de Chapra y Canale (2015).
"""
import numpy as np


def regresion_polinomial(x, y, m):
    """Ajusta y = a0 + a1 x + ... + am x^m. Devuelve a, s_y/x, r^2, [A] y {b}."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < m + 1:
        raise ValueError("Se necesitan al menos m + 1 datos")
    A = np.zeros((m + 1, m + 1))
    b = np.zeros(m + 1)
    for i in range(m + 1):              # ecuaciones normales (17.19)
        for j in range(m + 1):
            A[i, j] = np.sum(x ** (i + j))
        b[i] = np.sum(y * x**i)
    a = np.linalg.solve(A, b)           # sistema simétrico (Unidad 3)
    Sr = np.sum((y - np.polyval(a[::-1], x)) ** 2)
    St = np.sum((y - y.mean()) ** 2)
    syx = np.sqrt(Sr / (n - (m + 1)))   # se pierden m + 1 grados de libertad
    return a, syx, (St - Sr) / St, A, b


if __name__ == "__main__":
    x = np.array([0, 1, 2, 3, 4, 5], float)
    y = np.array([2.1, 7.7, 13.6, 27.2, 40.9, 61.1])
    a, syx, r2, A, b = regresion_polinomial(x, y, 2)
    print("Ecuaciones normales [A | b]:")
    print(np.column_stack([A, b]))
    print(f"a0 = {a[0]:.5f}, a1 = {a[1]:.5f}, a2 = {a[2]:.5f}")
    print(f"s_y/x = {syx:.4f}   r² = {r2:.5f}   r = {np.sqrt(r2):.5f}")
    print(f"np.polyfit(x, y, 2) = {np.polyfit(x, y, 2)}  (orden: a2, a1, a0)")
    # Comparación con la recta: ¿mejora el grado 2?
    for m in (1, 2, 3):
        _, s, r, *_ = regresion_polinomial(x, y, m)
        print(f"grado {m}: s_y/x = {s:7.4f}   r² = {r:.5f}")

    import matplotlib.pyplot as plt
    xx = np.linspace(0, 5, 100)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(x, y, "o", label="datos")
    ax.plot(xx, np.polyval(a[::-1], xx), "-",
            label=f"$y={a[0]:.4f}+{a[1]:.4f}x+{a[2]:.4f}x^2$")
    a1, *_ = regresion_polinomial(x, y, 1)
    ax.plot(xx, np.polyval(a1[::-1], xx), "--", label="recta (grado 1)")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig("../img/regresion-polinomial.png", dpi=200)
