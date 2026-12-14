# Primera derivada de datos con espaciamiento desigual (Chapra, ec. 23.9;
# problema 23.11). En cada punto se usa la parábola por tres puntos vecinos.
import numpy as np


def derivada_3puntos(x0, x1, x2, f0, f1, f2, x):
    """Derivada en x de la parábola por los tres puntos (ec. 23.9)."""
    return (f0 * (2 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
            + f1 * (2 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
            + f2 * (2 * x - x0 - x1) / ((x2 - x0) * (x2 - x1)))


def derivada_desigual(x, y):
    """Interiores: puntos i-1, i, i+1; extremos: tres primeros o últimos."""
    n = len(x)
    if n < 3:
        raise ValueError("se necesitan al menos tres puntos")
    d = np.empty(n)
    for i in range(n):
        k = min(max(i - 1, 0), n - 3)
        d[i] = derivada_3puntos(x[k], x[k + 1], x[k + 2],
                                y[k], y[k + 1], y[k + 2], x[i])
    return d


x = np.array([1, 1.5, 1.6, 2.5, 3.5])
y = np.array([0.6767, 0.3734, 0.3261, 0.08422, 0.01596])
d = derivada_desigual(x, y)
verdadera = 5 * np.exp(-2 * x) * (1 - 2 * x)     # derivada de 5 x e^(-2x)
print("   x     f'(aprox)   f'(verdadera)   et (%)")
for xi, di, vi in zip(x, d, verdadera):
    e = abs((vi - di) / vi) * 100
    print(f"{xi:5.2f}  {di:10.5f}  {vi:12.5f}  {e:8.2f}")
# np.gradient también admite x desigual (equivale en los interiores)
print("np.gradient:", np.round(np.gradient(y, x, edge_order=2), 5))
