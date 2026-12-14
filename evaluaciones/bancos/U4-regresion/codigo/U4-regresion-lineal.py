# Regresión lineal por mínimos cuadrados (Chapra, problema 17.23)
import numpy as np


def regresion_lineal(x, y):
    """Ajusta y = a0 + a1*x. Devuelve a0, a1, s_y/x y r^2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("Se necesitan al menos 3 puntos para estimar s_y/x")
    sx, sy = x.sum(), y.sum()
    sxx, sxy = (x * x).sum(), (x * y).sum()
    den = n * sxx - sx**2
    if den == 0:
        raise ValueError("Todos los x son iguales: la pendiente no está definida")
    a1 = (n * sxy - sx * sy) / den
    a0 = sy / n - a1 * sx / n
    st = ((y - y.mean())**2).sum()          # dispersión alrededor de la media
    sr = ((y - a0 - a1 * x)**2).sum()       # dispersión alrededor de la recta
    syx = np.sqrt(sr / (n - 2))             # error estándar de la estimación
    r2 = (st - sr) / st                     # coeficiente de determinación
    return a0, a1, syx, r2


x = [0, 2, 4, 6, 9, 11, 12, 15, 17, 19]     # datos del problema 17.3
y = [5, 6, 7, 6, 9, 8, 7, 10, 12, 12]
a0, a1, syx, r2 = regresion_lineal(x, y)
print(f"y = {a0:.4f} + {a1:.4f} x")
print(f"s_y/x = {syx:.4f}   r^2 = {r2:.4f}   r = {np.sqrt(r2):.4f}")
print("Comprobación con np.polyfit:", np.round(np.polyfit(x, y, 1)[::-1], 4))
