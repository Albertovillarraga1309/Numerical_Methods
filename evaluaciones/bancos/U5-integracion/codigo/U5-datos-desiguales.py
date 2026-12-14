# Integración de datos con espaciamiento desigual
# (Chapra, fig. 21.15b; problema 21.18)
# En cada grupo de segmentos consecutivos de igual ancho:
#   1 segmento -> trapecio
#   número impar (>= 3) -> un Simpson 3/8 y el resto con Simpson 1/3
#   número par -> Simpson 1/3
import numpy as np


def integrar_desigual(x, y, tol=1e-9):
    x = np.asarray(x, float); y = np.asarray(y, float)
    h = np.diff(x); n = len(h)
    total = 0.0; i = 0
    while i < n:
        k = 1                    # cuántos segmentos iguales siguen
        while i + k < n and abs(h[i + k] - h[i]) < tol:
            k += 1
        if k == 1:
            parte, regla, usados = h[i] * (y[i] + y[i + 1]) / 2, "trapecio", 1
        elif k % 2 == 1:
            parte = 3 * h[i] / 8 * (y[i] + 3 * y[i + 1]
                                    + 3 * y[i + 2] + y[i + 3])
            regla, usados = "Simpson 3/8", 3
        else:
            parte = h[i] / 3 * (y[i] + 4 * y[i + 1] + y[i + 2])
            regla, usados = "Simpson 1/3", 2
        print(f"  [{x[i]:.2f}, {x[i + usados]:.2f}]  {regla:12s} {parte:.7f}")
        total += parte
        i += usados
    return total


x = [0, 0.12, 0.22, 0.32, 0.36, 0.40, 0.44, 0.54, 0.64, 0.70, 0.80]
y = [0.2, 1.309729, 1.305241, 1.743393, 2.074903, 2.456,
     2.842985, 3.507297, 3.181929, 2.363, 0.232]
exacta = 1.640533
I = integrar_desigual(x, y)
It = np.trapezoid(y, x)
et = lambda v: abs(exacta - v) / exacta * 100
print(f"Combinación:   I = {I:.6f}  (et = {et(I):.2f} %)")
print(f"Solo trapecio: I = {It:.6f}  (et = {et(It):.2f} %)")
