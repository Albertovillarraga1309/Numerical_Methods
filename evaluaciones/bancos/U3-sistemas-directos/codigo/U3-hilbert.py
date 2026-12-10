# Número de condición de la matriz de Hilbert de orden 10
import numpy as np

n = 10
i = np.arange(1, n + 1)
H = 1.0 / (i[:, None] + i[None, :] - 1)   # h_ij = 1/(i+j-1)
b = H.sum(axis=1)          # así la solución exacta es x = 1
x = np.linalg.solve(H, b)

k = np.linalg.cond(H, 2)    # número de condición espectral
print(f"cond2(H) = {k:.4e}")
print(f"cifras que se pueden perder = {np.log10(k):.1f}")
print("x =")
print(x)
err = np.max(np.abs(x - 1))
print(f"error máximo = {err:.2e}")
