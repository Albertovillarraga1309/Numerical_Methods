# Regresión lineal múltiple: oxígeno disuelto en función de T y del cloruro
# (Chapra, problema 20.23)
import numpy as np

T = np.array([0, 5, 10, 15, 20, 25, 30], dtype=float)
o = {0: [14.6, 12.8, 11.3, 10.1, 9.09, 8.26, 7.56],      # c = 0 g/L
     10: [12.9, 11.3, 10.1, 9.03, 8.17, 7.46, 6.85],     # c = 10 g/L
     20: [11.4, 10.3, 8.96, 8.08, 7.35, 6.73, 6.20]}     # c = 20 g/L

# Se arma una fila por cada par (T, c): 21 datos
x1 = np.concatenate([T, T, T])
x2 = np.concatenate([np.full(7, c) for c in o])
y = np.concatenate([o[c] for c in o])

Z = np.column_stack([np.ones_like(x1), x1, x2])         # modelo y = a0 + a1 T + a2 c
a = np.linalg.solve(Z.T @ Z, Z.T @ y)                    # ecuaciones normales
sr = np.sum((y - Z @ a)**2)
st = np.sum((y - y.mean())**2)
print(f"o = {a[0]:.4f} + ({a[1]:.4f}) T + ({a[2]:.4f}) c")
print(f"s_y/x = {np.sqrt(sr / (len(y) - 3)):.4f}   r2 = {1 - sr / st:.4f}")
print(f"o(T=17, c=5) = {a[0] + a[1] * 17 + a[2] * 5:.3f} mg/L")
