"""Unidad 3 · Sistemas lineales · Forma matricial [A]{x} = {b} con NumPy.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio: circuito de dos mallas (R1 = 2, R3 = 4, R2 = 8 ohm, V = 14 V).
"""
import numpy as np

# Ecuaciones de malla:  (R1 + R3) i1 -      R3 i2 = V
#                           -R3 i1 + (R2 + R3) i2 = 0
A = np.array([[6.0, -4.0],
              [-4.0, 12.0]])        # matriz de coeficientes (ohm)
b = np.array([14.0, 0.0])           # vector de términos independientes (V)

x = np.linalg.solve(A, b)           # resuelve [A]{x} = {b}
print("Corrientes de malla i1, i2 (A):", x)
print("Comprobación  A @ x =", A @ x)
print("Residuo  b - A @ x =", b - A @ x)
print("Determinante de A =", round(np.linalg.det(A), 10))
print("Corriente en R3 = i1 - i2 =", x[0] - x[1], "A")

# Operaciones de la sección PT3.2 de Chapra y Canale (2015)
X = np.array([[3, 1], [8, 6], [0, 4]])
Y = np.array([[5, 9], [7, 2]])
print("Producto [X][Y] =\n", X @ Y)            # cuadro PT3.2
print("Transpuesta de X =\n", X.T)
print("Traza de A =", np.trace(A))
print("Matriz aumentada [A | b] =\n", np.column_stack([A, b]))
