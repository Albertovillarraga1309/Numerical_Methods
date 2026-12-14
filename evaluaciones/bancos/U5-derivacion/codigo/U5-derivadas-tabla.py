# Primera y segunda derivadas O(h^2) en los puntos interiores de una tabla
# (Chapra, problema 23.18)
import numpy as np

x = np.arange(0, 11.0)
y = np.array([1.4, 2.1, 3.3, 4.8, 6.8, 6.6, 8.6, 7.5, 8.9, 10.9, 10])
h = x[1] - x[0]

d1 = (y[2:] - y[:-2]) / (2 * h)                 # centrada O(h^2)
d2 = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2      # centrada O(h^2)
print("  x     y      dy/dx    d2y/dx2")
for xi, yi, a, b in zip(x[1:-1], y[1:-1], d1, d2):
    print(f"{xi:3.0f}  {yi:5.1f}  {a:8.3f}  {b:8.3f}")
# Comprobación con np.diff y np.gradient
print(np.allclose(d1, np.gradient(y, h)[1:-1]),
      np.allclose(d2, np.diff(y, 2) / h**2))
