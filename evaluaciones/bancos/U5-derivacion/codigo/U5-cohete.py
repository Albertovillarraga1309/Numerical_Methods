# Cohete: distancia, aceleración y sobreaceleración (Chapra, problema 24.45)
import numpy as np


def v(t):
    t = np.asarray(t, float)
    return np.where(t <= 10, 11 * t**2 - 5 * t,
           np.where(t <= 20, 1100 - 5 * t, 50 * t + 2 * (t - 20)**2))


def simpson13(y, h):
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


t = np.linspace(0, 30, 31)          # h = 1 s, n = 30 (par)
h = t[1] - t[0]
y = v(t)
print(f"Distancia (Simpson 1/3, n = 30): {simpson13(y, h):.2f} m")

a = np.gradient(y, h, edge_order=2)          # dv/dt, O(h^2)
j = np.gradient(a, h, edge_order=2)          # d2v/dt2 (sobreaceleración)
print("  t      v        a       sobreacel.")
for k in [0, 5, 9, 10, 11, 15, 19, 20, 21, 25, 30]:
    print(f"{t[k]:4.0f}  {y[k]:7.1f}  {a[k]:8.2f}  {j[k]:9.2f}")
