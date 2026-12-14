# Distancia de detención de un automóvil (Chapra, problema 20.51)
import numpy as np

v = np.array([30, 45, 60, 75, 90, 120], dtype=float)            # km/h
pensamiento = np.array([5.6, 8.5, 11.1, 14.5, 16.7, 22.4])       # m
frenado = np.array([5.0, 12.3, 21.0, 32.9, 47.6, 84.7])          # m


def r2(y, yhat):
    return 1 - np.sum((y - yhat)**2) / np.sum((y - y.mean())**2)


# Pensamiento: recta por el origen (distancia = velocidad x tiempo de reacción)
k = (v @ pensamiento) / (v @ v)
print(f"pensamiento = {k:.5f} v      r2 = {r2(pensamiento, k*v):.4f}"
      f"   (tiempo de reacción = {k*3.6:.3f} s)")

# Frenado: potencia por linealización log-log
b, log_a = np.polyfit(np.log10(v), np.log10(frenado), 1)
a = 10**log_a
print(f"frenado = {a:.5f} v^{b:.4f}  r2 = {r2(frenado, a*v**b):.4f}")

total = k * 110 + a * 110**b
print(f"Distancia total a 110 km/h = {k*110:.1f} + {a*110**b:.1f} = {total:.1f} m")
