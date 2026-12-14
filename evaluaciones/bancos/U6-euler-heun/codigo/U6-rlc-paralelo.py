# Corriente en un circuito RLC en paralelo con Euler (Burden y Faires, 5.2, ejercicio 16)
#   di/dt = C E''(t) + E'(t)/R + E(t)/L,   i(0) = 0
import numpy as np
from scipy.integrate import quad

C, R, L = 0.3, 1.4, 1.7
a = 0.06 * np.pi
E = lambda t: np.exp(-a * t) * np.sin(2 * t - np.pi)
dE = lambda t: np.exp(-a * t) * (2 * np.cos(2 * t - np.pi) - a * np.sin(2 * t - np.pi))
d2E = lambda t: np.exp(-a * t) * ((a**2 - 4) * np.sin(2 * t - np.pi) - 4 * a * np.cos(2 * t - np.pi))
f = lambda t, i: C * d2E(t) + dE(t) / R + E(t) / L      # no depende de i

h, n = 0.1, 100
t = h * np.arange(n + 1)
i = np.zeros(n + 1)
for k in range(n):
    i[k + 1] = i[k] + h * f(t[k], i[k])                  # Euler

# Solución exacta: se integra di/dt de 0 a t
exacta = lambda s: C * (dE(s) - dE(0)) + (E(s) - E(0)) / R + quad(E, 0, s)[0] / L
print("  t     i Euler    i exacta   error")
for k in range(0, n + 1, 10):
    ie = exacta(t[k])
    print(f"{t[k]:4.1f}  {i[k]:9.5f}  {ie:9.5f}  {i[k] - ie:8.5f}")
err = max(abs(i[k] - exacta(t[k])) for k in range(n + 1))
print(f"Máximo |error| en los 101 nodos: {err:.5f}")
