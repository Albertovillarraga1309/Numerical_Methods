# Reactor completamente mezclado con entrada variable (Chapra, problema 28.4)
#   V dc/dt = Q (c_ent - c),   c_ent = cb (1 - e^(-0.12 t))
import numpy as np

cb, Q, V, c0 = 40.0, 6.0, 100.0, 20.0
c_ent = lambda t: cb * (1 - np.exp(-0.12 * t))
f = lambda t, c: Q / V * (c_ent(t) - c)


def heun(f, t0, y0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i + 1], y[i] + k1 * h)
        y[i + 1] = y[i] + (k1 + k2) / 2 * h
    return t, y


t, c = heun(f, 0, c0, 100, 2)
# Solución exacta (ecuación lineal de primer orden), con a = Q/V
a, b = Q / V, 0.12
exacta = lambda t: cb + (c0 - cb) * np.exp(-a * t) + cb * a / (b - a) * (np.exp(-b * t) - np.exp(-a * t))
print("  t(min)  c_ent    c Heun   c exacta  (mg/m3)")
for i in range(0, len(t), 5):
    print(f"{t[i]:6.0f}  {c_ent(t[i]):7.3f}  {c[i]:7.3f}  {exacta(t[i]):7.3f}")
print(f"Mínimo de c (Heun): {c.min():.3f} mg/m3 en t = {t[c.argmin()]:.0f} min")
print(f"Máximo |error| de Heun: {np.max(abs(c - exacta(t))):.4f} mg/m3")
