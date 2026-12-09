"""Unidad 4 · Ajuste de curvas · Encoder (polinomial) y regresión no lineal (descarga RC).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos propios simulados, no tomados de un experimento real.
"""
import numpy as np
from scipy.optimize import curve_fit
from regresion_polinomial import regresion_polinomial

# Mecatrónica: posición de un carro medida con encoder, x = x0 + v0 t + (a/2) t^2
t = np.arange(0, 1.01, 0.1)                                      # s
x = np.array([4.6, 7.5, 12.4, 16.8, 21.6, 30.0, 38.2, 48.5, 58.4, 71.7, 85.1])  # mm
c, syx, r2, *_ = regresion_polinomial(t, x, 2)
print(f"Encoder: x = {c[0]:.3f} + {c[1]:.3f} t + {c[2]:.3f} t²   s_y/x = {syx:.3f} mm"
      f"   r² = {r2:.5f}")
print(f"  v0 = {c[1]:.2f} mm/s,  aceleración a = 2 a2 = {2 * c[2]:.2f} mm/s²")

# Electrónica: descarga RC ajustada SIN linealizar (mínimos cuadrados no lineales)
tt = np.array([0, 1, 2, 3, 4, 5, 6], float)                      # ms
v = np.array([5.02, 3.08, 1.82, 1.13, 0.66, 0.41, 0.25])        # V


def modelo(t, V0, tau):
    return V0 * np.exp(-t / tau)


(V0, tau), _ = curve_fit(modelo, tt, v, p0=[5, 2])               # p0: valores iniciales
Sr_nl = np.sum((v - modelo(tt, V0, tau)) ** 2)
# Comparación con la linealización (ln v vs t) del programa linealizacion.py
B, A = np.polyfit(tt, np.log(v), 1)
Sr_lin = np.sum((v - modelo(tt, np.exp(A), -1 / B)) ** 2)
print(f"RC no lineal:   V0 = {V0:.4f} V, tau = {tau:.4f} ms, S_r = {Sr_nl:.6f} V²")
print(f"RC linealizado: V0 = {np.exp(A):.4f} V, tau = {-1 / B:.4f} ms, S_r = {Sr_lin:.6f} V²")
