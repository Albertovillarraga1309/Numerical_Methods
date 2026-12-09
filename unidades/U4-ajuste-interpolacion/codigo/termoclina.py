"""Unidad 4 · Splines · Profundidad de la termoclina (estudio de caso 20.2).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: tabla 20.2 de Chapra y Canale (2015), lago Platte (Michigan).
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

z = np.array([0, 2.3, 4.9, 9.1, 13.7, 18.3, 22.9, 27.2])         # profundidad (m)
T = np.array([22.8, 22.8, 22.8, 20.6, 13.9, 11.7, 11.1, 11.1])  # temperatura (°C)

s = CubicSpline(z, T, bc_type="natural")
dT, d2T = s.derivative(1), s.derivative(2)
# Termoclina: punto de inflexión (d2T/dz2 = 0) donde el gradiente es máximo en valor absoluto.
# La segunda derivada es lineal en cada tramo; cambia de signo en [9.1, 13.7]:
print("d2T/dz2 en 9.1 y 13.7 m:", round(float(d2T(9.1)), 4), round(float(d2T(13.7)), 4))
zt = brentq(d2T, 9.1, 13.7)                                      # raíz (Unidad 2)
print(f"profundidad de la termoclina = {zt:.2f} m,  gradiente = {float(dT(zt)):.2f} °C/m")
