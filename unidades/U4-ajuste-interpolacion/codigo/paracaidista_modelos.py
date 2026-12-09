"""Unidad 4 · Ajuste de curvas · Prueba de modelos con regresión lineal.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplo 17.3 y tabla 17.2 de Chapra y Canale (2015), paracaidista de la Unidad 1.
"""
import numpy as np
from regresion_lineal import regresion_lineal

g, m, c = 9.8, 68.1, 12.5
t = np.arange(1, 16)
v_medida = np.array([10.00, 16.30, 23.00, 27.50, 31.00, 35.60, 39.00, 41.50,
                     42.90, 45.00, 46.00, 45.50, 46.00, 49.00, 50.00])
v_teorico = g * m / c * (1 - np.exp(-c / m * t))       # ec. (1.10)
v_empirico = g * m / c * (t / (3.75 + t))              # ec. (E17.3.1)

# v_modelo = a0 + a1 v_medida; modelo perfecto: a0 = 0, a1 = 1, r = 1
for nombre, v_mod in [("teórico (1.10)", v_teorico),
                      ("empírico (E17.3.1)", v_empirico)]:
    a0, a1, Sr, St, syx, r2 = regresion_lineal(v_medida, v_mod)
    print(f"Modelo {nombre:19s}: v_modelo = {a0:6.3f} + {a1:5.3f} v_medida"
          f"   r = {np.sqrt(r2):.4f}")
