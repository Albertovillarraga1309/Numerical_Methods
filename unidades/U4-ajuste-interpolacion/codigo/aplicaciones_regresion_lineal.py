"""Unidad 4 · Ajuste de curvas · Aplicaciones de la regresión lineal por programa.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos propios (simulados con ruido), no tomados de un experimento real.
"""
import numpy as np
from regresion_lineal import regresion_lineal

casos = {
    # Electrónica: calibración de un sensor de temperatura (salida en mV)
    "Sensor (mV vs °C)": ([20, 30, 40, 50, 60, 70, 80],
                          [205, 297, 403, 499, 602, 698, 806]),
    # Mecatrónica: constante de un resorte, fuerza (N) vs elongación (mm)
    "Resorte (N vs mm)": ([4.1, 8.3, 12.0, 16.4, 20.1, 24.6],
                          [0.98, 1.96, 2.94, 3.92, 4.90, 5.88]),
    # Sistemas: tiempo de un algoritmo lineal (ms) vs registros (miles)
    "Algoritmo (ms vs miles)": ([10, 20, 30, 40, 50, 60, 70, 80],
                                [12.1, 21.8, 33.5, 41.9, 54.2, 62.8, 75.0, 83.1]),
}

for nombre, (x, y) in casos.items():
    a0, a1, Sr, St, syx, r2 = regresion_lineal(x, y)
    print(f"{nombre:24s} a0 = {a0:9.4f}  a1 = {a1:8.5f}  s_y/x = {syx:7.4f}  r² = {r2:.5f}")

# Uso del modelo: predicciones
a0, a1, *_ = regresion_lineal(*casos["Sensor (mV vs °C)"])
print(f"Sensor: lectura de 450 mV  ->  T = {(450 - a0) / a1:.2f} °C")
a0, a1, *_ = regresion_lineal(*casos["Resorte (N vs mm)"])
print(f"Resorte: k ≈ {a1 * 1000:.1f} N/m  (pendiente en N/mm × 1000)")
a0, a1, *_ = regresion_lineal(*casos["Algoritmo (ms vs miles)"])
print(f"Algoritmo: 200 mil registros  ->  t ≈ {a0 + a1 * 200:.1f} ms (extrapolación)")
