"""Unidad 4 · Interpolación · Tabla de un termistor NTC con el polinomio de Newton.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio: la tabla se genera con el modelo B de un NTC de 10 kΩ (B = 3950 K),
como la que trae la hoja de datos de un fabricante.
"""
import numpy as np
from newton_interpolacion import newton_int


def R_ntc(T, R0=10.0, B=3950.0, T0=25.0):
    """Resistencia en kΩ a la temperatura T en °C (modelo B)."""
    return R0 * np.exp(B * (1 / (T + 273.15) - 1 / (T0 + 273.15)))


T_tabla = np.array([0, 10, 20, 30, 40, 50], float)
R_tabla = np.round(R_ntc(T_tabla), 4)            # tabla con 4 decimales (kΩ)
print("T (°C):", T_tabla)
print("R (kΩ):", R_tabla)

# Se ordenan los puntos por cercanía a T = 37 °C: 40, 30, 50, 20, 10, 0
T = 37.0
orden = np.argsort(np.abs(T_tabla - T), kind="stable")
yint, ea = newton_int(T_tabla[orden], R_tabla[orden], T)
R_real = R_ntc(T)
print(f"Valor del modelo en {T} °C: {R_real:.4f} kΩ")
print("grado   R(37) kΩ   error estimado   error verdadero")
for g in range(4):
    print(f"{g:4d}   {yint[g]:8.4f}   {ea[g]:+10.4f}       {R_real - yint[g]:+9.4f}")
