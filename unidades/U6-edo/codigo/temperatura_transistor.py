"""Unidad 6 · Calentamiento de un transistor de potencia con su disipador (ejemplo propio).

Modelo térmico de primer orden:  C_th dT/dt = P - (T - Ta) / R_th,  T(0) = Ta.
Solución exacta: T = Ta + P R_th (1 - e^{-t/tau}),  tau = R_th C_th.
Compara Euler, Heun y punto medio con el mismo número de evaluaciones de f.
"""
import numpy as np
from euler import euler
from heun_punto_medio import heun, punto_medio

P, R_th, C_th, Ta = 10.0, 2.5, 20.0, 25.0    # W, °C/W, J/°C, °C
tau = R_th * C_th                             # 50 s


def f(t, T):
    return (P - (T - Ta) / R_th) / C_th


def exacta(t):
    return Ta + P * R_th * (1 - np.exp(-t / tau))


print(f"tau = {tau:.0f} s;  temperatura final = {Ta + P * R_th:.1f} °C;  T(100 s) exacta = {exacta(100):.4f} °C")
print("Primer paso con h = 10 s:")
k1 = f(0, Ta)
print(f"  Euler:  k1 = {k1:.4f} °C/s,  T1 = {Ta + k1 * 10:.4f}")
k2 = f(10, Ta + k1 * 10)
print(f"  Heun:   k2 = f(10, {Ta + k1 * 10:.2f}) = {k2:.4f},  T1 = {Ta + (k1 + k2) / 2 * 10:.4f}")
km = f(5, Ta + k1 * 5)
print(f"  P.medio: km = f(5, {Ta + k1 * 5:.2f}) = {km:.4f},  T1 = {Ta + km * 10:.4f}")
print(f"  Exacta:  T(10) = {exacta(10):.4f}")

print("\nT(100 s) y error con el mismo trabajo (20 evaluaciones de f):")
for nombre, metodo, h in [("Euler, h = 5 s ", euler, 5.0), ("Heun, h = 10 s ", heun, 10.0),
                          ("P. medio, h = 10 s", punto_medio, 10.0)]:
    t, T = metodo(f, 0.0, Ta, 100.0, h)
    print(f"  {nombre:18s}  T = {T[-1]:.4f} °C   error = {exacta(100) - T[-1]:8.4f} °C")
