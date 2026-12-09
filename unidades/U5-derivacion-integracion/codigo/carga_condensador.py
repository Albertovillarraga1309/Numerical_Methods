"""Unidad 5 · Integración numérica · Carga entregada a un condensador (Electrónica).

Un circuito RC (V = 5 V, R = 1 kOhm, C = 100 uF) se conecta en t = 0. Un osciloscopio registra
la corriente cada 20 ms. La carga es q = integral de i(t) dt. Ejemplo propio.
"""
import numpy as np
from trapecio import trapecio_datos

V, R, C = 5.0, 1e3, 100e-6
tau = R * C                                    # constante de tiempo: 0.1 s

t = np.arange(0, 0.2001, 0.02)                 # 11 muestras: 0, 0.02, ..., 0.2 s
i = V / R * np.exp(-t / tau)                   # corriente "medida" (A)

if __name__ == "__main__":
    for tk, ik in zip(t, i):
        print(f"t = {tk:4.2f} s   i = {1e3*ik:.4f} mA")
    q = trapecio_datos(t, i)
    q_exacta = C * V * (1 - np.exp(-t[-1] / tau))
    print(f"Carga con el trapecio (n = {len(t)-1}): q = {1e6*q:.3f} uC")
    print(f"Carga exacta C V (1 - e^-2):        q = {1e6*q_exacta:.3f} uC")
    print(f"Error relativo: {100*(q - q_exacta)/q_exacta:.3f} %")
    print(f"numpy.trapezoid da el mismo valor: {1e6*np.trapezoid(i, t):.3f} uC")
    print(f"Voltaje del condensador al final: q/C = {q/C:.4f} V")
