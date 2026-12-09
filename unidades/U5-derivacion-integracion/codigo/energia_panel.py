"""Unidad 5 · Integración numérica · Energía diaria de un panel solar (Electrónica).

Potencia medida cada hora entre las 6:00 y las 18:00 (datos simulados, redondeados a 1 W).
Energía E = integral de P(t) dt en Wh. Ejemplo propio.
"""
import numpy as np
from trapecio import trapecio_datos
from simpson import simpson13_compuesto

t = np.arange(6, 19)                                   # 13 lecturas: 6, 7, ..., 18 h
P = np.round(300 * np.sin(np.pi * (t - 6) / 12))       # potencia "medida" (W)

if __name__ == "__main__":
    print("t (h):", t)
    print("P (W):", P.astype(int))
    print(f"Suma impares = {P[1:-1:2].sum():.0f}, suma pares interiores = {P[2:-1:2].sum():.0f}")
    Et = trapecio_datos(t, P)
    Es = simpson13_compuesto(P, 1.0)
    E_modelo = 300 * 12 * 2 / np.pi                    # integral exacta de la curva sin redondear
    print(f"Trapecio:    E = {Et:.1f} Wh  ({100*(Et - E_modelo)/E_modelo:+.2f} % frente al modelo)")
    print(f"Simpson 1/3: E = {Es:.1f} Wh  ({100*(Es - E_modelo)/E_modelo:+.2f} % frente al modelo)")
    print(f"Modelo sin redondeo: E = {E_modelo:.1f} Wh")
