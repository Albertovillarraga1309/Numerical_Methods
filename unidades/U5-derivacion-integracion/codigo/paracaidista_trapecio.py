"""Unidad 5 · Integración numérica · Distancia recorrida por el paracaidista.

d = integral de v(t) entre 0 y 10 s con la regla del trapecio de aplicación múltiple,
en doble precisión (float64) y en precisión simple (float32) para ver el redondeo.
Ejemplo: Chapra y Canale (2015), ejemplo 21.3.
"""
import numpy as np

g, m, c, T = 9.8, 68.1, 12.5, 10.0


def trapecio_acumulado(n, tipo):
    """Suma término a término, como el algoritmo de la figura 21.9b, en el tipo dado."""
    h = tipo(T / n)
    suma = tipo(0.0)
    for i in range(n + 1):
        t = tipo(i) * h
        v = tipo(g * m / c) * (tipo(1) - np.exp(-tipo(c / m) * t))
        peso = tipo(1) if i in (0, n) else tipo(2)
        suma = suma + peso * v
    return h / tipo(2) * suma


if __name__ == "__main__":
    exacto = g * m / c * (T + m / c * (np.exp(-c / m * T) - 1))
    print(f"Distancia exacta = {exacto:.5f} m")
    print("     n        h     d float64   et (%)      d float32   et (%)")
    for n in [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]:
        d64 = trapecio_acumulado(n, np.float64)
        d32 = trapecio_acumulado(n, np.float32)
        print(f"{n:6d} {T/n:8.3f} {d64:11.4f} {100*(exacto-d64)/exacto:9.1e}"
              f" {float(d32):11.4f} {100*(exacto-float(d32))/exacto:9.1e}")
