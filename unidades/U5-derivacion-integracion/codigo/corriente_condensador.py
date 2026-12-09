"""Unidad 5 · Derivación numérica · Corriente de un condensador a partir del voltaje medido (Electrónica).

i = C dv/dt. Voltaje registrado cada 10 ms al cargar un condensador (V = 5 V, RC = 0.1 s, C = 100 uF).
Se usan diferencias centradas en el interior y fórmulas O(h^2) hacia adelante y hacia atrás en los
extremos, que es lo que hace numpy.gradient(..., edge_order=2). Ejemplo propio.
"""
import numpy as np

V, R, C = 5.0, 1e3, 100e-6
tau = R * C
t = np.round(np.arange(0, 0.0501, 0.01), 4)          # 0, 10, ..., 50 ms
v = np.round(V * (1 - np.exp(-t / tau)), 4)          # voltaje "medido", 4 decimales


def derivada_tabla(y, h):
    """Derivada O(h^2) en todos los puntos de una tabla igualmente espaciada."""
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / (2*h)             # centrada
    d[0] = (-y[2] + 4*y[1] - 3*y[0]) / (2*h)       # adelante O(h^2)
    d[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2*h)    # atrás O(h^2)
    return d


if __name__ == "__main__":
    h = 0.01
    i_num = C * derivada_tabla(v, h)
    i_exacta = V / R * np.exp(-t / tau)
    print(" t (ms)   v (V)    i numérica (mA)   i exacta (mA)   error (%)")
    for k in range(len(t)):
        print(f"{1e3*t[k]:6.0f}  {v[k]:7.4f}   {1e3*i_num[k]:12.4f}   {1e3*i_exacta[k]:12.4f}"
              f"   {100*(i_num[k] - i_exacta[k])/i_exacta[k]:8.2f}")
    print("numpy.gradient da lo mismo:",
          np.allclose(C * np.gradient(v, h, edge_order=2), i_num))
