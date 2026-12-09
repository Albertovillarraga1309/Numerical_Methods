"""Unidad 5 · Derivación numérica · Velocidad a partir de un encoder con ruido (Mecatrónica).

Posición de un eje lineal x(t) = 0.1 sin(2 pi t) m, muestreada cada 1 ms por un encoder de
resolución 0.05 mm (la lectura se redondea a múltiplos de 0.05 mm: ruido de cuantización).
Se compara la velocidad con diferencias centradas usando el paso h = 1 ms y h = 10 ms.
Genera img/encoder-velocidad.png. Ejemplo propio con datos simulados.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dt, res = 1e-3, 0.05e-3                       # periodo de muestreo (s) y resolución (m)
t = np.arange(0, 1 + dt/2, dt)
x = res * np.round(0.1*np.sin(2*np.pi*t) / res)          # lectura cuantizada del encoder
v_exacta = 0.1 * 2*np.pi * np.cos(2*np.pi*t)


def centrada_paso(y, dt, m):
    """Diferencia centrada con paso h = m*dt (usa las muestras k-m y k+m)."""
    v = np.full_like(y, np.nan)
    v[m:-m] = (y[2*m:] - y[:-2*m]) / (2*m*dt)
    return v


if __name__ == "__main__":
    for m in [1, 10]:
        v = centrada_paso(x, dt, m)
        err = np.nanmax(np.abs(v - v_exacta))
        print(f"h = {1e3*m*dt:4.0f} ms: error máximo de la velocidad = {err:.4f} m/s "
              f"({100*err/0.6283:.1f} % de la velocidad máxima)")
    h = 10*dt
    print(f"Cota de truncamiento con h = 10 ms: h^2 |x'''|max / 6 = "
          f"{h**2 * 0.1*(2*np.pi)**3 / 6:.4f} m/s")
    print(f"Cota de cuantización: (res/2)/h = {res/2/dt:.4f} m/s (h = 1 ms), "
          f"{res/2/h:.4f} m/s (h = 10 ms)")

    fig, eje = plt.subplots(figsize=(6.5, 3.4))
    for m, c in [(1, "tab:gray"), (10, "tab:orange")]:
        eje.plot(t, 1e3*(centrada_paso(x, dt, m) - v_exacta), lw=0.8 if m == 1 else 1.5,
                 color=c, label=f"centrada, $h$ = {m} ms")
    eje.set_xlabel("$t$ (s)")
    eje.set_ylabel("error de la velocidad (mm/s)")
    eje.grid(alpha=0.3)
    eje.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    salida = Path(__file__).resolve().parent.parent / "img" / "encoder-velocidad.png"
    fig.savefig(salida, dpi=200)
    print("Figura guardada en", salida)
