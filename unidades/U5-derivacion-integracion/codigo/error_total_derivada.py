"""Unidad 5 · Derivación numérica · Error de truncamiento frente a error de redondeo.

Se reduce h desde 1e-1 hasta 1e-13 y se mide el error de f'(0.5) para la función del ejemplo 23.1.
Genera img/error-total-derivada.png. Ejemplo propio a partir de Chapra y Canale (2015), sección 4.3.1.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from derivadas_alta_exactitud import f, adelante_h1, centrada_h2

x, exacta = 0.5, -0.9125
eps = np.finfo(float).eps                  # épsilon de máquina, 2.2e-16
f0, d2, d3 = 0.925, -1.75, -2.1             # f(0.5), f''(0.5) y f'''(0.5)

# Paso óptimo: minimiza (cota de redondeo) + (cota de truncamiento)
h_adel = np.sqrt(4 * eps * abs(f0) / abs(d2))        # 2 eps |f| / h + h |f''| / 2
h_cent = (3 * eps * abs(f0) / abs(d3)) ** (1 / 3)    # eps |f| / h + h^2 |f'''| / 6

if __name__ == "__main__":
    hs = 10.0 ** -np.arange(1, 14)
    print("    h        error adelante   error centrada")
    for h in hs:
        ea, ec = abs(adelante_h1(f, x, h) - exacta), abs(centrada_h2(f, x, h) - exacta)
        print(f"{h:8.0e}   {ea:14.3e}   {ec:14.3e}")
    print(f"Paso óptimo teórico: adelante h = {h_adel:.1e}, centrada h = {h_cent:.1e}")

    hh = np.logspace(-13, -1, 200)
    fig, eje = plt.subplots(figsize=(6.5, 3.6))
    eje.loglog(hh, [abs(adelante_h1(f, x, h) - exacta) for h in hh], ".", ms=3,
               label="adelante $O(h)$")
    eje.loglog(hh, [abs(centrada_h2(f, x, h) - exacta) for h in hh], ".", ms=3,
               label="centrada $O(h^2)$")
    eje.loglog(hh, 2*eps*f0/hh + hh*abs(d2)/2, "-", color="tab:blue", lw=1, alpha=0.6)
    eje.loglog(hh, eps*f0/hh + hh**2*abs(d3)/6, "-", color="tab:orange", lw=1, alpha=0.6)
    for h0, c in [(h_adel, "tab:blue"), (h_cent, "tab:orange")]:
        eje.axvline(h0, color=c, ls=":", lw=1)
    eje.set_xlabel("$h$")
    eje.set_ylabel("error absoluto de $f'(0.5)$")
    eje.grid(alpha=0.3, which="both")
    eje.legend(fontsize=8)
    fig.tight_layout()
    salida = Path(__file__).resolve().parent.parent / "img" / "error-total-derivada.png"
    fig.savefig(salida, dpi=200)
    print("Figura guardada en", salida)
