"""Unidad 7 · EDP · Efecto del factor de sobrerrelajación en el método de Liebmann.

Usa liebmann() y placa() de liebmann.py con la placa de la figura 29.4 de Chapra y Canale (2015).
  1) Primeras dos iteraciones del ejemplo 29.1 (lam = 1.5).
  2) Número de iteraciones según lam, con 3 x 3 y con 15 x 15 nodos interiores.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from liebmann import liebmann, placa

bordes = dict(T_sup=100, T_inf=0, T_izq=75, T_der=50)

# 1) iteraciones 1 y 2 del ejemplo 29.1 (max_iter=1 obliga a parar; se captura el aviso)
T = placa(3, **bordes)
for k in (1, 2):
    try:
        liebmann(T, lam=1.5, es=1.0, max_iter=1)
    except RuntimeError:
        pass
    print(f"Iteración {k}:", np.round(T[1:-1, 1:-1].ravel(), 5))

# 2) iteraciones necesarias según lam (criterio es = 0.01 % para que la comparación sea clara)
lams = np.round(np.arange(1.0, 1.96, 0.05), 2)
print("\n lam   it(3x3)  it(15x15)")
its = {3: [], 15: []}
for lam in lams:
    for n in (3, 15):
        T = placa(n, **bordes)
        it, _ = liebmann(T, lam=lam, es=0.01, max_iter=5000)
        its[n].append(it)
    print(f"{lam:4.2f}  {its[3][-1]:7d}  {its[15][-1]:9d}")

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(lams, its[3], "o-", label="3×3 nodos interiores")
ax.plot(lams, its[15], "s-", label="15×15 nodos interiores")
ax.set_xlabel("factor de sobrerrelajación λ")
ax.set_ylabel("iteraciones hasta εa < 0.01 %")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "liebmann-lambda.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
