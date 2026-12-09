"""Unidad 3 · Sistemas lineales · Método gráfico para dos ecuaciones.

Dibuja las rectas de cuatro sistemas 2 x 2 (Chapra y Canale, 2015,
figuras 9.1 y 9.2) y guarda img/metodo-grafico-sistemas.png.
"""
import os

import matplotlib
matplotlib.use("Agg")                  # permite guardar la figura sin pantalla
import matplotlib.pyplot as plt
import numpy as np

# Cada sistema: lista de ecuaciones (a1, a2, b) para a1*x1 + a2*x2 = b
sistemas = {
    "a) Solución única": [(3, 2, 18), (-1, 2, 2)],
    "b) Sin solución": [(-0.5, 1, 1), (-0.5, 1, 0.5)],
    "c) Infinitas soluciones": [(-0.5, 1, 1), (-1, 2, 2)],
    "d) Mal condicionado": [(-0.5, 1, 1), (-2.3 / 5, 1, 1.1)],
}

fig, ejes = plt.subplots(1, 4, figsize=(13, 3.4))
x1 = np.linspace(0, 6, 100)
for ax, (titulo, ecs) in zip(ejes, sistemas.items()):
    A = np.array([[a1, a2] for a1, a2, _ in ecs])
    D = np.linalg.det(A)
    for k, (a1, a2, b) in enumerate(ecs):
        estilo = "-" if k == 0 else "--"
        ax.plot(x1, (b - a1 * x1) / a2, estilo, lw=2, label=f"ecuación {k + 1}")
    ax.set(xlabel="$x_1$", ylabel="$x_2$", title=f"{titulo}\nD = {D:.2f}")
    ax.grid(True)
    print(f"{titulo:25s} D = {D:8.4f}")
ejes[0].plot(4, 3, "o", color="tab:red")          # solución x1 = 4, x2 = 3
ejes[3].plot(2.5, 2.25, "o", color="tab:red")      # solución x1 = 2.5, x2 = 2.25
ejes[0].legend(fontsize=8)
fig.tight_layout()
ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img",
                    "metodo-grafico-sistemas.png")
fig.savefig(ruta, dpi=150)
print("Figura guardada en img/metodo-grafico-sistemas.png")
