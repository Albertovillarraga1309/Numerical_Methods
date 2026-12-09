"""Unidad 4 · Splines · Trayectoria de una articulación de robot (Mecatrónica).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio con datos simulados: posiciones angulares deseadas (puntos de paso).
"""
import numpy as np
from scipy.interpolate import CubicSpline

t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])          # tiempo (s)
theta = np.array([0.0, 30.0, 75.0, 90.0, 60.0])  # ángulo deseado (grados)

# "clamped": velocidad cero al arrancar y al detenerse (primeras derivadas dadas)
s = CubicSpline(t, theta, bc_type="clamped")
w = s.derivative(1)                              # velocidad angular (grados/s)
a = s.derivative(2)                              # aceleración angular (grados/s^2)

tt = np.linspace(0, 4, 4001)
k = np.argmax(s(tt))
print("ángulo máximo =", round(float(s(tt[k])), 2), "grados en t =", round(tt[k], 2), "s")
print("velocidad máxima     =", round(float(max(abs(w(tt)))), 2), "grados/s")
print("aceleración máxima   =", round(float(max(abs(a(tt)))), 2), "grados/s^2")
# Con rectas (spline lineal) la velocidad salta en cada punto de paso:
v_tramos = np.diff(theta) / np.diff(t)
print("spline lineal: velocidades por tramo =", v_tramos, "grados/s")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.6))
    ax[0].plot(tt, s(tt), label="cúbico sujeto"); ax[0].plot(t, theta, "--o", label="lineal")
    ax[0].set_title(r"a) posición $\theta$ (°)", fontsize=9); ax[0].legend(fontsize=7)
    ax[1].plot(tt, w(tt)); ax[1].step(t, np.append(v_tramos, v_tramos[-1]), where="post", ls="--")
    ax[1].set_title(r"b) velocidad $\omega$ (°/s)", fontsize=9)
    ax[2].plot(tt, a(tt)); ax[2].set_title(r"c) aceleración $\alpha$ (°/s$^2$)", fontsize=9)
    for g in ax:
        g.set_xlabel("$t$ (s)"); g.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("../img/trayectoria-spline.png", dpi=200)
