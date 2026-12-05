# Unidad U1-errores-taylor-python · Método de Euler: velocidad del paracaidista
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import numpy as np
import matplotlib.pyplot as plt

def euler_parachutist(m, c, g, dt, v0, t_final):
    """
    Resuelve la ecuación diferencial dv/dt = g - (c/m) * v
    mediante el método de Euler explícito.
    """
    n_steps = int(np.ceil(t_final / dt))
    t = np.linspace(0, n_steps * dt, n_steps + 1)
    v = np.zeros_like(t)
    v[0] = v0

    for i in range(n_steps):
        dvdt = g - (c / m) * v[i]
        v[i + 1] = v[i] + dvdt * dt

    return t, v
def main():
    m = float(input("Masa m [kg]: "))
    c = float(input("Coeficiente de arrastre c [kg/s]: "))
    g_in = input("Gravedad g [m/s^2] (Enter = 9.81): ")
    g = float(g_in) if g_in else 9.81
    dt = float(input("Paso de tiempo dt [s]: "))
    v0 = float(input("Velocidad inicial v0 [m/s]: "))
    t_final = float(input("Tiempo final [s]: "))
    t, v = euler_parachutist(m, c, g, dt, v0, t_final)

    print("\n  t (s)     v (m/s)")
    print("-" * 21)
    for ti, vi in zip(t, v):
        print(f"{ti:7.2f}   {vi:8.2f}")

    plt.plot(t, v, marker="o")
    plt.title("Velocidad del paracaidista (Euler)")
    plt.xlabel("t (s)")
    plt.ylabel("v (m/s)")
    plt.grid()
    plt.show()
if __name__ == "__main__":
    main()
