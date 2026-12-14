# Vaciado de un tanque cónico invertido con RK4 (Burden y Faires, 5.4, ejercicio 28)
#   dx/dt = -0.6 pi r^2 sqrt(2g) sqrt(x) / A(x)
import numpy as np

r, g, x0 = 0.1, 32.1, 8.0            # ft, ft/s^2, ft
# Volumen inicial 512 pi / 3 = (1/3) pi R^2 (8)  ->  R = 8 ft en x = 8: el radio a la altura x es x
A = lambda x: np.pi * x**2            # área de la sección transversal a la altura x
f = lambda t, x: -0.6 * np.pi * r**2 * np.sqrt(2 * g) * np.sqrt(x) / A(x)


def paso_rk4(f, t, x, h):
    k1 = f(t, x)
    k2 = f(t + h / 2, x + k1 * h / 2)
    k3 = f(t + h / 2, x + k2 * h / 2)
    k4 = f(t + h, x + k3 * h)
    return x + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h


h, t, x = 20.0, 0.0, x0
k = 0.6 * r**2 * np.sqrt(2 * g)       # dx/dt = -k x^(-3/2)
exacta = lambda t: (x0**2.5 - 2.5 * k * t) ** 0.4
while t < 600 - 1e-9:
    x = paso_rk4(f, t, x, h)
    t += h
print(f"a) Nivel a los 10 min: RK4 = {x:.5f} ft,  exacto = {exacta(600):.5f} ft")

# b) Se sigue integrando hasta que el siguiente paso deje x <= 0 (o no se pueda evaluar)
while True:
    with np.errstate(invalid="ignore"):
        x_nuevo = paso_rk4(f, t, x, h)
    if not np.isfinite(x_nuevo) or x_nuevo <= 0:
        break
    t, x = t + h, x_nuevo
print(f"b) Último nodo con agua: t = {t:.0f} s = {t / 60:.2f} min, x = {x:.4f} ft")
print(f"   Tiempo exacto de vaciado: {x0**2.5 / (2.5 * k):.0f} s = {x0**2.5 / (2.5 * k) / 60:.2f} min")
