# Vaciado de un tanque cilíndrico con Euler (Chapra, problema 25.17)
#   dy/dt = -k sqrt(y),  k = 0.06,  y(0) = 3 m,  h = 0.5 min
import numpy as np

k, y0, h = 0.06, 3.0, 0.5
t, y = 0.0, y0
print("   t(min)    y(m)")
while y > 0:
    if t % 5 == 0:
        print(f"{t:8.1f}  {y:7.4f}")
    y_nuevo = y + h * (-k * np.sqrt(y))
    if y_nuevo <= 0:
        # interpolación lineal en el último paso para hallar y = 0
        t_vacio = t + h * y / (y - y_nuevo)
        break
    t, y = t + h, y_nuevo
print(f"Último nodo con agua: t = {t:.1f} min, y = {y:.5f} m")
print(f"Tiempo de vaciado con Euler: {t_vacio:.2f} min")
print(f"Tiempo exacto 2*sqrt(y0)/k: {2 * np.sqrt(y0) / k:.2f} min")
