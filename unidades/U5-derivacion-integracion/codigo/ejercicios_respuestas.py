"""Unidad 5 · Derivación e integración · Respuestas de los ejercicios propuestos (capítulo 4 de la guía).

Ejecutar:  python ejercicios_respuestas.py
Usa las funciones de los programas de la unidad. Todos los datos son simulados.
"""
import math

import numpy as np
from scipy.integrate import quad

from trapecio import trapecio_compuesto, trapecio_datos
from simpson import simpson, simpson13_compuesto, simpson13, simpson38
from datos_irregulares import integral_mixta
from derivadas_alta_exactitud import (adelante_h1, adelante_h2, atras_h1, atras_h2,
                                      centrada_h2, centrada_h4)
from corriente_condensador import derivada_tabla


def titulo(texto):
    print("\n" + texto)


# E1. Trapecio y orden observado
titulo("E1")
g = lambda x: np.exp(-x**2)
exacto = quad(g, 0, 2)[0]
print(f"   valor de referencia (quad) = {exacto:.6f}")
previo = None
for n in [1, 2, 4, 8]:
    I = trapecio_compuesto(g, 0, 2, n)
    E = exacto - I
    p = "" if previo is None else f"  E(n/2)/E(n) = {previo / E:.2f}"
    print(f"   n = {n}: I = {I:.6f}  Et = {E:.6f}{p}")
    previo = E

# E2. Energía disipada en una resistencia (Electrónica)
titulo("E2")
t = np.arange(0, 7) * 1e-3
i = np.array([2.000, 1.433, 1.027, 0.736, 0.527, 0.378, 0.271])
R = 10.0
W = trapecio_datos(t, R * i**2)
print(f"   W = {W:.6f} J = {1e3*W:.3f} mJ;  Simpson: {1e3*simpson13_compuesto(R*i**2, 1e-3):.3f} mJ")
print(f"   modelo i = 2 e^(-t/3 ms): W = {1e3*R*4*0.0015*(1-math.exp(-4)):.3f} mJ")

# E3. Área bajo una curva ROC (Sistemas)
titulo("E3")
fpr = np.array([0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00])
tpr = np.array([0, 0.40, 0.58, 0.75, 0.86, 0.92, 0.97, 1.00])
print(f"   AUC (trapecio con segmentos desiguales) = {trapecio_datos(fpr, tpr):.6f}")

# E4. Trapecio frente a Simpson para pi
titulo("E4")
h4 = lambda x: 4 / (1 + x**2)
for n in [2, 4, 8]:
    It, Is = trapecio_compuesto(h4, 0, 1, n), simpson(h4, 0, 1, n)
    print(f"   n = {n}: trapecio = {It:.6f} (Et = {math.pi - It:.2e})   "
          f"Simpson = {Is:.6f} (Et = {math.pi - Is:.2e})")

# E5. Distancia recorrida por un robot móvil (Mecatrónica)
titulo("E5")
v = np.array([0, 0.35, 0.62, 0.80, 0.88, 0.90, 0.86, 0.75, 0.60])
print(f"   0-4 s: trapecio = {trapecio_datos(np.arange(9)*0.5, v):.6f} m, "
      f"Simpson 1/3 = {simpson13_compuesto(v, 0.5):.6f} m")
d = simpson38(*v[:4], 0.5) + simpson13_compuesto(v[3:8], 0.5)
print(f"   0-3.5 s (3/8 en 0-1.5 s y 1/3 en 1.5-3.5 s) = {d:.6f} m")
print(f"   aceleración en t = 2 s (centrada): h = 0.5 -> {(v[5]-v[3])/1.0:.4f} m/s2, "
      f"h = 1 -> {(v[6]-v[2])/2.0:.4f} m/s2")

# E6. Datos transferidos por un servidor con muestreo irregular (Sistemas)
titulo("E6")
ts = np.array([0, 10, 20, 30, 35, 40, 45, 60, 75, 90], float)
r = np.array([12.0, 15.5, 18.2, 20.1, 20.8, 21.0, 20.6, 17.9, 14.1, 10.3])
print(f"   trapecio = {trapecio_datos(ts, r):.4f} MB;  reglas combinadas = {integral_mixta(ts, r, detalle=True):.4f} MB")

# E7. Número de segmentos para |Ea| < 1e-6 en la integral de e^x entre 0 y 1
titulo("E7")
n_t = math.ceil(math.sqrt(math.e / (12 * 1e-6)))
n_s = math.ceil((math.e / (180 * 1e-6)) ** 0.25)
n_s += n_s % 2
exacto = math.e - 1
print(f"   trapecio: n >= {n_t}, error real = {abs(exacto - trapecio_compuesto(np.exp, 0, 1, n_t)):.2e}")
print(f"   Simpson:  n >= {n_s}, error real = {abs(exacto - simpson(np.exp, 0, 1, n_s)):.2e}")

# E8. Fórmulas de derivación para sen x en pi/4
titulo("E8")
x0, h, exacta = math.pi / 4, 0.1, math.cos(math.pi / 4)
for nombre, D in [("adelante O(h)", adelante_h1), ("atrás O(h)", atras_h1),
                  ("adelante O(h2)", adelante_h2), ("atrás O(h2)", atras_h2),
                  ("centrada O(h2)", centrada_h2), ("centrada O(h4)", centrada_h4)]:
    dd = D(math.sin, x0, h)
    print(f"   {nombre:15s} {dd:.6f}  et = {100*(exacta - dd)/exacta:8.4f} %")

# E9. Voltaje en una bobina (Electrónica)
titulo("E9")
L, dt = 50e-3, 0.25e-3
il = np.array([0, 0.3399, 0.6466, 0.8899, 1.0462, 1.1000, 1.0462, 0.8899, 0.6466])
vL = L * derivada_tabla(il, dt)
print("   v_L (V):", np.round(vL, 3))
tl = np.arange(len(il)) * dt
print("   modelo  :", np.round(L * 1.1 * 2*np.pi*200 * np.cos(2*np.pi*200*tl), 3))

# E10. Brazo robótico: velocidad y aceleración angular (Mecatrónica)
titulo("E10")
th = np.array([0, 2.5, 9.4, 19.4, 31.7, 45.0, 58.3, 70.6, 80.6, 87.5, 90.0])
w = derivada_tabla(th, 0.1)
a = (th[2:] - 2*th[1:-1] + th[:-2]) / 0.1**2
print("   omega (grados/s):", np.round(w, 1))
print("   alfa interior (grados/s2):", np.round(a, 0) + 0.0)
print(f"   omega máxima = {w.max():.1f} grados/s en t = {0.1*np.argmax(w):.1f} s")

# E11. Paso óptimo para ln x en x = 2 (centrada)
titulo("E11")
eps = np.finfo(float).eps
hopt = (3 * eps * math.log(2) / (2 / 8)) ** (1 / 3)
print(f"   h_opt = {hopt:.2e}")
for hh in [1e-2, 1e-5, 1e-8, 1e-11]:
    print(f"   h = {hh:.0e}: error = {abs(centrada_h2(math.log, 2.0, hh) - 0.5):.2e}")

# E12. Ruido: derivar frente a integrar los mismos datos
titulo("E12")
tt = np.arange(0, 1.01, 0.1)
y = np.array([0.00, 0.31, 0.58, 0.81, 0.95, 1.00, 0.95, 0.81, 0.58, 0.31, 0.00]) + \
    np.array([0, 0.02, -0.02, 0.01, 0.02, -0.01, 0.02, -0.02, 0.01, -0.02, 0])
print("   y medida:", y)
print(f"   integral: Simpson = {simpson13_compuesto(y, 0.1):.4f} (sin ruido: "
      f"{simpson13_compuesto(np.sin(np.pi*tt), 0.1):.4f}; exacta 2/pi = {2/math.pi:.4f})")
d_r = (y[4] - y[2]) / 0.2
d_l = (math.sin(np.pi*0.4) - math.sin(np.pi*0.2)) / 0.2
print(f"   derivada en t = 0.3: con ruido = {d_r:.4f}, sin ruido = {d_l:.4f}, "
      f"exacta = {math.pi*math.cos(math.pi*0.3):.4f}")
