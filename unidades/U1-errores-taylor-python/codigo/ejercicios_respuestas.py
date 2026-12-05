# Unidad U1 · Guía, capítulo 6: respuestas de los ejercicios propuestos
# Cada bloque calcula la respuesta que aparece al final de la guía.
import math
import numpy as np

print("--- E1: paracaidista m = 80 kg, c = 15 kg/s, dt = 1 s ---")
g, m, c, dt = 9.81, 80.0, 15.0, 1.0
v = 0.0
for i in range(3):
    v = v + (g - c / m * v) * dt
ve = g * m / c * (1 - math.exp(-c / m * 3))
print(f"Euler v(3) = {v:.4f}, exacta = {ve:.4f}, error = {abs(ve - v) / ve * 100:.2f} %")

print("--- E2: cos(0.4) con 4 cifras significativas ---")
x, es = 0.4, 0.5 * 10 ** (2 - 4)
suma, n = 1.0, 0
while True:
    n += 1
    termino = (-1) ** n * x ** (2 * n) / math.factorial(2 * n)
    nueva = suma + termino
    ea = abs(termino / nueva) * 100
    suma = nueva
    if ea < es:
        break
print(f"es = {es} %, términos = {n + 1}, aprox = {suma:.8f}, ea = {ea:.2e} %, "
      f"et = {abs((math.cos(x) - suma) / math.cos(x)) * 100:.2e} %")

print("--- E3: términos de e^x para e^0.5 con |R_n| < 1e-8 ---")
n = 0
while 2 * 0.5 ** (n + 1) / math.factorial(n + 1) >= 1e-8:   # e^xi < e^0.5 < 2
    n += 1
aprox = sum(0.5 ** k / math.factorial(k) for k in range(n + 1))
print(f"n = {n} ({n + 1} términos), error real = {abs(math.exp(0.5) - aprox):.2e}")

print("--- E4: f(x) = ln x, f'(2) ---")
f, x0, d = math.log, 2.0, 0.5
for h in (0.1, 0.05):
    ad = (f(x0 + h) - f(x0)) / h
    at = (f(x0) - f(x0 - h)) / h
    ce = (f(x0 + h) - f(x0 - h)) / (2 * h)
    print(f"h = {h}: adelante {ad:.6f} ({abs(ad - d) / d * 100:.3f} %), "
          f"atrás {at:.6f} ({abs(at - d) / d * 100:.3f} %), "
          f"centrada {ce:.6f} ({abs(ce - d) / d * 100:.4f} %)")

print("--- E5: f''(1) de sin x con h = 0.1 ---")
h = 0.1
d2 = (math.sin(1 + h) - 2 * math.sin(1) + math.sin(1 - h)) / h**2
print(f"centrada = {d2:.6f}, exacta = {-math.sin(1):.6f}, "
      f"error = {abs(d2 + math.sin(1)) / math.sin(1) * 100:.4f} %")

print("--- E7 (Electrónica): circuito RC, tau = 1 s, V = 5 V, dt = 0.2 s ---")
V, tau, dt = 5.0, 1.0, 0.2
vc = 0.0
for i in range(5):
    vc = vc + (V - vc) / tau * dt
vce = V * (1 - math.exp(-1))
print(f"Euler vC(1) = {vc:.4f} V, exacta = {vce:.4f} V, error = {abs(vce - vc) / vce * 100:.2f} %")

print("--- E8 (Electrónica): P = V^2 / R, V = 12 ± 0.1 V, R = 100 ± 2 Ω ---")
V, dV, R, dR = 12.0, 0.1, 100.0, 2.0
P = V**2 / R
dP = abs(2 * V / R) * dV + abs(-V**2 / R**2) * dR
pmin, pmax = (V - dV) ** 2 / (R + dR), (V + dV) ** 2 / (R - dR)
print(f"P = {P:.4f} W, ΔP = {dP:.4f} W, extremos {pmin:.4f} a {pmax:.4f} W")

print("--- E9 (Mecatrónica): motor DC, K u = 24 rad/s, tau = 0.5 s, dt = 0.1 s ---")
Ku, tau, dt = 24.0, 0.5, 0.1
w = 0.0
for i in range(5):
    w = w + (Ku - w) / tau * dt
we = Ku * (1 - math.exp(-0.5 / tau))
print(f"Euler w(0.5) = {w:.4f} rad/s, exacta = {we:.4f} rad/s, error = {abs(we - w) / we * 100:.2f} %")

print("--- E10 (Mecatrónica): velocidad desde posiciones x = 0.5 sin(2t) ---")
x = lambda t: 0.5 * math.sin(2 * t)
for h in (0.1, 0.05):
    vc = (x(1 + h) - x(1 - h)) / (2 * h)
    print(f"h = {h}: x(1-h) = {x(1 - h):.6f}, x(1+h) = {x(1 + h):.6f}, "
          f"v ≈ {vc:.6f}, exacta = {math.cos(2):.6f}, error = {abs(vc - math.cos(2)) / abs(math.cos(2)) * 100:.3f} %")

print("--- E11 (Sistemas): épsilon de máquina en float32 ---")
eps = np.float32(1.0)
while np.float32(1.0) + eps / np.float32(2) > np.float32(1.0):
    eps = eps / np.float32(2)
print(f"calculado = {eps:.6e}, np.finfo = {np.finfo(np.float32).eps:.6e}")

print("--- E12 (Sistemas): suma de 1/n^2, n = 1..10^6, en float32 ---")
N = 10**6
ad = np.float32(0.0)
for n in range(1, N + 1):
    ad += np.float32(1.0 / (n * n))                    # de mayor a menor término
at = np.float32(0.0)
for n in range(N, 0, -1):
    at += np.float32(1.0 / (n * n))                    # de menor a mayor término
ref = sum(1.0 / (n * n) for n in range(N, 0, -1))      # doble precisión, de menor a mayor
print(f"hacia adelante = {ad:.8f}, hacia atrás = {at:.8f}, doble precisión = {ref:.8f}")
print(f"errores: adelante {abs(ad - ref):.2e}, atrás {abs(at - ref):.2e}")

print("--- E6: condición de f(x) = x / (1 - x) en x = 0.999 ---")
xx = 0.999
cond = abs(xx * (1 / (1 - xx) ** 2) / (xx / (1 - xx)))
print(f"condición = {cond:.1f}")
