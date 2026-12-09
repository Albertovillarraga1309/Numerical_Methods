"""Unidad 6 · EDO · Respuestas de los ejercicios propuestos (capítulo 4 de la guía).

Ejecutar:  python ejercicios_respuestas.py
Usa las funciones de los programas de la unidad. Todos los datos son simulados.
"""
import numpy as np
from scipy.integrate import quad

from euler import euler
from heun_punto_medio import heun, punto_medio
from runge_kutta import rk2, rk4


def titulo(texto):
    print("\n" + texto)


# E1. Euler y orden observado: y' = x - y, y(0) = 1; exacta y = x - 1 + 2 e^{-x}
titulo("E1")
f = lambda x, y: x - y
exacta = lambda x: x - 1 + 2 * np.exp(-x)
previo = None
for h in [0.2, 0.1, 0.05]:
    y = euler(f, 0, 1, 1, h)[1][-1]
    E = exacta(1) - y
    p = "" if previo is None else f"  cociente {previo / E:.2f}"
    print(f"   h = {h}: y(1) = {y:.6f}  Et = {E:.6f}{p}")
    previo = E
print(f"   exacta y(1) = {exacta(1):.6f}")

# E2. Circuito RL (Electrónica): L di/dt + R i = V
titulo("E2")
L, R, V = 0.5, 10.0, 12.0
f = lambda t, i: (V - R * i) / L
ex = lambda t: V / R * (1 - np.exp(-R * t / L))
for h in [0.01, 0.005]:
    i = euler(f, 0, 0, 0.1, h)[1]
    print(f"   h = {h}: i(0.1) = {i[-1]:.6f} A  error = {ex(0.1) - i[-1]:.6f} A")
print(f"   exacta i(0.1) = {ex(0.1):.6f} A;  tau = L/R = {L / R} s;  Euler estable si h < 2 tau = {2 * L / R} s")
i = euler(f, 0, 0, 1.0, 0.125)[1]
print(f"   h = 0.125 s: primeros valores {np.round(i[:5], 4)}")

# E3. Cola de tareas de un servidor (Sistemas): dQ/dt = lam - mu Q/(Q + K)
titulo("E3")
lam, mu, K = 8.0, 10.0, 5.0
f = lambda t, Q: lam - mu * Q / (Q + K)
for h in [1.0, 0.5]:
    t, Q = euler(f, 0, 40, 10, h)
    print(f"   Euler h = {h}: Q(2) = {Q[int(2 / h)]:.4f}  Q(10) = {Q[-1]:.4f}")
t, Q = rk4(f, 0, 40, 10, 0.01)
print(f"   Referencia RK4 h = 0.01: Q(2) = {Q[200]:.4f}  Q(10) = {Q[-1]:.4f};  equilibrio = {lam * K / (mu - lam):.1f}")

# E4. Heun con y sin iteración: y' = -2 x y^2, y(0) = 1; exacta 1/(1 + x^2)
titulo("E4")
f = lambda x, y: -2 * x * y**2
ex = lambda x: 1 / (1 + x**2)
for nombre, kw in [("1 iteración", dict(iteraciones=1)), ("iterado, es = 0.01 %", dict(iteraciones=50, es=0.01))]:
    x, y = heun(f, 0, 1, 1, 0.25, **kw)
    print(f"   Heun {nombre}: " + "  ".join(f"{v:.6f}" for v in y[1:]) + f"   error en x=1: {ex(1) - y[-1]:.6f}")
x, y = punto_medio(f, 0, 1, 1, 0.25)
print("   Punto medio:          " + "  ".join(f"{v:.6f}" for v in y[1:]) + f"   error en x=1: {ex(1) - y[-1]:.6f}")
x, y = rk2(f, 0, 1, 1, 0.25, a2=2 / 3)
print("   Ralston:              " + "  ".join(f"{v:.6f}" for v in y[1:]) + f"   error en x=1: {ex(1) - y[-1]:.6f}")
print("   exacta:               " + "  ".join(f"{ex(v):.6f}" for v in x[1:]))

# E5. Ventilador con arrastre cuadrático (Mecatrónica): J dw/dt = tau - k w^2
titulo("E5")
J, tau, k = 0.02, 0.8, 2e-5
f = lambda t, w: (tau - k * w**2) / J
ex = lambda t: np.sqrt(tau / k) * np.tanh(np.sqrt(tau * k) / J * t)
for nombre, m in [("Euler", euler), ("Heun", heun), ("Punto medio", punto_medio)]:
    t, w = m(f, 0, 0, 10, 1.0)
    print(f"   {nombre:12s} h = 1 s: w(5) = {w[5]:.3f}  w(10) = {w[-1]:.3f} rad/s")
print(f"   exacta: w(5) = {ex(5):.3f}  w(10) = {ex(10):.3f};  velocidad final = {np.sqrt(tau / k):.1f} rad/s")

# E6. Heun = trapecio: y' = e^{-x^2}, y(0) = 0  ->  y(2) = integral de 0 a 2
titulo("E6")
f = lambda x, y: np.exp(-x**2)
ref = quad(lambda x: np.exp(-x**2), 0, 2)[0]
for h in [0.5, 0.25]:
    yh = heun(f, 0, 0, 2, h)[1][-1]
    ym = punto_medio(f, 0, 0, 2, h)[1][-1]
    yr = rk4(f, 0, 0, 2, h)[1][-1]
    print(f"   h = {h}: Heun {yh:.6f}  punto medio {ym:.6f}  RK4 {yr:.6f}")
print(f"   referencia (quad) = {ref:.6f}")

# E7. RK4 a mano y orden: y' = y - x^2, y(0) = 1; exacta x^2 + 2x + 2 - e^x
titulo("E7")
f = lambda x, y: y - x**2
ex = lambda x: x**2 + 2 * x + 2 - np.exp(x)
h = 0.1
k1 = f(0, 1); k2 = f(h / 2, 1 + k1 * h / 2); k3 = f(h / 2, 1 + k2 * h / 2); k4 = f(h, 1 + k3 * h)
print(f"   k1 = {k1:.6f}, k2 = {k2:.6f}, k3 = {k3:.6f}, k4 = {k4:.6f}; y(0.1) = {1 + (k1 + 2*k2 + 2*k3 + k4) / 6 * h:.6f}"
      f"  exacta {ex(0.1):.6f}")
previo = None
for h in [0.5, 0.25, 0.125]:
    E = ex(1) - rk4(f, 0, 1, 1, h)[1][-1]
    p = "" if previo is None else f"  cociente {previo / E:.1f}"
    print(f"   h = {h}: error en x = 1: {E:.2e}{p}")
    previo = E

# E8. Comparación con el mismo trabajo: y' = -2 x y^2 hasta x = 2, 16 evaluaciones de f
titulo("E8")
f = lambda x, y: -2 * x * y**2
ex = 1 / (1 + 4)
for nombre, m, h in [("Euler h=0.125", euler, 0.125), ("Heun h=0.25", heun, 0.25),
                     ("Ralston h=0.25", lambda *a: rk2(*a, a2=2/3), 0.25), ("RK4 h=0.5", rk4, 0.5)]:
    y = np.atleast_1d(m(f, 0, 1, 2, h)[1])[-1]
    print(f"   {nombre:15s} y(2) = {y:.6f}  |error| = {abs(ex - y):.2e}")

# E9. Masa-resorte forzado en resonancia (Mecatrónica)
titulo("E9")
m_, c, kk, F0, w = 1.0, 0.4, 16.0, 2.0, 4.0
f = lambda t, y: np.array([y[1], (F0 * np.cos(w * t) - c * y[1] - kk * y[0]) / m_])
t, y = rk4(f, 0, np.array([0.0, 0.0]), 40, 0.05)
for T in [5, 10, 20, 40]:
    i = int(round(T / 0.05))
    print(f"   t = {T:2d} s: x = {y[i, 0]:8.4f} m")
print(f"   amplitud en [30, 40] s: {np.max(abs(y[t >= 30, 0])):.4f} m;  teórica F0/(c w) = {F0 / (c * w):.4f} m")
t2, y2 = rk4(f, 0, np.array([0.0, 0.0]), 40, 0.1)
print(f"   con h = 0.1: x(40) = {y2[-1, 0]:.4f} (h = 0.05: {y[-1, 0]:.4f})")

# E10. RLC sobreamortiguado (Electrónica)
titulo("E10")
V, R, L, C = 10.0, 100.0, 0.1, 100e-6
f = lambda t, y: np.array([y[1] / C, (V - R * y[1] - y[0]) / L])
alfa, w0 = R / (2 * L), 1 / np.sqrt(L * C)
s1, s2 = -alfa + np.sqrt(alfa**2 - w0**2), -alfa - np.sqrt(alfa**2 - w0**2)
ex = lambda t: V * (1 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1))
print(f"   alfa = {alfa:.0f}, w0 = {w0:.2f}  ->  sobreamortiguado; raíces s1 = {s1:.2f}, s2 = {s2:.2f}")
t, y = rk4(f, 0, np.array([0.0, 0.0]), 0.1, 0.0005)
for T in [0.005, 0.01, 0.05]:
    i = int(round(T / 0.0005))
    print(f"   t = {T * 1e3:4.0f} ms: v_C RK4 = {y[i, 0]:.4f} V  exacta = {ex(T):.4f} V")
i9 = np.argmax(y[:, 0] >= 9)
print(f"   primer instante con v_C >= 9 V: {t[i9] * 1e3:.1f} ms;  máximo de v_C = {y[:, 0].max():.4f} V (sin sobrepaso)")

# E11. Propagación de malware en una red, modelo SIR (Sistemas)
titulo("E11")
N, beta, gamma = 1000.0, 0.4, 0.1
f = lambda t, y: np.array([-beta * y[0] * y[1] / N, beta * y[0] * y[1] / N - gamma * y[1], gamma * y[1]])
t, y = rk4(f, 0, np.array([990.0, 10.0, 0.0]), 100, 0.5)
ip = np.argmax(y[:, 1])
print(f"   pico de infectados: {y[ip, 1]:.1f} equipos en t = {t[ip]:.1f} h")
print(f"   en t = 100 h: S = {y[-1, 0]:.1f}, I = {y[-1, 1]:.1f}, R = {y[-1, 2]:.1f};  suma = {y[-1].sum():.1f}")
t2, y2 = rk4(f, 0, np.array([990.0, 10.0, 0.0]), 100, 0.25)
print(f"   con h = 0.25: pico {y2[:, 1].max():.1f} equipos")

# E12. EDO de tercer orden: y''' + 2y'' - y' - 2y = 0, y(0) = 1, y'(0) = y''(0) = 0
titulo("E12")
f = lambda x, z: np.array([z[1], z[2], -2 * z[2] + z[1] + 2 * z[0]])
ex = lambda x: np.exp(x) / 3 + np.exp(-x) - np.exp(-2 * x) / 3
for h in [0.1, 0.05]:
    y = rk4(f, 0, np.array([1.0, 0.0, 0.0]), 1, h)[1][-1, 0]
    print(f"   h = {h}: y(1) = {y:.6f}  error = {ex(1) - y:.2e}")
print(f"   exacta y(1) = {ex(1):.6f}")
