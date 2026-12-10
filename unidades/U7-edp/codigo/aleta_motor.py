"""Unidad 7 · EDP · Barra de aluminio unida a la carcasa de un motor, con el otro extremo aislado.

Ejemplo propio (Mecatrónica). Barra de 10 cm, k = 0.835 cm^2/s, inicialmente a 25 °C. En t = 0 el
extremo x = 0 pasa a 80 °C (carcasa del motor); el extremo x = L está aislado (dT/dx = 0).
Se desprecian las pérdidas laterales. ¿Cuándo llega el extremo libre a 70 °C?
Método: Crank-Nicolson con nodo imaginario en x = L + dx (T(m+1) = T(m-1)).
"""
import numpy as np

from calor_1d import thomas

k, L, T_motor, T_ini = 0.835, 10.0, 80.0, 25.0


def cn_extremo_aislado(dx, dt, t_final):
    """Tiempos y temperatura del extremo aislado con Crank-Nicolson."""
    m = int(round(L / dx))            # incógnitas: nodos 1..m (m = extremo aislado)
    lam = k * dt / dx**2
    T = np.full(m, T_ini)
    e = np.full(m, -lam)
    f = np.full(m, 2 * (1 + lam))
    g = np.full(m, -lam)
    e[-1] = -2 * lam                  # último nodo: vecino imaginario = T(m-1)
    tiempos, extremo = [0.0], [T_ini]
    for paso in range(1, int(round(t_final / dt)) + 1):
        izq = np.concatenate(([T_motor], T[:-1]))      # vecino izquierdo en t(l)
        der = np.concatenate((T[1:], [T[-2]]))         # vecino derecho (imaginario)
        r = lam * izq + 2 * (1 - lam) * T + lam * der
        r[0] += lam * T_motor                          # extremo del motor en t(l+1)
        T = thomas(e, f, g, r)
        tiempos.append(paso * dt)
        extremo.append(T[-1])
    return np.array(tiempos), np.array(extremo), lam


def extremo_analitico(t, terminos=100):
    """Solución exacta en x = L (barra con un extremo fijo y el otro aislado)."""
    n = np.arange(terminos)
    a = (2 * n + 1) * np.pi / (2 * L)
    serie = np.sum(4 / ((2 * n + 1) * np.pi) * np.sin(a * L) * np.exp(-k * a**2 * t))
    return T_motor + (T_ini - T_motor) * serie


if __name__ == "__main__":
    for dx, dt in [(1.0, 1.0), (0.5, 0.5), (0.25, 0.25)]:
        t, Tx, lam = cn_extremo_aislado(dx, dt, 300)
        i = np.argmax(Tx >= 70)                         # primer instante con T >= 70 °C
        # interpolación lineal entre los dos pasos que encierran los 70 °C (Unidad 4)
        t70 = t[i - 1] + (70 - Tx[i - 1]) * (t[i] - t[i - 1]) / (Tx[i] - Tx[i - 1])
        print(f"dx = {dx:4.2f}  dt = {dt:4.2f}  lambda = {lam:5.3f}  "
              f"T(L, 60 s) = {Tx[int(round(60 / dt))]:6.2f}  t(70 °C) = {t70:6.1f} s")
    print(f"Analítica: T(L, 60 s) = {extremo_analitico(60):6.2f}")
    # tiempo exacto con bisección (Unidad 2)
    a, b = 0.0, 300.0
    for _ in range(50):
        c = (a + b) / 2
        a, b = (c, b) if extremo_analitico(c) < 70 else (a, c)
    print(f"Analítica: t(70 °C) = {c:6.1f} s")
