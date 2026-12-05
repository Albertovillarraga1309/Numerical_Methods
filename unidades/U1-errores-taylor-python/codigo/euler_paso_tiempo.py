# Unidad U1 · Guía, capítulo 1: efecto del paso de tiempo en el método de Euler
# Compara la solución exacta del paracaidista con Euler para varios pasos.
import math

G, M, C = 9.81, 68.1, 12.5           # gravedad (m/s^2), masa (kg), arrastre (kg/s)


def v_exacta(t):
    """Solución analítica con v(0) = 0."""
    return G * M / C * (1 - math.exp(-C / M * t))


def euler(dt, t_final):
    """Método de Euler explícito: devuelve listas de tiempos y velocidades."""
    n = round(t_final / dt)           # número de pasos (t_final debe ser múltiplo de dt)
    t, v = [0.0], [0.0]
    for i in range(n):
        pendiente = G - C / M * v[i]  # dv/dt evaluada en el punto actual
        v.append(v[i] + pendiente * dt)
        t.append((i + 1) * dt)
    return t, v


if __name__ == "__main__":
    print(" dt (s)   v_Euler(12)   v_exacta(12)   error rel. (%)")
    for dt in (2.0, 1.0, 0.5, 0.25):
        t, v = euler(dt, 12.0)
        ve = v_exacta(12.0)
        et = abs((ve - v[-1]) / ve) * 100
        print(f"{dt:6.2f}   {v[-1]:11.4f}   {ve:12.4f}   {et:12.4f}")
