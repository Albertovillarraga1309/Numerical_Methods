"""Unidad 7 · EDP · Ecuación de calor en una barra: métodos explícito, implícito y Crank-Nicolson.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplos 30.1 a 30.4 (barra de aluminio de 10 cm).
    dT/dt = k d2T/dx2,  T(x, 0) = T0(x),  T(0, t) = Ta,  T(L, t) = Tb
"""
import numpy as np


def thomas(e, f, g, r):
    """Sistema tridiagonal (Unidad 3): e sub-, f diagonal, g superdiagonal, r derecho."""
    e, f, r = (np.asarray(v, dtype=float).copy() for v in (e, f, r))
    n = len(f)
    for k in range(1, n):
        e[k] = e[k] / f[k - 1]
        f[k] = f[k] - e[k] * g[k - 1]
        r[k] = r[k] - e[k] * r[k - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k] * x[k + 1]) / f[k]
    return x


def explicito(T, lam, Ta, Tb):
    """Un paso del método explícito (ec. 30.5). T: nodos interiores en t(l)."""
    Tc = np.concatenate(([Ta], T, [Tb]))          # agrega los extremos
    return T + lam * (Tc[2:] - 2 * T + Tc[:-2])


def implicito(T, lam, Ta, Tb):
    """Un paso del método implícito simple (ecs. 30.8, 30.10 y 30.11)."""
    m = len(T)
    e = np.full(m, -lam)                          # subdiagonal
    f = np.full(m, 1 + 2 * lam)                   # diagonal
    g = np.full(m, -lam)                          # superdiagonal
    r = T.copy()
    r[0] += lam * Ta                              # extremos conocidos en t(l+1)
    r[-1] += lam * Tb
    return thomas(e, f, g, r)


def crank_nicolson(T, lam, Ta, Tb):
    """Un paso de Crank-Nicolson (ecs. 30.14 a 30.16), extremos constantes."""
    m = len(T)
    e = np.full(m, -lam)
    f = np.full(m, 2 * (1 + lam))
    g = np.full(m, -lam)
    Tc = np.concatenate(([Ta], T, [Tb]))
    r = lam * Tc[:-2] + 2 * (1 - lam) * T + lam * Tc[2:]   # valores en t(l)
    r[0] += lam * Ta                              # extremo en t(l+1)
    r[-1] += lam * Tb
    return thomas(e, f, g, r)


def resolver(metodo, T0, lam, Ta, Tb, pasos):
    """Aplica 'metodo' durante 'pasos' pasos y devuelve los nodos interiores."""
    T = np.asarray(T0, dtype=float)
    for _ in range(pasos):
        T = metodo(T, lam, Ta, Tb)
    return T


def analitica(x, t, k, L, Ta, Tb, terminos=200):
    """Solución exacta con T(x,0) = 0 (ec. 30.17 corregida: n desde 1 y sen(n pi x / L)),
    sumando por superposición el efecto de cada extremo."""
    n = np.arange(1, terminos + 1)
    def escalon(xx):                              # extremo derecho a 1, izquierdo a 0
        return xx / L + np.sum(2 / (n * np.pi) * (-1) ** n * np.sin(n * np.pi * xx / L)
                               * np.exp(-n**2 * np.pi**2 * k * t / L**2))
    return Tb * escalon(x) + Ta * escalon(L - x)  # izquierdo = derecho reflejado


if __name__ == "__main__":
    k = 0.835                     # cm^2/s: 0.49/(2.7*0.2174) = 0.8348, redondeado como el libro
    L, dx, dt = 10.0, 2.0, 0.1
    lam = k * dt / dx**2
    print(f"k = {k:.4f} cm^2/s, lambda = {lam:.6f}")
    T0 = np.zeros(4)                              # nodos interiores x = 2, 4, 6, 8 cm
    for nombre, metodo in [("Explícito", explicito), ("Implícito", implicito),
                           ("Crank-Nicolson", crank_nicolson)]:
        print(nombre)
        for pasos in (1, 2):
            T = resolver(metodo, T0, lam, 100, 50, pasos)
            print(f"  t = {pasos * dt:.1f} s:", np.round(T, 4))
