# Convergencia del método explícito para la ecuación de onda
# (Sauer, sección 8.2, problemas de computadora 3 y 4)
import numpy as np


def onda(c, f, g, izq, der, h, k, T=1.0):
    m = round(1 / h); N = round(T / k); s = c * k / h
    x = np.linspace(0, 1, m + 1); t = k * np.arange(N + 1)
    w = np.zeros((N + 1, m + 1))
    w[0] = f(x); w[:, 0] = izq(t); w[:, -1] = der(t)
    w[1, 1:-1] = ((1 - s**2) * w[0, 1:-1] + k * g(x[1:-1])
                  + s**2 / 2 * (w[0, :-2] + w[0, 2:]))
    for j in range(1, N):
        w[j + 1, 1:-1] = ((2 - 2 * s**2) * w[j, 1:-1]
                          + s**2 * (w[j, :-2] + w[j, 2:]) - w[j - 1, 1:-1])
    return w


pi = np.pi
# Ejercicio 2 de Sauer (c = 2): u_tt = 4 u_xx
prob = {
    "(a)": (lambda x: 0 * x, lambda x: 2 * pi * np.sin(pi * x),
            lambda t: 0 * t, lambda t: 0 * t,
            lambda x, t: np.sin(pi * x) * np.sin(2 * pi * t)),
    "(b)": (lambda x: x**5, lambda x: 10 * x**4,
            lambda t: 32 * t**5, lambda t: (1 + 2 * t)**5,
            lambda x, t: (x + 2 * t)**5),
    "(c)": (np.sinh, lambda x: 0 * x, lambda t: 0 * t,
            lambda t: 0.5 * (np.e - 1 / np.e) * np.cosh(2 * t),
            lambda x, t: np.sinh(x) * np.cosh(2 * t)),
}
c = 2
for nombre, (f, g, izq, der, u) in prob.items():
    print(f"Ejercicio 2{nombre}: aproximación y error en (1/4, 3/4)")
    print("   h       k        w(1/4,3/4)        error     cociente")
    anterior = None
    for p in range(4, 9):
        for kfac in (1.0, 0.5):                 # CFL = 1 y CFL = 0.5
            h = 2.0**-p; k = kfac * h / c
            w = onda(c, f, g, izq, der, h, k)
            i = round(0.25 / h); j = round(0.75 / k)
            e = abs(w[j, i] - u(0.25, 0.75))
            if kfac == 0.5:
                coc = f"{anterior / e:8.2f}" if anterior else ""
                anterior = e
                print(f" 2^-{p}  h/(2c)  {w[j, i]:16.10f}  {e:10.2e} {coc}")
