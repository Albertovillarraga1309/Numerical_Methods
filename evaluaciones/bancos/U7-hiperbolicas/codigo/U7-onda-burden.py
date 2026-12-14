# Método explícito para la ecuación de onda (Burden, algoritmo 12.4)
#   u_tt - alpha^2 u_xx = 0, 0 < x < l;  u(0,t) = u(l,t) = 0
#   u(x,0) = f(x),  u_t(x,0) = g(x)
import numpy as np


def onda(f, g, alpha, l, T, m, N):
    h = l / m
    k = T / N
    lam = alpha * k / h
    if lam > 1:
        print(f"Advertencia: lambda = {lam:.4f} > 1, el método es inestable")
    x = np.linspace(0, l, m + 1)
    w = np.zeros((N + 1, m + 1))           # w[j, i] aproxima u(x_i, t_j)
    w[0, 1:-1] = f(x[1:-1])
    # primer paso, ecuación (12.25)
    w[1, 1:-1] = ((1 - lam**2) * f(x[1:-1])
                  + lam**2 / 2 * (f(x[2:]) + f(x[:-2])) + k * g(x[1:-1]))
    for j in range(1, N):                 # ecuación (12.19)
        w[j + 1, 1:-1] = (2 * (1 - lam**2) * w[j, 1:-1]
                          + lam**2 * (w[j, 2:] + w[j, :-2]) - w[j - 1, 1:-1])
    return x, w, lam


pi = np.pi
cero = lambda x: 0 * x
casos = [
    ("Ejemplo 1", lambda x: np.sin(pi * x), cero, 2, 1, 1, 10, 20,
     lambda x, t: np.sin(pi * x) * np.cos(2 * pi * t)),
    ("Ejercicio 1", lambda x: np.sin(pi * x), cero, 1, 1, 1, 4, 4,
     lambda x, t: np.cos(pi * t) * np.sin(pi * x)),
    ("Ejercicio 2", cero, lambda x: np.sin(4 * pi * x), 1 / (4 * pi), 0.5, 0.5,
     4, 4, lambda x, t: np.sin(t) * np.sin(4 * pi * x)),
]
for nombre, f, g, alpha, l, T, m, N, u in casos:
    x, w, lam = onda(f, g, alpha, l, T, m, N)
    err = np.abs(w[-1] - u(x, T)).max()
    print(f"{nombre}: lambda = {lam:.4f}, t = {T}, error máximo = {err:.2e}")
    print("   w =", np.round(w[-1], 7))
