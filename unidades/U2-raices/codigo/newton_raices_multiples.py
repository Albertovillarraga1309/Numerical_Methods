"""Unidad 2 · Raíces de ecuaciones · Raíces múltiples.

Compara Newton-Raphson estándar con la forma modificada
    x_{i+1} = x_i - f f' / (f'^2 - f f'')
(Chapra y Canale, ec. 6.16) para f(x) = (x - 3)(x - 1)^2, que tiene
una raíz doble en x = 1.
"""


def f(x):
    return x**3 - 5 * x**2 + 7 * x - 3


def df(x):
    return 3 * x**2 - 10 * x + 7


def d2f(x):
    return 6 * x - 10


def newton(x):
    return x - f(x) / df(x)


def newton_modificado(x):
    denominador = df(x)**2 - f(x) * d2f(x)
    if denominador == 0:          # ya se llegó a la raíz (f = f' = 0)
        return x
    return x - f(x) * df(x) / denominador


if __name__ == "__main__":
    x_est, x_mod = 0.0, 0.0
    print(" i   Newton estandar   et (%)      Newton modificado   et (%)")
    for i in range(7):
        print(f"{i:2d}   {x_est:.7f}      {abs(1 - x_est) * 100:9.3g}   "
              f"{x_mod:.7f}           {abs(1 - x_mod) * 100:9.3g}")
        x_est, x_mod = newton(x_est), newton_modificado(x_mod)
