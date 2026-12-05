# Unidad U1 · Guía, capítulo 4: orden de convergencia observado
# p = log(E(h) / E(h/2)) / log(2): debe acercarse a 1 (adelante) y a 2 (centrada).
import math


def f(x):
    return -0.1 * x**4 - 0.15 * x**3 - 0.5 * x**2 - 0.25 * x + 1.25


def df(x):
    return -0.4 * x**3 - 0.45 * x**2 - x - 0.25


x0 = 0.5
hs = [0.5, 0.25, 0.125, 0.0625]
prev = None
print("   h       E_adelante    p      E_centrada    p")
for h in hs:
    ea = abs((f(x0 + h) - f(x0)) / h - df(x0))
    ec = abs((f(x0 + h) - f(x0 - h)) / (2 * h) - df(x0))
    if prev is None:
        print(f"{h:7.4f}   {ea:10.6f}    --     {ec:10.6f}    --")
    else:
        pa = math.log(prev[0] / ea, 2)
        pc = math.log(prev[1] / ec, 2)
        print(f"{h:7.4f}   {ea:10.6f}   {pa:4.2f}   {ec:10.6f}   {pc:4.2f}")
    prev = (ea, ec)
