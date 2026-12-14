# Error de redondeo en la diferencia hacia adelante (Burden, ejercicio 27, 4.1)
# f'(x) ~ (f(x + 10^-n) - f(x)) / 10^-n  para n = 1, ..., 20
import numpy as np

f, x = np.exp, 1.0
exacta = np.exp(1.0)
print(" n      h         aprox.            error")
for n in range(1, 21):
    h = 10.0 ** (-n)
    aprox = (f(x + h) - f(x)) / h
    print(f"{n:2d}  {h:8.0e}  {aprox:16.12f}  {abs(aprox - exacta):10.2e}")
