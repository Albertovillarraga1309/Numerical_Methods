import numpy as np
import matplotlib.pyplot as plt

## Función y derivadas exactas
def f(x):
    return x**3 - 2*x + 4

def fp_exacta(x):
    return 3*x**2 - 2

def fpp_exacta(x):
    return 6*x

h = 0.25
x = np.arange(-2, 2 + h, h)

## Primera derivada
x_fwd_1 = x[:-1]
fp_fwd = (f(x_fwd_1 + h) - f(x_fwd_1)) / h

x_bwd_1 = x[1:]
fp_bwd = (f(x_bwd_1) - f(x_bwd_1 - h)) / h

x_ctr_1 = x[1:-1]
fp_ctr = (f(x_ctr_1 + h) - f(x_ctr_1 - h)) / (2*h)

## Segunda derivada
x_fwd_2 = x[:-2]
fpp_fwd = (f(x_fwd_2 + 2*h) - 2*f(x_fwd_2 + h) + f(x_fwd_2)) / h**2

x_bwd_2 = x[2:]
fpp_bwd = (f(x_bwd_2) - 2*f(x_bwd_2 - h) + f(x_bwd_2 - 2*h)) / h**2

x_ctr_2 = x[1:-1]
fpp_ctr = (f(x_ctr_2 + h) - 2*f(x_ctr_2) + f(x_ctr_2 - h)) / h**2

## Gráfica primera derivada
plt.figure(figsize=(8,5))
plt.plot(x, fp_exacta(x), label='Exacta')
plt.plot(x_fwd_1, fp_fwd, 'o-', label='Adelante')
plt.plot(x_bwd_1, fp_bwd, 's-', label='Atrás')
plt.plot(x_ctr_1, fp_ctr, '^-', label='Centrada')
plt.xlabel('x')
plt.ylabel("f'(x)")
plt.title('Primera derivada')
plt.grid(True)
plt.legend()
plt.show()

## Gráfica segunda derivada
plt.figure(figsize=(8,5))
plt.plot(x, fpp_exacta(x), label='Exacta')
plt.plot(x_fwd_2, fpp_fwd, 'o-', label='Adelante')
plt.plot(x_bwd_2, fpp_bwd, 's-', label='Atrás')
plt.plot(x_ctr_2, fpp_ctr, '^-', label='Centrada')
plt.xlabel('x')
plt.ylabel("f''(x)")
plt.title('Segunda derivada')
plt.grid(True)
plt.legend()
plt.show()
