# Factorizacion de una funcion de transferencia G(s) = C(s)/N(s)
import numpy as np

num = [1, 9, 26, 24]              # s^3 + 9s^2 + 26s + 24
den = [1, 5, 77, 153, 90]         # s^4 + 5s^3 + 77s^2 + 153s + 90
ceros, polos = np.roots(num), np.roots(den)
print("raices del numerador:", np.round(ceros, 4))
print("raices del denominador:", np.round(polos, 4))
# a_i = -cero, b_i = -polo, porque (s + a) = 0 en s = -a
print("a_i:", np.round(-ceros, 4))
print("b_i:", np.round(-polos, 4))
# comprobacion: reconstruir los polinomios
print(np.round(np.poly(ceros).real, 4))
print(np.round(np.poly(polos).real, 4))
