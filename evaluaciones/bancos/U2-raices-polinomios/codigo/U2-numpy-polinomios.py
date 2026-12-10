# Operaciones con polinomios en numpy (coeficientes de mayor a menor)
import numpy as np

# 1) f(x) = (x+2)(x+5)(x-6)(x-4)(x-8): coeficientes desde las raices
f = np.poly([-2, -5, 6, 4, 8])
print("coeficientes:", f)
# 2) evaluar f(1)
print("f(1) =", np.polyval(f, 1))
# 3) dividir entre (x - 4): cociente y residuo
q, r = np.polydiv(f, [1, -4])
print("cociente:", q, " residuo:", r)
# 4) raices del cociente y del polinomio original
print("raices del cociente:", np.roots(q))
print("raices de f:", np.roots(f))
# 5) volver a multiplicar el cociente por (x - 4)
print("q(x)(x-4):", np.polymul(q, [1, -4]))
