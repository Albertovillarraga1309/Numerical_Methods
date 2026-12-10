# Raices de polinomios con numpy.roots y comprobacion con numpy.poly
import numpy as np

polinomios = {   # coeficientes de mayor a menor grado
    "a": [0.7, -4, 6.2, -2],
    "b": [-3.704, 16.3, -21.97, 9.34],
    "c": [1, -2, 6, -2, 5],
}
for nombre, c in polinomios.items():
    r = np.roots(c)
    print(f"{nombre}) raices:", np.round(r, 4))
    # poly devuelve el polinomio monico con esas raices: se escala
    print("   reconstruido:", np.round(c[0] * np.poly(r).real, 4))
