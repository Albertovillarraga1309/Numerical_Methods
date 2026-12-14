# Trazador cúbico de la función de gibas (humps) (Chapra, problema 18.27)
import numpy as np
from scipy.interpolate import CubicSpline


def gibas(x):
    return 1 / ((x - 0.3)**2 + 0.01) + 1 / ((x - 0.9)**2 + 0.04) - 6


x = np.linspace(0, 1, 11)                      # datos a intervalos de 0.1
s_nat = CubicSpline(x, gibas(x), bc_type="natural")
s_nak = CubicSpline(x, gibas(x))               # not-a-knot (defecto de SciPy)
xx = np.linspace(0, 1, 1001)
for nombre, s in [("natural", s_nat), ("not-a-knot", s_nak)]:
    err = np.abs(s(xx) - gibas(xx))
    k = err.argmax()
    print(f"{nombre:11s}: error máx. = {err[k]:.3f} en x = {xx[k]:.3f}")
k = gibas(xx).argmax()
print(f"Máximo de la función: {gibas(xx)[k]:.3f} en x = {xx[k]:.3f}")
print(f"Máximo del trazador natural: {s_nat(xx).max():.3f}")
# Con paso 0.05 el error baja
x2 = np.linspace(0, 1, 21)
s2 = CubicSpline(x2, gibas(x2), bc_type="natural")
print(f"Paso 0.05: error máximo = {np.max(np.abs(s2(xx) - gibas(xx))):.3f}")
# Gráfica: plt.plot(xx, gibas(xx), xx, s_nat(xx), x, gibas(x), 'o')
