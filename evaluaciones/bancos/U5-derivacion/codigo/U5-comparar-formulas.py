# Comparación de diferencias finitas de segundo orden (Chapra, problema 23.19)
# f(x) = e^(-2x) - x en x = 2, con dx desde 0.5 hasta 0.01
import numpy as np

f = lambda x: np.exp(-2 * x) - x
x0 = 2.0
exacta = -2 * np.exp(-2 * x0) - 1
print(f"Derivada exacta: {exacta:.8f}")
print("   dx      centrada     adelante      atrás")
dxs = np.arange(0.5, 0.0099, -0.01)
cen, ade, atr = [], [], []
for dx in dxs:
    cen.append((f(x0 + dx) - f(x0 - dx)) / (2 * dx))
    ade.append((-f(x0 + 2 * dx) + 4 * f(x0 + dx) - 3 * f(x0)) / (2 * dx))
    atr.append((3 * f(x0) - 4 * f(x0 - dx) + f(x0 - 2 * dx)) / (2 * dx))
for k in list(range(0, len(dxs) - 1, 7)) + [len(dxs) - 1]:
    print(f"{dxs[k]:5.2f}  {cen[k]:11.8f}  {ade[k]:11.8f}  {atr[k]:11.8f}")
# Gráfica:
# import matplotlib.pyplot as plt
# plt.plot(dxs, cen, dxs, ade, dxs, atr); plt.axhline(exacta); plt.show()
