# Sistema u^2 - 2v^2 = a^2, u + v = 2, a^2 - 2a - u = 0
# Se reduce a un polinomio en a: u = a^2 - 2a, v = 2 - u
import numpy as np

u_a = np.array([1, -2, 0])                 # u(a) = a^2 - 2a
v_a = np.polysub([2], u_a)                 # v(a) = 2 - u(a)
# P(a) = u^2 - 2 v^2 - a^2
P = np.polysub(np.polysub(np.polymul(u_a, u_a),
                          2 * np.polymul(v_a, v_a)), [1, 0, 0])
print("P(a) =", P)
for a in np.roots(P):
    if abs(a.imag) < 1e-10:                # solo soluciones reales
        a = a.real
        u = np.polyval(u_a, a)
        v = 2 - u
        print(f"a = {a:.6f}, u = {u:.6f}, v = {v:.6f}, "
              f"residuo = {u**2 - 2*v**2 - a**2:.1e}")
