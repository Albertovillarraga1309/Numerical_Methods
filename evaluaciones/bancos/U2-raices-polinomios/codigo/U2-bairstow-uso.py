# Uso de bairstow (programa anterior) en tres polinomios, es = 0.01 %
# bairstow: misma funcion del programa anterior
import cmath

def bairstow(a, r, s, es=1.0, imax=100):
    """a = [a0, a1, ..., an] (coeficientes de menor a mayor grado),
    r, s iniciales, es (%). Devuelve la lista de raices."""
    a = list(a)
    raices = []
    while len(a) - 1 >= 3:                 # grado n >= 3
        n = len(a) - 1
        for it in range(1, imax + 1):
            b = [0.0] * (n + 1)
            c = [0.0] * (n + 1)
            b[n] = a[n]
            b[n-1] = a[n-1] + r * b[n]
            c[n] = b[n]
            c[n-1] = b[n-1] + r * c[n]
            for i in range(n - 2, -1, -1):
                b[i] = a[i] + r * b[i+1] + s * b[i+2]
                c[i] = b[i] + r * c[i+1] + s * c[i+2]
            # c2 dr + c3 ds = -b1 ;  c1 dr + c2 ds = -b0
            det = c[2] * c[2] - c[3] * c[1]
            dr = (-b[1] * c[2] + b[0] * c[3]) / det
            ds = (-b[0] * c[2] + b[1] * c[1]) / det
            r, s = r + dr, s + ds
            ear, eas = abs(dr / r) * 100, abs(ds / s) * 100
            if ear < es and eas < es:
                break
        print(f"grado {n}: r = {r:.4f}, s = {s:.4f}, {it} iteraciones")
        raices += [(r + cmath.sqrt(r*r + 4*s)) / 2,
                   (r - cmath.sqrt(r*r + 4*s)) / 2]
        a = b[2:]                          # polinomio cociente
    if len(a) - 1 == 2:                    # queda una cuadratica
        r, s = -a[1] / a[2], -a[0] / a[2]
        raices += [(r + cmath.sqrt(r*r + 4*s)) / 2,
                   (r - cmath.sqrt(r*r + 4*s)) / 2]
    elif len(a) - 1 == 1:                  # queda un factor lineal
        raices.append(-a[0] / a[1])
    return raices


polinomios = {   # coeficientes de menor a mayor grado
    "a": [-2, 6.2, -4, 0.7],
    "b": [9.34, -21.97, 16.3, -3.704],
    "c": [5, -2, 6, -2, 1],
}
for nombre, a in polinomios.items():
    print(f"--- {nombre})")
    for x in bairstow(a, -1.0, -1.0, es=0.01):
        print(f"   {x.real:.4f} {x.imag:+.4f}i")
