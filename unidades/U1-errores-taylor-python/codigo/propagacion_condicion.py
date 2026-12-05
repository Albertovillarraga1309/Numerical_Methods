# Unidad U1 · Guía, capítulo 5: propagación de errores y número de condición
import math

# --- Mástil de velero: y = F L^4 / (8 E I) ---
F, L, E, I = 750.0, 9.0, 7.5e9, 0.0005
dF, dL, dE, dI = 30.0, 0.03, 5e7, 0.000005
y = F * L**4 / (8 * E * I)
terminos = [
    abs(L**4 / (8 * E * I)) * dF,              # |dy/dF| dF
    abs(4 * F * L**3 / (8 * E * I)) * dL,      # |dy/dL| dL
    abs(-F * L**4 / (8 * E**2 * I)) * dE,      # |dy/dE| dE
    abs(-F * L**4 / (8 * E * I**2)) * dI,      # |dy/dI| dI
]
dy = sum(terminos)
print(f"y = {y:.6f} m, Δy = {dy:.6f} m")
print("Aportes:", [f"{t:.6f}" for t in terminos])
y_min = (F - dF) * (L - dL) ** 4 / (8 * (E + dE) * (I + dI))
y_max = (F + dF) * (L + dL) ** 4 / (8 * (E - dE) * (I - dI))
print(f"Extremos directos: {y_min:.6f} a {y_max:.6f} m")


# --- Número de condición: |x f'(x) / f(x)| ---
def condicion(f, df, x):
    return abs(x * df(x) / f(x))


casos = [
    ("sqrt(x), x = 100", math.sqrt, lambda x: 0.5 / math.sqrt(x), 100.0),
    ("tan(x), x = 1.57", math.tan, lambda x: 1 / math.cos(x) ** 2, 1.57),
    ("e^x, x = 10", math.exp, math.exp, 10.0),
]
for nombre, f, df, x in casos:
    print(f"Condición de {nombre:18s}: {condicion(f, df, x):10.2f}")
