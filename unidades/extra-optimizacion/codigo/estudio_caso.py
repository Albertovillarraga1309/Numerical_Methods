# Unidad extra-optimizacion · Estructura del estudio de caso
# NOTA: es un esquema de la diapositiva; faltan masa_total, n_max, tiempo_impacto, etc. No se ejecuta solo.
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

mejor = None

for n in range(1, n_max + 1):
    m = masa_total / n

    def restriccion(r):
        A = 2 * math.pi * r**2
        c = kc * A
        t = tiempo_impacto(m, c, z0)  # raiz de s(t)-z0
        return velocidad(t, m, c) - vc

    r = radio_minimo_factible(restriccion, r_min, r_max)
    A = 2 * math.pi * r**2
    costo = n * (c0 + c1*(2*r) + c2*A**2)

    candidato = (costo, r, n)
    if mejor is None or candidato[0] < mejor[0]:
        mejor = candidato
