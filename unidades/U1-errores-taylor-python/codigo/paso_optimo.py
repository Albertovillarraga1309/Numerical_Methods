# Unidad U1 · Material adicional: error total en diferencias finitas
# Truncamiento (baja con h) frente a redondeo (sube cuando h es muy pequeño).
import math
import os
import matplotlib
matplotlib.use("Agg")                 # permite guardar la figura sin pantalla
import matplotlib.pyplot as plt

x = 1.0
exacta = math.exp(x)                  # derivada exacta de e^x en x = 1
hs = [10.0 ** (-k) for k in range(1, 17)]
err_ad, err_ce = [], []
for h in hs:
    adelante = (math.exp(x + h) - math.exp(x)) / h
    centrada = (math.exp(x + h) - math.exp(x - h)) / (2 * h)
    err_ad.append(abs(adelante - exacta))
    err_ce.append(abs(centrada - exacta))

print("   h        error adelante   error centrada")
for h, ea, ec in zip(hs, err_ad, err_ce):
    print(f"{h:8.0e}   {ea:14.3e}   {ec:14.3e}")
k_ad = min(range(len(hs)), key=lambda i: err_ad[i])
k_ce = min(range(len(hs)), key=lambda i: err_ce[i])
print(f"Mejor h adelante: {hs[k_ad]:.0e} (error {err_ad[k_ad]:.2e})")
print(f"Mejor h centrada: {hs[k_ce]:.0e} (error {err_ce[k_ce]:.2e})")

plt.figure(figsize=(6, 4))
plt.loglog(hs, err_ad, "o-", label="Hacia adelante, O(h)")
plt.loglog(hs, err_ce, "s-", label="Centrada, O(h²)")
plt.xlabel("Paso h")
plt.ylabel("Error absoluto")
plt.title("Derivada de $e^x$ en x = 1")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
# La figura se guarda en la carpeta img/ de la unidad
ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img", "paso-optimo.png")
plt.savefig(ruta, dpi=200)
print("Figura guardada en", os.path.normpath(ruta))
