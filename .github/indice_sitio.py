"""Genera sitio/index.html: lista de todos los PDF publicados con su enlace fijo.

Uso: python3 .github/indice_sitio.py sitio
La página sirve para copiar los enlaces que se pegan en Moodle (recurso URL).
"""
import html
import sys
from datetime import datetime, timezone
from pathlib import Path

TITULOS = {
    "unidad1": "Unidad 1 · Errores, serie de Taylor y Python",
    "unidad2": "Unidad 2 · Raíces de ecuaciones",
    "unidad3": "Unidad 3 · Sistemas de ecuaciones lineales",
    "unidad4": "Unidad 4 · Ajuste de curvas e interpolación",
    "unidad5": "Unidad 5 · Derivación e integración numérica",
    "unidad6": "Unidad 6 · Ecuaciones diferenciales ordinarias",
    "unidad7": "Unidad 7 · Ecuaciones diferenciales parciales",
    "unidad-extra": "Unidad extra · Optimización",
    "proyecto-integrador": "Proyecto integrador · Guías por programa",
    ".": "Curso completo",
}


def main(raiz: Path) -> None:
    grupos: dict[str, list[Path]] = {}
    for pdf in sorted(raiz.rglob("*.pdf")):
        rel = pdf.relative_to(raiz)
        grupos.setdefault(str(rel.parent), []).append(rel)

    orden = [k for k in TITULOS if k in grupos] + sorted(k for k in grupos if k not in TITULOS)
    secciones = []
    for clave in orden:
        filas = "\n".join(
            f'<li><a href="{html.escape(str(r))}">{html.escape(r.name)}</a></li>' for r in grupos[clave]
        )
        secciones.append(f"<h2>{html.escape(TITULOS.get(clave, clave))}</h2>\n<ul>\n{filas}\n</ul>")

    fecha = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pagina = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Métodos Numéricos · Material en PDF</title>
<style>
 body{{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;line-height:1.5}}
 h2{{margin-top:1.8rem;font-size:1.1rem}} ul{{padding-left:1.2rem}} small{{color:#666}}
</style></head><body>
<h1>Métodos Numéricos · Material en PDF</h1>
<p>Diapositivas, guías, material adicional y enunciados de talleres para la Universidad Santo Tomás (USTA) y la
Universidad de los Llanos (UNILLANOS). Cada enlace siempre lleva a la versión más reciente.</p>
{chr(10).join(secciones)}
<p><small>Actualizado: {fecha}</small></p>
</body></html>
"""
    (raiz / "index.html").write_text(pagina, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "sitio"))
