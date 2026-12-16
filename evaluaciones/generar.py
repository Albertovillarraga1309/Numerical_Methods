#!/usr/bin/env python3
"""Genera los PDF de una actividad para varios grupos: enunciado y solucionario.

Ejemplos (desde la carpeta banco-ejercicios):
    python3 generar.py actividades/taller-U2-metodos-cerrados.tex --universidad USTA --grupos 6
    python3 generar.py actividades/taller-U1-errores-taylor.tex --universidad UNILLANOS --grupos 1-4

Cada grupo recibe un sorteo distinto (semilla de la actividad + 1000 x grupo).
El solucionario de un grupo tiene exactamente los mismos ejercicios que su enunciado.
Requiere pdflatex (TeX Live o MiKTeX) con la clase exam.
"""
import argparse
import pathlib
import shutil
import subprocess
import sys

RAIZ = pathlib.Path(__file__).resolve().parent


def rango_grupos(texto: str) -> list[int]:
    """'6' -> 1..6 ; '2-5' -> 2..5 ; '1,3,7' -> 1,3,7 ; '0' -> versión única [0]."""
    if texto.strip() == "0":
        return [0]
    if "," in texto:
        return [int(x) for x in texto.split(",")]
    if "-" in texto:
        a, b = texto.split("-")
        return list(range(int(a), int(b) + 1))
    return list(range(1, int(texto) + 1))


def compilar(actividad: str, universidad: str, grupo: int, solucionario: int, salida: pathlib.Path,
             semestre: str | None = None) -> pathlib.Path:
    nombre = pathlib.Path(actividad).stem
    tipo = "solucionario" if solucionario else "enunciado"
    job = f"{nombre}-{universidad}-G{grupo:02d}-{tipo}"
    entrada = (
        (rf"\def\Semestre{{{semestre}}}" if semestre else "")
        + rf"\def\Universidad{{{universidad}}}"
        rf"\def\ArchivoActividad{{{actividad.removesuffix('.tex')}}}"
        rf"\def\Grupo{{{grupo}}}\def\Solucionario{{{solucionario}}}"
        r"\input{actividad.tex}"
    )
    orden = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={salida}", f"-jobname={job}", entrada]
    for _ in range(2):  # dos pasadas: número de páginas y tabla de puntos
        r = subprocess.run(orden, cwd=RAIZ, capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            print(f"ERROR al compilar {job}. Revise {salida / (job + '.log')}", file=sys.stderr)
            (salida / f"{job}.pdf").unlink(missing_ok=True)
            return salida / f"{job}.pdf"
    return salida / f"{job}.pdf"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("actividad", help="archivo de la actividad, por ejemplo actividades/taller-U1-errores-taylor.tex")
    p.add_argument("--universidad", choices=["USTA", "UNILLANOS"], default="USTA")
    p.add_argument("--grupos", default="0", help="'0' = versión única del semestre (por defecto); '6' (1 a 6), '2-5' o '1,3,7'")
    p.add_argument("--salida", default="salida", help="carpeta de los PDF")
    p.add_argument("--sin-solucionario", action="store_true")
    p.add_argument("--semestre", help="año y período, p. ej. 20271 (por defecto, el de actividad.tex)")
    a = p.parse_args()

    if shutil.which("pdflatex") is None:
        sys.exit("No se encontró pdflatex. Instale TeX Live o MiKTeX, o use Overleaf.")
    salida = (RAIZ / a.salida).resolve()
    salida.mkdir(parents=True, exist_ok=True)
    actividad = pathlib.Path(a.actividad).as_posix()

    fallos = 0
    for g in rango_grupos(a.grupos):
        versiones = [0] if a.sin_solucionario else [0, 1]
        for s in versiones:
            pdf = compilar(actividad, a.universidad, g, s, salida, a.semestre)
            ok = pdf.exists()
            fallos += not ok
            print(("OK   " if ok else "FALLO"), pdf.name)
    if fallos:
        sys.exit(f"{fallos} archivo(s) con error; se conservan los .log en {salida}")
    for ext in ("aux", "log", "out"):
        for f in salida.glob(f"*.{ext}"):
            f.unlink()


if __name__ == "__main__":
    main()
