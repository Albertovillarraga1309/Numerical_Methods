#!/usr/bin/env bash
# Construye la carpeta ./sitio/ que se publica en GitHub Pages (enlaces fijos para Moodle).
#   ./compilar-sitio.sh                      -> USTA, UNILLANOS y guías del proyecto integrador
#   ./compilar-sitio.sh UNILLANOS            -> solo Unillanos
#   ./compilar-sitio.sh proyecto             -> solo las guías del proyecto integrador
#   ./compilar-sitio.sh talleres-USTA        -> solo los enunciados de los talleres de la USTA
#
# Estructura que se obtiene (siempre los mismos nombres, para que el enlace de Moodle no cambie):
#   sitio/unidad1/diapositivas-USTA.pdf      (diapositivas de una sola unidad)
#   sitio/unidad1/guia-USTA.pdf              (guía paso a paso de la unidad)
#   sitio/unidad1/introduccion-python-USTA.pdf  (material adicional, con su nombre)
#   sitio/unidad-extra/diapositivas-USTA.pdf (optimización)
#   sitio/curso-completo-USTA.pdf            (unidades 1 a 7 en un solo PDF)
#   sitio/proyecto-integrador/guia-proyecto-sistemas.pdf
#   sitio/unidad2/taller-metodos-cerrados-USTA.pdf  (enunciado del taller: versión única del semestre,
#                                            igual para los tres programas; solo cambia la institución)
#
# De evaluaciones/ solo se publican los ENUNCIADOS de los talleres, con la semilla del semestre
# (\Semestre en evaluaciones/actividad.tex). Los solucionarios, preparciales y parciales NO se publican.
set -e
PARTES=${1:-"USTA UNILLANOS proyecto talleres-USTA talleres-UNILLANOS"}
SITIO=$(pwd)/sitio

carpeta() {            # número de unidad -> carpeta del sitio
  case "$1" in X) echo "unidad-extra" ;; *) echo "unidad$1" ;; esac
}

for P in $PARTES; do
  if [ "$P" = "proyecto" ]; then
    bash compilar-proyecto.sh
    mkdir -p "$SITIO/proyecto-integrador"
    cp pdf/proyecto-integrador/*.pdf "$SITIO/proyecto-integrador/"
    continue
  fi

  if [[ "$P" == talleres-* ]]; then
    U=${P#talleres-}
    TMP=$(mktemp -d)
    for F in evaluaciones/actividades/taller-U*.tex; do
      NOMBRE=$(basename "$F" .tex)                       # taller-U2-metodos-cerrados
      N=$(echo "$NOMBRE" | sed -E 's/^taller-U([0-9]+)-.*/\1/')
      TEMA=$(echo "$NOMBRE" | sed -E 's/^taller-U[0-9]+-//')
      # Grupo 0 = versión única del semestre, igual para Sistemas, Mecatrónica y Electrónica
      (cd evaluaciones && python3 generar.py "actividades/$NOMBRE.tex" --universidad "$U" \
          --grupos 0 --sin-solucionario --salida "$TMP")
      mkdir -p "$SITIO/$(carpeta $N)"
      cp "$TMP/$NOMBRE-$U-G00-enunciado.pdf" "$SITIO/$(carpeta $N)/taller-$TEMA-$U.pdf"
    done
    rm -rf "$TMP"
    continue
  fi

  U=$P   # USTA | UNILLANOS
  # 1) Diapositivas: un PDF por unidad
  for N in 1 2 3 4 5 6 7 X; do
    bash compilar.sh "$U" "$N"
    mkdir -p "$SITIO/$(carpeta $N)"
    cp "pdf/curso-$U.pdf" "$SITIO/$(carpeta $N)/diapositivas-$U.pdf"
  done
  # 2) Curso completo (unidades 1 a 7)
  bash compilar.sh "$U" "1,2,3,4,5,6,7"
  cp "pdf/curso-$U.pdf" "$SITIO/curso-completo-$U.pdf"

  # 3) Guías y material adicional de cada unidad
  bash compilar-material.sh "$U"
  for F in unidades/U*/material/*.tex; do
    NOMBRE=$(basename "$F" .tex)
    PDF="pdf/material/$U/$NOMBRE-$U.pdf"
    [ -f "$PDF" ] || continue                 # estilo-material.tex y otros que no se compilan
    N=$(echo "$F" | sed -E 's|unidades/U([0-9]+)-.*|\1|')
    case "$NOMBRE" in guia-U*) DESTINO="guia-$U.pdf" ;; *) DESTINO="$NOMBRE-$U.pdf" ;; esac
    cp "$PDF" "$SITIO/$(carpeta $N)/$DESTINO"
  done
done
echo "Sitio listo en $SITIO"
