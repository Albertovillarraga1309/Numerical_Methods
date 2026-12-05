#!/usr/bin/env bash
# Compila el curso para una o ambas universidades sin editar config.tex
#   ./compilar.sh                 -> USTA y UNILLANOS, unidades de config.tex
#   ./compilar.sh UNILLANOS 1,2,3 -> solo Unillanos, unidades 1 a 3
set -e
UNIS=${1:-"USTA UNILLANOS"}
UNID=${2:-}
mkdir -p pdf
for U in $UNIS; do
  PRE="\\def\\universidad{$U}"
  [ -n "$UNID" ] && PRE="$PRE\\def\\unidades{$UNID}"
  latexmk -g -xelatex -interaction=nonstopmode -halt-on-error \
          -jobname="curso-$U" -outdir=build \
          -usepretex="$PRE" curso.tex
  cp "build/curso-$U.pdf" pdf/
done
echo "PDF listos en ./pdf"
