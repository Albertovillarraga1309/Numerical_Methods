#!/usr/bin/env bash
# Compila las guías y el material adicional (carpetas material/ de las unidades)
#   ./compilar-material.sh                 -> USTA y UNILLANOS, todos los .tex de material/
#   ./compilar-material.sh UNILLANOS guia  -> solo Unillanos, solo archivos cuyo nombre contiene "guia"
# Los PDF quedan en ./pdf/material/<universidad>/
set -e
UNIS=${1:-"USTA UNILLANOS"}
FILTRO=${2:-}
for U in $UNIS; do
  mkdir -p "pdf/material/$U"
  for F in unidades/*/material/*.tex; do
    [[ "$F" == */estilo-material.tex ]] && continue
    grep -q "input{.*estilo-material}" "$F" || continue   # solo documentos con el estilo común
    [ -n "$FILTRO" ] && [[ "$F" != *"$FILTRO"* ]] && continue
    N=$(basename "$F" .tex)
    latexmk -g -xelatex -interaction=nonstopmode -halt-on-error \
            -jobname="$N-$U" -outdir=build/material \
            -usepretex="\\def\\universidad{$U}" "$F"
    cp "build/material/$N-$U.pdf" "pdf/material/$U/"
  done
done
echo "PDF listos en ./pdf/material"
