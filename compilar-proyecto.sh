#!/usr/bin/env bash
# Compila la guía del proyecto integrador (proyecto-integrador/guia-proyecto.tex)
#   ./compilar-proyecto.sh                     -> electronica, sistemas y mecatronica
#   ./compilar-proyecto.sh "sistemas mecatronica"
# La universidad (logo, color, escala de rúbricas) la fija cada programa.
# Los PDF quedan en ./pdf/proyecto-integrador/
set -e
PROGS=${1:-"electronica sistemas mecatronica"}
mkdir -p pdf/proyecto-integrador
for P in $PROGS; do
  latexmk -g -xelatex -interaction=nonstopmode -halt-on-error \
          -jobname="guia-proyecto-$P" -outdir=build/proyecto-integrador \
          -usepretex="\\def\\programa{$P}" proyecto-integrador/guia-proyecto.tex
  cp "build/proyecto-integrador/guia-proyecto-$P.pdf" pdf/proyecto-integrador/
done
echo "PDF listos en ./pdf/proyecto-integrador"
