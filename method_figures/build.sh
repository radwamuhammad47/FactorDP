#!/bin/bash
# Compile every TikZ figure to PDF (vector, for the paper) and PNG (preview). CPU only.
cd "$(dirname "$0")/tikz"
mkdir -p ../pdf ../png
for f in ${@:-fig[0-9]*.tex}; do   # fig1..fig4 (not the shared figstyle.tex)
  b=${f%.tex}
  pdflatex -interaction=nonstopmode -halt-on-error $f > /dev/null || { echo "FAILED $f"; grep -A3 "^!" $b.log | head; continue; }
  cp $b.pdf ../pdf/; pdftoppm -png -r 220 -singlefile $b.pdf ../png/$b
  echo "ok $b"
done
rm -f *.aux *.log
