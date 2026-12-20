#!/usr/bin/env bash
# Build the revised manuscript and its supporting text.
#
#   ./build.sh          builds S1_Text.pdf and manuscript_with_figures.pdf
#   ./build.sh clean    removes the LaTeX by-products
#
# manuscript.tex follows the journal's template, in which the figures are separate files
# (figures/Fig1.tif to Fig3.tif) and the text holds only their captions; compiled on its own
# it gives a PDF without figures. manuscript_with_figures.pdf is the same text with each
# figure placed above its caption, for reading.
#
# Needs latexmk with pdflatex and bibtex, pdfinfo, and uv (for the Pillow call that converts
# the figures).
set -euo pipefail
cd "$(dirname "$0")"

LATEXMK=(latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error)

if [[ "${1:-}" == "clean" ]]; then
    for f in manuscript manuscript_with_figures S1_Text; do
        latexmk -c -quiet "$f.tex" >/dev/null 2>&1 || true
        rm -f "$f.bbl"
    done
    rm -rf manuscript_with_figures.tex reading_figs
    exit 0
fi

build() {  # build one document, keep only the PDF afterwards
    local name=$1
    if ! "${LATEXMK[@]}" "$name.tex" >"$name.build.log" 2>&1; then
        echo "FAILED: $name.tex (log: $name.build.log, $name.log)" >&2
        tail -n 30 "$name.build.log" >&2
        exit 1
    fi
    if grep -E "undefined" "$name.log" >/dev/null; then
        echo "WARNING: $name.tex has undefined references or citations:" >&2
        grep -E "undefined" "$name.log" | sort -u >&2
    fi
    echo "built $name.pdf ($(pdfinfo "$name.pdf" 2>/dev/null | awk '/^Pages:/{print $2}') pages)"
    latexmk -c -quiet "$name.tex" >/dev/null 2>&1
    rm -f "$name.build.log" "$name.bbl"
}

build S1_Text   # make_tables.py fills two of its tables from bench/results/all_runs.json

# pdflatex cannot read TIFF, so the figure files are converted to PNG at half resolution.
mkdir -p reading_figs
uv run --no-project --with pillow python -c "
from PIL import Image
for n in (1, 2, 3):
    im = Image.open(f'figures/Fig{n}.tif')
    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(f'reading_figs/Fig{n}.png')
"
awk '/\\begin\{figure\}/ { n++; print; printf "\\centering\\includegraphics[width=\\linewidth]{reading_figs/Fig%d}\\par\\vspace{6pt}\n", n; next } 1' \
    manuscript.tex > manuscript_with_figures.tex
build manuscript_with_figures
rm -rf reading_figs manuscript_with_figures.tex
