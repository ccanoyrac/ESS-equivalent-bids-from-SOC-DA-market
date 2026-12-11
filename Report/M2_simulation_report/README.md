# M2 simulation report

`report.tex` is the LaTeX source of `M2_simulation_report.pdf`. Figures are in `fig/`.

Build (run twice so the cross-references resolve):

    pdflatex report.tex
    pdflatex report.tex

`fig/model_infographic.pdf` is a compiled figure; its TikZ source has been lost.
The "persistence" label in it was patched over the old "naive" label.
