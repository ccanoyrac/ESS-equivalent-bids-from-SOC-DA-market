"""Build the two code documents from the code itself:

  docs/out/Code_listings_M2_experiments.pdf   every function: what it does, steps, the code with its line numbers
  docs/out/Code_map_M2_experiments.pdf        structure: model and code side by side, functions and variables
  (each with its full LaTeX source, .tex, next to it)

The descriptions live in listings_meta.py (listings) and code_map_src.tex (map); the code, the line numbers and the
page numbers are filled in here, so after a change of the code it is enough to run

  python docs/build_docs.py            (needs pdflatex; run from Code/ or from anywhere)

Every function of the library and of the scripts must have an entry in listings_meta.py: missing ones are reported.
"""
import ast
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
BUILD = os.path.join(HERE, "build")
sys.path.insert(0, HERE)

import listings_meta as M  # noqa: E402

ASCII = {"€": "EUR", "–": "-", "—": "--", "·": ".", "λ": "lambda", "−": "-", "→": "->", "↑": "up", "↓": "down",
         "ψ": "psi", "Δ": "Delta", "±": "+-", "’": "'", "×": "x", "≤": "<=", "≥": ">=", "π": "pi", "ν": "nu",
         "ε": "eps", "ζ": "zeta", "γ": "gamma", "δ": "delta", "⋆": "*", "′": "'"}


def read(path):
    with open(os.path.join(CODE, path), encoding="utf-8") as f:
        return f.read().splitlines()


def locate(target):
    """(file, first line, last line) of a target: ("f", file, name) for a function/class/method (Class.method),
    ("b", file, start_regex, end_regex) for a block of a script (end_regex None = end of file; end line inclusive)."""
    kind, path = target[0], target[1]
    lines = read(path)
    if kind == "f":
        tree = ast.parse("\n".join(lines))
        parts = target[2].split(".")
        body = tree.body
        node = None
        for p in parts:
            node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == p), None)
            assert node is not None, f"{path}: {target[2]} not found"
            body = node.body
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        return path, first, node.end_lineno
    start = next((i for i, l in enumerate(lines, 1) if re.search(target[2], l)), None)
    assert start, f"{path}: start {target[2]!r} not found"
    if target[3] is None:
        end = len(lines)
        while end > start and not lines[end - 1].strip():
            end -= 1
    else:
        end = next((i for i, l in enumerate(lines, 1) if i >= start and re.search(target[3], l)), None)
        assert end, f"{path}: end {target[3]!r} not found"
    return path, start, end


def all_functions(path):
    """Top-level functions, classes and methods of a file (names as Class.method)."""
    tree = ast.parse("\n".join(read(path)))
    out = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            out.append(n.name)
        elif isinstance(n, ast.ClassDef):
            out.append(n.name)
            out += [f"{n.name}.{m.name}" for m in n.body if isinstance(m, ast.FunctionDef)]
    return out


def tex_escape_code(s):
    return "".join(ASCII.get(ch, ch if ord(ch) < 128 else "?") for ch in s)


def tt(s):
    return r"\code{" + s + "}"


def entry_tex(e, n):
    path, a, b = locate(e["target"])
    lines = read(path)[a - 1:b]
    code = "\n".join(tex_escape_code(l) for l in lines)
    rows = [("File", rf"\code{{{path}}}, lines {a}--{b}"), ("What it does", e["what"]), ("Input", e.get("inp", "--")),
            ("Output", e.get("out", "--")), ("Called by", e.get("called", "--")), ("In the model", e.get("model", "--"))]
    s = [rf"\subsection{{{e['title']}}}\label{{fn:{e['id']}}}",
         r"\begin{infobox}\begin{tabularx}{\linewidth}{@{}>{\bfseries}p{2.6cm}X@{}}"]
    s += [rf"{k} & {v}\\" for k, v in rows]
    s += [r"\end{tabularx}\end{infobox}"]
    if e.get("steps"):
        s += [rf"\begin{{stepbox}}{{{n}}}{{{e['title']}}}", r"\begin{enumerate}[label=\arabic*,leftmargin=1.5em,itemsep=1pt,topsep=2pt]"]
        s += [rf"\item {x}" for x in e["steps"]]
        s += [r"\end{enumerate}\end{stepbox}"]
    s += [rf"\begin{{lstlisting}}[firstnumber={a},caption={{{e['title']} -- \texttt{{{path.replace('_', chr(92) + '_')}}}}}]", code, r"\end{lstlisting}"]
    if e.get("vars"):
        s += [r"\par\medskip\textbf{Key variables}\par\nopagebreak", r"\begin{tabularx}{\linewidth}{@{}p{3.6cm}Xp{3.3cm}@{}}\toprule",
              r"Name & Meaning & Symbol\\\midrule"]
        s += [rf"{tt(v[0])} & {v[1]} & {v[2]}\\" for v in e["vars"]]
        s += [r"\bottomrule\end{tabularx}"]
    return "\n".join(s), (path, a, b)


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=2cm,headheight=14pt]{geometry}
\usepackage{amsmath,amssymb,booktabs,tabularx,longtable,array,enumitem,xcolor,fancyhdr}
\usepackage[most]{tcolorbox}
\usepackage{listings}
\usepackage{pdflscape}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,fit}
\usepackage[colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\definecolor{dtublue}{HTML}{2F3EEA}\definecolor{navy}{HTML}{030F4F}\definecolor{codebg}{HTML}{F6F7FB}
\DeclareRobustCommand{\code}[1]{\texttt{\detokenize{#1}}}\pdfstringdefDisableCommands{\def\code#1{#1}}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\lstset{language=Python,basicstyle=\ttfamily\footnotesize,numbers=left,numberstyle=\tiny\color{gray},numbersep=6pt,
  breaklines=true,breakatwhitespace=false,postbreak=\mbox{\textcolor{gray}{$\hookrightarrow$}\space},
  keywordstyle=\color{navy}\bfseries,commentstyle=\color{green!40!black},stringstyle=\color{red!50!black},
  backgroundcolor=\color{codebg},frame=single,rulecolor=\color{gray!40},columns=fullflexible,keepspaces=true,
  showstringspaces=false,captionpos=t,xleftmargin=18pt,framexleftmargin=18pt,upquote=true}
\newtcolorbox{infobox}{colback=dtublue!4,colframe=dtublue!60,boxrule=0.5pt,arc=2pt,left=4pt,right=4pt,top=3pt,bottom=3pt}
\newtcolorbox{stepbox}[2]{colback=white,colframe=navy!70,boxrule=0.5pt,arc=2pt,left=4pt,right=4pt,top=2pt,bottom=2pt,
  title={Steps of #2},fonttitle=\small\bfseries,coltitle=white,colbacktitle=navy!80}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
"""


def build_listings():
    for path in M.CHECK_FILES:          # every function must be documented (an entry of its own or inside a block)
        spans = [locate(e["target"])[1:] for e in M.ENTRIES if e["target"][1] == path]
        tree = ast.parse("\n".join(read(path)))
        defs = {}
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs[n.name] = n.lineno
        miss = [f for f in all_functions(path)
                if not any(a <= defs[f.split(".")[-1]] <= b for a, b in spans)]
        if miss:
            print(f"WARNING {path}: no entry for {miss}")

    body, index = [], []
    n = 0
    for part, sections in M.PARTS:
        body.append(rf"\part{{{part}}}")
        for sec_title, entries in sections:
            body.append(rf"\section{{{sec_title}}}")
            for eid in entries:
                e = M.BY_ID[eid]
                n += 1
                tex, (path, a, b) = entry_tex(e, n)
                body.append(tex)
                index.append((e, path, a, b, part))
    idx = [r"\section{Index of functions}", r"Click a name to jump to its listing.\par",
           r"\begin{longtable}{@{}p{6.2cm}p{4.2cm}p{1.6cm}p{1.1cm}@{}}\toprule Function & File & Lines & Page\\\midrule\endhead"]
    idx += [rf"\hyperref[fn:{e['id']}]{{{e['title']}}} & \code{{{p}}} & {a}--{b} & \pageref{{fn:{e['id']}}}\\" for e, p, a, b, _ in index]
    idx += [r"\bottomrule\end{longtable}"]
    glo = [r"\section{Glossary: model symbols and code names}", M.GLOSSARY_INTRO,
           r"\begin{longtable}{@{}p{2.4cm}p{5.0cm}p{8.6cm}@{}}\toprule Symbol & Code name & Meaning\\\midrule\endhead"]
    glo += [rf"{s} & {c} & {m}\\" for s, c, m in M.GLOSSARY] + [r"\bottomrule\end{longtable}"]

    doc = [PREAMBLE, rf"\fancyfoot[R]{{\small Code listings, {M.VERSION} \quad\textbf{{\thepage}}}}",
           r"\begin{document}", M.TITLE_LISTINGS, r"\tableofcontents\newpage"] + idx + glo + body + [r"\end{document}"]
    return "\n".join(doc), {e["id"]: (p, a, b) for e, p, a, b, _ in index}


def build_map(locs):
    with open(os.path.join(HERE, "code_map_src.tex"), encoding="utf-8") as f:
        src = f.read()

    def lines(m):                       # <<L:id>> -> "a--b";  <<F:id>> -> file
        kind, eid = m.group(1), m.group(2)
        if eid not in locs:
            raise KeyError(f"code_map_src.tex refers to unknown entry {eid}")
        p, a, b = locs[eid]
        return f"{a}--{b}" if kind == "L" else rf"\code{{{p}}}"
    src = re.sub(r"<<([LF]):([\w.]+)>>", lines, src)
    return src.replace("%%PREAMBLE%%", PREAMBLE).replace("%%VERSION%%", M.VERSION)


def pdflatex(name, tex):
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(BUILD, name + ".tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    for _ in range(3):                  # labels, page references, table of contents
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"], cwd=BUILD,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode:
            sys.exit(f"pdflatex failed on {name}.tex; see {BUILD}/{name}.log")
    shutil.copyfile(os.path.join(BUILD, name + ".pdf"), os.path.join(OUT, name + ".pdf"))
    shutil.copyfile(os.path.join(BUILD, name + ".tex"), os.path.join(OUT, name + ".tex"))   # the full LaTeX, kept in git
    print("written", os.path.join(OUT, name + ".pdf"))


if __name__ == "__main__":
    tex, locs = build_listings()
    pdflatex("Code_listings_M2_experiments", tex)
    pdflatex("Code_map_M2_experiments", build_map(locs))
