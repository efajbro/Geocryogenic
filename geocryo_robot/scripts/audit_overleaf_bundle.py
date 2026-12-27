#!/usr/bin/env python3
"""
Static pre-flight auditor for the GeoCryo-Dig Overleaf bundle (no LaTeX toolchain required).

Usage:
    python3 scripts/audit_overleaf_bundle.py [BUNDLE_DIR] [--doc main.tex|supplementary.tex]
                                                             (default: paper/overleaf_bundle, main.tex)

The bundle must contain main.tex, geocryo_dig.bib and figures/*.pdf, and may contain the self-contained
supplementary.tex, which is audited by the same checks with --doc supplementary.tex (class elsarticle 3p,times, no
pending markers). Checks:
  A. Zero non-ASCII bytes in main.tex and geocryo_dig.bib (file, line, code point).
  B. Balanced syntax: { } (respecting \\{ \\} and % comments), \\begin/\\end pairs,
     inline $...$, \\( \\) and \\[ \\] delimiters (no math left open across a paragraph).
  C. Assets: every \\includegraphics target exists at its relative path inside the bundle,
     uses a clean relative path, and is a non-empty PDF (starts with %PDF-); every
     \\input/\\include target exists inside the bundle; no extra/forbidden files.
  D. Citations: every key of \\cite/\\citep/\\citet/\\citeauthor/\\citeyear exists in the .bib
     (multi-key aware); unused .bib entries are listed for information; .bib syntax.
  E. Cross-references: every \\ref/\\eqref/\\autoref/\\pageref has a \\label; no duplicate labels.
  F. Escaping: likely unescaped _ or # outside math, comments and verbatim-like arguments, and
     "<digit>%" (a percent sign that silently comments out the rest of the line).
  G. Pending-marker inventory: lists the [PENDING: ...] markers; any other TODO/TBD/PENDING/FIXME
     string is an error.
  H. Class/preamble hygiene for elsarticle 5p,times (Overleaf, pdfLaTeX).
Exit status 0 only if there are 0 errors.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
_doc = sys.argv[sys.argv.index("--doc") + 1] if "--doc" in sys.argv else "main.tex"
_args = [a for a in _args if a != _doc]
BUNDLE = os.path.abspath(_args[0]) if _args else os.path.join(ROOT, "paper", "overleaf_bundle")
DOCS = ("main.tex", "supplementary.tex")            # the top-level documents a bundle may hold
if _doc not in DOCS:
    sys.exit(f"--doc must be one of {DOCS}")
MAIN, BIB = _doc, "geocryo_dig.bib"
# the two user-only markers live in main.tex; the supplementary material has none
EXPECTED_MARKERS = {"GITHUB URL", "ZENODO DOI"} if MAIN == "main.tex" else set()
DOC_CLASS = {"main.tex": "5p", "supplementary.tex": "3p"}[MAIN]
MATH_ENVS = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*",
             "eqnarray", "eqnarray*", "displaymath", "math", "flalign", "flalign*", "alignat", "alignat*"}
FORBIDDEN_EXT = (".aux", ".log", ".bbl", ".blg", ".out", ".toc", ".synctex.gz", ".fls", ".fdb_latexmk",
                 ".md", ".png", ".py", ".pyc", ".zip", ".txt")

errors, warnings = [], []


def err(sect, msg):
    errors.append(f"[{sect}] {msg}")
    print(f"  ERROR  {msg}")


def warn(sect, msg):
    warnings.append(f"[{sect}] {msg}")
    print(f"  warn   {msg}")


def ok(msg):
    print(f"  ok     {msg}")


def info(msg):
    print(f"  info   {msg}")


def strip_comment(line):
    """Remove a TeX comment: the first % not escaped by an odd number of backslashes."""
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if c == "%":
            return line[:i]
        i += 1
    return line


def read(path):
    with open(path, "rb") as f:
        return f.read()


# --------------------------------------------------------------------------------------------
print(f"Auditing bundle: {BUNDLE} (document {MAIN})")
main_path, bib_path = os.path.join(BUNDLE, MAIN), os.path.join(BUNDLE, BIB)
for p in (main_path, bib_path):
    if not os.path.isfile(p):
        print(f"  ERROR  missing {os.path.relpath(p, BUNDLE)}")
        sys.exit(1)

raw_tex, raw_bib = read(main_path), read(bib_path)

# ---- A. non-ASCII ---------------------------------------------------------------------------
print("A. Non-ASCII characters")
for name, raw in ((MAIN, raw_tex), (BIB, raw_bib)):
    n_bad = 0
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        err("A", f"{name}: not valid UTF-8/ASCII ({e})")
        continue
    for ln, line in enumerate(text.splitlines(), 1):
        for col, ch in enumerate(line, 1):
            if ord(ch) > 127:
                n_bad += 1
                err("A", f"{name}:{ln}:{col}: non-ASCII U+{ord(ch):04X} {ch!r}")
    if b"\r" in raw:
        warn("A", f"{name}: contains CR (Windows line endings)")
    if n_bad == 0:
        ok(f"{name}: 0 non-ASCII characters ({len(raw)} bytes)")

tex = raw_tex.decode("utf-8", "replace")
bib = raw_bib.decode("utf-8", "replace")
tex_lines = tex.splitlines()
nc_lines = [strip_comment(l) for l in tex_lines]          # comment-free, line structure preserved
nc = "\n".join(nc_lines)


def lineno(pos, s=nc):
    return s.count("\n", 0, pos) + 1


# ---- B. balanced syntax -----------------------------------------------------------------------
print("B. Balanced syntax")
stack, brace_ok = [], True
math_open = None              # (kind, line) for $, \( , \[
for ln, line in enumerate(nc_lines, 1):
    if not line.strip() and math_open and math_open[0] in ("$", "\\("):
        err("B", f"inline math opened with {math_open[0]} on line {math_open[1]} not closed before paragraph break (line {ln})")
        math_open = None
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            nxt = line[i + 1:i + 2]
            if nxt in ("(", "["):
                if math_open:
                    err("B", f"line {ln}: \\{nxt} opened inside math opened on line {math_open[1]}")
                math_open = ("\\" + nxt, ln)
            elif nxt in (")", "]"):
                want = "\\(" if nxt == ")" else "\\["
                if not math_open or math_open[0] != want:
                    err("B", f"line {ln}: \\{nxt} without matching {want}")
                math_open = None
            if nxt.isalpha():
                j = i + 1
                while j < len(line) and line[j].isalpha():
                    j += 1
                i = j
            else:
                i += 2
            continue
        if c == "{":
            stack.append(ln)
        elif c == "}":
            if not stack:
                err("B", f"line {ln}: unmatched '}}'")
                brace_ok = False
            else:
                stack.pop()
        elif c == "$":
            if line[i + 1:i + 2] == "$":
                err("B", f"line {ln}: $$ display math (use \\[ \\] or equation)")
                i += 2
                continue
            if math_open and math_open[0] == "$":
                math_open = None
            elif math_open:
                err("B", f"line {ln}: $ inside math opened with {math_open[0]} on line {math_open[1]}")
            else:
                math_open = ("$", ln)
        i += 1
if stack:
    err("B", f"{len(stack)} unclosed '{{' (opened on lines {stack[:10]})")
elif brace_ok:
    ok("braces balanced")
if math_open:
    err("B", f"math opened with {math_open[0]} on line {math_open[1]} never closed")
else:
    ok("inline/display math delimiters balanced")
env_stack, env_ok = [], True
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", nc):
    kind, name = m.groups()
    if kind == "begin":
        env_stack.append((name, lineno(m.start())))
    elif not env_stack:
        err("B", f"line {lineno(m.start())}: \\end{{{name}}} without \\begin")
        env_ok = False
    elif env_stack[-1][0] != name:
        err("B", f"line {lineno(m.start())}: \\end{{{name}}} closes \\begin{{{env_stack[-1][0]}}} (line {env_stack[-1][1]})")
        env_ok = False
        env_stack.pop()
    else:
        env_stack.pop()
if env_stack:
    err("B", f"unclosed environments: {env_stack}")
elif env_ok:
    ok("\\begin/\\end environments balanced and properly nested")

# ---- C. assets ----------------------------------------------------------------------------------
print("C. Asset resolution")
referenced = set()
for m in re.finditer(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", nc):
    f, ln = m.group(1).strip(), lineno(m.start())
    if os.path.isabs(f) or f.startswith(("./", "../", "paper/")) or "\\" in f or ".." in f:
        err("C", f"line {ln}: unclean graphics path '{f}' (want figures/<name>.pdf)")
    cands = [f] if os.path.splitext(f)[1] else [f + e for e in (".pdf", ".png", ".jpg")]
    hit = next((c for c in cands if os.path.isfile(os.path.join(BUNDLE, c))), None)
    if not hit:
        err("C", f"line {ln}: \\includegraphics target missing in bundle: {f}")
        continue
    referenced.add(os.path.normpath(hit))
    data = read(os.path.join(BUNDLE, hit))
    if not data:
        err("C", f"{hit}: empty file")
    elif hit.lower().endswith(".pdf") and not data.startswith(b"%PDF-"):
        err("C", f"{hit}: does not start with %PDF-")
    elif hit.lower().endswith(".pdf") and b"%%EOF" not in data[-1024:]:
        err("C", f"{hit}: no %%EOF trailer (truncated PDF?)")
    else:
        ok(f"{hit} ({len(data)} bytes, {data[:8].decode('latin-1').strip()})")
for m in re.finditer(r"\\(input|include)\s*\{([^}]*)\}", nc):
    f = m.group(2).strip()
    f2 = f if os.path.splitext(f)[1] else f + ".tex"
    if not os.path.isfile(os.path.join(BUNDLE, f2)):
        err("C", f"line {lineno(m.start())}: \\{m.group(1)} target missing in bundle: {f}")
    else:
        referenced.add(os.path.normpath(f2))
        ok(f"\\{m.group(1)}{{{f}}} resolves")
if not re.search(r"\\(input|include)\s*\{", nc):
    ok("no \\input/\\include used (tables inlined)")
bm = re.search(r"\\bibliography\{([^}]*)\}", nc)
if not bm:
    err("C", "no \\bibliography{...}")
else:
    for b in bm.group(1).split(","):
        b = b.strip()
        if b.endswith(".bib"):
            err("C", f"\\bibliography{{{b}}} must omit the .bib extension")
        elif not os.path.isfile(os.path.join(BUNDLE, b + ".bib")):
            err("C", f"bibliography file missing: {b}.bib")
        else:
            ok(f"\\bibliography{{{b}}} -> {b}.bib present")
# the other top-level document of the bundle and the files it references are legitimate members too
for other in DOCS:
    op = os.path.join(BUNDLE, other)
    if other == MAIN or not os.path.isfile(op):
        continue
    referenced.add(other)
    onc = "\n".join(strip_comment(l) for l in read(op).decode("utf-8", "replace").splitlines())
    for m in re.finditer(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", onc):
        f = m.group(1).strip()
        cands = [f] if os.path.splitext(f)[1] else [f + e for e in (".pdf", ".png", ".jpg")]
        hit = next((c for c in cands if os.path.isfile(os.path.join(BUNDLE, c))), None)
        if hit:
            referenced.add(os.path.normpath(hit))
allowed = {MAIN, BIB} | referenced
for dp, dn, fn in os.walk(BUNDLE):
    for f in fn:
        rel = os.path.normpath(os.path.relpath(os.path.join(dp, f), BUNDLE))
        if rel.lower().endswith(FORBIDDEN_EXT) or ":" in f or "Zone.Identifier" in f:
            err("C", f"forbidden file in bundle: {rel}")
        elif rel not in allowed:
            err("C", f"unreferenced file in bundle: {rel}")
ok(f"bundle file set checked ({len(allowed)} expected files)")

# ---- D. citations and .bib ------------------------------------------------------------------------
print("D. Citations and bibliography")
bib_nc = "\n".join(l for l in bib.splitlines() if not l.lstrip().startswith("%"))
entries, depth, i = [], 0, 0
for m in re.finditer(r"@(\w+)\s*\{", bib_nc):
    if m.start() < i:
        continue
    j, d = m.end(), 1
    while j < len(bib_nc) and d:
        d += {"{": 1, "}": -1}.get(bib_nc[j], 0) if bib_nc[j - 1] != "\\" else 0
        j += 1
    body = bib_nc[m.end():j - 1]
    if d:
        err("D", f"{BIB}: unbalanced braces in @{m.group(1)} entry at line {lineno(m.start(), bib_nc)}")
        break
    entries.append((m.group(1).lower(), body, lineno(m.start(), bib_nc)))
    i = j
keys = {}
for typ, body, ln in entries:
    if typ in ("comment", "preamble", "string"):
        continue
    km = re.match(r"\s*([^,\s]+)\s*,", body)
    if not km:
        err("D", f"{BIB}:{ln}: entry without key")
        continue
    k = km.group(1)
    if k in keys:
        err("D", f"{BIB}:{ln}: duplicate key {k}")
    keys[k] = ln
    for fm in re.finditer(r"(\w+)\s*=\s*\{", body):
        fname, j, d = fm.group(1).lower(), fm.end(), 1
        while j < len(body) and d:
            d += {"{": 1, "}": -1}.get(body[j], 0) if body[j - 1] != "\\" else 0
            j += 1
        val = body[fm.end():j - 1]
        if fname in ("url", "doi", "eprint"):
            continue
        for ch in "&%#_":
            for cm in re.finditer(re.escape(ch), val):
                if val[cm.start() - 1:cm.start()] != "\\" and not (ch == "_" and "$" in val):
                    err("D", f"{BIB}: {k}.{fname}: unescaped '{ch}'")
if all(b.count("{") - b.count("\\{") == b.count("}") - b.count("\\}") for _, b, _ in entries):
    ok(f"{BIB}: {len(keys)} entries, braces balanced, no unescaped & % # _ outside url/doi")
cited = {}
for m in re.finditer(r"\\(cite|citep|citet|citeauthor|citeyear|citealp|citealt|citenum)\*?"
                     r"\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}", nc):
    for k in m.group(2).split(","):
        cited.setdefault(k.strip(), lineno(m.start()))
missing = {k: l for k, l in cited.items() if k not in keys}
for k, l in sorted(missing.items()):
    err("D", f"line {l}: citation key '{k}' not in {BIB}")
if not missing:
    ok(f"all {len(cited)} cited keys resolve in {BIB}")
unused = sorted(set(keys) - set(cited))
info(f"unused .bib entries (not printed by BibTeX): {unused if unused else 'none'}")
cur_key = None
for ln, l in enumerate(bib.splitlines(), 1):
    km = re.match(r"\s*@\w+\s*\{\s*([^,\s]+)\s*,", l)
    if km:
        cur_key = km.group(1)
    if "VERIFY" in l and not l.lstrip().startswith("%"):
        if cur_key in cited:
            warn("D", f"{BIB}:{ln}: [{cur_key}] author-to-verify field WILL PRINT in references: {l.strip()[:80]}")
        else:
            info(f"{BIB}:{ln}: [{cur_key}] author-to-verify field (entry uncited, not printed)")

# ---- E. cross-references --------------------------------------------------------------------------
print("E. Cross-references")
labels = {}
for m in re.finditer(r"\\label\{([^}]*)\}", nc):
    k, ln = m.group(1).strip(), lineno(m.start())
    if k in labels:
        err("E", f"line {ln}: duplicate \\label{{{k}}} (first on line {labels[k]})")
    labels.setdefault(k, ln)
refs = {}
for m in re.finditer(r"\\(ref|eqref|autoref|pageref|cref|Cref|nameref)\{([^}]*)\}", nc):
    for k in m.group(2).split(","):
        refs.setdefault(k.strip(), lineno(m.start()))
bad = {k: l for k, l in refs.items() if k not in labels}
for k, l in sorted(bad.items()):
    err("E", f"line {l}: reference to undefined label '{k}'")
if not bad:
    ok(f"all {len(refs)} referenced labels defined ({len(labels)} labels, no duplicates)"
       if len(labels) == len(set(labels)) else "refs resolve")
info(f"labels never referenced: {sorted(set(labels) - set(refs)) or 'none'}")

# ---- F. escaping --------------------------------------------------------------------------------
print("F. Escaping outside math")
doc_start = nc.find("\\begin{document}")
s = list(nc)
# blank out arguments that legitimately contain _ # etc.
for m in re.finditer(r"\\(label|ref|eqref|autoref|pageref|cite\w*|includegraphics|input|include|url|nolinkurl|href|"
                     r"bibliography|bibliographystyle|usetikzlibrary|path)\*?\s*(?:\[[^\]]*\])?\s*\{", nc):
    j, d = m.end(), 1
    while j < len(nc) and d:
        d += {"{": 1, "}": -1}.get(nc[j], 0) if nc[j - 1] != "\\" else 0
        j += 1
    for q in range(m.end(), j - 1):
        if s[q] != "\n":
            s[q] = " "
masked = "".join(s)
in_math = [False] * len(masked)
env_math_depth, inline, i = 0, False, 0
while i < len(masked):
    m = re.compile(r"\\(begin|end)\{([^}]+)\}").match(masked, i)
    if m:
        if m.group(2) in MATH_ENVS:
            env_math_depth += 1 if m.group(1) == "begin" else -1
        i = m.end()
        continue
    c = masked[i]
    if c == "\\":
        nxt = masked[i + 1:i + 2]
        if nxt in ("(", "["):
            inline = True
        elif nxt in (")", "]"):
            inline = False
        in_math[i] = in_math[min(i + 1, len(masked) - 1)] = True
        i += 2
        continue
    if c == "$":
        inline = not inline
    in_math[i] = inline or env_math_depth > 0
    i += 1
esc_bad = 0
for i, c in enumerate(masked):
    if i < doc_start or in_math[i] or c not in "_#":
        continue
    if masked[i - 1:i] == "\\":
        continue
    if c == "#" and masked[i + 1:i + 2].isdigit():
        continue
    esc_bad += 1
    ln = lineno(i)
    err("F", f"line {ln}: likely unescaped '{c}' outside math: ...{nc[max(0, i - 30):i + 20]!r}")
for ln, raw_line in enumerate(tex_lines, 1):
    cut = strip_comment(raw_line)
    if len(cut) < len(raw_line) and cut[-1:].isdigit():
        esc_bad += 1
        err("F", f"line {ln}: '<digit>%' starts a comment (unescaped percent?): ...{raw_line[max(0, len(cut) - 25):len(cut) + 10]!r}")
if esc_bad == 0:
    ok("no unescaped _ / # outside math or verbatim-like arguments; no '<digit>%' comment traps")

# ---- G. pending markers -----------------------------------------------------------------------------
print("G. Pending-marker inventory")
found = []
for ln, line in enumerate(nc_lines, 1):
    if "\\newcommand{\\pending}" in line:
        continue
    for m in re.finditer(r"\\pending\{([^}]*)\}", line):
        found.append((ln, m.group(1)))
        print(f"  marker line {ln}: [PENDING: {m.group(1)}]    | {tex_lines[ln - 1].strip()[:110]}")
names = [n for _, n in found]
if sorted(names) != sorted(EXPECTED_MARKERS):
    err("G", f"marker set {names} != expected {sorted(EXPECTED_MARKERS)}")
else:
    ok(f"exactly the {len(EXPECTED_MARKERS)} user-only markers remain")
stray = 0
for fname, lines in ((MAIN, nc_lines), (BIB, [l for l in bib.splitlines() if not l.lstrip().startswith("%")])):
    for ln, line in enumerate(lines, 1):
        if fname == MAIN and "\\newcommand{\\pending}" in line:
            continue
        for m in re.finditer(r"TODO|TBD|FIXME|PENDING|\?\?\?", line):
            stray += 1
            err("G", f"{fname}:{ln}: stray '{m.group(0)}': {line.strip()[:100]}")
if stray == 0:
    ok("no other TODO / TBD / PENDING / FIXME strings in non-comment text")

# ---- H. class / preamble hygiene -------------------------------------------------------------------
print(f"H. Class and preamble (elsarticle {DOC_CLASS},times)")
pre = nc[:doc_start] if doc_start >= 0 else nc
if doc_start < 0 or "\\end{document}" not in nc:
    err("H", "missing \\begin{document} or \\end{document}")
if re.search(r"\\documentclass\[" + DOC_CLASS + r",\s*times\]\{elsarticle\}", pre):
    ok(f"\\documentclass[{DOC_CLASS},times]{{elsarticle}}")
else:
    err("H", f"document class is not \\documentclass[{DOC_CLASS},times]{{elsarticle}}")
pkgs = []
for m in re.finditer(r"\\usepackage\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}", pre):
    pkgs += [p.strip() for p in m.group(2).split(",")]
for bad_pkg in ("cite", "geometry", "inputenc"):
    if bad_pkg in pkgs:
        err("H", f"\\usepackage{{{bad_pkg}}} conflicts with elsarticle {DOC_CLASS} (or is unnecessary)")
need = ["amsmath", "amssymb", "amsfonts", "graphicx", "booktabs", "array", "multirow", "xcolor", "tikz",
        "url", "hyperref", "siunitx"]
miss = [p for p in need if p not in pkgs]
if miss:
    err("H", f"packages not loaded: {miss}")
else:
    ok(f"required packages loaded: {', '.join(need)}")
if pkgs and pkgs[-1] != "hyperref":
    err("H", f"hyperref is not the last package (last: {pkgs[-1]})")
else:
    ok("hyperref loaded last")
used_libs = set()
for m in re.finditer(r"\\usetikzlibrary\{([^}]*)\}", pre):
    used_libs |= {x.strip() for x in m.group(1).split(",")}
if "\\begin{tikzpicture}" in nc:
    body_tikz = nc[nc.find("\\begin{tikzpicture}"):nc.rfind("\\end{tikzpicture}")]
    needs = {"arrows.meta": r"Stealth|Latex\[|-\{", "positioning": r"(above|below|left|right)\s*=\s*[^,\]]*of",
             "fit": r"\bfit\s*=", "calc": r"\(\$", "shapes.geometric": r"diamond|ellipse|trapezium|regular polygon",
             "backgrounds": r"on background layer|background rectangle"}
    lack = [lib for lib, pat in needs.items() if re.search(pat, body_tikz) and lib not in used_libs]
    if lack:
        err("H", f"TikZ libraries used but not loaded: {lack}")
    else:
        ok(f"TikZ libraries loaded: {sorted(used_libs)}")
if re.search(r"\\bibliographystyle\{elsarticle-num\}", nc):
    ok("\\bibliographystyle{elsarticle-num}")
else:
    err("H", "\\bibliographystyle{elsarticle-num} missing")
fm = re.search(r"\\begin\{frontmatter\}(.*?)\\end\{frontmatter\}", nc, re.S)
if not fm:
    err("H", "no frontmatter environment")
else:
    f = fm.group(1)
    for cmd in ("\\title{", "\\author", "\\begin{abstract}", "\\end{abstract}", "\\begin{keyword}", "\\end{keyword}"):
        if cmd not in f:
            err("H", f"frontmatter lacks {cmd}")
    if not re.search(r"\\(address|affiliation)", f):
        err("H", "frontmatter lacks \\address/\\affiliation")
    if "\\begin{keyword}" in f and "\\sep" not in f:
        err("H", "keyword environment does not use \\sep")
    outside = nc[:fm.start()] + nc[fm.end():]
    for cmd in ("\\ead", "\\cortext", "\\address", "\\affiliation", "\\begin{keyword}"):
        if cmd in outside[doc_start if doc_start >= 0 else 0:]:
            err("H", f"{cmd} used outside frontmatter")
    if re.search(r"\\ead\{[^}]*\\", f):
        err("H", "\\ead{} contains a macro (elsarticle prints \\ead via \\meaning: raw code would appear)")
    ok("frontmatter structure valid (title, author, address, abstract, keyword with \\sep)")
for m in re.finditer(r"\\begin\{tikzpicture\}", nc):
    if "\\resizebox" not in nc[max(0, m.start() - 60):m.start()]:
        err("H", f"line {lineno(m.start())}: tikzpicture not wrapped in \\resizebox")
for m in re.finditer(r"\\caption\{", nc):           # \url/\nolinkurl are fragile in moving arguments
    j, d = m.end(), 1
    while j < len(nc) and d:
        d += {"{": 1, "}": -1}.get(nc[j], 0) if nc[j - 1] != "\\" else 0
        j += 1
    if re.search(r"\\(nolinkurl|url|path)\{", nc[m.end():j]):
        err("H", f"line {lineno(m.start())}: \\nolinkurl/\\url inside \\caption (fragile; use \\texttt)")
for m in re.finditer(r"\\begin\{tabular\*?\}", nc):
    if not re.search(r"\\(resizebox|fitto)", nc[max(0, m.start() - 40):m.start()]):
        warn("H", f"line {lineno(m.start())}: tabular not wrapped in a width guard")
for m in re.finditer(r"\\begin\{table\*\}(.*?)\\end\{table\*\}", nc, re.S):
    if "\\hline" in m.group(1):
        warn("H", f"line {lineno(m.start())}: table* uses \\hline instead of booktabs rules")
ok("figure/table width guards checked")

# ---- summary --------------------------------------------------------------------------------------
print("\nSUMMARY: %d error(s), %d warning(s)" % (len(errors), len(warnings)) + f" [{MAIN}]")
for e in errors:
    print("  E " + e)
for w in warnings:
    print("  W " + w)
sys.exit(1 if errors else 0)
