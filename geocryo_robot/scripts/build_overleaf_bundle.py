#!/usr/bin/env python3
"""
Build the Overleaf upload bundle for the GeoCryo-Dig manuscript.

  1. Re-creates paper/overleaf_bundle/ with main.tex, the self-contained supplementary.tex, geocryo_dig.bib,
     every \\input/\\include fragment and every \\includegraphics target of the two documents (nothing else).
  2. Runs scripts/audit_overleaf_bundle.py on it for each document (exit 1 on any audit error).
  3. Writes paper/geocryo_dig_optionb_overleaf.zip (flat layout: main.tex, supplementary.tex, geocryo_dig.bib,
     figures/...) and copies it to every path listed in GEOCRYO_BUNDLE_COPIES (os.pathsep-separated), if set.

Usage: python3 scripts/build_overleaf_bundle.py [--no-downloads]
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
BUNDLE = os.path.join(PAPER, "overleaf_bundle")
ZIP = os.path.join(PAPER, "geocryo_dig_optionb_overleaf.zip")
DOWNLOADS = [p for p in os.environ.get("GEOCRYO_BUNDLE_COPIES", "").split(os.pathsep) if p]   # optional copies
DOCS = ["main.tex", "supplementary.tex"]          # main.tex is required; supplementary.tex if present


def bundle_members(tex: str):
    """members referenced by one document: \\input/\\include fragments and \\includegraphics targets"""
    body = re.sub(r"(?<!\\)%.*", "", tex)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    inputs = []
    for f in re.findall(r"\\(?:input|include)\{([^}]+)\}", body):
        inputs.append(f if f.endswith(".tex") else f + ".tex")
    return inputs + figs


def all_members():
    docs = [d for d in DOCS if d == "main.tex" or os.path.isfile(os.path.join(PAPER, d))]
    members = docs[:1] + ["geocryo_dig.bib"] + docs[1:]
    for d in docs:
        for m in bundle_members(open(os.path.join(PAPER, d), encoding="utf-8").read()):
            if m not in members:
                members.append(m)
    return docs, members


def build(bundle_dir=BUNDLE, zip_path=ZIP):
    """Copy the members of paper/main.tex (and paper/supplementary.tex) into bundle_dir, audit every document and
    write zip_path (exits on any error). tests/test_cobble_bound_and_manuscript.py builds into pytest's tmp_path, so no zip has to be
    committed."""
    docs, members = all_members()
    if os.path.isdir(bundle_dir):
        shutil.rmtree(bundle_dir)
    for m in members:
        src = os.path.join(PAPER, m)
        if not os.path.isfile(src):
            sys.exit(f"missing bundle member: {m}")
        dst = os.path.join(bundle_dir, m)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    for d in docs:
        audit = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "audit_overleaf_bundle.py"), bundle_dir,
                                "--doc", d])
        if audit.returncode != 0:
            sys.exit(f"Overleaf bundle audit failed ({d})")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for m in members:
            z.write(os.path.join(bundle_dir, m), m)
    print(f"wrote {zip_path} ({len(members)} files)")
    return members


def main():
    build()
    if "--no-downloads" not in sys.argv:
        for dst in DOWNLOADS:
            if os.path.isdir(os.path.dirname(dst)):
                shutil.copyfile(ZIP, dst)
                print(f"copied to {dst}")


if __name__ == "__main__":
    main()
