"""
Cobble-survival bound and manuscript gates.

  1. optionb_cobble_bound_check.json: the closed-form cobble-survival bound is self-consistent with the affine axle-load
     model (cohesion-scaled cobble), and the empirical 72 N run eliminates lift-off but leaves strict success unchanged.

The remaining gates need the manuscript sources in paper/ and skip without them:
  2. scripts/check_manuscript_consistency.py passes 100 %: every generated table row is in paper/main.tex, every key
     claim matches the result JSONs, every numeric token of main.tex is traced, and no forbidden legacy string occurs.
  3. paper/main.tex has no learned-policy content and no superseded number (independent of the checker).
  4. Every figure of main.tex is a vector PDF regenerated from the result JSONs (sha256 manifest).
  5. The manuscript states the measured cobble-bound outcome.
  6. The verification-suite table of supplementary.tex (S:tab:tests) sums exactly to the collected pytest suite, per file.
  7. The Overleaf bundle, built from paper/ into pytest's tmp_path, passes the bundle audit and holds every manuscript
     member byte-identical; so does a local paper/ zip when present.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "benchmarks", "results")
PAPER = os.path.join(ROOT, "paper")
TEX = os.path.join(PAPER, "main.tex")
ZIP = os.path.join(PAPER, "geocryo_dig_optionb_overleaf.zip")
FORBIDDEN = ("factor of 26", "inverts the throughput", "identifies ice content", "stays below the 110 K validity floor",
             "no controller succeeds", "cuts warm-rim lift-off", "before it stalls a drum", "invert",
             "only true-state controllers reach 100%", "recurrent_ppo", "mlp_ppo", "cbf_rppo", "1.51M", "1,507,328",
             "16.1 N", "34.66%", "in-loop trained")
FIG_INPUTS = {
    "fig2_empirical_calibration.pdf": ["calibration_report.json", "longfox_crosscheck.json"],
    "fig3_fim_crlb_observability.pdf": ["identifiability_fim.json"],
    "fig4_optionb_controllers.pdf": ["optionb_benchmark.json", "optionb_benchmark_draw2.json"],
    "fig5_cobble_trace.pdf": ["optionb_fig5_trace.json"],
    "fig6_multibody_crossval.pdf": ["multibody_crosscheck.json"],
    "fig7_scale_transfer.pdf": ["optionb_scale_transfer_sensitivity.json"],
    "fig8_phase_map.pdf": ["shallow_start_governor.json"],
}


def _tex():
    return open(TEX, encoding="utf-8").read()


def _body(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def _require_manuscript():
    if not os.path.isfile(TEX):
        pytest.skip("Manuscript source omitted from public code-only release")


def test_manuscript_consistency_passes_100pct():
    _require_manuscript()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_manuscript_consistency.py")],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    tail = r.stdout[-4000:]
    assert r.returncode == 0, f"consistency checker failed:\n{tail}\n{r.stderr[-2000:]}"
    m = re.search(r"SUMMARY: (\d+)/(\d+) checks passed \(([\d.]+)%\)", r.stdout)
    assert m, tail
    passed, total = int(m.group(1)), int(m.group(2))
    print(f"\n[MS-1] checker {passed}/{total}")
    assert passed == total and total >= 150 and m.group(3) == "100.0", tail
    t = re.search(r"NUMBER TRACE: (\d+)/(\d+) numeric tokens traced", r.stdout)
    assert t and t.group(1) == t.group(2), tail


def test_no_learned_policy_or_superseded_content():
    _require_manuscript()
    tex = _tex()
    low = tex.lower()
    for s in FORBIDDEN:
        assert s.lower() not in low, f"forbidden string in main.tex: {s!r}"
    body = _body(tex)
    for pat in (r"\bPPO\b", r"\bBPTT\b", r"\bRPPO\b", r"three seeds", r"3 seeds", r"policy checkpoint",
                r"\\num\{1507328\}", r"158\.9", r"training curve"):
        assert not re.search(pat, body), f"legacy content /{pat}/ in main.tex"
    # learning-based control appears at most in the Future-work paragraph (1-2 sentences)
    hits = [m.start() for m in re.finditer(r"learn", body, re.I)]
    fw = body.find("Future work")
    assert fw > 0, "Future work paragraph missing"
    assert all(fw <= h <= fw + 900 for h in hits), "learning-based control mentioned outside Future work"
    assert "fig_training_curves" not in body


def test_figures_regenerated_from_result_jsons():
    """content-based freshness: every manuscript figure was written by scripts/generate_optionb_figures.py from the
    CURRENT content of its input JSONs (sha256 manifest), and the PDF on disk is the one it wrote. (mtime is not used:
    the Gate-3 tests regenerate calibration_report.json with identical content on every run.)"""
    _require_manuscript()
    import hashlib
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    body = _body(_tex()) + _body(open(os.path.join(PAPER, "supplementary.tex"), encoding="utf-8").read())
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", body)
    assert set(figs) == set(FIG_INPUTS), f"figures in the manuscript: {figs}"
    man = json.load(open(os.path.join(PAPER, "figures", "optionb_figures_manifest.json")))
    script = os.path.join(ROOT, "scripts", "generate_optionb_figures.py")
    for fig, inputs in FIG_INPUTS.items():
        p = os.path.join(PAPER, "figures", fig)
        assert open(p, "rb").read(5) == b"%PDF-", fig
        m = man[fig]
        assert m["pdf_sha256"] == sha(p), f"{fig} is not the PDF the generator wrote"
        assert m["script_sha256"] == sha(script), f"{fig} generated by an older generate_optionb_figures.py"
        assert set(m["inputs_sha256"]) == set(inputs), fig
        for j in inputs:
            assert m["inputs_sha256"][j] == sha(os.path.join(RES, j)), f"{fig}: {j} changed since the figure was made"


def test_cobble_bound_closed_form_and_empirical_check():
    """The cobble scales only the cohesive torque. With the sub-step plant the closed-form 72 N
    reserve eliminates cobble lift-off but leaves strict success unchanged, because stall binds in Regime 2 (measured:
    lift-off-free 90 -> 100 %, mean lift-off 0.12 -> 0.00 steps, success 6 -> 6 %, stall-free 6 % at both margins)."""
    cb = json.load(open(os.path.join(RES, "optionb_cobble_bound_check.json")))
    cf = cb["closed_form"]
    a0, af1, af2 = cf["a0_N"], cf["a_f1_N_per_Nm"], cf["a_f2_N_per_Nm"]
    assert abs(a0 - 87.48) < 1e-9 and af1 < 0 < af2
    assert abs(cf["a_r1_N_per_Nm"] - af2) < 1e-9 and abs(cf["a_r2_N_per_Nm"] - af1) < 1e-9   # symmetric layout
    d, tau_g = cf["evaluated_at_depth_m"], cf["tau_g_Nm"]
    assert abs(tau_g - cf["k_g_Nm_per_kg_m3_m2"] * cf["rho_nominal_kg_m3"] * d ** 2) < 1e-9
    assert sorted(float(k) for k in cf["by_cobble_factor"]) == [2.5, 2.95, 3.0, 3.5]
    for k, row in cf["by_cobble_factor"].items():
        k = float(k)
        tau_c = (a0 + (af1 + af2) * tau_g) / (-af1 * k - af2)
        tau0, tau_cob = tau_c + tau_g, k * tau_c + tau_g
        assert abs(row["tau0_max_Nm"] - tau0) < 1e-6
        assert abs(row["cobble_torque_Nm"] - tau_cob) < 1e-6
        assert abs(a0 + af1 * tau_cob + af2 * tau0) < 1e-6                       # front axle exactly at zero load
        assert abs(row["required_pre_cobble_axle_load_N"] - (a0 + (af1 + af2) * tau0)) < 1e-6
        assert row["cobble_torque_Nm"] < 150.0
    lo, hi = cb["runs"]["17.5"], cb["runs"]["72.0"]
    assert abs(hi["N_axle_min_N"] - cf["by_cobble_factor"]["3.0"]["required_pre_cobble_axle_load_N"]) < 0.5
    print(f"\n[MS-4] tau0 < {cf['by_cobble_factor']['3.0']['tau0_max_Nm']:.2f} N m; 17.5 -> 72 N: success "
          f"{lo['success_rate_pct']:.0f} -> {hi['success_rate_pct']:.0f} %, lift-off {lo['mean_liftoff_steps']:.2f} -> "
          f"{hi['mean_liftoff_steps']:.2f}, water {lo['throughput_g_s']:.1f} -> {hi['throughput_g_s']:.1f} g/s")
    # there is lift-off to remove at 17.5 N, and the 72 N reserve removes all of it
    assert lo["liftoff_free_pct"] < 100.0 and lo["mean_liftoff_steps"] > 0.0
    assert hi["liftoff_free_pct"] == 100.0 and hi["mean_liftoff_steps"] == 0.0
    # strict success is unchanged and stall-bound at both margins
    assert hi["success_rate_pct"] == lo["success_rate_pct"]
    assert lo["stall_free_pct"] == lo["success_rate_pct"] and hi["stall_free_pct"] == hi["success_rate_pct"]
    assert hi["P_elec_mean_W"] > lo["P_elec_mean_W"]                                  # the reserve costs power
    cmp_ = cb["comparison_closed_form_bound_vs_17p5"]
    assert cmp_["success_rate_pct_change"] == hi["success_rate_pct"] - lo["success_rate_pct"] == 0.0
    # lift-off IS eliminated and strict success does not change
    assert cmp_["cobble_impact_liftoff_eliminated"] is True


def test_cobble_bound_outcome_stated_in_manuscript():
    """The manuscript states the measured outcome: lift-off is eliminated, strict success does not change."""
    _require_manuscript()
    tex = _tex()
    assert "Lift-off is eliminated" in tex and "Strict success does not change" in tex
    assert "Lift-off is \\emph{not} eliminated" not in tex


_COLLECT_PLUGIN = r'''
import json, sys
class P:
    def __init__(self): self.items = []
    def pytest_collection_modifyitems(self, items):
        for it in items:
            self.items.append([it.nodeid.split("::")[0], it.get_closest_marker("skip") is not None])
p = P()
import pytest
rc = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "tests"], plugins=[p])
json.dump(p.items, open(sys.argv[1], "w"))
'''


NOT_IN_TABLE = ("test_learned_policy_pipeline.py", "test_learned_policy_manuscript.py")     # superseded study, every test skipped


def test_table3_test_counts_sum_to_suite_total():
    _require_manuscript()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "items.json")
        script = os.path.join(td, "collect.py")
        open(script, "w").write(_COLLECT_PLUGIN)
        r = subprocess.run([sys.executable, script, out], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert os.path.isfile(out), r.stdout[-2000:] + r.stderr[-2000:]
        items = json.load(open(out))
    per = {}
    for f, skipped in items:
        name = os.path.basename(f)
        a, s = per.get(name, (0, 0))
        per[name] = (a + (not skipped), s + skipped)
    body = _body(open(os.path.join(PAPER, "supplementary.tex"), encoding="utf-8").read())
    tab = body[body.index("\\label{S:tab:tests}"):]
    tab = tab[:tab.index("\\end{tabular}")]
    assert all(per.pop(f)[0] == 0 for f in NOT_IN_TABLE if f in per), "a test of the superseded study is active"
    rows = re.findall(r"\\texttt\{(test\\_[a-z0-9\\_]+)\.py\}[^&]*& (\d+) & (\d+) & (\d+) \\\\", tab)
    got = {r[0].replace("\\_", "_") + ".py": (int(r[1]), int(r[2])) for r in rows}
    tot = re.search(r"Total & (\d+) & (\d+) & (\d+) \\\\", tab)
    print(f"\n[MS-5] suite per file {per}")
    assert got == per, f"tab:tests {got} != collected {per}"
    assert tot, "Total row missing"
    n_act, n_skip = sum(a for a, _ in per.values()), sum(s for _, s in per.values())
    assert (int(tot.group(1)), int(tot.group(2))) == (n_act, n_skip)
    assert sum(a for a, _ in got.values()) == int(tot.group(1)) and sum(s for _, s in got.values()) == int(tot.group(2))
    # public clone column: never more than the full tree, and it adds up
    assert all(int(r[3]) <= int(r[1]) for r in rows) and sum(int(r[3]) for r in rows) == int(tot.group(3))


def _members():
    out = []
    for doc in ("main.tex", "supplementary.tex"):       # the supplementary is a second top-level document
        body = _body(open(os.path.join(PAPER, doc), encoding="utf-8").read())
        figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
        inputs = [f if f.endswith(".tex") else f + ".tex" for f in re.findall(r"\\(?:input|include)\{([^}]+)\}", body)]
        bibs = [b + ".bib" for b in re.findall(r"\\bibliography\{([^}]+)\}", body)]
        out += [doc] + bibs + inputs + figs
    return list(dict.fromkeys(out))


def test_overleaf_zip_complete(tmp_path):
    _require_manuscript()
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_overleaf_bundle
    built = str(tmp_path / "geocryo_dig_optionb_overleaf.zip")
    build_overleaf_bundle.build(bundle_dir=str(tmp_path / "overleaf_bundle"), zip_path=built)
    members = _members()
    # the paper/ zip is a local build product (not committed)
    zips = [built] + ([ZIP] if os.path.isfile(ZIP) else [])
    for zp in zips:
        assert os.path.isfile(zp), zp
        with zipfile.ZipFile(zp) as z:
            names = set(z.namelist())
            assert not [m for m in members if m not in names], f"{zp}: missing members"
            for m in members:
                assert z.read(m) == open(os.path.join(PAPER, m), "rb").read(), f"{zp}: {m} differs"
            assert z.testzip() is None
