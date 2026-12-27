"""
Final-artefact gates of the learned-policy manuscript.

  1. regime2_extrapolation_sensitivity.json is valid and fresh: written after the script and the benchmark inputs
     it depends on, contains the nominal_1x / flat_0x / steep_2x strength models for every controller, finite
     Spearman correlations and no NaN anywhere.
  2. scripts/check_manuscript_consistency.py passes with 100% of its checks (every number in paper/main.tex
     recomputed from the learned-policy benchmark JSON files).
  3. paper/main.tex contains no superseded numbers or statements.
  4. paper/geocryo_dig_overleaf.zip contains main.tex,
     geocryo_dig.bib, every \\input fragment and every figure of the manuscript, byte-identical to paper/.
"""
import json
import math
import os
import re
import subprocess
import sys
import zipfile

import pytest

# The learned-policy manuscript and its benchmark JSONs are not distributed with this code.
pytestmark = pytest.mark.skip(reason="learned-policy manuscript gates: manuscript and benchmark JSONs not distributed")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "benchmarks", "results")
PAPER = os.path.join(ROOT, "paper")
EXTRAP_JSON = os.path.join(RES, "regime2_extrapolation_sensitivity.json")
MODELS = ("nominal_1x", "flat_0x", "steep_2x")
ZIP = os.path.join(PAPER, "geocryo_dig_overleaf.zip")


def _walk_numbers(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_numbers(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        yield path, obj


def test_extrapolation_sensitivity_json_valid():
    assert os.path.isfile(EXTRAP_JSON), "run scripts/extrapolation_sensitivity.py"
    d = json.load(open(EXTRAP_JSON))
    # freshness: generated after the script and after every input it depends on
    deps = [os.path.join(ROOT, "scripts", "extrapolation_sensitivity.py"),
            os.path.join(ROOT, "run_paper_benchmarks.py"),
            os.path.join(ROOT, "physics", "rover_dynamics.py"),
            os.path.join(RES, "regime2_thermal_stress.json")]
    deps += [os.path.join(ROOT, "brain", "checkpoints", f"{fam}_seed{s}.pt")
             for fam in ("recurrent_ppo", "mlp_ppo", "cbf_rppo") for s in (42, 43, 44)]
    newest = max(os.path.getmtime(p) for p in deps if os.path.exists(p))
    assert d["generated_unix"] >= newest - 1.0, "extrapolation JSON is older than one of its inputs"
    assert abs(os.path.getmtime(EXTRAP_JSON) - d["generated_unix"]) < 3600.0
    assert d["pillar"] == 4 and d["enable_rover_dynamics"] is True
    # the three strength models, for every Regime-2 controller of the study
    assert tuple(d["models"]) == MODELS or set(d["models"]) == set(MODELS)
    assert d["slope_factor_above_200K"] == {"nominal_1x": 1.0, "flat_0x": 0.0, "steep_2x": 2.0}
    assert set(d["controller_short"].values()) >= {"3", "3c", "3d", "4", "5", "5c", "7"}
    for key in d["controller_keys"]:
        c = d["controllers"][key]
        for m in MODELS:
            assert m in c, f"{key}: model {m} missing"
            for metric in ("throughput_mean_g_s", "stall_steps_per_50_scenarios", "escaped_water_mean_mg",
                           "T_surface_max_K", "success_rate_pct"):
                assert math.isfinite(c[m][metric]), f"{key}/{m}/{metric} not finite"
            assert c[m]["n_episodes"] == 150
            assert 0.0 < c[m]["frac_surface_evals_above_200K"] < 1.0
    # finite Spearman correlations for every metric and model pair
    pairs = {"nominal_1x_vs_flat_0x", "nominal_1x_vs_steep_2x", "flat_0x_vs_steep_2x"}
    for block in ("spearman_controller_ranking", "spearman_pooled_per_scenario"):
        for metric, dd in d[block].items():
            assert set(dd) == pairs, f"{block}/{metric}: pairs {set(dd)}"
            for pair, v in dd.items():
                assert math.isfinite(v["rho"]) and -1.0 <= v["rho"] <= 1.0, f"{block}/{metric}/{pair}"
    assert math.isfinite(d["spearman_controller_ranking_min_rho"])
    # the nominal model reproduces the published Regime-2 benchmark
    assert d["nominal_reproduces_published"]["max_abs_deviation"] < 1e-2
    # no NaN / inf anywhere in the file
    bad = [p for p, v in _walk_numbers(d) if not math.isfinite(v)]
    assert not bad, f"non-finite values: {bad[:5]}"


def test_manuscript_consistency_passes_100pct():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_manuscript_consistency.py")],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    tail = r.stdout[-3000:]
    assert r.returncode == 0, f"consistency checker failed:\n{tail}\n{r.stderr[-2000:]}"
    m = re.search(r"SUMMARY: (\d+)/(\d+) checks passed \(([\d.]+)%\)", r.stdout)
    assert m, tail
    passed, total = int(m.group(1)), int(m.group(2))
    assert passed == total and total >= 150 and m.group(3) == "100.0", tail


def test_no_stale_legacy_numbers_in_main_tex():
    tex = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
    for s in ("15 360", "15360", "\\num{15360}", "no back-propagation through time", "training script was not re-run",
              "164.0", "232.66", "16.7\\%", "965.6", "198.0",
              "Outside this envelope no result in this paper applies", "prescribed kinematic trench"):
        assert s not in tex, f"superseded content in paper/main.tex: '{s}'"
    # the replacement content is there
    assert "\\num{1507328}" in tex and "BPTT" in tex and "Tier~2" in tex


def _manuscript_members():
    tex = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
    body = re.sub(r"(?<!\\)%.*", "", tex)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    inputs = [f if f.endswith(".tex") else f + ".tex" for f in re.findall(r"\\(?:input|include)\{([^}]+)\}", body)]
    bibs = [b + ".bib" for b in re.findall(r"\\bibliography\{([^}]+)\}", body)]
    return ["main.tex"] + bibs + inputs + figs


def test_overleaf_zip_complete():
    assert os.path.isfile(ZIP), "run scripts/build_overleaf_bundle.py"
    members = _manuscript_members()
    assert "geocryo_dig.bib" in members and len([m for m in members if m.startswith("figures/")]) >= 6
    zips = [ZIP]
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            names = set(z.namelist())
            missing = [m for m in members if m not in names]
            assert not missing, f"{zp}: missing {missing}"
            for m in members:
                assert z.read(m) == open(os.path.join(PAPER, m), "rb").read(), f"{zp}: {m} differs from paper/{m}"
            assert z.testzip() is None
