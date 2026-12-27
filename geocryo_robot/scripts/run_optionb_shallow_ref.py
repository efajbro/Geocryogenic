#!/usr/bin/env python3
"""
GeoCryo-Dig - shallow-reference adaptive controllers.

fixed_conservative differs from the adaptive controllers in two ways: its control law (none) and its operating point
(depth reference min(0.35 d_target, 15 mm) instead of d_target). This experiment gives the adaptive controllers 3c
(mhe_p_cobble_guard), 4 (mhe_qpcbf) and 7 (mpc_n5) the operating point of controller 1 and changes nothing else (same
plant, scenarios, noise seeds, limits and gains), so that
  * shallow adaptive vs fixed_conservative   isolates the CONTROL LAW at a common operating point, and
  * shallow vs nominal of the same controller isolates the OPERATING POINT at a common control law.
Primary draw: 5 noise seeds x 50 scenarios, Wilcoxon / Hodges-Lehmann / McNemar with Holm-Bonferroni per family
(run_optionb_benchmark.paired). Draw 2 (scenario seeds 3026 / 3027, noise seed 7): exact McNemar tests on the 50
scenarios and Wilcoxon signed-rank tests, Holm-Bonferroni per family.

Run (per-seed chunks may run in parallel; the nominal parts of run_optionb_benchmark.py are needed by --merge):
  python3 scripts/run_optionb_benchmark.py --regime 2 --controllers mhe_qpcbf --seeds 7 --depth-ref shallow [--draw 2]
  python3 scripts/run_optionb_benchmark.py --assemble --depth-ref shallow [--draw 2]
  python3 scripts/run_optionb_shallow_ref.py --regime 1 [--controllers mhe_qpcbf ...] [--draw 2]   (unchunked)
  python3 scripts/run_optionb_shallow_ref.py --merge        -> benchmarks/results/optionb_shallow_ref.json
"""
import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import run_optionb_benchmark as ob                                                                          # noqa: E402

PHASE = "4"
OUT = os.path.join(ob.OUT_DIR, "optionb_shallow_ref.json")
SHALLOW_KEYS = ("mhe_p_cobble_guard", "mhe_qpcbf", "mpc_n5")
REF = "fixed_conservative"


def _load(part_dir, keys):
    """{regime: {controller: part}}; parts computed on an older plant version are refused, not merged."""
    P = {1: {}, 2: {}}
    for p in sorted(glob.glob(os.path.join(part_dir, "r*_*.json"))):
        with open(p) as f:
            d = json.load(f)
        if d["controller"] not in keys:
            continue
        if d.get("option_b_phase") != PHASE:
            raise SystemExit(f"{p} was not computed by the Phase {PHASE} benchmark; regenerate it before merging")
        P[d["regime"]][d["controller"]] = d
    return P


def _family(pairs):
    """Holm-Bonferroni over one family {controller: paired statistics}: every metric plus the McNemar majority test."""
    tests = [(c, m) for c in pairs for m in list(ob.PAIRED_METRICS) + ["success_mcnemar_exact_majority"]]
    raw = [pairs[c][m]["wilcoxon_p_seed_averaged"] if m in ob.PAIRED_METRICS else pairs[c][m]["p_value"] for c, m in tests]
    for (c, m), p in zip(tests, ob.holm(raw)):
        e = pairs[c][m]
        e["p_holm"] = p
        if m in ob.PAIRED_METRICS:
            e["significant_holm_and_practical"] = bool(p < 0.05 and not e["practically_negligible"])
    return {"n_tests": len(tests), "comparisons": pairs}


def _one_seed(part):
    """single-seed (draw 2) per-episode arrays and summary"""
    pe = {k: np.asarray(v, float) for k, v in part["seeds"][str(ob.NOISE_SEEDS[0])]["per_episode"].items()}
    summ = {"success_rate_pct": float(np.mean(pe["success"] > 0.5) * 100.0),
            "liftoff_free_pct": float(np.mean(pe["liftoff_steps"] == 0) * 100.0),
            "liftoff_episodes": int(np.sum(pe["liftoff_steps"] > 0)), "liftoff_steps": float(np.mean(pe["liftoff_steps"])),
            "stall_free_pct": float(np.mean(pe["stall_steps"] == 0) * 100.0),
            "overtemp_free_pct": float(np.mean(pe["overtemp_steps"] == 0) * 100.0),
            "immobilised_episodes": int(np.sum(pe["immobilised"] > 0.5)),
            "regolith_rate_g_s": float(np.mean(pe["regolith_rate_g_s"])),
            "water_rate_g_s": float(np.mean(pe["water_rate_g_s"]))}
    return pe, summ


def _draw2_family(ref_pe, others):
    """exact McNemar (success) and Wilcoxon (lift-off steps, regolith rate) of a reference against each controller,
    Holm-Bonferroni over the family"""
    out, tests = {}, []
    for k, pe in others.items():
        mc = ob.rpb.mcnemar_exact(ref_pe["success"] > 0.5, pe["success"] > 0.5)
        e = {"success_mcnemar_exact": mc}
        for m in ("liftoff_steps", "regolith_rate_g_s"):
            e[m] = ob.rpb.paired_wilcoxon(ref_pe[m], pe[m])
        out[k] = e
        tests += [(k, "success_mcnemar_exact"), (k, "liftoff_steps"), (k, "regolith_rate_g_s")]
    for (k, m), p in zip(tests, ob.holm([out[k][m]["p_value"] for k, m in tests])):
        out[k][m]["p_holm"] = p
    return {"n_tests": len(tests), "comparisons": out}


def merge():
    shallow = _load(ob.PART_DIR_SHALLOW, SHALLOW_KEYS)
    nominal = _load(ob.PART_DIR, (REF,) + SHALLOW_KEYS)
    out = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": PHASE,
           "depth_reference": "min(0.35 d_target, 15 mm), identical to fixed_conservative",
           "controllers": list(SHALLOW_KEYS), "reference_controller": REF,
           "scenario_seeds": ob.SCENARIO_SEEDS, "sensor_noise_seeds": ob.NOISE_SEEDS, "n_scenarios": ob.N_SCEN,
           "sign_convention": "paired difference = reference minus other; the reference is named in each family",
           "regimes": {}}
    for reg in (1, 2):
        S, N = shallow[reg], nominal[reg]
        missing = [k for k in SHALLOW_KEYS if k not in S or k not in N] + ([] if REF in N else [REF])
        if missing:
            raise SystemExit(f"regime {reg}: missing parts for {missing}")
        law = {k: ob.paired({"ref": N[REF], "o": S[k]}, "ref", "o") for k in SHALLOW_KEYS}
        point = {k: ob.paired({"ref": S[k], "o": N[k]}, "ref", "o") for k in SHALLOW_KEYS}
        out["regimes"][str(reg)] = {
            "name": ob.REGIMES[reg]["name"],
            REF: ob.summarize(N[REF]),
            "nominal": {k: ob.summarize(N[k]) for k in SHALLOW_KEYS},
            "shallow": {k: ob.summarize(S[k]) for k in SHALLOW_KEYS},
            "control_law_effect": dict(_family(law), reference=REF, other="shallow adaptive controller"),
            "operating_point_effect": dict(_family(point), reference="shallow adaptive controller",
                                           other="the same controller at the nominal depth reference")}
    sh2 = _load(ob.PART_DIR_SHALLOW_DRAW2, SHALLOW_KEYS)
    nom2 = _load(ob.PART_DIR_DRAW2, (REF,) + SHALLOW_KEYS)
    d2 = {"scenario_seeds": ob.SCENARIO_SEEDS_DRAW2, "noise_seed": ob.NOISE_SEEDS[0], "regimes": {}}
    for reg in (1, 2):
        S, N = sh2[reg], nom2[reg]
        missing = [k for k in SHALLOW_KEYS if k not in S or k not in N] + ([] if REF in N else [REF])
        if missing:
            raise SystemExit(f"draw 2, regime {reg}: missing parts for {missing}")
        ref_pe, ref_s = _one_seed(N[REF])
        sp = {k: _one_seed(S[k]) for k in SHALLOW_KEYS}
        npe = {k: _one_seed(N[k]) for k in SHALLOW_KEYS}
        law = _draw2_family(ref_pe, {k: sp[k][0] for k in SHALLOW_KEYS})
        point = {"n_tests": 0, "comparisons": {}}
        tests = []
        for k in SHALLOW_KEYS:
            fam = _draw2_family(sp[k][0], {k: npe[k][0]})["comparisons"][k]
            point["comparisons"][k] = fam
            tests += [(k, m) for m in fam]
        for (k, m), p in zip(tests, ob.holm([point["comparisons"][k][m]["p_value"] for k, m in tests])):
            point["comparisons"][k][m]["p_holm"] = p
        point["n_tests"] = len(tests)
        d2["regimes"][str(reg)] = {REF: ref_s, "nominal": {k: npe[k][1] for k in SHALLOW_KEYS},
                                   "shallow": {k: sp[k][1] for k in SHALLOW_KEYS},
                                   "control_law_effect": dict(law, reference=REF, other="shallow adaptive controller"),
                                   "operating_point_effect": dict(point, reference="shallow adaptive controller",
                                                                  other="the same controller at the nominal depth reference")}
    out["draw2"] = d2
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", type=int, choices=(1, 2))
    ap.add_argument("--controllers", nargs="*", default=list(SHALLOW_KEYS), choices=list(ob.ADAPTIVE_KEYS))
    ap.add_argument("--draw", type=int, choices=(1, 2), default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    elif a.regime is None:
        ap.error("--regime or --merge is required")
    else:
        ob.run_part(a.regime, a.controllers, draw=a.draw, depth_ref="shallow")


if __name__ == "__main__":
    main()
