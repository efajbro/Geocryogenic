"""
Factor-of-10 strength scale-transfer sensitivity of the 8 deterministic controllers.

Every scenario's soil cohesion is multiplied by m (Regime 1: cohesion_dry; Regime 2: cohesion_initial, so
c(T_0, w_0) = m c_0) over a sweep spanning a factor of 10, default m in {0.3, 1.0, 3.0}. Everything else (strength
model temperature / ice dependence, friction angle, density, cobble multipliers, controller design constants, plant,
sensor-noise seed 7) is unchanged. The benchmark of scripts/run_optionb_benchmark.py (coupled rover dynamics ON,
opposing front/rear centreline drums, strict success metric) is re-run for every controller at every multiplier.

Reported (benchmarks/results/optionb_scale_transfer_sensitivity.json): per regime, multiplier and controller the
summary metrics and per-scenario values; Spearman rho AND Kendall tau of the controller ranking between every pair of
multipliers (per metric, N = 8 controllers) and of the pooled controller x scenario values; and an explicit list of
EVERY pairwise controller rank flip between any two multipliers (per metric). Correlations that are undefined
because one ranking is constant (e.g. all controllers have zero stalls) are stored as null with the reason, never as
NaN.

Usage (CPU; parts can run in parallel processes):
    python3 scripts/scale_transfer_sensitivity.py --regime 2 --multiplier 0.3 --controllers ...
    python3 scripts/scale_transfer_sensitivity.py --merge
    python3 scripts/scale_transfer_sensitivity.py --smoke --out /tmp/x.json     (2 scenarios, plumbing check only)
"""
import argparse
import datetime
import glob
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import scipy.stats

import run_optionb_benchmark as ob

DEFAULT_MULTIPLIERS = (0.3, 1.0, 3.0)
NOISE_SEED = ob.NOISE_SEEDS[0]
TIE_REL_TOL = 0.02          # a rank flip counts only if the pair differs by > 2 % (relative) at BOTH ends
N_BOOT = 2000
BOOT_SEED = 12345
METRICS = {   # summary metric -> (per-episode field, direction: +1 larger is better)
    "throughput_g_s": ("throughput_g_s", +1),
    "regolith_rate_g_s": ("regolith_rate_g_s", +1),
    "water_rate_g_s": ("water_rate_g_s", +1),
    "stall_steps": ("stall_steps", -1),
    "liftoff_steps": ("liftoff_steps", -1),
    "success_rate_pct": ("success", +1),
    "escaped_water_mg": ("escaped_water_mg", -1),
    "T_s_max_K": ("T_s_max_K", -1),
    "P_elec_mean_W": ("P_elec_mean_W", -1),
}
PART_DIR = os.path.join(ob.OUT_DIR, ".optionb_scale_parts")
OUT_JSON = os.path.join(ob.OUT_DIR, "optionb_scale_transfer_sensitivity.json")


def run_part(regime: int, m: float, keys, n: int, out_dir=PART_DIR):
    os.makedirs(out_dir, exist_ok=True)
    sm, ref = ob.strength()
    sc = ob.scenarios(regime, n, cohesion_multiplier=m)
    for key in keys:
        t0 = time.time()
        r = ob.evaluate(sc, key, regime, NOISE_SEED, sm, ref)
        e = {"regime": regime, "multiplier": m, "controller": key, "n_scenarios": n,
             "per_scenario": {k: r[f].tolist() for k, (f, _) in METRICS.items()}, "runtime_s": time.time() - t0}
        e["summary"] = {k: float(np.mean(v)) * (100.0 if k == "success_rate_pct" else 1.0)
                        for k, v in e["per_scenario"].items()}
        e["summary"].update({"liftoff_free_pct": float(np.mean(r["liftoff_steps"] == 0) * 100.0),
                             "liftoff_episodes": int(np.sum(r["liftoff_steps"] > 0)),
                             "stall_episodes": int(np.sum(r["stall_steps"] > 0)),
                             "melt_episodes": int(np.sum(r["melt"] > 0.5))})
        with open(os.path.join(out_dir, f"r{regime}_m{m}_{key}.json"), "w") as f:
            json.dump(e, f)
        print(f"  R{regime} x{m} {key}: regolith {e['summary']['regolith_rate_g_s']:.1f} g/s, water "
              f"{e['summary']['water_rate_g_s']:.2f} g/s, success "
              f"{e['summary']['success_rate_pct']:.0f}%, stall eps {e['summary']['stall_episodes']}, liftoff eps "
              f"{e['summary']['liftoff_episodes']} ({e['runtime_s']:.0f} s)", flush=True)


def _corr(fn, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"value": None, "p": None, "undefined_reason": "constant input (all values tied)"}
    r = fn(a, b)
    return {"value": float(r.statistic if hasattr(r, "statistic") else r.correlation), "p": float(r.pvalue)}


def _rel_gap(x, y):
    return abs(x - y) / max(abs(x), abs(y), 1e-12)


def _boot_ci(points, a, b, keys, metric, fn):
    """95 % percentile bootstrap CI of the controller-ranking correlation between multipliers a and b, resampling
    scenarios (same resample for every controller and both multipliers)."""
    pa = np.array([points[a][k]["per_scenario"][metric] for k in keys], float)    # [K, n]
    pb = np.array([points[b][k]["per_scenario"][metric] for k in keys], float)
    n = pa.shape[1]
    rng = np.random.default_rng(BOOT_SEED)
    vals, undefined = [], 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        va, vb = pa[:, idx].mean(1), pb[:, idx].mean(1)
        if np.ptp(va) == 0 or np.ptp(vb) == 0:
            undefined += 1
            continue
        r = fn(va, vb)
        v = float(r.statistic if hasattr(r, "statistic") else r.correlation)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"ci95": None, "n_boot": N_BOOT, "n_undefined": undefined}
    return {"ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n_boot": N_BOOT,
            "n_undefined": undefined}


def _ranking(vals: dict, direction: int) -> list:
    return sorted(vals, key=lambda k: -direction * vals[k])


def analyse(points: dict, keys) -> dict:
    """points[m][controller] = part dict."""
    ms = sorted(points, key=float)
    out = {"spearman_controller_ranking": {}, "kendall_controller_ranking": {}, "spearman_pooled_per_scenario": {},
           "kendall_pooled_per_scenario": {}, "rank_flips": {}, "rank_flips_tie_tolerant": {}, "rankings": {},
           "tie_tolerance_relative": TIE_REL_TOL,
           "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "resampling": "scenarios (paired across controllers and "
                                                                           "multipliers), percentile 95 % CI"}}
    for metric, (_, direction) in METRICS.items():
        vals = {m: {k: points[m][k]["summary"][metric] for k in keys} for m in ms}
        out["rankings"][metric] = {f"x{m}": _ranking(vals[m], direction) for m in ms}
        for d in ("spearman_controller_ranking", "kendall_controller_ranking", "spearman_pooled_per_scenario",
                  "kendall_pooled_per_scenario"):
            out[d][metric] = {}
        flips, flips_tt = [], []
        for a, b in itertools.combinations(ms, 2):
            tag = f"x{a}_vs_x{b}"
            va = [vals[a][k] for k in keys]; vb = [vals[b][k] for k in keys]
            out["spearman_controller_ranking"][metric][tag] = _corr(scipy.stats.spearmanr, va, vb)
            out["kendall_controller_ranking"][metric][tag] = _corr(scipy.stats.kendalltau, va, vb)
            out["spearman_controller_ranking"][metric][tag]["bootstrap"] = _boot_ci(points, a, b, keys, metric,
                                                                                    scipy.stats.spearmanr)
            out["kendall_controller_ranking"][metric][tag]["bootstrap"] = _boot_ci(points, a, b, keys, metric,
                                                                                   scipy.stats.kendalltau)
            pa = np.concatenate([points[a][k]["per_scenario"][metric] for k in keys])
            pb = np.concatenate([points[b][k]["per_scenario"][metric] for k in keys])
            out["spearman_pooled_per_scenario"][metric][tag] = _corr(scipy.stats.spearmanr, pa, pb)
            out["kendall_pooled_per_scenario"][metric][tag] = _corr(scipy.stats.kendalltau, pa, pb)
            for i, j in itertools.combinations(keys, 2):
                da = direction * (vals[a][i] - vals[a][j]); db = direction * (vals[b][i] - vals[b][j])
                if da * db < 0:                       # strict order reversal (ties are not counted as flips)
                    f_ = {"multipliers": tag, "pair": [i, j],
                          f"better_at_x{a}": i if da > 0 else j, f"better_at_x{b}": i if db > 0 else j,
                          f"values_x{a}": [vals[a][i], vals[a][j]], f"values_x{b}": [vals[b][i], vals[b][j]],
                          f"rel_gap_x{a}": _rel_gap(vals[a][i], vals[a][j]), f"rel_gap_x{b}": _rel_gap(vals[b][i], vals[b][j])}
                    flips.append(f_)
                    if _rel_gap(vals[a][i], vals[a][j]) > TIE_REL_TOL and _rel_gap(vals[b][i], vals[b][j]) > TIE_REL_TOL:
                        flips_tt.append(f_)
        out["rank_flips"][metric] = {"n_flips": len(flips), "flips": flips,
                                     "definition": "strict order reversal (exact ties are not flips)"}
        out["rank_flips_tie_tolerant"][metric] = {
            "n_flips": len(flips_tt), "flips": flips_tt,
            "definition": f"order reversal with a relative difference > {100 * TIE_REL_TOL:g} % at BOTH multipliers"}
    return out


def merge(out_path=OUT_JSON, part_dir=PART_DIR, smoke=False):
    parts = [json.load(open(p)) for p in glob.glob(os.path.join(part_dir, "*.json"))]
    regs = sorted({p["regime"] for p in parts})
    res = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "generated_unix": time.time(),
           "option_b_phase": "3A", "smoke_test_only": smoke, "sensor_noise_seed": NOISE_SEED,
           "controllers": ob.KEYS, "learned_policies_used": False, "enable_rover_dynamics": True,
           "perturbation": "soil cohesion of every scenario multiplied by m (Regime 1 cohesion_dry, Regime 2 "
                           "cohesion_initial); strength-model temperature/ice dependence, friction angle, density, "
                           "cobble multipliers, controller constants and plant unchanged",
           "regimes": {}}
    for reg in regs:
        pts = {}
        for p in parts:
            if p["regime"] == reg:
                pts.setdefault(str(p["multiplier"]), {})[p["controller"]] = p
        complete = [m for m in sorted(pts, key=float) if all(k in pts[m] for k in ob.KEYS)]
        res["regimes"][str(reg)] = {
            "multipliers": [float(m) for m in complete],
            "strength_span_factor": float(max(map(float, complete)) / min(map(float, complete))) if complete else None,
            "n_scenarios": parts[0]["n_scenarios"],
            "points": {m: {k: {"summary": pts[m][k]["summary"], "per_scenario": pts[m][k]["per_scenario"],
                               "runtime_s": pts[m][k]["runtime_s"]} for k in ob.KEYS} for m in complete},
            "analysis": analyse({m: pts[m] for m in complete}, ob.KEYS),
            "runtime_s_total": float(sum(pts[m][k]["runtime_s"] for m in complete for k in ob.KEYS)),
        }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=int, choices=(1, 2), default=2)
    ap.add_argument("--multiplier", type=float, nargs="*", default=list(DEFAULT_MULTIPLIERS))
    ap.add_argument("--controllers", nargs="*", default=ob.KEYS)
    ap.add_argument("--n", type=int, default=ob.N_SCEN)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 scenarios into a scratch part dir (plumbing check only)")
    ap.add_argument("--out", default=OUT_JSON)
    a = ap.parse_args()
    if a.merge:
        merge(a.out)
        return
    if a.smoke:
        d = os.path.join("/tmp", "optionb_scale_smoke")
        for m in a.multiplier:
            run_part(a.regime, m, a.controllers, 2, out_dir=d)
        merge(a.out, d, smoke=True)
        return
    for m in a.multiplier:
        run_part(a.regime, m, a.controllers, a.n)


if __name__ == "__main__":
    main()
