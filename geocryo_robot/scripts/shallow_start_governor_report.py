#!/usr/bin/env python3
"""
Merge the part files of scripts/run_shallow_start_governor.py into benchmarks/results/shallow_start_governor.json and print
the report tables. Every number is computed from result files; --before DIR is the earlier copy of benchmarks/results.

  python3 scripts/shallow_start_governor_report.py --before DIR
"""
import argparse
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np                                                                                          # noqa: E402

import run_shallow_start_governor as p7                                                                                    # noqa: E402
import run_phase_map as pm                                                                                  # noqa: E402
from run_shallow_start_governor import ob, CTRL1, CTRL4, SHALLOW, RG, RG2, C3, OWN, DEPTHS_MM, COBBLES, COHESIONS, SEEDS    # noqa: E402

OUT = os.path.join(ob.OUT_DIR, "shallow_start_governor.json")
FRONTIER_MM = tuple(d for d in DEPTHS_MM if d <= 30)
T_LIMIT_K = 220.0
NAME = {CTRL1: "1", C3: "3c", p7.C3S: "3c-shallow", CTRL4: "4", SHALLOW: "4-shallow", RG: "4-RG", RG2: "4-RG2"}


def load():
    rows = []
    for n in p7.all_batches():
        J = json.load(open(p7.part_path(n)))
        if not n.startswith("dev_") and "rg2" in n:
            assert J["selected2"] == p7.SELECTED2, f"{n}: run with other parameters"
        rows += J["rows"]
    return rows


def label(b):
    return NAME[b["ctrl"]] + (f"@{b['depth_mm']}mm" if b["depth_mm"] is not None else "")


def group(rows, stage, reg, **kw):
    """{label: {field: [noise seeds, 50]}} for the blocks of one stage"""
    g = {}
    for r in rows:
        b = r["block"]
        if r["stage"] == stage and b["regime"] == reg and all(b[k] == v for k, v in kw.items()):
            g.setdefault(label(b), []).append(r["per_episode"])
    keys = p7.KEEP
    return {k: {f: np.array([e[f] for e in v], float) for f in keys} for k, v in g.items()}


def summ(a):
    s = pm.summary(a)
    mech = (a["stall_steps"] == 0) & (a["liftoff_steps"] == 0)
    s.update({"n_noise_seeds": int(a["success"].shape[0]), "mechanical_success_pct": float(mech.mean() * 100),
              "success_below_220K_pct": float((mech & (a["T_s_max_K"] < T_LIMIT_K)).mean() * 100),
              "immobilised_pct": float((a["immobilised"] > 0.5).mean() * 100),
              "vapor_loss_mg_per_episode": float(a["escaped_water_mg"].mean()),
              "water_g_per_episode": float(a["water_g"].mean()),
              "net_water_g_per_episode": float((a["water_g"] - a["escaped_water_mg"] / 1e3).mean()),
              "vapor_loss_over_water_ppm": float(a["escaped_water_mg"].sum() / 1e3 / a["water_g"].sum() * 1e6)})
    return s


def paired(own, const):
    """4-RG2 against every constant depth: exact McNemar on the seed-majority success and Wilcoxon on the seed-mean water
    rate; one Holm family over both tests and every constant depth."""
    out, raw = {}, []
    for k, a in const.items():
        c = pm.compare(own, a)
        w = ob.rpb.paired_wilcoxon(own["water_rate_g_s"].mean(0), a["water_rate_g_s"].mean(0))
        out[k] = {"success_difference_pct": c["success_difference_pct"], "success_difference_ci95_pct": c["success_difference_ci95_pct"],
                  "water_difference_g_s": c["water_difference_g_s"], "water_difference_ci95_g_s": c["water_difference_ci95_g_s"],
                  "dominates": c["dominates"], "dominated": c["dominated"],
                  "mcnemar": c["mcnemar"]["majority_over_seeds"], "wilcoxon_water_p": w["p_value"]}
        raw += [out[k]["mcnemar"]["p_value"], w["p_value"]]
    adj = ob.holm(raw)
    for i, k in enumerate(out):
        out[k]["mcnemar_p_holm"], out[k]["wilcoxon_water_p_holm"] = adj[2 * i], adj[2 * i + 1]
    return out, len(raw)


def verdict(g):
    const = {k: v for k, v in g.items() if "@" in k and int(k.split("@")[1][:-2]) in FRONTIER_MM}
    own = g["4-RG2"]
    cmp_, m = paired(own, const)
    gap = {t: pm.hull_gap(own, [v for k, v in const.items() if t == "both" or k.startswith(t + "@")]) for t in ("1", "4", "both")}
    lo = gap["both"]["ci95_pct"]
    return {"paired": cmp_, "holm_family_size": m, "frontier_gap": gap,
            "dominates_every_constant_depth": all(c["dominates"] for c in cmp_.values()),
            "constant_depths_dominating_4RG2": [k for k, c in cmp_.items() if c["dominated"]],
            "constant_depths_dominated_by_4RG2": [k for k, c in cmp_.items() if c["dominates"]],
            "above_frontier_significant": bool(lo is not None and gap["both"]["gap_pct"] is not None and lo[0] > 0)}


def boundary(tab):
    out = {}
    for c in ("1", "4"):
        s = {d: tab[f"{c}@{d}mm"]["strict_success_pct"] for d in DEPTHS_MM}
        bad = [d for d in DEPTHS_MM if s[d] < 100.0]
        out[c] = {"first_depth_below_100pct_mm": bad[0] if bad else None,
                  "deepest_depth_with_100pct_up_to_it_mm": max([d for d in DEPTHS_MM if not bad or d < bad[0]], default=None)}
    return out


def clip_stats(paths):
    out = {}
    for p in paths:
        J = json.load(open(p))
        for r in (J["rows"] if "rows" in J else [{"block": {"regime": int(os.path.basename(p)[1])}, "per_episode": J["per_episode"]}]):
            e = {k: np.asarray(r["per_episode"][k], float) for k in ("drum_mech_energy_J", "E_wheel_mech_J", "Q_soil_J", "E_soil_J", "E_soil_clip_J")}
            sup = e["drum_mech_energy_J"] + e["E_wheel_mech_J"]
            s = out.setdefault(f"R{r['block']['regime']}", {"n_episodes": 0, "episodes_with_clipping": 0, "clipped_over_supply_max_pct": 0.0,
                                                            "heat_over_supply_max": 0.0, "net_soil_work_over_supply_max": 0.0})
            s["n_episodes"] += int(sup.size)
            s["episodes_with_clipping"] += int((e["E_soil_clip_J"] > 0).sum())
            for k, v in (("clipped_over_supply_max_pct", 100 * e["E_soil_clip_J"] / sup), ("heat_over_supply_max", e["Q_soil_J"] / sup),
                         ("net_soil_work_over_supply_max", (e["E_soil_J"] - e["E_soil_clip_J"]) / sup)):
                s[k] = max(s[k], float(v.max()))
    return out


CANON = [".optionb_parts/seeds", ".optionb_parts_draw2/seeds", ".optionb_parts_shallow/seeds", ".optionb_parts_shallow_draw2/seeds",
         ".optionb_parts_rg/seeds"]


def eq3(before):
    canon = lambda base: [p for d in CANON for p in sorted(glob.glob(os.path.join(base, d, "r*.json")))]
    sweep = lambda base: sorted(glob.glob(os.path.join(base, ".phase_map_parts", "*.json")))
    out = {"canonical_before": clip_stats(canon(before)), "canonical_after": clip_stats(canon(ob.OUT_DIR)),
           "sweeps_before": clip_stats(sweep(before)), "sweeps_after": clip_stats(sweep(ob.OUT_DIR)),
           "shallow_start_blocks_after": clip_stats(sorted(glob.glob(os.path.join(p7.PART_DIR, "*.json"))))}
    F = {"strict_success_pct": lambda e: 100 * np.mean(e["success"]), "liftoff_free_pct": lambda e: 100 * np.mean(np.asarray(e["liftoff_steps"]) == 0),
         "stall_free_pct": lambda e: 100 * np.mean(np.asarray(e["stall_steps"]) == 0),
         "overtemp_free_pct": lambda e: 100 * np.mean(np.asarray(e["overtemp_steps"]) == 0),
         "water_rate_g_s": lambda e: np.mean(e["water_rate_g_s"]), "regolith_rate_g_s": lambda e: np.mean(e["regolith_rate_g_s"]),
         "specific_energy_J_g": lambda e: np.sum(e["electrical_energy_J"]) / np.sum(e["excavated_g"])}
    delta = {}
    for d in CANON:
        names = {}
        for p in sorted(glob.glob(os.path.join(ob.OUT_DIR, d, "r*.json"))):
            b = os.path.basename(p)
            cfg = b.rsplit("_s", 1)[0] + ("_draw2" if "draw2" in p else "_draw1") if d != CANON[4] else b[:2] + "_" + RG + ("_draw2" if "draw2" in b else "_draw1")
            names.setdefault(cfg + ("_shallow" if "shallow" in d else ""), []).append(b)
        for cfg, bs in names.items():
            v = [[json.load(open(os.path.join(base, d, b)))["per_episode"] for b in bs] for base in (before, ob.OUT_DIR)]
            delta[cfg] = {k: [float(np.mean([f(e) for e in x])) for x in v] for k, f in F.items()}
            delta[cfg]["episodes_success_changed"] = int(sum(np.sum(np.asarray(a["success"]) != np.asarray(b["success"])) for a, b in zip(*v)))
    out["canonical_before_after"] = delta
    # surge of scenario traces with the front drum on the cobble and below 0.5 rad/s
    tr = {}
    for tag, base in (("before", before), ("after", ob.OUT_DIR)):
        T = json.load(open(os.path.join(base, "optionb_fig5_trace.json")))["regimes"]
        for rg_, c in ((r, c) for r in T for c in T[r]["controllers"]):
            t = T[rg_]["controllers"][c]
            v, cob = np.array(t["v_act_m_s"], float), np.array(t["cobble_hit"], float) > 0
            dv = np.diff(v)
            big = np.abs(dv) > 1e-3
            alt = (np.sign(dv[:-2]) * np.sign(dv[1:-1]) < 0) & (np.sign(dv[1:-1]) * np.sign(dv[2:]) < 0) & big[:-2] & big[1:-1] & big[2:]
            tr.setdefault(tag, {})[f"R{rg_}_{c}"] = {"max_dv_on_cobble_mm_s": float(1e3 * np.abs(dv)[cob[1:]].max()) if cob[1:].any() else None,
                                                     "period2_events": [int(i) for i in np.nonzero(alt)[0]]}
    out["traces"] = tr
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    a = ap.parse_args()
    rows = load()
    tab = p7.dev_table()
    assert p7.select(tab) == p7.SELECTED2
    J = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "phase": "7A",
         "governor": {"key": RG2, "selected": p7.SELECTED2, "params": {f"R{r}": p7.rg2_params(r) for r in (1, 2)}, "development_seed": p7.DEV,
                      "grid": p7.GRID, "selection_rule": getattr(p7.rg, "SELECTION_RULE", None), "development_table": tab},
         "scenario_seeds": {"draw1": ob.SCENARIO_SEEDS, "draw2": ob.SCENARIO_SEEDS_DRAW2, "draw3": p7.DRAW3},
         "noise_seeds": {"draw1": list(SEEDS), "draw2": list(SEEDS[:1]), "draw3": list(SEEDS)},
         "verdict_criteria": "see the protocol in scripts/run_shallow_start_governor.py (written before the first 4-RG2 run)",
         "eq3_fix": eq3(a.before), "draws": {}, "stress": {}, "r1_boundary": {}}
    for reg in (1, 2):
        J["draws"][str(reg)] = {}
        for d in ("draw1", "draw2", "draw3"):
            g = group(rows, d, reg)
            J["draws"][str(reg)][d] = {"table": {k: summ(v) for k, v in g.items()}, "verdict": verdict(g)}
        S = J["stress"][str(reg)] = {"cobble": {}, "cohesion": {}}
        for st, vals in (("cobble", COBBLES), ("cohesion", COHESIONS)):
            for v in vals:
                g = group(rows, "draw1", reg) if (st, v) == ("cohesion", 1.0) else group(rows, st, reg, **{st: v})
                S[st][str(v)] = {k: summ(x) for k, x in g.items()}
    H = {k: summ(v) for k, v in group(rows, "hopper", 1).items()}
    N = J["draws"]["1"]["draw1"]["table"]
    J["r1_boundary"] = {"hopper_kg_per_drum": {"nominal": float(p7.rd.PAYLOAD_CAP_KG), "enlarged": p7.HOPPER_KG},
                        "nominal": {"table": N, "boundary": boundary(N)}, "enlarged": {"table": H, "boundary": boundary(H)},
                        "enlarged_verdict": verdict(group(rows, "hopper", 1))}
    J["r2_dual_thermal"] = {d: {k: {f: v[f] for f in ("strict_success_pct", "success_below_220K_pct", "mechanical_success_pct", "overtemp_free_pct", "vapor_loss_mg_per_episode",
                                                      "water_g_per_episode", "net_water_g_per_episode", "vapor_loss_over_water_ppm",
                                                      "specific_energy_J_g", "T_s_max_K_max", "water_rate_g_s")}
                                for k, v in J["draws"]["2"][d]["table"].items()} for d in ("draw1", "draw2", "draw3")}
    for f, k in (("multibody_crosscheck_rg2.json", "multibody_rg2"),):
        M = json.load(open(os.path.join(ob.OUT_DIR, f)))
        J[k] = {q: v for q, v in M.items() if q not in ("rows", "replays")}
    with open(OUT, "w") as f:
        json.dump(J, f, indent=1, allow_nan=False)
    print("wrote", OUT, os.path.getsize(OUT))
    p = lambda k, v: print(f"  {k:12s} succ {v['strict_success_pct']:.1f} LOfree {v['liftoff_free_pct']:.1f} stallfree {v['stall_free_pct']:.1f} OTfree "
                           f"{v['overtemp_free_pct']:.1f} mech {v['mechanical_success_pct']:.1f} water {v['water_rate_g_s']:.2f} reg {v['regolith_rate_g_s']:.1f} "
                           f"J/g {v['specific_energy_J_g']:.4f} vap {v['vapor_loss_mg_per_episode']:.4g}mg water {v['water_g_per_episode']:.1f}g Tmax {v['T_s_max_K_max']:.1f}")
    for k in ("canonical_before", "canonical_after", "sweeps_before", "sweeps_after", "shallow_start_blocks_after"):
        print(k, json.dumps(J["eq3_fix"][k]))
    for k, v in J["eq3_fix"]["canonical_before_after"].items():
        print(f"  {k}: " + ", ".join(f"{m.replace('_pct', '').replace('_g_s', '')} {x[0]:.4g}->{x[1]:.4g}" for m, x in v.items() if isinstance(x, list))
              + f", changed {v['episodes_success_changed']}")
    print("traces", json.dumps(J["eq3_fix"]["traces"]))
    for reg in ("1", "2"):
        for d, D in J["draws"][reg].items():
            print(f"R{reg} {d}")
            for k, v in D["table"].items():
                p(k, v)
            V = D["verdict"]
            print("  VERDICT", {k: V[k] for k in V if k != "paired"})
            for k, c in V["paired"].items():
                print(f"    vs {k}: dS {c['success_difference_pct']:+.1f} {np.round(c['success_difference_ci95_pct'], 1).tolist()} McN pH {c['mcnemar_p_holm']:.3g} "
                      f"dW {c['water_difference_g_s']:+.2f} {np.round(c['water_difference_ci95_g_s'], 2).tolist()} Wil pH {c['wilcoxon_water_p_holm']:.3g}")
        for st in ("cobble", "cohesion"):
            for x, T in J["stress"][reg][st].items():
                print(f"R{reg} {st} x{x}: " + "; ".join(f"{k} {v['strict_success_pct']:.1f}/{v['water_rate_g_s']:.1f}" for k, v in T.items()))
    print("ENLARGED HOPPER", J["r1_boundary"]["nominal"]["boundary"], J["r1_boundary"]["enlarged"]["boundary"])
    for k, v in H.items():
        p(k, v)
    print("  VERDICT", {k: v for k, v in J["r1_boundary"]["enlarged_verdict"].items() if k != "paired"})


if __name__ == "__main__":
    main()
