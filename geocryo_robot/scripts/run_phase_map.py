#!/usr/bin/env python3
"""
Safety versus water-production phase map: where does feedback control beat a fixed shallow cut?

  frontier   controllers 1 and 4 at constant depth references {6, 8, 10, 12, 15, 20} mm (5 noise seeds x 50 scenarios of
             the primary draw, and draw 2 with noise seed 7); 4-RG, 4-shallow, 4 and 1 at their own references are read
             from the canonical benchmark chunks (same scenarios and noise seeds)
  refine     added after the frontier was seen: constant 9, 11, 25 and 30 mm, to resolve the frontier near 4-RG
  stress     constant-depth ladder of 1 and 4 outside nominal conditions (cohesion x0.3, x3; cobble factor 4.5; noise seed
             7): is there ONE constant depth that is as robust as 4-RG?
  cobble     cobble cohesion factor {1.0 (no cobble), 1.5, 2.0, 2.5, 3.5, 4.5} for 1, 4, 4-shallow and 4-RG (5 seeds);
             4.5 lies outside the 2.5-3.5 range every design choice was made on
  cohesion   cohesion multiplier {0.3, 1, 3} for the same four controllers (5 seeds, own 2.5-3.5 cobbles)
  grid       4-RG thresholds beyond the original grid (m_low 0.8, 0.9) and the floor d_min, on the development draw
             (scenario and noise seed 9001) with its own cobbles and with the unseen factors 1.5 and 4.5
  reserve    controller 4 with the closed-form cobble reserve (optionb_cobble_bound_check.json, about 72 N per axle)
             instead of 17.5 N
  delta      soil-tool friction angle of the plant at 0.5 phi and 0.75 phi (19 and 28.5 deg; benchmark 20 deg): lift-off

Every configuration is evaluated by the unmodified evaluate() / evaluate_rg() through scripts/phase_map_blocks.py.

  python3 scripts/run_phase_map.py --list                      batch names
  python3 scripts/run_phase_map.py --batch NAME [NAME ...]     run batches (resumable part files)
  python3 scripts/run_phase_map.py --merge [--before DIR]      -> benchmarks/results/phase_map.json
      --before: benchmarks/results directory computed with the earlier Eq. (9), for the Eq. (9) before / after comparison
"""
import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np                                                                                          # noqa: E402
import torch                                                                                                # noqa: E402

import phase_map_blocks as pb                                                                               # noqa: E402
from phase_map_blocks import ob, rg, CTRL1, CTRL4, SHALLOW, RG                                              # noqa: E402
from geocryo_robot.physics import rover_dynamics as rd                                                      # noqa: E402

PART_DIR = os.path.join(ob.OUT_DIR, ".phase_map_parts")
OUT = os.path.join(ob.OUT_DIR, "phase_map.json")
DEPTHS_MM = (6, 8, 10, 12, 15, 20)
REFINE_MM = (9, 11, 25, 30)
STRESS = ({"cohesion": 0.3}, {"cohesion": 3.0}, {"cobble": 4.5})
COBBLES = (1.0, 1.5, 2.0, 2.5, 3.5, 4.5)
COHESIONS = (0.3, 1.0, 3.0)
FOUR = (CTRL1, CTRL4, SHALLOW, RG)
SEEDS = ob.NOISE_SEEDS
DEV = rg.DEV_SEED
GRID = ([{"m_low": a, "m_high": b, "d_min": 0.008} for a, b in rg.DEV_GRID + [(0.8, 0.9), (0.9, 0.95), (0.9, 1.0)]]
        + [{"m_low": 0.7, "m_high": 0.8, "d_min": d} for d in (0.006, 0.010, 0.012)])
GRID_COBBLES = (None, 1.5, 4.5)
DELTAS_DEG = (0.5 * 38.0, 0.75 * 38.0)               # plant phi = 38 deg; benchmark delta = 20 deg
MAX_BLOCKS = 32
KEEP = ("success", "stall_steps", "liftoff_steps", "melt", "overtemp_steps", "water_rate_g_s", "regolith_rate_g_s",
        "specific_energy_J_g", "electrical_energy_J", "excavated_g", "T_s_max_K", "min_axle_load_N", "immobilised",
        "fallback_frac", "Q_soil_J", "E_soil_J", "E_soil_clip_J", "drum_mech_energy_J", "E_wheel_mech_J")
N_BOOT, BOOT_SEED = 4000, 6001


def reserve_n():
    """The closed-form cobble reserve (N per axle) recorded by scripts/verify_cobble_survival_bound.py."""
    with open(os.path.join(ob.OUT_DIR, "optionb_cobble_bound_check.json")) as f:
        return float(json.load(f)["bounds_N"][1])


def all_batches():
    """{name: (list of (stage, block), run_blocks options)}"""
    out = {}
    for reg in (1, 2):
        draw2 = ob.SCENARIO_SEEDS_DRAW2[reg]
        by = {CTRL1: [], CTRL4: [], RG: []}
        for c in (CTRL1, CTRL4):
            for d in DEPTHS_MM:
                by[c] += [("frontier", pb.block(c, reg, s, depth_mm=d)) for s in SEEDS]
                by[c].append(("frontier", pb.block(c, reg, SEEDS[0], scen_seed=draw2, depth_mm=d)))
        for c in FOUR:
            fam = CTRL4 if c == SHALLOW else c
            by[fam] += [("cobble", pb.block(c, reg, s, cobble=k)) for k in COBBLES for s in SEEDS]
            by[fam] += [("cohesion", pb.block(c, reg, s, cohesion=m)) for m in COHESIONS for s in SEEDS]
        by[RG] += [("grid", pb.block(RG, reg, DEV, scen_seed=DEV, cobble=k, gov=g)) for g in GRID for k in GRID_COBBLES]
        for fam, bl in by.items():
            for i in range(0, len(bl), MAX_BLOCKS):
                out[f"r{reg}_{fam}_{i // MAX_BLOCKS}"] = (bl[i:i + MAX_BLOCKS], {})
        out[f"r{reg}_reserve"] = ([("reserve", pb.block(CTRL4, reg, s)) for s in SEEDS]
                                  + [("reserve", pb.block(CTRL4, reg, SEEDS[0], scen_seed=draw2))], {"n_axle_min": reserve_n()})
        for c in (CTRL1, CTRL4):
            out[f"r{reg}_refine_{c}_0"] = ([("refine", pb.block(c, reg, s, scen_seed=sd, depth_mm=d)) for d in REFINE_MM
                                            for s, sd in [(s, None) for s in SEEDS] + [(SEEDS[0], draw2)]], {})
            out[f"r{reg}_stress_{c}_0"] = ([("stress", pb.block(c, reg, SEEDS[0], depth_mm=d, **k)) for k in STRESS
                                            for d in DEPTHS_MM], {})
        for dl in DELTAS_DEG:
            for fam in (CTRL1, CTRL4, RG):
                out[f"r{reg}_delta{dl:g}_{fam}"] = ([(f"delta{dl:g}", pb.block(c, reg, s)) for c in FOUR for s in SEEDS
                                                     if (CTRL4 if c == SHALLOW else c) == fam], {"delta_deg": dl})
    return out


def run(name):
    items, opt = all_batches()[name]
    t0 = time.time()
    r = pb.run_blocks([b for _, b in items], **opt)
    os.makedirs(PART_DIR, exist_ok=True)
    rows = [{"stage": st, "block": b, "per_episode": {k: x[k].tolist() for k in KEEP}} for (st, b), x in zip(items, r)]
    path = os.path.join(PART_DIR, name + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump({"batch": name, "options": opt, "runtime_s": time.time() - t0, "rows": rows}, f)
    os.replace(path + ".tmp", path)
    print(f"{name}: {len(rows)} blocks, {50 * len(rows)} episodes, {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------------------------------
#  Statistics.  A configuration is {field: [S noise seeds, 50 scenarios]}
# --------------------------------------------------------------------------------------------------------------------

def stack(rows):
    return {k: np.array([r["per_episode"][k] for r in rows], float) for k in KEEP}


def _boot_idx():
    return np.random.default_rng(BOOT_SEED).integers(0, 50, (N_BOOT, 50))


def _ci(per_scenario):
    m = per_scenario[_boot_idx()].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summary(a):
    ok = a["success"] > 0.5
    pct = lambda m: float(np.mean(m) * 100.0)
    return {"n_episodes": int(ok.size), "strict_success_pct": pct(ok), "strict_success_ci95_pct": _ci(ok.mean(0) * 100.0),
            "liftoff_free_pct": pct(a["liftoff_steps"] == 0), "overtemp_free_pct": pct(a["overtemp_steps"] == 0),
            "stall_free_pct": pct(a["stall_steps"] == 0), "melt_free_pct": pct(a["melt"] < 0.5),
            "water_rate_g_s": float(a["water_rate_g_s"].mean()), "water_rate_ci95_g_s": _ci(a["water_rate_g_s"].mean(0)),
            "regolith_rate_g_s": float(a["regolith_rate_g_s"].mean()),
            "specific_energy_J_g": float(a["electrical_energy_J"].sum() / a["excavated_g"].sum()),
            "safe_water_rate_g_s": float((a["water_rate_g_s"] * ok).mean()),
            "T_s_max_K_max": float(a["T_s_max_K"].max())}


def mcnemar(a, b):
    """Exact McNemar on the seed-majority success of each scenario (independent units), and per noise seed."""
    A, B = a["success"] > 0.5, b["success"] > 0.5
    maj = lambda x: x.mean(axis=0) > 0.5
    return {"majority_over_seeds": ob.rpb.mcnemar_exact(maj(A), maj(B)),
            "per_noise_seed_p": [float(ob.rpb.mcnemar_exact(x, y)["p_value"]) for x, y in zip(A, B)]}


def compare(a, b):
    """a minus b, paired on scenarios and noise seeds."""
    ds = (a["success"] - b["success"]).mean(0) * 100.0
    dw = (a["water_rate_g_s"] - b["water_rate_g_s"]).mean(0)
    s, w = float(ds.mean()), float(dw.mean())
    return {"success_difference_pct": s, "success_difference_ci95_pct": _ci(ds), "water_difference_g_s": w,
            "water_difference_ci95_g_s": _ci(dw), "mcnemar": mcnemar(a, b),
            "dominates": bool(s >= 0 and w >= 0 and (s > 0 or w > 0)),
            "dominated": bool(s <= 0 and w <= 0 and (s < 0 or w < 0))}


def hull_success(points, water):
    """Largest success reachable at a mean water rate >= water by one constant depth or by time-sharing two of them."""
    best = max([s for w, s in points if w >= water], default=None)
    for w1, s1 in points:
        for w2, s2 in points:
            if w1 < water < w2:
                s = s1 + (s2 - s1) * (water - w1) / (w2 - w1)
                best = s if best is None else max(best, s)
    return best


def hull_gap(own, const):
    """4-RG success minus the constant-depth (time-sharing) frontier at 4-RG's water rate, with a scenario bootstrap that
    resamples 4-RG and every constant depth together."""
    f = lambda a: (a["water_rate_g_s"].mean(0), a["success"].mean(0) * 100.0)
    (w, s), C = f(own), [f(a) for a in const]
    idx = np.concatenate([np.arange(50)[None], _boot_idx()[:1000]])
    g = []
    for i in idx:
        h = hull_success([(x[i].mean(), y[i].mean()) for x, y in C], w[i].mean())
        g.append(np.nan if h is None else s[i].mean() - h)
    g = np.array(g)
    b = g[1:][np.isfinite(g[1:])]
    return {"gap_pct": None if np.isnan(g[0]) else float(g[0]),
            "ci95_pct": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None,
            "resamples_without_a_constant_depth_at_that_rate": int(np.isnan(g[1:]).sum()), "n_boot": 1000}


def canonical(regime, draw, base=ob.OUT_DIR):
    """The four controllers at their own references, from the canonical chunk files (chunks of the earlier Eq. (9) lack the E_* fields)."""
    d = {1: (".optionb_parts", ".optionb_parts_shallow"), 2: (".optionb_parts_draw2", ".optionb_parts_shallow_draw2")}[draw]
    seeds = SEEDS if draw == 1 else SEEDS[:1]
    f = {CTRL1: lambda s: f"{d[0]}/seeds/r{regime}_{CTRL1}_s{s}.json", CTRL4: lambda s: f"{d[0]}/seeds/r{regime}_{CTRL4}_s{s}.json",
         SHALLOW: lambda s: f"{d[1]}/seeds/r{regime}_{CTRL4}_s{s}.json",
         RG: lambda s: f".optionb_parts_rg/seeds/r{regime}_s{s}_draw{draw}.json"}
    return {c: _load_seeds([os.path.join(base, p(s)) for s in seeds]) for c, p in f.items()}


def _load_seeds(paths):
    pe = [json.load(open(p))["per_episode"] for p in paths]
    return {k: np.array([x[k] for x in pe], float) for k in pe[0]}


def load_rows():
    src = max(os.path.getmtime(p) for p in (rd.__file__, ob.xi.__file__, ob.__file__, rg.__file__, pb.__file__))
    rows = []
    for name in all_batches():
        p = os.path.join(PART_DIR, name + ".json")
        if not os.path.isfile(p):
            sys.exit(f"missing batch {name}")
        if os.path.getmtime(p) < src:
            sys.exit(f"batch {name} is older than its sources")
        rows += json.load(open(p))["rows"]
    return rows


def pick(rows, stage, **kw):
    r = [x for x in rows if x["stage"] == stage and all(x["block"][k] == v for k, v in kw.items())]
    assert r, (stage, kw)
    return stack(r)


def frontier(rows):
    out = {}
    for reg in (1, 2):
        out[str(reg)] = {}
        for draw, sd in ((1, ob.SCENARIO_SEEDS[reg]), (2, ob.SCENARIO_SEEDS_DRAW2[reg])):
            const = {f"{c}@{d}mm": pick(rows, "frontier", regime=reg, ctrl=c, depth_mm=d, scen_seed=sd)
                     for c in (CTRL1, CTRL4) for d in DEPTHS_MM}
            own = canonical(reg, draw)
            S = {k: summary(v) for k, v in {**const, **own}.items()}
            R = S[RG]
            cmp_ = {k: compare(own[RG], v) for k, v in {**const, CTRL1: own[CTRL1], CTRL4: own[CTRL4], SHALLOW: own[SHALLOW]}.items()}
            ver = {}
            for tag, keys in ((CTRL1, [k for k in const if k.startswith(CTRL1 + "@")]),
                              (CTRL4, [k for k in const if k.startswith(CTRL4 + "@")]), ("both", list(const))):
                pts = [(S[k]["water_rate_g_s"], S[k]["strict_success_pct"]) for k in keys]
                h = hull_success(pts, R["water_rate_g_s"])
                ver[tag] = {
                    "frontier_members": [k for k in keys if not any(
                        S[j]["water_rate_g_s"] >= S[k]["water_rate_g_s"] and S[j]["strict_success_pct"] >= S[k]["strict_success_pct"]
                        and (S[j]["water_rate_g_s"] > S[k]["water_rate_g_s"] or S[j]["strict_success_pct"] > S[k]["strict_success_pct"])
                        for j in keys)],
                    "dominated_by_4RG": [k for k in keys if cmp_[k]["dominates"]],
                    "dominating_4RG": [k for k in keys if cmp_[k]["dominated"]],
                    "4RG_dominates_every_constant_depth": all(cmp_[k]["dominates"] for k in keys),
                    "frontier_success_pct_at_4RG_water_rate": h,
                    "4RG_success_minus_frontier_pct": None if h is None else R["strict_success_pct"] - h,
                    "4RG_strictly_above_frontier": bool(h is None or R["strict_success_pct"] > h)}
            extra = {f"{c}@{d}mm": pick(rows, "refine", regime=reg, ctrl=c, depth_mm=d, scen_seed=sd)
                     for c in (CTRL1, CTRL4) for d in REFINE_MM}
            allc = {**const, **extra}
            xc = {k: compare(own[RG], v) for k, v in extra.items()}
            fin = {"points": {k: summary(v) for k, v in extra.items()}, "4RG_minus_other": xc,
                   "hull_gap_specified_depths": hull_gap(own[RG], list(const.values())),
                   "hull_gap_with_refined_depths": hull_gap(own[RG], list(allc.values())),
                   "dominating_4RG": [k for k in allc if {**cmp_, **xc}[k]["dominated"]],
                   "matching_4RG_success_with_at_least_its_water": [k for k, v in allc.items() if v["success"].mean() >= own[RG]["success"].mean()
                                                                    and v["water_rate_g_s"].mean() >= own[RG]["water_rate_g_s"].mean()]}
            out[str(reg)][f"draw{draw}"] = {"points": S, "4RG_minus_other": cmp_, "dominance": ver, "refined": fin}
    return out


def sweep(rows, stage, key, values):
    out = {}
    for reg in (1, 2):
        tab = {}
        for v in values:
            A = {c: pick(rows, stage, regime=reg, ctrl=c, **{key: v}) for c in FOUR}
            tab[str(v)] = {"controllers": {c: summary(A[c]) for c in FOUR},
                           "4RG_minus_other": {c: compare(A[RG], A[c]) for c in (CTRL1, CTRL4, SHALLOW)},
                           "4_minus_fixed": compare(A[CTRL4], A[CTRL1])}
        out[str(reg)] = {"values": list(values), "table": tab}
        if stage == "cobble":
            succ = lambda c: [tab[str(v)]["controllers"][c]["strict_success_pct"] for v in values]
            def crossing(c, level=50.0):
                y = succ(c)
                for i in range(1, len(y)):
                    if y[i - 1] >= level > y[i]:
                        return float(values[i - 1] + (values[i] - values[i - 1]) * (y[i - 1] - level) / (y[i - 1] - y[i]))
                return None
            out[str(reg)]["thresholds"] = {
                "factor_where_success_falls_below_50pct_linear_interpolation": {c: crossing(c) for c in FOUR},
                "4RG_success_above_fixed_at": [v for v in values if tab[str(v)]["4RG_minus_other"][CTRL1]["success_difference_pct"] > 0],
                "4RG_success_above_fixed_ci95_excludes_0_at": [
                    v for v in values if tab[str(v)]["4RG_minus_other"][CTRL1]["success_difference_ci95_pct"][0] > 0],
                "4RG_dominates_fixed_at": [v for v in values if tab[str(v)]["4RG_minus_other"][CTRL1]["dominates"]],
                "4RG_dominates_4_shallow_at": [v for v in values if tab[str(v)]["4RG_minus_other"][SHALLOW]["dominates"]]}
    return out


def stress(rows):
    """Noise seed 7, 50 scenarios per condition; the nominal condition is taken from the frontier blocks of seed 7."""
    one = lambda a: {k: v[:1] for k, v in a.items()}
    out = {}
    for reg in (1, 2):
        T, A = {}, {}
        for k in ({},) + STRESS:
            tag = "nominal" if not k else "_x".join(map(str, *k.items()))
            C = {f"{c}@{d}mm": (pick(rows, "stress", regime=reg, ctrl=c, depth_mm=d, cohesion=k.get("cohesion", 1.0), cobble=k.get("cobble"))
                                if k else pick(rows, "frontier", regime=reg, ctrl=c, depth_mm=d, noise_seed=SEEDS[0],
                                               scen_seed=ob.SCENARIO_SEEDS[reg])) for c in (CTRL1, CTRL4) for d in DEPTHS_MM}
            if not k:
                C[RG] = one(canonical(reg, 1)[RG])
            else:
                st = "cohesion" if "cohesion" in k else "cobble"
                C[RG] = pick(rows, st, regime=reg, ctrl=RG, noise_seed=SEEDS[0], **{st: k[st]})
            A[tag] = C
            T[tag] = {"points": {n: summary(a) for n, a in C.items()},
                      "dominating_4RG": [n for n in C if n != RG and compare(C[RG], C[n])["dominated"]],
                      "4RG_minus_other": {n: compare(C[RG], C[n]) for n in C if n != RG}}
        worst = {n: min(T[t]["points"][n]["strict_success_pct"] for t in T) for n in A["nominal"]}
        safe = {n: float(np.mean([T[t]["points"][n]["safe_water_rate_g_s"] for t in T])) for n in worst}
        out[str(reg)] = {"conditions": T, "worst_case_success_pct": worst, "mean_safe_water_rate_g_s_over_conditions": safe,
                         "constant_depths_with_worst_case_success_at_least_4RG": [n for n in worst if n != RG and worst[n] >= worst[RG]]}
    return out


def grid(rows):
    tab = []
    for g in GRID:
        e = {**g, "can_recover": g["m_high"] < 1.0}
        for k in GRID_COBBLES:
            for reg in (1, 2):
                a = pick(rows, "grid", regime=reg, cobble=k, gov=g)
                s = summary(a)
                e[f"R{reg}_cobble_{'own' if k is None else k}"] = {
                    "successes_of_50": int((a["success"] > 0.5).sum()), "water_rate_g_s": s["water_rate_g_s"],
                    **{f: s[f] for f in ("liftoff_free_pct", "stall_free_pct", "overtemp_free_pct")}}
        tab.append(e)
    def best(sub, cob):
        wmax = {r: max(e[f"R{r}_cobble_{cob}"]["water_rate_g_s"] for e in sub) for r in (1, 2)}
        return max(sub, key=lambda e: (sum(e[f"R{r}_cobble_{cob}"]["successes_of_50"] for r in (1, 2)),
                                       sum(e[f"R{r}_cobble_{cob}"]["water_rate_g_s"] / wmax[r] for r in (1, 2))))
    ids = ("m_low", "m_high", "d_min")
    at8 = [e for e in tab if e["d_min"] == 0.008]
    orig = [e for e in at8 if (e["m_low"], e["m_high"]) in rg.DEV_GRID]
    return {"dev_seed": DEV, "rule": rg.SELECTION_RULE, "selected_in_use": rg.SELECTED, "table": tab,
            "argmax_original_grid": {k: best(orig, "own")[k] for k in ids},
            "argmax_extended_m_grid": {c: {k: best(at8, c)[k] for k in ids} for c in ("own", "1.5", "4.5")}}


def reserve(rows):
    out = {"N_axle_min_N": reserve_n(), "nominal_N_axle_min_N": ob.N_AXLE_MIN_N}
    for reg in (1, 2):
        for draw, sd in ((1, ob.SCENARIO_SEEDS[reg]), (2, ob.SCENARIO_SEEDS_DRAW2[reg])):
            a, b = pick(rows, "reserve", regime=reg, scen_seed=sd), canonical(reg, draw)[CTRL4]
            lift = lambda x: {"success": (x["liftoff_steps"] == 0).astype(float)}
            out[f"R{reg}_draw{draw}"] = {"reserve": summary(a), "nominal": summary(b), "reserve_minus_nominal": compare(a, b),
                                         "liftoff_free_mcnemar": mcnemar(lift(a), lift(b))}
    return out


def delta_sweep(rows):
    out = {"phi_deg": 38.0, "nominal_delta_deg": rd.DELTA_DEG,
           "vertical_reaction_sign_change_depth_mm": {
               f"{d:g}": 1e3 * rd.DRUM_RADIUS * (1 - np.cos(2 * np.radians(90.0 - rd.ALPHA_DEG - d))) for d in (rd.DELTA_DEG,) + DELTAS_DEG}}
    for reg in (1, 2):
        own = canonical(reg, 1)
        out[str(reg)] = {c: {f"{rd.DELTA_DEG:g}": summary(own[c]),
                             **{f"{d:g}": summary(pick(rows, f"delta{d:g}", regime=reg, ctrl=c)) for d in DELTAS_DEG}} for c in FOUR}
    return out


def energy_balance(rows):
    """Deposited heat over the mechanical work supplied by drums and wheels, every canonical and phase-map episode."""
    def stat(a):
        sup = a["drum_mech_energy_J"] + a["E_wheel_mech_J"]
        return {"n_episodes": int(sup.size), "heat_over_supply_max": float((a["Q_soil_J"] / sup).max()),
                "soil_work_over_supply_max": float((a["E_soil_J"] / sup).max()),
                "net_soil_work_over_supply_max": float(((a["E_soil_J"] - a["E_soil_clip_J"]) / sup).max()),
                "clipped_negative_work_J_max": float(a["E_soil_clip_J"].max()),
                "clipped_over_supply_max": float((a["E_soil_clip_J"] / sup).max()),
                "episodes_with_clipping": int((a["E_soil_clip_J"] > 0).sum())}
    out = {"definition": "supply = drum shaft work + signed wheel work T v_w (boom work and the initial kinetic energy are "
                         "left out, which makes the test stricter); heat = eta x work on the soil; soil_work is the sum of "
                         "the clipped (non-negative) drum powers, net_soil_work also counts the negative ones"}
    for reg in (1, 2):
        for draw in (1, 2):
            for c, a in canonical(reg, draw).items():
                out[f"R{reg}_draw{draw}_{c}"] = stat(a)
        out[f"R{reg}_phase_map_all_blocks"] = stat(stack([r for r in rows if r["block"]["regime"] == reg]))
        full = canonical(reg, 1)[CTRL4]
        sup = full["drum_mech_energy_J"] + full["E_wheel_mech_J"]
        res = (sup - (full["E_soil_J"] - full["E_soil_clip_J"]) - full["E_wheel_slip_J"] - full["E_rolling_J"]
               - full["E_kinetic_J"] + full["E_v_floor_J"])
        out[f"R{reg}_closure_relative_residual_max"] = float(np.abs(res / sup).max())
        out[f"R{reg}_boom_work_over_supply_max"] = float((full["E_boom_mech_J"] / sup).max())
    out["heat_over_supply_max"] = max(v["heat_over_supply_max"] for v in out.values() if isinstance(v, dict))
    return out


def eq9_delta(before):
    """Chunks of the earlier Eq. (9) against the regenerated ones, episode by episode (same scenarios, same noise)."""
    out = {}
    fields = ("T_s_max_K", "water_rate_g_s", "regolith_rate_g_s", "specific_energy_J_g", "liftoff_steps", "stall_steps",
              "overtemp_steps", "escaped_water_mg")
    for reg in (1, 2):
        T_ep = ob.REGIMES[reg]["n_steps"] * ob.REGIMES[reg]["dt"]
        for draw in (1, 2):
            pd = {1: ".optionb_parts", 2: ".optionb_parts_draw2"}[draw]
            ps = {1: ".optionb_parts_shallow", 2: ".optionb_parts_shallow_draw2"}[draw]
            seeds = SEEDS if draw == 1 else SEEDS[:1]
            files = {k: [f"{pd}/seeds/r{reg}_{k}_s{s}.json" for s in seeds] for k in ob.KEYS}
            files.update({k + "_shallow": [f"{ps}/seeds/r{reg}_{k}_s{s}.json" for s in seeds]
                          for k in ("mhe_p_cobble_guard", "mhe_qpcbf", "mpc_n5")})
            files[RG] = [f".optionb_parts_rg/seeds/r{reg}_s{s}_draw{draw}.json" for s in seeds]
            for k, fs in files.items():
                o = _load_seeds([os.path.join(before, f) for f in fs])
                n = _load_seeds([os.path.join(ob.OUT_DIR, f) for f in fs])
                assert "Q_soil_J" in n and "Q_soil_J" not in o, f"{k}: chunk not regenerated"
                q_o, q_n = o["Q_cut_J"] + o["Q_slide_J"], n["Q_soil_J"]
                sup_o = o["drum_mech_energy_J"] + o["P_wheel_elec_mean_W"] * T_ep * rd.ETA_MOB
                e = {"n_episodes": int(q_o.size), "success_before_pct": float(o["success"].mean() * 100),
                     "success_after_pct": float(n["success"].mean() * 100),
                     "episodes_success_changed": int((o["success"] != n["success"]).sum()),
                     "overtemp_free_before_pct": float((o["overtemp_steps"] == 0).mean() * 100),
                     "overtemp_free_after_pct": float((n["overtemp_steps"] == 0).mean() * 100),
                     "heat_J_mean_before": float(q_o.mean()), "heat_J_mean_after": float(q_n.mean()),
                     "heat_over_supply_max_before": float((q_o / sup_o).max()),
                     "heat_over_supply_max_after": float((q_n / (n["drum_mech_energy_J"] + n["E_wheel_mech_J"])).max())}
                for f in fields:
                    d = n[f] - o[f]
                    e[f] = {"mean_before": float(np.nanmean(o[f])), "mean_after": float(np.nanmean(n[f])),
                            "max_abs_delta": float(np.nanmax(np.abs(d)))}
                out[f"R{reg}_draw{draw}_{k}"] = e
    return out


def merge(before):
    rows = load_rows()
    res = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "noise_seeds": SEEDS, "scenario_seeds": {"primary": ob.SCENARIO_SEEDS, "draw2": ob.SCENARIO_SEEDS_DRAW2},
           "n_scenarios": 50, "success_definition": "no stall, no wheel lift-off, no melt, T_s <= T_safe in every step",
           "specific_energy_definition": "total electrical energy / captured regolith, pooled over the episodes",
           "ci95": f"percentile bootstrap over the 50 scenarios (seed-averaged), {N_BOOT} resamples",
           "n_phase_map_episodes": 50 * len(rows),
           "eq9_energy_balance": energy_balance(rows),
           "eq9_before_after": eq9_delta(before) if before else None,
           "pareto_frontier": frontier(rows), "constant_depth_under_stress": stress(rows), "cobble_sweep": sweep(rows, "cobble", "cobble", COBBLES),
           "cohesion_sweep": sweep(rows, "cohesion", "cohesion", COHESIONS), "governor_grid": grid(rows),
           "contact_reserve": reserve(rows), "delta_sensitivity": delta_sweep(rows)}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    print("wrote", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--batch", nargs="*", default=[])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--before")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.list:
        print("\n".join(all_batches()))
    for b in a.batch:
        run(b)
    if a.merge:
        merge(a.before)


if __name__ == "__main__":
    main()
