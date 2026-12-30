#!/usr/bin/env python3
"""
Controller 4-RG2 (start-shallow governor + 3c cobble guard) against constant depths on three scenario draws,
the extended Regime 1 depth range with a nominal and an enlarged hopper, stress sweeps and the dual Regime 2 audit.

Protocol, fixed before the first 4-RG2 run:
  development   scenario and noise seed 9001 only; GRID over (d_min, k_res, r_up); rule rg.SELECTION_RULE (the rule of 4-RG):
                most strict successes summed over both regimes, ties by the mean normalised water rate
  evaluation    primary draw (5 noise seeds), draw 2 (noise seed 7), draw 3 (scenario seeds 4026 / 4027, 5 noise seeds);
                draw 3 is generated only by the evaluation batches, never by --dev
  verdict       (a) "dominates": success >= and water >= every constant depth 6-30 mm of controllers 1 and 4, one of them
                    strictly; (b) "above the frontier": success minus the best success any constant depth, or time-sharing of
                    two, reaches at 4-RG2's water rate, bootstrap 95 % CI above 0
                exact McNemar on the seed-majority success and Wilcoxon on the seed-mean water rate against every constant
                depth, Holm-corrected in one family per regime and draw
Blocks (50 scenarios each) are evaluated like in phase_map_blocks.py, whose noise, reference and governor substitutions
are reused; the controllers are the unmodified evaluate() / evaluate_rg() branches.

  python3 scripts/run_shallow_start_governor.py --list [PREFIX]
  python3 scripts/run_shallow_start_governor.py --batch NAME ...        resumable part files in benchmarks/results/.shallow_start_parts
  python3 scripts/run_shallow_start_governor.py --select                development table and selection
"""
import argparse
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
from phase_map_blocks import ob, rg, rd, xi, CTRL1, CTRL4, SHALLOW, RG                                      # noqa: E402

RG2, C3, C3S = rg.KEY2, "mhe_p_cobble_guard", "mhe_p_cobble_guard_shallow"
FAMILY = {CTRL1: "1", CTRL4: "4", SHALLOW: "4", C3: "3c", C3S: "3c", RG: "rg", RG2: "rg2"}
OWN = (CTRL1, C3, C3S, CTRL4, SHALLOW, RG, RG2)
PART_DIR = os.path.join(ob.OUT_DIR, ".shallow_start_parts")
SEEDS, DEV = ob.NOISE_SEEDS, rg.DEV_SEED
DRAW3 = {1: 4026, 2: 4027}
DEPTHS_MM = (6, 8, 10, 12, 15, 20, 25, 30, 35)          # 35 mm: Regime 1 boundary; the frontier verdict uses 6-30 mm
COBBLES, COHESIONS = (1.0, 1.5, 2.0, 2.5, 3.5, 4.5), (0.3, 1.0, 3.0)
HOPPER_KG = 3.0 * rd.PAYLOAD_CAP_KG                      # enlarged hopper, per drum
GRID = [{"d_min": d, "k_res": k, "r_up": u} for d in (0.008, 0.010) for k in (2.5, 3.0, 3.5, 4.0) for u in (0.005, 0.010, 0.020)]
SELECTED2 = {"d_min": 0.010, "k_res": 4.0, "r_up": 0.020}   # --select on seed 9001: 100/100; all three at the grid edge
KEEP = ("success", "stall_steps", "liftoff_steps", "melt", "overtemp_steps", "overtemp_limit_steps", "water_rate_g_s",
        "regolith_rate_g_s", "electrical_energy_J", "excavated_g", "water_g", "escaped_water_mg", "T_s_max_K",
        "min_axle_load_N", "immobilised", "travel_frac", "fallback_frac", "Q_soil_J", "E_soil_J", "E_soil_clip_J",
        "drum_mech_energy_J", "E_wheel_mech_J", "fill_cap_step_drum1", "fill_cap_step_drum2", "spilled_regolith_g",
        "v_x_max_m_s", "cobble_guard_triggers", "N_obs_rmse_grounded_N", "true_contact_violation_steps")
KEEP_GOV = ("d_ref_mean_mm", "d_ref_at_floor_frac", "gov_backoff_frac", "gov_recover_frac", "boom_depth_mean_mm")


def rg2_params(regime_id, gov=None):
    g = gov or SELECTED2
    if g is None:
        raise RuntimeError("run --select on the development draw first")
    return dict(g, law="start_shallow", T_safe=ob.REGIMES[regime_id]["T_safe"])


def block(ctrl, regime, noise_seed, **kw):
    return pb.block(ctrl, regime, noise_seed, **kw)


def reference(b, sc):
    d = torch.tensor([s["cut_depth_target"] for s in sc], dtype=torch.float32)
    if b["depth_mm"] is not None:
        return torch.full_like(d, b["depth_mm"] / 1000.0)
    return torch.clamp(d * 0.35, max=0.015) if b["ctrl"] in (CTRL1, SHALLOW, C3S) else d


def run_blocks(blocks, n=pb.N, n_steps=None, hopper_kg=None):
    """Blocks of one regime and controller family in one batch; [per-episode dict of block i]."""
    reg = blocks[0]["regime"]
    assert len({(b["regime"], FAMILY[b["ctrl"]]) for b in blocks}) == 1
    fam = FAMILY[blocks[0]["ctrl"]]
    sm, ref = ob.strength()
    sc = [pb.block_scenarios(b, n) for b in blocks]
    flat, seeds = [s for x in sc for s in x], [b["noise_seed"] for b in blocks]
    d_ref = torch.cat([reference(b, x) for b, x in zip(blocks, sc)])
    old = ob.shallow_reference, rg.ScalarReferenceGovernor, xi.PAYLOAD_CAP_KG, rd.PAYLOAD_CAP_KG
    per_env = lambda qs, k: torch.tensor([q[k] for q in qs], dtype=torch.float32).repeat_interleave(n)
    try:
        ob.shallow_reference = lambda d_target: d_ref.clone()
        if hopper_kg is not None:                     # plant hopper and the observer's payload integrator
            xi.PAYLOAD_CAP_KG = rd.PAYLOAD_CAP_KG = float(hopper_kg)
        with pb.block_noise(seeds, n):
            if fam == "1":
                r = ob.evaluate(flat, CTRL1, reg, seeds[0], sm, ref, n_steps=n_steps)
            elif fam in ("4", "3c"):
                r = ob.evaluate(flat, CTRL4 if fam == "4" else C3, reg, seeds[0], sm, ref, n_steps=n_steps, depth_ref="shallow")
            else:
                assert all(b["depth_mm"] is None for b in blocks)
                if fam == "rg":
                    qs = [dict(rg.selected_params(reg), **(b["gov"] or {})) for b in blocks]
                    keys, rg.ScalarReferenceGovernor = ("m_low", "m_high", "d_min"), pb._PerEnvGovernor
                else:
                    qs, keys = [rg2_params(reg, b["gov"]) for b in blocks], ("d_min", "k_res", "r_up")
                r = rg.evaluate_rg(flat, reg, seeds[0], sm, ref, dict(qs[0], **{k: per_env(qs, k) for k in keys}), n_steps=n_steps)
    finally:
        ob.shallow_reference, rg.ScalarReferenceGovernor, xi.PAYLOAD_CAP_KG, rd.PAYLOAD_CAP_KG = old
    arr = {k: v for k, v in r.items() if isinstance(v, np.ndarray) and v.shape == (len(flat),)}
    return [{k: v[i * n:(i + 1) * n] for k, v in arr.items()} for i in range(len(blocks))]


def all_batches():
    """{name: (list of (stage, block), options)}"""
    out = {}

    def put(prefix, items, size, **opt):
        by = {}
        for st, b in items:
            by.setdefault(FAMILY[b["ctrl"]], []).append((st, b))
        for fam, bl in by.items():
            for i in range(0, len(bl), size):
                out[f"{prefix}_{fam}_{i // size}"] = (bl[i:i + size], opt)

    for reg in (1, 2):
        size = {1: 32, 2: 14}[reg]
        put(f"dev_r{reg}", [("dev", block(RG2, reg, DEV, scen_seed=DEV, gov=g)) for g in GRID], {1: 24, 2: 12}[reg])
        draws = [("draw1", ob.SCENARIO_SEEDS[reg], SEEDS), ("draw2", ob.SCENARIO_SEEDS_DRAW2[reg], SEEDS[:1]),
                 ("draw3", DRAW3[reg], SEEDS)]
        put(f"own_r{reg}", [(d, block(c, reg, s, scen_seed=sd)) for c in OWN for d, sd, ss in draws for s in ss], size)
        put(f"const_r{reg}", [(d, block(c, reg, s, scen_seed=sd, depth_mm=mm)) for c in (CTRL1, CTRL4)
                              for mm in DEPTHS_MM for d, sd, ss in draws for s in ss], size)
        stress = [("cobble", {"cobble": k}) for k in COBBLES] + [("cohesion", {"cohesion": m}) for m in COHESIONS if m != 1.0]
        put(f"sweep_r{reg}", [(st, block(c, reg, s, **k)) for c in OWN for st, k in stress for s in SEEDS], size)
        put(f"csweep_r{reg}", [(st, block(c, reg, SEEDS[0], depth_mm=mm, **k)) for c in (CTRL1, CTRL4)
                               for mm in DEPTHS_MM[:8] for st, k in stress], size)
        if reg == 1:
            put("hopper_r1", [("hopper", block(c, 1, s, depth_mm=mm)) for c in (CTRL1, CTRL4) for mm in DEPTHS_MM for s in SEEDS]
                + [("hopper", block(c, 1, s)) for c in (CTRL4, SHALLOW, RG, RG2) for s in SEEDS], size, hopper_kg=HOPPER_KG)
    return out


def part_path(name):
    return os.path.join(PART_DIR, name + ".json")


def run(name):
    items, opt = all_batches()[name]
    t0 = time.time()
    r = run_blocks([b for _, b in items], **opt)
    os.makedirs(PART_DIR, exist_ok=True)
    rows = [{"stage": st, "block": b, "per_episode": {k: x[k].tolist() for k in KEEP + KEEP_GOV if k in x}}
            for (st, b), x in zip(items, r)]
    with open(part_path(name) + ".tmp", "w") as f:
        json.dump({"batch": name, "options": opt, "selected2": SELECTED2, "runtime_s": time.time() - t0, "rows": rows}, f)
    os.replace(part_path(name) + ".tmp", part_path(name))
    print(f"{name}: {len(rows)} blocks, {time.time() - t0:.0f} s", flush=True)


def dev_table():
    rows = [r for n in all_batches() if n.startswith("dev_") for r in json.load(open(part_path(n)))["rows"]]
    tab = []
    for g in GRID:
        e = dict(g)
        for reg in (1, 2):
            p = next(r["per_episode"] for r in rows if r["block"]["gov"] == g and r["block"]["regime"] == reg)
            a = {k: np.asarray(v) for k, v in p.items()}
            e[f"R{reg}"] = {"successes_of_50": int(a["success"].sum()), "stall_episodes": int((a["stall_steps"] > 0).sum()),
                            "liftoff_episodes": int((a["liftoff_steps"] > 0).sum()),
                            "overtemp_episodes": int((a["overtemp_steps"] > 0).sum()),
                            "water_rate_g_s_mean": float(a["water_rate_g_s"].mean()),
                            "d_ref_mean_mm": float(a["d_ref_mean_mm"].mean())}
        tab.append(e)
    return tab


def select(tab):
    """rg.SELECTION_RULE on the development table."""
    wmax = {r: max(e[f"R{r}"]["water_rate_g_s_mean"] for e in tab) for r in (1, 2)}
    best = max(tab, key=lambda e: (sum(e[f"R{r}"]["successes_of_50"] for r in (1, 2)),
                                   sum(e[f"R{r}"]["water_rate_g_s_mean"] / wmax[r] for r in (1, 2))))
    return {k: best[k] for k in ("d_min", "k_res", "r_up")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", nargs="?", const="", default=None)
    ap.add_argument("--batch", nargs="*", default=[])
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.list is not None:
        print("\n".join(n for n in all_batches() if n.startswith(a.list)))
    for b in a.batch:
        run(b)
    if a.select:
        tab = dev_table()
        for e in tab:
            print(f"d_min {1e3 * e['d_min']:.0f} k_res {e['k_res']} r_up {1e3 * e['r_up']:.0f}: " + "; ".join(
                f"R{r} {e[f'R{r}']['successes_of_50']}/50 stall {e[f'R{r}']['stall_episodes']} LO {e[f'R{r}']['liftoff_episodes']} "
                f"OT {e[f'R{r}']['overtemp_episodes']} water {e[f'R{r}']['water_rate_g_s_mean']:.1f} d {e[f'R{r}']['d_ref_mean_mm']:.1f}"
                for r in (1, 2)))
        print("SELECTED:", select(tab))


if __name__ == "__main__":
    main()
