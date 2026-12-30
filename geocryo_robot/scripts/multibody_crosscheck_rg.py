#!/usr/bin/env python3
"""
MuJoCo replay of controller 4-RG (mhe_qpcbf_rg), the --rg mode of the multibody cross-check.

scripts/multibody_crosscheck.py is a SHA-256-gated source of benchmarks/results/multibody_crosscheck.json
(scripts/artifact_hashes.py): adding the flag inside that file would invalidate the recorded provenance of the canonical
cross-check JSON, so the --rg mode lives in this companion script. It imports multibody_crosscheck and uses its replay
functions unchanged (_replay_row -> replay + compare: yaw-locked MuJoCo model, the batched drum forces, drum speeds,
boom angle and payloads injected per step), and never calls its main() (which rewrites usd/geocryo_rover.xml).

Episodes: noise seed 7, full 50-scenario batch of each regime (so every traced episode is exactly the benchmark episode of
the primary seed-7 chunk; checked against the stored chunk), replayed for the batch scenarios of the existing controller 4
/ controller 1 cross-check (BATCH_SPECS, incl. Regime 1 #10 and #26, the two controller-4 MuJoCo airborne episodes) plus up
to FC_MAX_LIFTOFF scenarios per regime with the most batched 4-RG lift-off steps.

Run:  MUJOCO_GL=egl python3 scripts/multibody_crosscheck_rg.py --rg     -> benchmarks/results/multibody_crosscheck_rg.json
      MUJOCO_GL=egl python3 scripts/multibody_crosscheck_rg.py --rg2    -> benchmarks/results/multibody_crosscheck_rg2.json
--rg2: the same replay of controller 4-RG2 (scripts/run_shallow_start_governor.py). Its reference chunk is the seed-7 block of
the primary draw in .shallow_start_parts; that block ran in a larger batch, so the comparison with it is approximate (float32
kernel grouping), not bit-exact.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import datetime
import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import multibody_crosscheck as mbc                                                   # noqa: E402

OUT_JSON = os.path.join(mbc.RESULTS, "multibody_crosscheck_rg.json")
SUMMARY_KEYS = ("pitch_rmse_deg", "pitch_pearson_r", "axle_load_rmse_N", "airborne_steps_multibody",
                "liftoff_steps_batched")


def _rg2_chunk(reg):
    import run_shallow_start_governor as p7
    name = next(n for n in p7.all_batches() if n.startswith(f"own_r{reg}_rg2"))
    row = next(r_ for r_ in json.load(open(p7.part_path(name)))["rows"]
               if r_["stage"] == "draw1" and r_["block"]["noise_seed"] == 7)
    return {"per_episode": row["per_episode"]}


def _rg_regime(job):
    reg, rg2 = job
    import torch
    torch.set_num_threads(1)
    import run_optionb_benchmark as ob
    import run_optionb_reference_governor as rg
    sm, ref = ob.strength()
    if rg2:
        import run_shallow_start_governor as p7
        chunk, params, key = _rg2_chunk(reg), p7.rg2_params(reg), rg.KEY2
    else:
        chunk, params, key = json.load(open(rg.chunk_path(reg, ob.NOISE_SEEDS[0], 1))), rg.selected_params(reg), rg.KEY
    lift_chunk = np.asarray(chunk["per_episode"]["liftoff_steps"])
    lifted = [int(i) for i in np.argsort(-lift_chunk, kind="stable") if lift_chunk[i] > 0]
    chosen = lifted[:mbc.FC_MAX_LIFTOFF]
    idxs = sorted(set(mbc.BATCH_SPECS[reg]) | set(chosen))
    sc = ob.scenarios(reg)
    r = rg.evaluate_rg(sc, reg, ob.NOISE_SEEDS[0], sm, ref, params, trace_env=idxs)
    eq = (lambda a, b: bool(np.allclose(a, b, rtol=1e-3, atol=1e-2, equal_nan=True))) if rg2 else \
        (lambda a, b: bool(np.array_equal(a, b, equal_nan=True)))
    same = {k: eq(np.asarray(r[k]), np.asarray(chunk["per_episode"][k], float))
            for k in ("success", "liftoff_steps", "stall_steps", "water_rate_g_s", "regolith_rate_g_s", "pitch_peak_deg",
                      "min_axle_load_N", "d_ref_mean_mm") if k in chunk["per_episode"]}
    rows = []
    for i in idxs:
        tr = r["traces"][i]
        row = mbc._replay_row(tr, reg, i, key)
        row["selected_as"] = "+".join([s for s, t in (("batch", i in mbc.BATCH_SPECS[reg]), ("liftoff", i in chosen)) if t])
        row["d_ref_mean_mm"] = float(np.mean(tr["depth_ref_m"]) * 1e3)
        row["depth_mean_mm"] = float(np.mean(tr["depth_m"]) * 1e3)
        row["batched_min_axle_load_N"] = float(np.min(tr["min_axle_load_N"]))
        rows.append(row)
    return {"rows": rows, "liftoff_scenarios_batched": {str(i): int(lift_chunk[i]) for i in sorted(lifted)},
            "liftoff_scenarios_replayed": sorted(chosen), "n_scenarios_simulated": len(sc),
            "traced_batch_equals_primary_seed7_chunk": same}


def _summary(rows):
    a = lambda k: np.array([np.nan if r_[k] is None else r_[k] for r_ in rows], float)
    return {"n_replayed": len(rows), "pitch_pearson_r_mean": float(np.nanmean(a("pitch_pearson_r"))),
            "pitch_pearson_r_min": float(np.nanmin(a("pitch_pearson_r"))),
            "pitch_rmse_deg_mean": float(a("pitch_rmse_deg").mean()),
            "axle_load_rmse_N_mean": float(a("axle_load_rmse_N").mean()),
            "airborne_episodes_multibody": int((a("airborne_steps_multibody") > 0).sum()),
            "airborne_steps_multibody_total": int(a("airborne_steps_multibody").sum()),
            "liftoff_episodes_batched": int((a("liftoff_steps_batched") > 0).sum()),
            "liftoff_steps_batched_total": int(a("liftoff_steps_batched").sum()),
            "distance_gap_m_mean": float((a("distance_m_batched") - a("distance_m_multibody")).mean()),
            "n_nan_rows": int(sum(r_["has_nan"] for r_ in rows))}


def _subset(rows, idxs):
    return [r_ for r_ in rows if r_["scenario"] in idxs]


def _controller4_reference():
    """The existing controller 4 / controller 1 replays (read-only, from the canonical multibody_crosscheck.json)."""
    d = json.load(open(os.path.join(mbc.RESULTS, "multibody_crosscheck.json")))
    out = {}
    for name, sec in (("mhe_qpcbf", d["batch_validation"]), ("fixed_conservative", d["fixed_conservative_replay"])):
        out[name] = {}
        for reg in ("1", "2"):
            rows = [r_ for r_ in sec["rows"] if str(r_["regime"]) == reg]
            out[name][reg] = dict(_summary(_subset(rows, mbc.BATCH_SPECS[int(reg)])),
                                  scenarios=sorted(r_["scenario"] for r_ in _subset(rows, mbc.BATCH_SPECS[int(reg)])),
                                  per_scenario={str(r_["scenario"]): {k: r_[k] for k in SUMMARY_KEYS}
                                                for r_ in _subset(rows, mbc.BATCH_SPECS[int(reg)])})
    return out


def main():
    rg2 = "--rg2" in sys.argv[1:]
    if not rg2 and "--rg" not in sys.argv[1:]:
        sys.exit("usage: MUJOCO_GL=egl python3 scripts/multibody_crosscheck_rg.py --rg | --rg2")
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(2) as pool:
        res = dict(zip((1, 2), pool.map(_rg_regime, ((1, rg2), (2, rg2)))))
    import run_optionb_reference_governor as rg
    if rg2:
        import run_shallow_start_governor as p7
        gov_params, phase, out_json = {f"R{k}": p7.rg2_params(k) for k in (1, 2)}, "7A", OUT_JSON.replace("_rg.json", "_rg2.json")
    else:
        gov_params, phase, out_json = {"R1": rg.selected_params(1), "R2": rg.selected_params(2)}, "5A", OUT_JSON
    per = {}
    for reg, R in res.items():
        batch_rows = _subset(R["rows"], mbc.BATCH_SPECS[reg])
        per[str(reg)] = {"all_replayed": _summary(R["rows"]),
                         "batch_scenarios": dict(_summary(batch_rows), scenarios=mbc.BATCH_SPECS[reg]),
                         "liftoff_scenarios_batched_seed7_full_batch": R["liftoff_scenarios_batched"],
                         "n_liftoff_scenarios_batched_seed7_full_batch": len(R["liftoff_scenarios_batched"]),
                         "liftoff_scenarios_replayed": R["liftoff_scenarios_replayed"],
                         "n_scenarios_simulated": R["n_scenarios_simulated"],
                         "traced_batch_equals_primary_seed7_chunk": R["traced_batch_equals_primary_seed7_chunk"]}
    rows = res[1]["rows"] + res[2]["rows"]
    focus = {f"R1_{i}": next(({k: r_[k] for k in SUMMARY_KEYS} for r_ in rows if r_["regime"] == 1 and r_["scenario"] == i), None)
             for i in (10, 26)}
    out = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": phase,
           "controller": rg.KEY2 if rg2 else rg.KEY, "governor_params": gov_params,
           "noise_seed": 7, "variant": "yaw_locked", "engine": {"name": "MuJoCo", "version": mbc.mujoco.__version__,
                                                               "render_backend": f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}",
                                                               "timestep_s": mbc.MJ_DT},
           "replay_functions": "multibody_crosscheck._replay_row / replay / compare (unchanged; same model as the "
                               "controller 4 and controller 1 replays)",
           "selection": f"batch scenarios {mbc.BATCH_SPECS} plus up to {mbc.FC_MAX_LIFTOFF} scenarios per regime with the "
                        "most batched 4-RG lift-off steps (noise seed 7, primary scenario draw)",
           "rows": rows, "per_regime": per, "regime1_controller4_airborne_scenarios": focus,
           "reference_replays_same_batch_scenarios": _controller4_reference(),
           "n_nan_rows": int(sum(r_["has_nan"] for r_ in rows)), "runtime_s": time.time() - t0,
           "flag_note": "--rg mode implemented as a companion script: scripts/multibody_crosscheck.py is a SHA-256-gated "
                        "source of the canonical multibody_crosscheck.json and is left byte-identical"}
    out = mbc._jsonable(out)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    for reg, p in per.items():
        for sel in ("batch_scenarios", "all_replayed"):
            s = p[sel]
            print(f"R{reg} {sel:13s} n {s['n_replayed']}: r mean {s['pitch_pearson_r_mean']:.3f} min "
                  f"{s['pitch_pearson_r_min']:.3f}, pitch RMSE {s['pitch_rmse_deg_mean']:.3f} deg, axle RMSE "
                  f"{s['axle_load_rmse_N_mean']:.2f} N, MuJoCo airborne {s['airborne_episodes_multibody']} eps / "
                  f"{s['airborne_steps_multibody_total']} steps, batched lift-off {s['liftoff_episodes_batched']} eps / "
                  f"{s['liftoff_steps_batched_total']} steps")
        print(f"   trace == chunk: {p['traced_batch_equals_primary_seed7_chunk']}")
    print(f"wrote {out_json} ({out['runtime_s']:.1f} s)")


if __name__ == "__main__":
    main()
