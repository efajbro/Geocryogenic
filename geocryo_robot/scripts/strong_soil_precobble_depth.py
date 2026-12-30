#!/usr/bin/env python3
"""
Why controller 3c recovers at three times the cohesion in Regime 2: boom depth and drum torque over the last second before
the front drum meets the cobble, controllers 3c and 4 at the target depth, cohesion x3, noise seed 7, on the five Regime 2
scenarios of the MuJoCo batch (5, 15, 25, 32, 45). Single-scenario runs of the unchanged benchmark plant.

  python3 scripts/strong_soil_precobble_depth.py --scenario N     one part file (about 2 minutes, one thread)
  python3 scripts/strong_soil_precobble_depth.py --merge          benchmarks/results/strong_soil_precobble_depth.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                      # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "benchmarks", "results")
OUT, PARTS = os.path.join(RES, "strong_soil_precobble_depth.json"), os.path.join(RES, ".strong_soil_parts")
SCENARIOS, KEYS, MULT, WINDOW = (5, 15, 25, 32, 45), ("mhe_p_cobble_guard", "mhe_qpcbf"), 3.0, 20      # 20 steps of 50 ms


def run(scenario):
    import torch
    torch.set_num_threads(1)
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    sc = ob.scenarios(2, cohesion_multiplier=MULT)[scenario]
    out = {}
    for k in KEYS:
        t = ob.evaluate([sc], k, 2, 7, sm, ref, trace_env=0)["trace"]
        a = lambda n: np.asarray(t[n], dtype=float)
        cob = a("cobble_hit") > 0
        i = int(np.argmax(cob)) if cob.any() else None
        out[k] = {"cobble_step": i, "stall_steps": int((a("stalled") > 0).sum()),
                  "depth_before_mm": None if i is None else float(1e3 * a("depth_m")[max(i - WINDOW, 0):i].mean()),
                  "torque_before_Nm": None if i is None else float(a("tau_drum1_Nm")[max(i - WINDOW, 0):i].mean()),
                  "cohesion_before_kPa": None if i is None else float(1e-3 * a("c_drum1_Pa")[i - 1])}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, choices=SCENARIOS)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.scenario is not None:
        os.makedirs(PARTS, exist_ok=True)
        json.dump(run(a.scenario), open(os.path.join(PARTS, f"{a.scenario}.json"), "w"), indent=1)
    if a.merge:
        rows = {str(s): json.load(open(os.path.join(PARTS, f"{s}.json"))) for s in SCENARIOS}
        json.dump({"regime": 2, "cohesion_multiplier": MULT, "noise_seed": 7, "window_steps": WINDOW, "scenarios": rows}, open(OUT, "w"), indent=1)
        for s, r in rows.items():
            print(s, {k: {q: (round(v, 1) if isinstance(v, float) else v) for q, v in x.items()} for k, x in r.items()})
