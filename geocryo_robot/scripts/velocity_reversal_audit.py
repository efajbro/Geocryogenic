#!/usr/bin/env python3
"""
Step-to-step velocity reversals of the stored Regime 2 traces and the 4x sub-step refinement of the same runs.

Events: period-2 velocity reversals (increments + - + or - + -, each above 1 mm/s) of optionb_fig5_trace.json, found by
optionb_manuscript_tables.velocity_reversals(). Each event gets the first class that applies:
  constant_command   the commanded drum speed does not change over the four steps (fixed schedule)
  follows_command    the commanded drum speed reverses on the same three increments with the same signs as the velocity
  cobble_restart     the remaining events: the front drum stops or restarts at a cobble while the command changes
Refinement: Regime 2 scenario 32 alone, noise seed 7, integrated with 2 ms and with 0.5 ms rover sub-steps. The runs are
single-scenario, so their sensor noise differs from that of the stored 50-scenario batch; only 2 ms and 0.5 ms are compared.

  python3 scripts/velocity_reversal_audit.py --controller KEY     one part file (about 5 minutes, one thread)
  python3 scripts/velocity_reversal_audit.py --merge              benchmarks/results/velocity_reversals.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                      # noqa: E402

import optionb_manuscript_tables as T                                   # noqa: E402

OUT = os.path.join(T.RES, "velocity_reversals.json")
PARTS = os.path.join(T.RES, ".velocity_reversal_parts")
CONTROLLERS = ("fixed_conservative", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf",
               "true_state_qpcbf", "mpc_n5")
SCENARIO, N_STEPS, SUBSTEPS_S = 32, 430, (2.0e-3, 0.5e-3)               # 430 steps: past the last stored event


def period2(v):
    """first steps of all period-2 reversals of a velocity history"""
    d = np.diff(np.asarray(v, dtype=float))
    b, s = np.abs(d) > 1e-3, np.sign(d)
    return [int(i) for i in np.nonzero((s[:-2] * s[1:-1] < 0) & (s[1:-1] * s[2:] < 0) & b[:-2] & b[1:-1] & b[2:])[0]]


def classify(events, controllers):
    out = []
    for e in events:
        i = e["first_step"]
        dc = np.diff(np.asarray(controllers[e["controller"]]["omega_cmd"][i:i + 4], dtype=float))
        if np.all(np.abs(dc) < 1e-6):
            c = "constant_command"
        elif not e["on_cobble"] and np.array_equal(np.sign(dc), np.sign(e["dv_mm_s"])):
            c = "follows_command"
        else:
            c = "cobble_restart"
        out.append({"regime": e["regime"], "controller": e["controller"], "first_step": i, "on_cobble": e["on_cobble"], "class": c,
                    "max_abs_dv_mm_s": max(abs(v) for v in e["dv_mm_s"])})
    return out


def run(key, max_substep, n_steps=N_STEPS):
    """velocity history (m/s) of the single-scenario run with the given largest rover sub-step"""
    import run_optionb_benchmark as ob
    from geocryo_robot.physics import rover_dynamics as rd
    base = rd.RoverDynamicsParams
    rd.RoverDynamicsParams = lambda **kw: base(**{**kw, "max_substep": max_substep})
    try:
        sm, ref = ob.strength()
        t = ob.evaluate([ob.scenarios(2)[SCENARIO]], key, 2, 7, sm, ref, trace_env=0, n_steps=n_steps)["trace"]
    finally:
        rd.RoverDynamicsParams = base
    return np.asarray(t["v_act_m_s"], dtype=float)


def compare(a, b, dt=0.05):
    d = np.abs(a - b)
    return {"events_2ms": period2(a), "events_0p5ms": period2(b), "max_abs_diff_mm_s": 1e3 * float(d.max()),
            "rms_diff_mm_s": 1e3 * float(np.sqrt(np.mean(d ** 2))), "steps_diff_above_5_mm_s": int((d > 5e-3).sum()),
            "largest_step_2ms_mm_s": 1e3 * float(np.abs(np.diff(a)).max()),
            "largest_step_0p5ms_mm_s": 1e3 * float(np.abs(np.diff(b)).max()),
            "travel_2ms_m": float(a.sum() * dt), "travel_0p5ms_m": float(b.sum() * dt),
            "travel_diff_pct": 100.0 * abs(float(b.sum() / a.sum()) - 1.0)}


def stopped_drum_steps(controllers):
    """largest velocity step (mm/s) on the cobble while the front drum turns slower than 0.5 rad/s"""
    out = {}
    for k in ("mhe_qpcbf", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard"):
        v, w, c = (np.asarray(controllers[k][n], dtype=float) for n in ("v_act_m_s", "omega_drum1", "cobble_hit"))
        dv = 1e3 * np.abs(np.diff(v))[(c[1:] > 0) & (w[1:] < 0.5)]
        out[k] = float(dv.max()) if dv.size else None
    return out


# the same metric on the traces of the earlier drum-force model, without the reversal of Eq. (3)
STOPPED_BEFORE = {"mhe_qpcbf": 176.9368, "mhe_qpcbf_no_contact": 176.9368,
                  "continuous_mhe_p": 83.0833, "mhe_p_cobble_guard": 71.1962}


def merge():
    J = T.load("optionb_fig5_trace.json")["regimes"]["2"]["controllers"]
    ev = classify(T.velocity_reversals(), J)
    n = lambda c: sum(e["class"] == c for e in ev)
    runs = {k: json.load(open(os.path.join(PARTS, k + ".json"))) for k in CONTROLLERS}
    out = {"events": ev, "counts": {"total": len(ev), "regime_2": sum(e["regime"] == "2" for e in ev), "changing_command": len(ev) - n("constant_command"),
                                    **{c: n(c) for c in ("constant_command", "follows_command", "cobble_restart")},
                                    "by_controller": {k: sum(e["controller"] == k for e in ev) for k in CONTROLLERS}},
           "stopped_drum_max_step_mm_s": {"without_reversal": STOPPED_BEFORE, "with_reversal": stopped_drum_steps(J)},
           "follows_command_max_abs_dv_mm_s": max(e["max_abs_dv_mm_s"] for e in ev if e["class"] == "follows_command"),
           "refinement": {"scenario": SCENARIO, "n_steps": N_STEPS, "substeps_ms": [1e3 * s for s in SUBSTEPS_S], "controllers": runs,
                          "max_travel_diff_pct": max(r["travel_diff_pct"] for r in runs.values()),
                          "max_rms_diff_mm_s": max(r["rms_diff_mm_s"] for r in runs.values())}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=CONTROLLERS)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.controller:
        import torch
        torch.set_num_threads(1)
        os.makedirs(PARTS, exist_ok=True)
        r = compare(*[run(a.controller, s) for s in SUBSTEPS_S])
        json.dump(r, open(os.path.join(PARTS, a.controller + ".json"), "w"), indent=1)
        print(a.controller, r)
    if a.merge:
        merge()
