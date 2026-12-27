"""
Empirical check of the closed-form cobble-survival bound.

Cohesion scaling: a k-fold cohesion step multiplies only the COHESIVE part of the drum torque,
    tau = tau_c + tau_g,   tau_c = k_c c d,   tau_g = k_g rho d^2   ->   tau_cobble = k tau_c + tau_g   (not k tau_0).
With the affine axle-load map N_i = a0_i + a_i1 tau_1 + a_i2 tau_2 (exact quasi-static loads of the planar model with
the FEE resultant direction and payload), a cobble under drum j (other drum o) keeps axle i loaded iff
    a0_i + a_ij (k tau_c + tau_g) + a_io (tau_c + tau_g) > 0
    <=>  tau_c < (a0_i + (a_ij + a_io) tau_g) / (-(k a_ij + a_io))         (only if k a_ij + a_io < 0)
    <=>  tau_0 = tau_c + tau_g < (a0_i - a_ij (k - 1) tau_g) / (-(k a_ij + a_io)).
The critical (axle, cobble drum) pair is the one with the smallest admissible tau_0; the bound is evaluated at the
benchmark reference depth for both regimes' nominal density. The legacy kappa-scaling form (tau_1 = k tau_0) is kept
for comparison under "legacy_k_tau0".

Closed form (brain/safety_shield.GroundContactModel, exact quasi-static axle loads of the planar rover model, affine in
the two drum torques):
    N_f = a0 + a_f1 tau_1 + a_f2 tau_2            (a0 = 87.48 N, a_f1 ~ -1.25, a_f2 ~ +0.47 N per N m)
Before an unforeseen cobble both drums cut at tau_0; a k-fold cohesion step under the front drum raises tau_1 to
k tau_0 (capped by the 150 N m stall torque). The front axle stays loaded iff
    a0 + a_f1 k tau_0 + a_f2 tau_0 > 0   <=>   tau_0 < a0 / (-a_f1 k - a_f2),
and the corresponding pre-cobble per-axle load a0 + (a_f1 + a_f2) tau_0 is the axle reserve a reactive controller must
hold. The values (cohesion scaling, FEE direction, payload) are computed below and written to the JSON.

Empirical check: the benchmark's heave-constrained mhe_qpcbf on Regime 2 (all 50 scenarios, noise seed 7) with the
ground-contact bound N_axle,min = 17.5 N (the benchmark value, N_margin = 35 N) and the closed-form k = 3 pre-cobble
axle load (set at run time from closed_form()).
The bound is passed by overriding run_optionb_benchmark.N_AXLE_MIN_N in this process only (the barrier reads it at
call time); the locked benchmark script and its results are not modified. Success definition unchanged (strict).

Output: benchmarks/results/optionb_cobble_bound_check.json
"""
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, HERE)

import numpy as np
import torch

import run_optionb_benchmark as ob
from geocryo_robot.brain.safety_shield import GroundContactModel
from geocryo_robot.physics import rover_dynamics as rd
from geocryo_robot.physics.terramechanics import DRUM_RADIUS, MOTOR_STALL_TORQUE

REGIME = 2
SEED = 7
BOUNDS_N = [17.5, None]          # [benchmark bound, closed-form bound (set in main from the k = 3 closed form)]
COBBLE_FACTORS = [2.5, 2.95, 3.0, 3.5]


def closed_form():
    from geocryo_robot.env.excavation_interface import controller_model_constants
    mc = controller_model_constants("cpu")
    rv = rd.RoverDynamics(1, dtype=torch.float64)
    gcm = GroundContactModel(rv, DRUM_RADIUS, 1.0, 1.0, 1.0)
    d = rd.D_REF_CUT
    beta = rv.beta_from_depth(torch.tensor([d], dtype=torch.float64))
    a0, A = gcm.coefficients(beta)
    a0v = [float(a0[0, i]) for i in range(2)]
    Av = [[float(A[0, i, j]) for j in range(2)] for i in range(2)]
    tau_g = mc["k_g"] * mc["rho_nominal"] * d * d
    out = {"a0_N": a0v[0], "a0_rear_N": a0v[1], "a_f1_N_per_Nm": Av[0][0], "a_f2_N_per_Nm": Av[0][1],
           "a_r1_N_per_Nm": Av[1][0], "a_r2_N_per_Nm": Av[1][1],
           "evaluated_at_depth_m": d, "k_c_Nm_per_Pa_m": mc["k_c"], "k_g_Nm_per_kg_m3_m2": mc["k_g"],
           "rho_nominal_kg_m3": mc["rho_nominal"], "tau_g_Nm": tau_g,
           "torque_split": "tau = tau_c + tau_g, tau_c = k_c c d, tau_g = k_g rho d^2 (planar-wedge FEE, exact)",
           "cobble_scaling": "tau_cobble = k tau_c + tau_g (cohesion scaling)",
           "by_cobble_factor": {}, "legacy_k_tau0": {}}
    names = ("front", "rear")
    for k in COBBLE_FACTORS:
        cands = []
        for j in range(2):                 # drum under the cobble
            o = 1 - j
            for i in range(2):             # axle
                den = -(k * Av[i][j] + Av[i][o])
                if den <= 0.0:
                    cands.append({"axle": names[i], "cobble_drum": j + 1, "bounded": False,
                                  "note": "k a_ij + a_io >= 0: this axle is not unloaded by the cobble"})
                    continue
                tc = (a0v[i] + (Av[i][j] + Av[i][o]) * tau_g) / den
                t0 = tc + tau_g
                cands.append({"axle": names[i], "cobble_drum": j + 1, "bounded": True, "tau_c_max_Nm": tc,
                              "tau0_max_Nm": t0, "cobble_torque_Nm": k * tc + tau_g,
                              "required_pre_cobble_axle_load_N": a0v[i] + (Av[i][0] + Av[i][1]) * t0})
        b = [c for c in cands if c["bounded"] and c["tau_c_max_Nm"] > 0]
        crit = min(b, key=lambda c: c["tau0_max_Nm"]) if b else None
        out["by_cobble_factor"][str(k)] = {
            "candidates": cands, "critical": crit,
            "tau0_max_Nm": crit["tau0_max_Nm"] if crit else None,
            "cobble_torque_Nm": crit["cobble_torque_Nm"] if crit else None,
            "below_stall_torque": bool(crit["cobble_torque_Nm"] < MOTOR_STALL_TORQUE) if crit else None,
            "required_pre_cobble_axle_load_N": crit["required_pre_cobble_axle_load_N"] if crit else None,
            "reserve_fraction_of_W_per_axle_pair": (2.0 * crit["required_pre_cobble_axle_load_N"] / rd.W_LUNAR)
            if crit else None,
        }
        den = -Av[0][0] * k - Av[0][1]
        out["legacy_k_tau0"][str(k)] = {"tau0_max_Nm": a0v[0] / den if den > 0 else None,
                                        "formula": "tau0 < a0 / (-a_f1 k - a_f2) (front axle, front cobble, tau_1 = k tau0)"}
    return out


def main():
    t0 = time.time()
    cf = closed_form()
    # second empirical bound = the cohesion-scaling closed form's required pre-cobble axle load for k = 3
    BOUNDS_N[1] = round(cf["by_cobble_factor"]["3.0"]["required_pre_cobble_axle_load_N"], 1)
    sm, ref = ob.strength()
    sc = ob.scenarios(REGIME)
    runs = {}
    default = ob.N_AXLE_MIN_N
    for nmin in BOUNDS_N:
        ob.N_AXLE_MIN_N = nmin
        t1 = time.time()
        o = ob.evaluate(sc, "mhe_qpcbf", REGIME, SEED, sm, ref)
        lift = o["liftoff_steps"]
        runs[f"{nmin:.1f}"] = {
            "N_axle_min_N": nmin, "N_margin_N": 2.0 * nmin, "Fz_sum_bound_N": rd.W_LUNAR - 2.0 * nmin,
            "success_rate_pct": float(o["success"].mean() * 100.0),
            "liftoff_free_pct": float(np.mean(lift == 0) * 100.0),
            "mean_liftoff_steps": float(lift.mean()),
            "stall_free_pct": float(np.mean(o["stall_steps"] == 0) * 100.0),
            "melt_free_pct": float(np.mean(o["melt"] < 0.5) * 100.0),
            "overtemp_free_pct": float(np.mean(o["overtemp_steps"] == 0) * 100.0),
            "throughput_g_s": float(o["throughput_g_s"].mean()),
            "P_elec_mean_W": float(o["P_elec_mean_W"].mean()),
            "min_axle_load_N_median": float(np.median(o["min_axle_load_N"])),
            "drum1_cobble_episodes": int(np.sum(o["drum1_cobble_first_step"] >= 0)),
            "runtime_s": time.time() - t1,
        }
        print(f"N_axle_min {nmin:5.1f} N: " + ", ".join(f"{k} {v:.3f}" for k, v in runs[f'{nmin:.1f}'].items()
                                                         if isinstance(v, float)), flush=True)
    ob.N_AXLE_MIN_N = default
    lo, hi = runs[f"{BOUNDS_N[0]:.1f}"], runs[f"{BOUNDS_N[1]:.1f}"]
    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "regime": REGIME, "noise_seed": SEED, "n_scenarios": len(sc), "controller": "mhe_qpcbf",
        "success_definition": "stall_steps == 0 AND wheel_liftoff_steps == 0 AND melt_exceeded == False AND "
                              "overtemp_steps == 0 (unchanged)",
        "closed_form": cf,
        "runs": runs,
        "bounds_N": list(BOUNDS_N),
        "bound_source": "N_axle_min = 17.5 N (benchmark) and the cohesion-scaling closed-form pre-cobble axle load for "
                        "k = 3 (critical axle / cobble-drum pair)",
        "comparison_closed_form_bound_vs_17p5": {
            "success_rate_pct_change": hi["success_rate_pct"] - lo["success_rate_pct"],
            "mean_liftoff_steps_change": hi["mean_liftoff_steps"] - lo["mean_liftoff_steps"],
            "liftoff_free_pct_change": hi["liftoff_free_pct"] - lo["liftoff_free_pct"],
            "throughput_penalty_pct": 100.0 * (1.0 - hi["throughput_g_s"] / lo["throughput_g_s"]),
            "cobble_impact_liftoff_eliminated": bool(hi["liftoff_free_pct"] == 100.0),
        },
        "method_note": "N_axle_min overridden in-process via run_optionb_benchmark.N_AXLE_MIN_N; benchmark script "
                       "and benchmark JSONs unchanged",
        "runtime_s": time.time() - t0,
    }
    path = os.path.join(ob.OUT_DIR, "optionb_cobble_bound_check.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["closed_form"]["by_cobble_factor"]["3.0"]["critical"]),
          json.dumps(out["comparison_closed_form_bound_vs_17p5"]))
    print("wrote", path)


if __name__ == "__main__":
    main()
