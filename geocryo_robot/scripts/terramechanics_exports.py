"""
FEE resultant-direction sensitivity and terramechanics parameter export.

Writes
  benchmarks/results/optionb_resultant_angle_sensitivity.json
      FEE resultant direction on the rotating drum at representative cut depths for delta = delta0 - 5, delta0,
      delta0 + 5 deg (delta0 = 20 deg) and both drum rotation senses: beta* (2001-angle grid), P, F_x / P, F_z / P,
      mean engagement angle psi_m; the destabilising pitch stiffness of the vertical drum reactions relative to the
      wheel-soil pitch stiffness k_theta; and an open-loop pitch / cut-depth simulation of the batched rover at a
      constant boom depth for both rotation senses (the reason for the benchmark's down-cutting sense).
  benchmarks/results/rover_terramechanics_params.json
      every wheel-soil parameter of the batched rover model and the MuJoCo replay (Bekker k_c, k_phi, n, soil
      cohesion / friction under the wheels, Janosi shear modulus K, wheel radius / width, compaction-resistance formula).

    python3 scripts/terramechanics_exports.py
"""
import datetime
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))

from geocryo_robot.physics import rover_dynamics as rd  # noqa: E402
from geocryo_robot.physics.terramechanics import (compute_cutting_force_vectorized, fee_resultant_factors,  # noqa: E402
                                                  drum_engagement_angle, FEE_ROTATION_SENSE, FEE_SENSES,
                                                  DRUM_RADIUS, DRUM_WIDTH, LUNAR_G)

RES = os.path.join(ROOT, "benchmarks", "results")
DELTA0 = rd.DELTA_DEG
DELTAS = (DELTA0 - 5.0, DELTA0, DELTA0 + 5.0)
DEPTHS = (0.010, 0.020, 0.030, 0.045, 0.060)
COHESION = {"regime1_representative": 9250.0, "regime2_representative": 27000.0}
RHO = 1650.0
PHI = 38.0
N_BETA = 2001


def fee(c, d, delta):
    P, _, _, b = compute_cutting_force_vectorized(
        alpha_deg=rd.ALPHA_DEG, delta_deg=delta, phi_deg=PHI, cohesion=torch.tensor([[c]], dtype=torch.float64),
        bulk_density=torch.tensor([[RHO]], dtype=torch.float64), cut_depth=torch.tensor([[d]], dtype=torch.float64),
        gravity=LUNAR_G, n_beta=N_BETA, device="cpu")
    return float(P[0, 0]), math.degrees(float(b[0, 0]))


def sensitivity():
    x_d = rd.DRUM_X_REF[0]
    k_theta = rd.RoverDynamics(1).k_theta
    out = {}
    for cname, c in COHESION.items():
        out[cname] = {}
        for delta in DELTAS:
            rows = []
            for d in DEPTHS:
                P, bstar = fee(c, d, delta)
                h = 1e-4
                dPdd = (fee(c, d + h, delta)[0] - fee(c, d - h, delta)[0]) / (2 * h)
                row = {"depth_m": d, "beta_star_deg": bstar, "P_N": P, "dP_dd_N_per_m": dPdd,
                       "psi_m_deg": math.degrees(drum_engagement_angle(d))}
                for sense in FEE_SENSES:
                    fx, fz, _ = fee_resultant_factors(d, rd.ALPHA_DEG, delta, sense=sense)
                    fx2, fz2, _ = fee_resultant_factors(d + h, rd.ALPHA_DEG, delta, sense=sense)
                    fx1, fz1, _ = fee_resultant_factors(d - h, rd.ALPHA_DEG, delta, sense=sense)
                    dFz_dd = fz * dPdd + P * (fz2 - fz1) / (2 * h)
                    # pitch moment of the two vertical reactions for a nose-down pitch dtheta (front drum deeper by
                    # x_d dtheta, rear shallower by x_d dtheta): dM/dtheta = 2 x_d^2 (-dF_z/dd) (nose-down positive);
                    # > 0 = destabilising (negative stiffness added to k_theta)
                    k_destab = 2.0 * x_d * x_d * (-dFz_dd)
                    row[sense] = {"Fx_over_P_front_drum": fx, "Fz_over_P": fz, "Fx_N_front_drum": fx * P,
                                  "Fz_N": fz * P, "resultant_angle_from_horizontal_deg": math.degrees(math.atan2(fz, fx)),
                                  "vertical_reaction_direction": "down" if fz < 0 else "up",
                                  "pitch_stiffness_from_vertical_reactions_Nm_rad": -k_destab,
                                  "destabilising_ratio_to_k_theta": k_destab / k_theta}
                rows.append(row)
            out[cname][f"delta_{delta:g}_deg"] = rows
    return out, {"x_d_m": x_d, "k_theta_Nm_rad": k_theta}


def open_loop_pitch(sense, c, d_target=0.030, T=3.0, dt=1.0 / 60.0):
    """Batched rover at a constant boom depth (ramped in 0.5 s), both drums rotating at 7 rad/s, cutting forces from
    the planar-wedge FEE at each drum's ACTUAL depth (boom depth + pitch/heave offset), re-evaluated at every rover
    integration sub-step (the plant's sub-step cutting model); no controller and no drum motor limit
    (infinite stall torque: the full FEE resultant is transmitted at 7 rad/s)."""
    rv = rd.RoverDynamics(1, device="cpu", dtype=torch.float32)
    rv.fee_sense = sense
    n = int(T / dt)
    th_max, th_min, Nmin, dmax = 0.0, 0.0, 1e9, 0.0
    lift = 0
    wedge = lambda face: torch.tensor([[fee(c, float(face[0, j]), DELTA0)[0] for j in range(2)]], dtype=torch.float32)
    dep_prev = 0.0
    for k in range(n):
        dep = min(d_target, d_target * (k + 1) * dt / 0.5)
        ro = rv.step_from_wedge(None, torch.full((1,), 7.0), torch.tensor([dep]), 0.30, dt, stall_torque=math.inf,
                                cut={"wedge_fn": wedge, "h_ahead": torch.zeros(1, 2), "depth_old": torch.tensor([dep_prev])})
        dep_prev = dep
        d_j = ro["d_cut_end"]
        th = math.degrees(float(rv.theta[0]))
        th_max, th_min = max(th_max, th), min(th_min, th)
        N = min(float(ro["N_front"][0]), float(ro["N_rear"][0]))
        Nmin = min(Nmin, N)
        lift += int(N <= 0.0)
        dmax = max(dmax, float(d_j.max()))
        if abs(th) > 20.0:
            break
    return {"sense": sense, "cohesion_Pa": c, "boom_depth_m": d_target, "duration_s": (k + 1) * dt,
            "pitch_max_deg": th_max, "pitch_min_deg": th_min, "min_axle_load_N": Nmin, "liftoff_steps": lift,
            "max_actual_drum_depth_m": dmax, "diverged": bool(abs(th_max) > 5.0 or abs(th_min) > 5.0)}


def terramechanics_params():
    ref = rd.static_reference()
    return {
        "wheel": {"radius_m": rd.WHEEL_RADIUS, "width_m": rd.WHEEL_WIDTH, "count": 4, "wheelbase_m": rd.WHEELBASE,
                  "track_half_width_m": rd.WHEEL_Y},
        "bekker": {"k_c_N_m_np1": rd.K_C, "k_phi_N_m_np2": rd.K_PHI, "n": 1.0,
                   "K_bekker_k_c_plus_b_k_phi_N_m2": rd.bekker_K(),
                   "load_sinkage": "N = (2/3) (k_c + b k_phi) sqrt(2 r) z^1.5  (rigid wheel, n = 1)",
                   "source": "Bekker (1969) / Wong (2008) lunar soil simulant values"},
        "wheel_soil_shear": {"c_wheel_Pa": rd.C_SURF, "phi_wheel_deg": rd.PHI_SURF_DEG, "K_shear_m": rd.K_SHEAR,
                             "traction": "Janosi-Hanamoto integrated over l = sqrt(2 r z): "
                                         "T = (b l c + N tan phi) [1 - (1 - e^{-|s| l / K}) / (|s| l / K)] sign(s)"},
        "compaction_resistance": {"formula": "R = (k_c + b k_phi) z^2 / 2 per wheel (Bekker compaction resistance, n = 1)",
                                  "direction_regularisation": f"R tanh(v_x / {rd.V_REG}) (same in MuJoCo)"},
        "slip_definition": "s = (v_w - v_x) / max(v_w, v_x, 1e-3) in [-1, 1]",
        "contact_damping": {"pitch_damping_ratio": rd.SOIL_DAMPING_RATIO,
                            "note": "stiffness-proportional damping, same time constant in the batched model and MuJoCo"},
        "static_reference": {k: float(v) for k, v in ref.items() if isinstance(v, (int, float))},
        "cutting_soil_model": {"alpha_deg": rd.ALPHA_DEG, "delta_deg": rd.DELTA_DEG, "phi_deg": PHI,
                               "drum_radius_m": DRUM_RADIUS, "drum_width_m": DRUM_WIDTH,
                               "fee_rotation_sense": FEE_ROTATION_SENSE},
        "used_by": ["physics/rover_dynamics.py (batched model)", "scripts/multibody_crosscheck.py (MuJoCo replay)"],
    }


def conclusion_text(sens, loops):
    """Every number in the conclusion is taken from the table it summarises (nothing is hard-coded)."""
    pts = [(r, dk) for byd in sens.values() for dk, rows in byd.items() for r in rows]
    ratio = lambda r, s: r[s]["destabilising_ratio_to_k_theta"]
    up = [ratio(r, "up_cutting_mirror_pair") for r, _ in pts]
    dn_pos = [(ratio(r, "down_cutting_mirror_pair"), r["depth_m"], dk) for r, dk in pts
              if ratio(r, "down_cutting_mirror_pair") > 0.0]
    fz = [abs(r["down_cutting_mirror_pair"]["Fz_over_P"]) for r, _ in pts]
    t_up = [l["duration_s"] for l in loops if l["sense"] == "up_cutting_mirror_pair"      # runs stop past 20 deg
            and max(abs(l["pitch_max_deg"]), abs(l["pitch_min_deg"])) > 20.0]
    n_up = sum(l["sense"] == "up_cutting_mirror_pair" for l in loops)
    div_dn = sum(l["diverged"] for l in loops if l["sense"] == "down_cutting_mirror_pair")
    if dn_pos:
        where = sorted({f"{dk.split('_')[1]} deg / {1e3 * d:g} mm" for _, d, dk in dn_pos})
        dn = (f"stabilising except at (delta / depth) {', '.join(where)}, where they are mildly destabilising "
              f"({min(v for v, _, _ in dn_pos):.2f}-{max(v for v, _, _ in dn_pos):.2f} k_theta, net-stable while < 1)")
    else:
        dn = "stabilising at every tabulated point"
    dive = f" (after {min(t_up):.2f}-{max(t_up):.2f} s)" if t_up else ""
    return (f"over every tabulated delta, depth and cohesion the up-cutting pair's vertical reactions add a destabilising "
            f"pitch stiffness of {min(up):.1f}-{max(up):.1f} k_theta, and {len(t_up)} of {n_up} open-loop up-cutting runs "
            f"nose-dive past 20 deg{dive}. The down-cutting pair's reactions are {dn}; {div_dn} open-loop down-cutting runs "
            f"diverged. The direction of the down-cutting vertical reaction depends on delta through the sign-change depth "
            f"listed above; its magnitude stays <= {max(fz):.2f} P over the table.")


def main():
    t0 = time.time()
    sens, geo = sensitivity()
    loops = [open_loop_pitch(s, c) for c in COHESION.values() for s in FEE_SENSES]
    sens_json = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "4",
        "benchmark_rotation_sense": FEE_ROTATION_SENSE,
        "rotation_senses": {
            "down_cutting_mirror_pair": "front drum bottom moves rearward, buckets sweep down the face and under: "
                                        "F_x = +P sin(alpha+delta+psi_m) (front), F_z = -P cos(alpha+delta+psi_m)",
            "up_cutting_mirror_pair": "front drum bottom moves forward, buckets rise up the face: "
                                      "F_x = -P sin(alpha+delta-psi_m) (front), F_z = -P cos(alpha+delta-psi_m)",
            "rear_drum": "mirror image of the front drum (F_x -> -F_x, F_z unchanged)",
            "pre_phase3a": "F_x = -P sin(alpha+delta) (front), F_z = +P cos(alpha+delta): horizontal sign of the "
                           "up-cutting sense with an upward vertical reaction -- no single rotation sense produces it"},
        "alpha_deg": rd.ALPHA_DEG, "delta0_deg": DELTA0, "deltas_deg": list(DELTAS), "depths_m": list(DEPTHS),
        "phi_deg": PHI, "rho_kg_m3": RHO, "beta_grid_size": N_BETA, "cohesions_Pa": COHESION, "geometry": geo,
        "sensitivity": sens,
        "open_loop_pitch_depth_loop": loops,
        "down_cutting_vertical_sign_change_depth_m": {
            f"delta_{dl:g}_deg": DRUM_RADIUS * (1.0 - math.cos(2.0 * math.radians(90.0 - rd.ALPHA_DEG - dl)))
            for dl in DELTAS},
        "down_cutting_vertical_sign_change_rule": "F_z changes from down to up where alpha + delta + psi_m = 90 deg, "
                                                  "i.e. d = r [1 - cos(2 (90 deg - alpha - delta))]",
        "max_destabilising_ratio_to_k_theta": {
            sense: max(r[sense]["destabilising_ratio_to_k_theta"] for byd in sens.values() for rows in byd.values()
                       for r in rows) for sense in FEE_SENSES},
        "conclusion": conclusion_text(sens, loops),
        "runtime_s": time.time() - t0,
    }
    with open(os.path.join(RES, "optionb_resultant_angle_sensitivity.json"), "w") as f:
        json.dump(sens_json, f, indent=2)
    tp = {"generated_utc": sens_json["generated_utc"], "option_b_phase": "4", **terramechanics_params()}
    with open(os.path.join(RES, "rover_terramechanics_params.json"), "w") as f:
        json.dump(tp, f, indent=2)
    for cname, byd in sens.items():
        for dk, rows in byd.items():
            for r in rows:
                if r["depth_m"] in (0.02, 0.045):
                    print(f"{cname} {dk} d={r['depth_m']}: beta* {r['beta_star_deg']:.2f} deg P {r['P_N']:.1f} N | "
                          + " | ".join(f"{s}: Fz/P {r[s]['Fz_over_P']:+.3f} destab/k_theta "
                                       f"{r[s]['destabilising_ratio_to_k_theta']:+.2f}" for s in FEE_SENSES))
    for l in loops:
        print(l)
    print("wrote optionb_resultant_angle_sensitivity.json, rover_terramechanics_params.json")


if __name__ == "__main__":
    main()
