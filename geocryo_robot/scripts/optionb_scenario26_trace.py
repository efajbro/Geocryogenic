"""
Diagnostic: Regime 1 scenario 26 (2.95x asymmetric cobble) through the shared ExcavationPlant
with a FIXED commanded depth (the scenario's d_target, rate-limited boom servo) and a FIXED drum speed
(14 rad/s), coupled rover dynamics on. No controller reacts to the cobble, so the trace isolates the plant
physics (longitudinal inertia, unscaled planar-wedge force, unilateral axle loads).

    python3 scripts/optionb_scenario26_trace.py [--json OUT]
"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))

from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel  # noqa: E402
from geocryo_robot.env.excavation_interface import (  # noqa: E402
    ExcavationPlant, REGIMES, scenario_tensors, boom_servo_rate,
)

SCENARIO = 26
OMEGA_FIXED = 14.0


def run_trace(scenario_index: int = SCENARIO, omega: float = OMEGA_FIXED, device: str = "cpu"):
    from geocryo_robot import run_paper_benchmarks as rpb
    torch.manual_seed(rpb.EVAL_NOISE_SEED)
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=device)
    ref = sm.compute_bts(torch.tensor(77.2, device=device), torch.tensor(0.03, device=device))
    sc = rpb.generate_stressing_psr_scenarios(50)[scenario_index:scenario_index + 1]
    scen = scenario_tensors(sc, sm, ref, device, True)
    regime = REGIMES[1]
    plant = ExcavationPlant(scen, regime, sm, ref, device, enable_rover_dynamics=True)
    rows = []
    for k in range(plant.n_steps):
        s = plant.sense()
        d_dot = boom_servo_rate(plant.depth, plant.d_target)
        o = plant.actuate(torch.full((1,), omega, device=device), d_dot)
        ro = o["ro"]
        rows.append({
            "step": k, "t_s": (k + 1) * plant.dt, "x_m": float(ro["x"][0]),
            "c_true_Pa": float(s["c_dyn"][0]), "c_drum1_Pa": float(s["c_dyn1"][0]), "c_drum2_Pa": float(s["c_dyn2"][0]),
            "cobble_hit_drum1": bool(s["cobble_hit"][0] > 0), "cobble_hit_drum2": bool(s["cobble_hit2"][0] > 0),
            "depth_m": float(plant.depth[0]), "d_cut_m": float(o["d_cut"][0]),
            "slip": float(ro["slip"][0]), "skid": float(ro["skid"][0]), "v_act": float(ro["v_act"][0]),
            "drum1_torque": float(ro["tau_drum"][0, 0]), "drum2_torque": float(ro["tau_drum"][0, 1]),
            "drum1_tau_resist": float(ro["tau_resist"][0, 0]),
            "sigma_tau": float(s["sigma_tau"][0]), "pitch_deg": math.degrees(float(ro["theta"][0])),
            "pitch_rate": math.degrees(float(ro["theta_dot"][0])),
            "N_front": float(ro["N_front"][0]), "N_rear": float(ro["N_rear"][0]),
            "N_front_demand": float(ro["N_front_demand"][0]), "N_rear_demand": float(ro["N_rear_demand"][0]),
            "wheel_liftoff": bool(ro["wheel_liftoff"][0]), "min_axle_load_N": float(ro["min_axle_load_N"][0]),
            "a_x_step": float(ro["a_x_step"][0]), "a_x_abs_max": float(ro["a_x_abs_max"][0]),
            "a_x_newton_abs_max": float(ro["a_x_newton_abs_max"][0]), "v_floor_hit": bool(ro["v_floor_hit"][0]),
            "F_x_net_N": float(ro["F_net"][0, 0]), "traction_N": float(ro["traction_total"][0]),
            "stalled": bool(ro["stalled"][0].any()),
        })
    return {"scenario": sc[0], "omega_fixed_rad_s": omega, "regime": regime["name"], "dt_s": plant.dt,
            "rover_static_reference": {k: float(v) for k, v in plant.rover.ref.items()}, "rows": rows}


def print_table(tr, window=12):
    rows = tr["rows"]
    k1 = next((r["step"] for r in rows if r["cobble_hit_drum1"]), None)
    k2 = next((r["step"] for r in rows if r["cobble_hit_drum2"]), None)
    sc = tr["scenario"]
    print(f"scenario {sc['id']}: cobble_x = {sc['cobble_x']:.4f} m, x{sc['cobble_intensity']:.3f}, "
          f"cobble_dx = {sc['cobble_dx']:.4f} m, d_target = {1000 * sc['cut_depth_target']:.1f} mm, "
          f"omega = {tr['omega_fixed_rad_s']} rad/s; drum-1 entry step {k1}, drum-2 entry step {k2}")
    hdr = ("step", "c_true_Pa", "slip", "v_act", "drum1_torque", "sigma_tau", "pitch_rate", "N_front", "N_rear",
           "max|dv/dt|")
    print(" ".join(f"{h:>12s}" for h in hdr))
    lo = max(0, (k1 if k1 is not None else 0) - 4)
    sel = [r for r in rows if lo <= r["step"] < lo + window]
    if k2 is not None and k2 >= lo + window:
        sel += [r for r in rows if k2 - 2 <= r["step"] < k2 + 4]
    for r in sel:
        print(f"{r['step']:12d} {r['c_true_Pa']:12.1f} {r['slip']:12.4f} {r['v_act']:12.4f} {r['drum1_torque']:12.2f} "
              f"{r['sigma_tau']:12.3f} {r['pitch_rate']:12.3f} {r['N_front']:12.2f} {r['N_rear']:12.2f} "
              f"{r['a_x_abs_max']:12.3f}")
    print(f"episode: max |dv/dt| = {max(r['a_x_abs_max'] for r in rows):.3f} m/s^2, min axle load = "
          f"{min(r['min_axle_load_N'] for r in rows):.2f} N, lift-off steps = {sum(r['wheel_liftoff'] for r in rows)}, "
          f"stall steps = {sum(r['stalled'] for r in rows)}, final x = {rows[-1]['x_m']:.3f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tr = run_trace()
    print_table(tr)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(tr, f, indent=1)
