#!/usr/bin/env python3
"""
Controller 4-RG (key mhe_qpcbf_rg): controller 4 (MHE + QP-CBF + ground-contact barrier) with the
deterministic scalar reference governor of brain/reference_governor.py, on the deterministic controller benchmark.

Strictly additive: scripts/run_optionb_benchmark.py, the nine controllers, the plant and the canonical result JSONs are
not modified. evaluate_rg() is the controller-4 branch of run_optionb_benchmark.evaluate() copied statement for
statement, with ONE change: the depth reference tracked by the boom servo is the governed reference d_ref(t) instead of
the scenario target d_target. With params=None it reproduces evaluate(..., "mhe_qpcbf") bit for bit (checked by
tests/test_reference_governor_and_anchor.py); the governor draws no random numbers, so 4-RG sees the same sensor-noise
realisation as controller 4 in every episode (paired design).

Governor parameters (brain/reference_governor.ReferenceGovernorParams):
  fixed a priori (hardware / design constants, never tuned):
      r_down = |D_DOT_MIN| = 0.10 m/s (boom retract limit), r_up = 0.1 D_DOT_MAX = 5 mm/s, t_dwell = 1.0 s, d_min = 8 mm
  tuned on the single held-out development seed DEV_SEED = 9001 (scenario draw seed 9001 in both regimes, sensor-noise
      seed 9001; never on the primary noise seeds 7/17/29/43/71, the primary scenario seeds 2026/2027 or the draw-2
      scenario seeds 3026/3027): (m_low, m_high) over DEV_GRID, chosen by SELECTION_RULE (select()).

Usage (CPU, one process per chunk; run chunks with xargs -P 2):
  python3 scripts/run_optionb_reference_governor.py --dev --regime R --m-low X --m-high Y
  python3 scripts/run_optionb_reference_governor.py --select
  python3 scripts/run_optionb_reference_governor.py --regime R --seeds S [--draw 2]
  python3 scripts/run_optionb_reference_governor.py --forensics
  python3 scripts/run_optionb_reference_governor.py --conservation
  python3 scripts/run_optionb_reference_governor.py --merge     -> benchmarks/results/optionb_reference_governor.json
"""
import argparse
import datetime
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, HERE)

import numpy as np                                                                   # noqa: E402
import scipy.stats                                                                   # noqa: E402
import torch                                                                         # noqa: E402

import run_optionb_benchmark as ob                                                   # noqa: E402
from geocryo_robot.brain.reference_governor import (                                 # noqa: E402
    ScalarReferenceGovernor, ReferenceGovernorParams, ALLOWED_SIGNALS)
from geocryo_robot.brain.reference_governor_rg2 import StartShallowGovernor, StartShallowParams   # noqa: E402
from geocryo_robot.physics import rover_dynamics as rd                               # noqa: E402

KEY = "mhe_qpcbf_rg"
KEY2 = "mhe_qpcbf_rg2"           # start-shallow governor + 3c cobble guard (scripts/run_shallow_start_governor.py)
LABEL = "4-RG. MHE + QP-CBF + contact + scalar reference governor"
DEVICE = ob.DEVICE
OUT_DIR = ob.OUT_DIR
OUT_JSON = os.path.join(OUT_DIR, "optionb_reference_governor.json")
PART_DIR = os.path.join(OUT_DIR, ".optionb_parts_rg")
DEV_DIR = os.path.join(OUT_DIR, ".optionb_parts_rg_dev")
DEV_SEED = 9001
EVAL_SEEDS = {"primary_noise_seeds": ob.NOISE_SEEDS, "primary_scenario_seeds": ob.SCENARIO_SEEDS,
              "draw2_scenario_seeds": ob.SCENARIO_SEEDS_DRAW2, "draw2_noise_seed": ob.NOISE_SEEDS[0]}

# --- governor parameters --------------------------------------------------------------------------------------------
FIXED_PARAMS = {"d_min": 0.008, "r_down": -ob.D_DOT_MIN, "r_up": 0.1 * ob.D_DOT_MAX, "t_dwell": 1.0}
FIXED_PROVENANCE = {"d_min": "8 mm, middle of the 6-10 mm floor range of the Phase 5A specification (fixed a priori)",
                    "r_down": "|D_DOT_MIN| = 0.10 m/s, the boom retract-rate limit (hardware)",
                    "r_up": "0.1 x D_DOT_MAX = 5 mm/s, one tenth of the boom plunge-rate limit (fixed a priori)",
                    "t_dwell": "1.0 s, lower end of the 1-2 s dwell range of the Phase 5A specification (fixed a priori)"}
DEV_GRID = [(m_low, round(m_low + gap, 2)) for m_low in (0.4, 0.5, 0.6, 0.7) for gap in (0.1, 0.2)]
SELECTION_RULE = ("maximise the development-draw strict successes summed over both regimes (100 episodes); ties broken "
                  "by the larger mean over the two regimes of the water rate divided by the grid maximum of that regime")
# selected on the development seed by select() (tests/test_reference_governor_and_anchor.py re-derives it from the recorded grid)
SELECTED = {"m_low": 0.7, "m_high": 0.8}     # development score 98/100 successes; m_low = 0.7 is the grid's upper edge

# controller-side signals: everything else in plant.sense() is privileged truth (metrics and traces only)
PRIVILEGED_SENSE_KEYS = ("x_vec", "T_surf", "T_hot", "ice_surf", "cobble_hit", "cobble_hit2", "drum_x", "c_dyn1",
                         "c_dyn2", "c_dyn", "escaped_g", "N_true")


def governor_params(regime_id, m_low, m_high):
    return dict(FIXED_PARAMS, m_low=float(m_low), m_high=float(m_high), T_safe=ob.REGIMES[regime_id]["T_safe"])


def selected_params(regime_id):
    if SELECTED["m_low"] is None:
        raise RuntimeError("run the development tuning and set SELECTED first")
    return governor_params(regime_id, SELECTED["m_low"], SELECTED["m_high"])


def _poisoned(s):
    """Copy of the sensed dict with every privileged entry replaced by NaN (causality test; the plant keeps its own
    dict, so its physics is untouched)."""
    s = dict(s)
    for k in PRIVILEGED_SENSE_KEYS:
        s[k] = torch.full_like(s[k].float(), float("nan"))
    return s


def evaluate_rg(scen_list, regime_id: int, noise_seed: int, sm, bts_ref, params=None, trace_env=None, n_steps=None,
                return_plant=False, poison_privileged=False, keep_dref=False):
    """Controller 4 (params=None) or controller 4-RG (params = governor_params(...)) on all scenarios in one batch.
    Statement-for-statement copy of run_optionb_benchmark.evaluate(..., key="mhe_qpcbf", depth_ref="nominal") except
    that the boom servo tracks d_ref(t) from the governor. Params with "law": "start_shallow" select controller
    4-RG2 (brain/reference_governor_rg2.py), whose cobble guard also overrides the boom rate like controller 3c's."""
    regime = dict(ob.REGIMES[regime_id])
    if n_steps is not None:
        regime["n_steps"] = n_steps
    torch.manual_seed(noise_seed)
    scen = ob.scenario_tensors(scen_list, sm, bts_ref, DEVICE, True)
    plant = ob.ExcavationPlant(scen, regime, sm, bts_ref, DEVICE, enable_rover_dynamics=True,
                               thermal_column_cls=ob.ThermalColumn)
    if return_plant:
        plant.h0_terrain_sum = plant.terrain.h_terrain.double().sum().item()
    B, dt, n = plant.B, plant.dt, plant.n_steps
    mc = plant.mc
    T_safe = regime["T_safe"]
    zeros = lambda: torch.zeros(B, device=DEVICE)
    interventions, infeasible, solver_fail, overtemp_safe = zeros(), zeros(), zeros(), zeros()
    guard_triggers = zeros()
    hit1_step = torch.full((B,), -1, dtype=torch.long)
    hit2_step = torch.full((B,), -1, dtype=torch.long)
    gcm = ob.GroundContactModel(plant.rover, ob.DRUM_RADIUS, mc["k_c"], mc["k_g"], mc["rho_nominal"], ob.N_AXLE_MIN_N)
    alo = ob.AxleLoadObserver(B, dt, plant.v_travel, mc["k_c"], mc["k_g"], mc["rho_nominal"], device=DEVICE,
                              gyro_gain=float(os.environ.get("ALO_GYRO_GAIN", ob.ALO_GYRO_GAIN)),
                              pitch_gain=float(os.environ.get("ALO_PITCH_GAIN", ob.ALO_PITCH_GAIN)),
                              drag_deadband=float(os.environ.get("ALO_DEADBAND", ob.ALO_DEADBAND)),
                              fast_gain=float(os.environ.get("ALO_FAST", ob.ALO_FAST)),
                              speed_gain=float(os.environ.get("ALO_SPEED_GAIN", ob.ALO_SPEED_GAIN)),
                              torque_face=os.environ.get("ALO_TORQUE_FACE", "1") == "1",
                              static_hold=os.environ.get("ALO_STATIC_HOLD", "1") == "1")
    nhat_se, nobs_se, n_grounded, viol_steps = zeros(), zeros(), zeros(), zeros()
    qp_c = ob.TorqueThermalContactQPCBF(B, plant.qp.p, dt=dt, device=DEVICE, log_infeasible=False)
    contact_active = zeros()
    d_target = plant.d_target
    rg2 = params is not None and params.get("law") == "start_shallow"
    if rg2:
        params = {k: v for k, v in params.items() if k != "law"}
        gov = StartShallowGovernor(B, dt, StartShallowParams(k_c=mc["k_c"], k_g_rho=mc["k_g"] * mc["rho_nominal"], **params), DEVICE)
        params = gov.p.as_dict()
    else:
        gov = None if params is None else ScalarReferenceGovernor(B, dt, ReferenceGovernorParams(**params), DEVICE)
    omega_cmd_prev = zeros()                                  # governor-side copy of the previous drum-speed command
    clamp_prev = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    ctrl_ms = []
    fb_run, fb_best = zeros(), zeros()
    standstill, deadlock, onsets, onsets_floor, onsets_still = zeros(), zeros(), zeros(), zeros(), zeros()
    v_max, v_floor_steps = zeros(), zeros()
    lift_prev = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    v_hist, hit_hist = [], []
    g_dref, g_m, g_mode, g_bind, g_clamp, g_depth = [], [], [], [], [], []
    trace = None
    trace_envs = [] if trace_env is None else ([trace_env] if isinstance(trace_env, int) else list(trace_env))
    if trace_envs:
        trace = {"rover_static_reference": {k: float(v) for k, v in plant.rover.ref.items()},
                 "v_cmd_m_s": plant.v_travel, "dt_s": dt, "controller": "mhe_qpcbf" if gov is None else (KEY2 if rg2 else KEY),
                 "noise_seed": noise_seed, "depth_ref": "nominal" if gov is None else "governor"}
        if gov is not None:
            trace["gov_mode_codes"] = {str(i): m_ for i, m_ in enumerate(ScalarReferenceGovernor.MODES)}
    tr_rows = {}

    for step in range(n):
        s = plant.sense()
        if poison_privileged:
            s = _poisoned(s)
        meas, T_tc, T_hat = s["meas"], s["T_tc"], s["T_hat"]
        c_hat, sigma_tau = s["c_hat"], s["sigma_tau"]
        T_surf, c_dyn, depth = s["T_surf"], s["c_dyn"], s["depth"]
        overtemp_safe += (s["T_hot"] > T_safe).float()          # hotter of the two drums (safety metric only)
        hit1_step = torch.where((hit1_step < 0) & (s["cobble_hit"].cpu() > 0), torch.tensor(step), hit1_step)
        hit2_step = torch.where((hit2_step < 0) & (s["cobble_hit2"].cpu() > 0), torch.tensor(step), hit2_step)
        tau_m = meas["torque"].max(dim=1).values           # both drum torque sensors (sensor-only)
        N_true = s["N_true"]
        N_obs = alo.update(meas["torque"], meas["omega"], depth, c_hat, meas["pitch_rate"], meas["pitch"],
                           meas["v_odo"] if ob.ALO_USE_ODO else None)
        beta_enc = plant.rover.beta_from_depth(depth)           # boom encoder
        tau_c = meas["torque"]                                  # both drum torque sensors
        slopes, c_eff = gcm.drum_slopes(depth, tau_c, c_hat)
        h_c, dh_c, N_hat, a0_c, A_c = gcm.barrier(beta_enc, depth, tau_c, c_hat, slopes=slopes,
                                                  N_now=N_obs, payload=alo.payload_hat)
        grounded = N_true.min(dim=1).values > 0.0
        nhat_se += torch.where(grounded, ((N_hat.float() - N_true) ** 2).mean(dim=1), torch.zeros_like(grounded, dtype=torch.float32))
        nobs_se += torch.where(grounded, ((N_obs.float() - N_true) ** 2).mean(dim=1), torch.zeros_like(grounded, dtype=torch.float32))
        n_grounded += grounded.float()
        viol_steps += (N_true.min(dim=1).values < ob.N_AXLE_MIN_N).float()
        t0 = time.perf_counter()
        if gov is None:
            d_ref = d_target
        elif rg2:
            d_ref, guard, gtel = gov.update(tau_m=tau_m, c_hat=c_hat, sigma_tau=sigma_tau, pitch_rate=meas["pitch_rate"],
                                            omega_meas=meas["omega"], omega_cmd_prev=omega_cmd_prev, T_hat=T_hat, h_c=h_c,
                                            hard_clamp_prev=clamp_prev, d_target=d_target)
        else:
            # the governor reads ONLY the ALLOWED_SIGNALS (keyword names are checked by the causality test)
            d_ref, gtel = gov.update(tau_m=tau_m, tau_pred=plant.observer.tau_pred(depth, c_hat),
                                     omega_meas=meas["omega"], omega_cmd_prev=omega_cmd_prev, T_hat=T_hat, h_c=h_c,
                                     clamp_prev=clamp_prev, d_target=d_target)
        servo_nom = ob.boom_servo_rate(depth, d_ref)
        omega_nom = torch.full((B,), ob.OMEGA_NOM, device=DEVICE)
        u_nom = torch.stack([servo_nom, omega_nom], dim=1)
        u, info = qp_c.filter(u_nom, plant.depth, c_hat, sigma_tau, T_hat, plant.observer,
                              tau_meas=tau_m, contact=(h_c, dh_c))
        if "contact_active" in info:
            contact_active += info["contact_active"].float()
        d_dot, omega = u[:, 0], u[:, 1]
        fallback = info["infeasible"]
        flag = info["intervened"]
        if rg2:                                                 # cobble guard: full-rate retraction, as in controller 3c
            d_dot = torch.where(guard, torch.full_like(d_dot, ob.D_DOT_MIN), d_dot)
            guard_triggers += guard.float()
        ctrl_ms.append((time.perf_counter() - t0) * 1e3)
        interventions += flag.float()
        infeasible += fallback.float()
        fb_run, fb_best = ob._longest_run(fb_run, fb_best, fallback)
        omega_cmd_prev = omega.detach().clone()
        clamp_prev = ((info["torque_active"] | info["contact_active"] | fallback) if rg2 else flag).detach().clone()
        if gov is not None:
            g_dref.append(d_ref.detach().cpu())
            g_m.append(torch.stack([gtel["m"], gtel["m_tau"], gtel["m_omega"], gtel["m_T"], gtel["m_c"]], dim=1).cpu())
            g_mode.append(gtel["mode"].cpu())
            g_bind.append(gtel["binding"].cpu())
            g_clamp.append(gtel["clamp"].cpu())
            g_depth.append(depth.detach().cpu().clone())

        o = plant.actuate(omega, d_dot)
        ro = o["ro"]
        still = ro["v_act"] < rd.V_STANDSTILL
        standstill += still.float()
        deadlock += (still & (plant.depth <= rd.DEPTH_RETRACTED)).float()
        v_max = torch.maximum(v_max, ro["v_act"])
        v_hist.append(ro["v_act"].detach().cpu().float())
        hit_hist.append(((s["cobble_hit"] > 0) | (s["cobble_hit2"] > 0)).detach().cpu())
        v_floor_steps += ro["v_floor_hit"].float()
        onset = ro["wheel_liftoff"] & ~lift_prev
        onsets += onset.float()
        onsets_floor += (onset & ro["v_floor_hit"]).float()
        onsets_still += (onset & still).float()
        lift_prev = ro["wheel_liftoff"].clone()
        if trace is not None:
          for e in trace_envs:
            rows_e = tr_rows.setdefault(e, [])
            ro = o["ro"]
            fb = ro["F_body"][e]
            row = {
                "t_s": step * dt, "x_m": float(s["x_vec"][e]), "T_true_K": float(T_surf[e]),
                "T_thermocouple_K": float(T_tc[e]), "T_mhe_K": float(T_hat[e]),
                "c_true_Pa": float(c_dyn[e]), "c_drum1_Pa": float(s["c_dyn1"][e]), "c_drum2_Pa": float(s["c_dyn2"][e]),
                "c_hat_Pa": float(c_hat[e]), "sigma_tau_Nm": float(sigma_tau[e]),
                "cobble_hit": int(s["cobble_hit"][e]), "cobble_hit_drum2": int(s["cobble_hit2"][e]),
                "tau_meas_max_Nm": float(tau_m[e]), "omega_cmd": float(omega[e]), "d_dot_cmd_m_s": float(d_dot[e]),
                "depth_m": float(plant.depth[e]), "depth_target_m": float(d_target[e]),
                "depth_cut_m": float(o["d_cut_d"][e, 0]), "depth_cut_drum2_m": float(o["d_cut_d"][e, 1]),
                "face_depth_drum1_m": float(o["face_d"][e, 0]), "face_depth_drum2_m": float(o["face_d"][e, 1]),
                "tau_drum1_Nm": float(plant.last_torque_d[e, 0]), "tau_drum2_Nm": float(plant.last_torque_d[e, 1]),
                "omega_drum1": float(plant.last_omega_d[e, 0]), "omega_drum2": float(plant.last_omega_d[e, 1]),
                "Fx_drum1_N": float(fb[0, 0]), "Fz_drum1_N": float(fb[0, 2]),
                "Fx_drum2_N": float(fb[1, 0]), "Fz_drum2_N": float(fb[1, 2]),
                "beta_rad": float(ro["beta"][e]), "pitch_deg": math.degrees(float(ro["theta"][e])),
                "pitch_rate_deg_s": math.degrees(float(ro["theta_dot"][e])),
                "imu_pitch_rate_meas_deg_s": math.degrees(float(meas["pitch_rate"][e])),
                "slip": float(ro["slip"][e]), "slip_signed": float(ro["slip_signed"][e]), "skid": float(ro["skid"][e]),
                "v_act_m_s": float(ro["v_act"][e]), "a_x_abs_max_m_s2": float(ro["a_x_abs_max"][e]),
                "N_front_N": float(ro["N_front"][e]), "N_rear_N": float(ro["N_rear"][e]),
                "min_axle_load_N": float(ro["min_axle_load_N"][e]), "wheel_liftoff": bool(ro["wheel_liftoff"][e]),
                "tip_margin": float(ro["tip_margin"][e]),
                "a_x_newton_abs_max_m_s2": float(ro["a_x_newton_abs_max"][e]), "v_floor_hit": bool(ro["v_floor_hit"][e]),
                "a_x_dalembert_m_s2": float(ro["a_x_dalembert_step"][e]), "a_x_kin_m_s2": float(ro["a_x_step"][e]),
                "F_drag_x_N": float(ro["F_drag_x"][e]), "fallback": int(fallback[e]),
                "depth_ref_m": float(d_ref[e]),
                "N_hat_front_N": float(N_hat[e, 0]), "N_hat_rear_N": float(N_hat[e, 1]),
                "N_obs_front_N": float(N_obs[e, 0]), "N_obs_rear_N": float(N_obs[e, 1]),
                "N_true_now_front_N": float(N_true[e, 0]), "N_true_now_rear_N": float(N_true[e, 1]),
                "payload_drum1_kg": float(plant.payload[e, 0]), "payload_drum2_kg": float(plant.payload[e, 1]),
                "payload_hat_drum1_kg": float(alo.payload_hat[e, 0]), "payload_hat_drum2_kg": float(alo.payload_hat[e, 1]),
                "motor_on_drum1": bool(ro["motor_on"][e, 0]), "motor_on_drum2": bool(ro["motor_on"][e, 1]),
                "dragged_drum1": bool(ro["dragged"][e, 0]), "dragged_drum2": bool(ro["dragged"][e, 1]),
                "tau_motor_drum1_Nm": float(ro["tau_drum"][e, 0]), "tau_motor_drum2_Nm": float(ro["tau_drum"][e, 1]),
                "q_slide_W": float(plant.last_q_slide[e].sum()), "m_step_g": float(o["m_step_g"][e]),
                "P_drum_elec_W": float(ro["P_drum_elec"][e]), "P_wheel_elec_W": float(ro["P_wheel_elec"][e]),
                "P_boom_elec_W": float(ro["P_boom_elec"][e]), "P_avionics_W": float(ro["P_avionics"][e]),
                "h_contact_N": float(h_c[e]),
                "wheel_horizontal_reaction_N": float(ro["wheel_horizontal_reaction"][e]),
                "P_elec_W": float(ro["P_elec"][e]), "stalled": int(o["stall_mask"][e]),
                "intervened": int(flag[e]), "M_escape_cum_mg": float(plant.col.M_escape[e].sum() * ob.CONTACT_AREA * 1e6),
                "melt_flag": bool(plant.phase_change_violation[e]),
            }
            if gov is not None:
                row.update({"gov_m": float(gtel["m"][e]), "gov_m_tau": float(gtel["m_tau"][e]),
                            "gov_m_omega": float(gtel["m_omega"][e]), "gov_m_T": float(gtel["m_T"][e]),
                            "gov_m_c": float(gtel["m_c"][e]), "gov_mode_code": int(gtel["mode"][e]),
                            "gov_clamp_prev": bool(gtel["clamp"][e])})
            rows_e.append(row)

    m = plant.metrics()
    ps = plant.power_log.summary()
    melt = plant.phase_change_violation
    stalls, liftoff = plant.stalls, plant.liftoff_steps
    success = (stalls == 0) & (liftoff == 0) & (~melt) & (overtemp_safe == 0)
    T_ep = n * dt
    x_cmd = n * plant.travel
    immobilised = (plant.rover.x < 0.5 * x_cmd) | (standstill > 0.5 * n)
    V, H = torch.stack(v_hist), torch.stack(hit_hist).float()                     # [n, B]
    w = int(round(ob.COBBLE_WINDOW_S / dt))
    cs = torch.cat([torch.zeros(1, B), torch.cumsum(H, dim=0)])                   # cs[t] = contacts in steps < t
    ti = torch.arange(n)
    near = (cs[torch.clamp(ti + w + 1, max=n)] - cs[torch.clamp(ti - w, min=0)]) > 0.5
    v_away = torch.where(near, torch.zeros_like(V), V).max(dim=0).values
    out = {
        "throughput_g_s": m["water_rate_g_s"], "water_rate_g_s": m["water_rate_g_s"],
        "regolith_rate_g_s": m["regolith_rate_g_s"], "excavated_g": plant.M_exc_g, "water_g": plant.M_water_g,
        "excavated_regolith_g": plant.M_exc_g, "excavated_water_g": plant.M_water_g,
        "energy_J": plant.E_mech, "drum_mech_energy_J": plant.E_mech, "electrical_energy_J": plant.E_elec,
        "specific_energy_J_g": m["e_spec"], "specific_energy_drum_mech_J_g": m["e_spec_drum_mech"],
        "P_drum_elec_mean_W": plant.E_drum_elec / T_ep, "P_wheel_elec_mean_W": plant.E_wheel_elec / T_ep,
        "P_boom_elec_mean_W": plant.E_boom_elec / T_ep, "P_avionics_mean_W": plant.E_avionics / T_ep,
        "payload_drum1_final_kg": plant.payload[:, 0], "payload_drum2_final_kg": plant.payload[:, 1],
        "spilled_regolith_g": plant.spilled_g,
        "fill_cap_step_drum1": plant.fill_cap_step[:, 0].float(), "fill_cap_step_drum2": plant.fill_cap_step[:, 1].float(),
        "Q_cut_J": plant.Q_cut_J, "Q_slide_J": plant.Q_slide_J,
        "Q_soil_J": plant.Q_soil_J, "E_soil_J": plant.E_soil_J, "E_soil_clip_J": plant.E_soil_clip_J,
        "E_wheel_mech_J": plant.E_wheel_mech, "E_wheel_slip_J": plant.E_wheel_slip, "E_rolling_J": plant.E_rolling,
        "E_kinetic_J": plant.E_kinetic, "E_v_floor_J": plant.E_v_floor, "E_boom_mech_J": plant.E_boom_mech,
        "dragged_steps": plant.dragged_steps, "motor_off_steps": plant.motor_off_steps,
        "N_hat_rmse_grounded_N": torch.sqrt(nhat_se / torch.clamp(n_grounded, min=1.0)),
        "N_obs_rmse_grounded_N": torch.sqrt(nobs_se / torch.clamp(n_grounded, min=1.0)),
        "N_hat_sq_err_sum": nhat_se, "N_obs_sq_err_sum": nobs_se, "grounded_steps": n_grounded,
        "true_contact_violation_steps": viol_steps,
        "escaped_water_mg": m["escaped_g"] * 1e3, "f_loss": m["f_loss"],
        "stall_steps": stalls, "liftoff_steps": liftoff, "melt": melt.float(),
        "overtemp_steps": overtemp_safe, "overtemp_limit_steps": plant.overtemps,
        "T_s_max_K": plant.T_surf_max, "P_v_max_Pa": plant.P_vap_max.float(),
        "P_elec_mean_W": ps["P_elec_mean_W"], "P_elec_peak_W": ps["P_elec_peak_W"],
        "frac_steps_over_633W": ps["frac_steps_over_633W"],
        "min_axle_load_N": plant.min_axle_load, "a_x_abs_max_m_s2": plant.ax_abs_max,
        "pitch_peak_deg": torch.rad2deg(plant.pitch_peak), "distance_m": plant.rover.x,
        "overburden_exceeded": plant.overburden_exceeded.float(),
        "interventions": interventions, "qp_or_mpc_infeasible_steps": infeasible, "solver_failure_steps": solver_fail,
        "cobble_guard_triggers": guard_triggers, "contact_constraint_active_steps": contact_active,
        "success": success.float(),
        "fallback_frac": infeasible / n, "fallback_max_consecutive_steps": fb_best,
        "travel_frac": plant.rover.x / x_cmd, "standstill_frac": standstill / n, "immobilised": immobilised.float(),
        "retracted_deadlock_steps": deadlock, "v_x_max_m_s": v_max, "v_floor_steps": v_floor_steps,
        "liftoff_onsets": onsets, "liftoff_onsets_at_v_floor": onsets_floor, "liftoff_onsets_at_standstill": onsets_still,
        "drum1_cobble_first_step": hit1_step.float(), "drum2_cobble_first_step": hit2_step.float(),
        "cobble_contact_steps": H.sum(dim=0), "v_x_max_away_from_cobble_m_s": v_away,
    }
    dref_series = None
    if gov is not None:
        DR = torch.stack(g_dref) * 1e3                                              # [n, B] mm
        M = torch.stack(g_m)                                                        # [n, B, 5]
        MODE, BIND, CL = torch.stack(g_mode), torch.stack(g_bind), torch.stack(g_clamp)
        q = torch.quantile(DR, torch.tensor([0.10, 0.50, 0.90]), dim=0)            # [3, B]
        back = MODE == 1
        d_floor = torch.as_tensor(params["d_min"], dtype=torch.float32)
        nb = torch.clamp(back.float().sum(dim=0), min=1.0)
        trig_m = back & (M[:, :, 0] < params["m_low"])
        out.update({
            "d_ref_mean_mm": DR.mean(dim=0), "d_ref_p10_mm": q[0], "d_ref_median_mm": q[1], "d_ref_p90_mm": q[2],
            "d_ref_min_mm": DR.min(dim=0).values, "d_ref_final_mm": DR[-1],
            "d_target_mm": d_target.cpu() * 1e3, "d_ref_mean_over_target": DR.mean(dim=0) / (d_target.cpu() * 1e3),
            "d_ref_at_floor_frac": (DR <= d_floor * 1e3 + 1e-6).float().mean(dim=0),
            "boom_depth_mean_mm": torch.stack(g_depth).mean(dim=0) * 1e3,
            "gov_backoff_frac": back.float().mean(dim=0), "gov_recover_frac": (MODE == 2).float().mean(dim=0),
            "gov_hold_frac": (MODE == 0).float().mean(dim=0),
            "gov_m_min": M[:, :, 0].min(dim=0).values, "gov_m_mean": M[:, :, 0].mean(dim=0),
            "gov_m_tau_min": M[:, :, 1].min(dim=0).values, "gov_m_omega_min": M[:, :, 2].min(dim=0).values,
            "gov_m_T_min": M[:, :, 3].min(dim=0).values, "gov_m_c_min": M[:, :, 4].min(dim=0).values,
            "gov_backoff_trigger_clamp_only_frac": (back & ~trig_m).float().sum(dim=0) / nb,
            "gov_backoff_trigger_tau_frac": (trig_m & (BIND == 0)).float().sum(dim=0) / nb,
            "gov_backoff_trigger_omega_frac": (trig_m & (BIND == 1)).float().sum(dim=0) / nb,
            "gov_backoff_trigger_T_frac": (trig_m & (BIND == 2)).float().sum(dim=0) / nb,
            "gov_backoff_trigger_contact_frac": (trig_m & (BIND == 3)).float().sum(dim=0) / nb,
            "gov_clamp_prev_frac": CL.float().mean(dim=0),
        })
        if keep_dref:
            dref_series = DR.t().contiguous()                                       # [B, n] mm
    out = {k: v.detach().cpu().numpy().astype(float) for k, v in out.items()}
    out["compute_batch_ms"] = np.asarray(ctrl_ms)
    out["n_envs"] = B
    out["mpc_solve_ms"] = None
    if dref_series is not None:
        out["d_ref_series_mm"] = dref_series.numpy()
    if trace is not None:
        traces = {}
        for e in trace_envs:
            tr = dict(trace)
            for k in tr_rows[e][0]:
                tr[k] = [r[k] for r in tr_rows[e]]
            tr["scenario"] = scen_list[e]
            tr["episode_metrics"] = {k: (float(v[e]) if np.isfinite(v[e]) else None)
                                     for k, v in out.items() if isinstance(v, np.ndarray) and v.shape == (B,)}
            traces[e] = tr
        if isinstance(trace_env, int):
            out["trace"] = traces[trace_env]
        else:
            out["traces"] = traces
    if return_plant:
        out["plant"] = plant
    return out


def single_robot_timing_rg(regime_id, sm, ref, params, n_steps=120):
    """1-env sequential controller + governor latency (B = 1, scenario 0, noise seed 7), first 5 steps discarded."""
    r = evaluate_rg(ob.scenarios(regime_id)[:1], regime_id, 7, sm, ref, params, n_steps=n_steps)
    ms = r["compute_batch_ms"][5:]
    return {"ms_per_single_robot_step_mean": float(np.mean(ms)), "ms_per_single_robot_step_p95": float(np.percentile(ms, 95)),
            "n_steps_timed": int(len(ms))}


# ---------------------------------------------------------------------------------------------------------------------
#  Chunks
# ---------------------------------------------------------------------------------------------------------------------

def chunk_path(regime_id, seed, draw):
    return os.path.join(PART_DIR, "seeds", f"r{regime_id}_s{seed}_draw{draw}.json")


def dev_path(regime_id, m_low, m_high):
    return os.path.join(DEV_DIR, f"r{regime_id}_mlow{m_low:.2f}_mhigh{m_high:.2f}.json")


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def run_chunk(regime_id, seed, draw=1):
    """Evaluation chunk: one regime, one noise seed (primary: 5 seeds x draw 1; draw 2: noise seed 7 only)."""
    if draw == 1 and seed not in ob.NOISE_SEEDS or draw == 2 and seed != ob.NOISE_SEEDS[0]:
        raise ValueError(f"seed {seed} is not an evaluation seed of draw {draw}")
    torch.set_num_threads(1)
    t0 = time.time()
    sm, ref = ob.strength()
    scen_seed = (ob.SCENARIO_SEEDS if draw == 1 else ob.SCENARIO_SEEDS_DRAW2)[regime_id]
    sc = ob.scenarios(regime_id, ob.N_SCEN, seed=scen_seed)
    params = selected_params(regime_id)
    te = ob.TRACE_SCENARIO[regime_id] if (draw == 1 and seed == ob.NOISE_SEEDS[0]) else None
    r = evaluate_rg(sc, regime_id, seed, sm, ref, params, trace_env=te, keep_dref=True)
    trace = r.pop("trace", None)
    dref = r.pop("d_ref_series_mm")
    comp = {"batch_ms": r.pop("compute_batch_ms").tolist(), "n_envs": r.pop("n_envs"), "mpc_solve_ms": r.pop("mpc_solve_ms")}
    chunk = {"regime": regime_id, "controller": KEY, "seed": seed, "draw": draw, "scenario_seed": scen_seed,
             "option_b_phase": "5A", "governor_params": params, "trace": trace,
             "per_episode": {k: v.tolist() for k, v in r.items()}, "compute": comp,
             "d_ref_series_mm": np.round(dref, 3).tolist(),
             "single_robot_timing": (single_robot_timing_rg(regime_id, sm, ref, params)
                                     if draw == 1 and seed == ob.NOISE_SEEDS[0] else None)}
    chunk["runtime_s"] = time.time() - t0
    _write(chunk_path(regime_id, seed, draw), chunk)
    print(f"  R{regime_id} {KEY} seed {seed} draw {draw}: success {100 * np.mean(r['success']):.0f}%, liftoff eps "
          f"{int(np.sum(r['liftoff_steps'] > 0))}, stall eps {int(np.sum(r['stall_steps'] > 0))}, water "
          f"{np.mean(r['water_rate_g_s']):.1f} g/s, d_ref mean {np.mean(r['d_ref_mean_mm']):.1f} mm "
          f"({chunk['runtime_s']:.0f} s)", flush=True)


def run_dev(regime_id, m_low, m_high):
    """Development chunk on the held-out seed 9001 (scenario draw and sensor noise)."""
    if (m_low, m_high) not in DEV_GRID:
        raise ValueError(f"({m_low}, {m_high}) is not in DEV_GRID")
    torch.set_num_threads(1)
    t0 = time.time()
    sm, ref = ob.strength()
    sc = ob.scenarios(regime_id, ob.N_SCEN, seed=DEV_SEED)
    params = governor_params(regime_id, m_low, m_high)
    r = evaluate_rg(sc, regime_id, DEV_SEED, sm, ref, params)
    keep = ("success", "stall_steps", "liftoff_steps", "overtemp_steps", "melt", "water_rate_g_s", "regolith_rate_g_s",
            "d_ref_mean_mm", "fallback_frac", "true_contact_violation_steps")
    chunk = {"regime": regime_id, "dev_seed": DEV_SEED, "m_low": m_low, "m_high": m_high, "governor_params": params,
             "per_episode": {k: r[k].tolist() for k in keep}, "runtime_s": time.time() - t0}
    _write(dev_path(regime_id, m_low, m_high), chunk)
    print(f"  DEV R{regime_id} m_low {m_low} m_high {m_high}: success {int(np.sum(r['success']))}/50, stall eps "
          f"{int(np.sum(r['stall_steps'] > 0))}, liftoff eps {int(np.sum(r['liftoff_steps'] > 0))}, water "
          f"{np.mean(r['water_rate_g_s']):.2f} g/s, d_ref mean {np.mean(r['d_ref_mean_mm']):.1f} mm "
          f"({chunk['runtime_s']:.0f} s)", flush=True)


def dev_table():
    rows = []
    for m_low, m_high in DEV_GRID:
        row = {"m_low": m_low, "m_high": m_high}
        for reg in (1, 2):
            p = dev_path(reg, m_low, m_high)
            if not os.path.isfile(p):
                return None, f"missing {os.path.basename(p)}"
            pe = json.load(open(p))["per_episode"]
            row[f"R{reg}"] = {"successes_of_50": int(np.sum(pe["success"])),
                              "stall_episodes": int(np.sum(np.asarray(pe["stall_steps"]) > 0)),
                              "liftoff_episodes": int(np.sum(np.asarray(pe["liftoff_steps"]) > 0)),
                              "overtemp_episodes": int(np.sum(np.asarray(pe["overtemp_steps"]) > 0)),
                              "water_rate_g_s_mean": float(np.mean(pe["water_rate_g_s"])),
                              "d_ref_mean_mm": float(np.mean(pe["d_ref_mean_mm"])),
                              "fallback_frac": float(np.mean(pe["fallback_frac"]))}
        rows.append(row)
    return rows, None


def select_from_table(rows):
    """SELECTION_RULE applied to the development table."""
    wmax = {r: max(row[f"R{r}"]["water_rate_g_s_mean"] for row in rows) for r in (1, 2)}
    def score(row):
        succ = row["R1"]["successes_of_50"] + row["R2"]["successes_of_50"]
        thr = 0.5 * sum(row[f"R{r}"]["water_rate_g_s_mean"] / wmax[r] for r in (1, 2))
        return succ, thr
    best = max(rows, key=score)
    return {"m_low": best["m_low"], "m_high": best["m_high"], "score": list(score(best))}


def select():
    rows, err = dev_table()
    if rows is None:
        sys.exit(err)
    for row in rows:
        print(f"  m_low {row['m_low']:.2f} m_high {row['m_high']:.2f}: R1 {row['R1']['successes_of_50']}/50 "
              f"(stall {row['R1']['stall_episodes']}, LO {row['R1']['liftoff_episodes']}, water "
              f"{row['R1']['water_rate_g_s_mean']:.1f}), R2 {row['R2']['successes_of_50']}/50 (stall "
              f"{row['R2']['stall_episodes']}, LO {row['R2']['liftoff_episodes']}, OT {row['R2']['overtemp_episodes']}, "
              f"water {row['R2']['water_rate_g_s_mean']:.2f}), d_ref {row['R1']['d_ref_mean_mm']:.1f}/{row['R2']['d_ref_mean_mm']:.1f} mm")
    print("SELECTED:", select_from_table(rows))


# ---------------------------------------------------------------------------------------------------------------------
#  Trace forensics and conservation of 4-RG
# ---------------------------------------------------------------------------------------------------------------------

def forensics():
    """trace_forensics.analyse / scorecard (unmodified) on 4-RG: R1 #26 and R2 #32, noise seed 7, single-scenario batch
    (the default) and the full 50-scenario benchmark episode (trace of the primary seed-7 chunk). The fallback
    check applies to 4-RG as to controller 4 (A1_KEYS extended in this process only)."""
    import trace_forensics as tf
    torch.set_num_threads(1)
    sm, ref = ob.strength()
    rows = []
    for reg in (1, 2):
        i = tf.SCENARIO[reg]
        r = evaluate_rg([ob.scenarios(reg)[i]], reg, tf.SEED, sm, ref, selected_params(reg), trace_env=0)
        rows.append(dict(tf.analyse(r["trace"], reg, KEY, "governor"), batch="single_scenario"))
        c = json.load(open(chunk_path(reg, ob.NOISE_SEEDS[0], 1)))
        assert c["trace"]["scenario"]["id"] == i
        rows.append(dict(tf.analyse(c["trace"], reg, KEY, "governor"), batch="full_batch"))
    tf.A1_KEYS = tuple(tf.A1_KEYS) + (KEY,)
    checks = []
    for batch in ("single_scenario", "full_batch"):
        for c in tf.scorecard([r for r in rows if r["batch"] == batch]):
            checks.append(dict(c, batch=batch))
    n_fail = sum(c["pass"] is False for c in checks)
    out = {"noise_seed": tf.SEED, "scenarios": {str(k): v for k, v in tf.SCENARIO.items()}, "limits": tf.LIMITS,
           "rows": rows, "checks": checks, "n_gated": sum(c["pass"] is not None for c in checks),
           "n_pass": sum(c["pass"] is True for c in checks), "n_fail": n_fail,
           "n_info": sum(c["pass"] is None for c in checks),
           "solver_failure_steps": int(sum(r["solver_failure_steps"] for r in rows)), "all_pass": n_fail == 0}
    _write(os.path.join(PART_DIR, "forensics.json"), out)
    for c in checks:
        print(f"{tf.STATUS[c['pass']]}  {c['check']}  R{c['regime']} {c['batch']:15s} {c['what']:52s} {c['measured']!s:>10} ({c['limit']})")
    print(f"FORENSICS 4-RG: {out['n_pass']}/{out['n_gated']} gated checks pass, {n_fail} FAIL, {out['n_info']} INFO, "
          f"solver failures {out['solver_failure_steps']}")


def conservation():
    """Same bookkeeping as phase4_plant_verification --conservation, on 4-RG: R2 #32 and R1 #26, noise seed 7."""
    import geocryo_robot.env.excavation_interface as xi
    torch.set_num_threads(1)
    sm, ref = ob.strength()
    out = {}
    for reg, idx in ((2, 32), (1, 26)):
        t0 = time.time()
        r = evaluate_rg([ob.scenarios(reg)[idx]], reg, 7, sm, ref, selected_params(reg), return_plant=True)
        p = r["plant"]
        dh = p.h0_terrain_sum - p.terrain.h_terrain.double().sum().item()
        m_terrain = dh * p.terrain.res * p.terrain.res * float(p.rho[0])
        m_cred = float(p.payload.double().sum() + p.spilled_g.double().sum() / 1000.0)
        _, e_pct = p.col.compute_energy_residual()
        out[f"R{reg}_{idx}_{KEY}"] = {
            "terrain_removed_kg": m_terrain, "payload_plus_spill_kg": m_cred,
            "terrain_mass_relative_residual": abs(m_terrain - m_cred) / max(m_cred, 1e-12),
            "column_mass_residual_kg_m2": float(p.col.compute_mass_balance_residual().abs().max()),
            "column_energy_residual_pct": float(torch.as_tensor(e_pct).abs().max()),
            "Q_cut_minus_eta_E_mech_J": float((p.Q_cut_J - xi.ETA_CUT * p.E_mech).abs().max()),
            "Q_cut_J": float(p.Q_cut_J.max()), "regolith_rate_g_s": float(r["regolith_rate_g_s"][0]),
            "runtime_s": time.time() - t0}
        print(f"  conservation R{reg} #{idx} {KEY}: " + json.dumps({k: v for k, v in out[f'R{reg}_{idx}_{KEY}'].items()
                                                                    if 'resid' in k}), flush=True)
    vals = list(out.values())
    out["summary"] = {"terrain_mass_relative_residual_max": max(v["terrain_mass_relative_residual"] for v in vals),
                      "column_mass_residual_kg_m2_max": max(v["column_mass_residual_kg_m2"] for v in vals),
                      "column_energy_residual_pct_max": max(v["column_energy_residual_pct"] for v in vals),
                      "note": "same bookkeeping as scripts/phase4_plant_verification.py --conservation; the terrain "
                              "height map is float32, so its residual is round-off of the height sums"}
    _write(os.path.join(PART_DIR, "conservation.json"), out)


# ---------------------------------------------------------------------------------------------------------------------
#  Merge
# ---------------------------------------------------------------------------------------------------------------------

def load_rg_part(regime_id, draw):
    seeds = ob.NOISE_SEEDS if draw == 1 else [ob.NOISE_SEEDS[0]]
    cs = {}
    for s in seeds:
        p = chunk_path(regime_id, s, draw)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        cs[s] = json.load(open(p))
    c0 = cs[seeds[0]]
    part = {"regime": regime_id, "controller": KEY, "draw": draw, "scenario_seed": c0["scenario_seed"],
            "trace": c0["trace"], "single_robot_timing": c0["single_robot_timing"],
            "runtime_s": float(sum(c["runtime_s"] for c in cs.values())),
            "seeds": {str(s): {"per_episode": cs[s]["per_episode"], "compute": cs[s]["compute"]} for s in seeds}}
    dref = np.concatenate([np.asarray(cs[s]["d_ref_series_mm"], float) for s in seeds], axis=0)   # [S*50, n]
    return part, dref, c0["governor_params"]


def load_reference_parts(regime_id, draw):
    """Canonical part files of the comparators (written by run_optionb_benchmark.py / run_optionb_shallow_ref.py)."""
    pd = ob.PART_DIR if draw == 1 else ob.PART_DIR_DRAW2
    ps = ob.PART_DIR_SHALLOW if draw == 1 else ob.PART_DIR_SHALLOW_DRAW2
    load = lambda d, k: json.load(open(os.path.join(d, f"r{regime_id}_{k}.json")))
    return {"fixed_conservative": load(pd, "fixed_conservative"), "mhe_qpcbf": load(pd, "mhe_qpcbf"),
            "mhe_qpcbf_shallow": load(ps, "mhe_qpcbf")}


COMPARATORS = {"fixed_conservative": "1. Fixed conservative", "mhe_qpcbf": "4. MHE + QP-CBF + contact (nominal reference)",
               "mhe_qpcbf_shallow": "4-shallow. Controller 4 with the static A5 reference min(0.35 d_target, 15 mm)"}


def headline(part):
    """Per-controller headline numbers (pooled over the part's seeds)."""
    a = lambda f: np.array([part["seeds"][s]["per_episode"][f] for s in part["seeds"]], float)    # [S, 50]
    succ, lift, stall, ot = a("success") > 0.5, a("liftoff_steps"), a("stall_steps"), a("overtemp_steps")
    T, w, obs = a("T_s_max_K"), a("water_rate_g_s"), a("N_obs_rmse_grounded_N")
    viol = a("true_contact_violation_steps")
    T_lim = ob.REGIMES[part["regime"]]["T_limit"]
    T_saf = ob.REGIMES[part["regime"]]["T_safe"]
    per_scen = np.nanmean(w, axis=0)
    return {
        "n_episodes": int(succ.size), "success_rate_pct": float(succ.mean() * 100.0),
        "liftoff_free_pct": float((lift == 0).mean() * 100.0), "stall_free_pct": float((stall == 0).mean() * 100.0),
        "melt_free_pct": float((a("melt") < 0.5).mean() * 100.0),
        "overtemp_free_T_safe_pct": float((ot == 0).mean() * 100.0),
        "overtemp_free_T_limit_pct": float((a("overtemp_limit_steps") == 0).mean() * 100.0),
        "T_safe_K": T_saf, "T_limit_K": T_lim,
        "T_s_max_below_210K_pct": float((T < 210.0).mean() * 100.0),
        "T_s_max_below_220K_pct": float((T < 220.0).mean() * 100.0),
        "throughput_g_s_mean": float(np.nanmean(w)), "throughput_g_s_median_over_scenarios": float(np.median(per_scen)),
        "throughput_g_s_median_over_episodes": float(np.median(w)),
        "regolith_rate_g_s_mean": float(np.nanmean(a("regolith_rate_g_s"))),
        "a12_audit": {
            "observer_rmse_requirement_N": ob.OBS_RMSE_REQ_N,
            "episodes_observer_rmse_gt_10p5N": int((obs > ob.OBS_RMSE_REQ_N).sum()),
            "max_episode_observer_rmse_N": float(obs.max()),
            "fallback_pct": float(a("fallback_frac").mean() * 100.0),
            "fallback_max_consecutive_steps": int(a("fallback_max_consecutive_steps").max()),
            "solver_failure_steps": int(a("solver_failure_steps").sum()),
            "qp_infeasible_steps": int(a("qp_or_mpc_infeasible_steps").sum()),
            "true_17p5N_violation_episodes": int((viol > 0).sum()), "true_17p5N_violation_steps": int(viol.sum())},
    }


def depth_telemetry(part, dref, scen_list, d_min_mm):
    """d_ref(t) statistics on easy vs hard scenarios. Easy / hard = scenario nominal cohesion (c_dry in Regime 1,
    c_0 in Regime 2) at or below / above the median of the 50 scenarios of this draw (post-hoc grouping only; the
    governor never sees it)."""
    key = "cohesion_dry" if part["regime"] == 1 else "cohesion_initial"
    coh = np.array([s[key] for s in scen_list], float)
    med = float(np.median(coh))
    S = len(part["seeds"])
    hard = np.tile(coh > med, S)                                                    # rows of dref: seed-major
    d_tgt = np.tile(np.array([s["cut_depth_target"] for s in scen_list], float) * 1e3, S)
    ep_mean = dref.mean(axis=1)
    def grp(mask):
        x = dref[mask].ravel()
        p10, p50, p90 = np.percentile(x, [10, 50, 90])
        return {"n_episodes": int(mask.sum()), "d_ref_mean_mm": float(x.mean()), "d_ref_p10_mm": float(p10),
                "d_ref_median_mm": float(p50), "d_ref_p90_mm": float(p90),
                "d_ref_mean_over_d_target": float((dref[mask] / d_tgt[mask][:, None]).mean()),
                "time_at_floor_pct": float((dref[mask] <= d_min_mm + 1e-6).mean() * 100.0),
                "time_at_full_target_pct": float((dref[mask] >= d_tgt[mask][:, None] - 1e-6).mean() * 100.0)}
    rho = scipy.stats.spearmanr(np.tile(coh, S), ep_mean)
    rho_v = float(rho.statistic if hasattr(rho, "statistic") else rho.correlation)
    per_scen = ep_mean.reshape(S, -1).mean(axis=0)
    rho_s = scipy.stats.spearmanr(coh, per_scen)
    return {"grouping": f"scenario {key} <= median ({med:.1f} Pa) = easy, > median = hard (post-hoc; not a governor input)",
            "easy": grp(~hard), "hard": grp(hard), "all": grp(np.ones_like(hard)),
            "spearman_episode_mean_d_ref_vs_cohesion": rho_v,
            "spearman_scenario_mean_d_ref_vs_cohesion": float(rho_s.statistic if hasattr(rho_s, "statistic") else rho_s.correlation),
            "scenario_mean_d_ref_mm_range": [float(per_scen.min()), float(per_scen.max())],
            "episodes_with_constant_d_ref": int((dref.max(axis=1) - dref.min(axis=1) < 1e-9).sum())}


def governor_activity(part):
    a = lambda f: np.array([part["seeds"][s]["per_episode"][f] for s in part["seeds"]], float)
    return {f: float(a(f).mean()) for f in ("gov_backoff_frac", "gov_recover_frac", "gov_hold_frac", "gov_m_min",
                                             "gov_m_mean", "gov_backoff_trigger_clamp_only_frac",
                                             "gov_backoff_trigger_tau_frac", "gov_backoff_trigger_omega_frac",
                                             "gov_backoff_trigger_T_frac", "gov_backoff_trigger_contact_frac",
                                             "gov_clamp_prev_frac", "d_ref_at_floor_frac", "boom_depth_mean_mm")}


def paired_draw2(ref_part, other_part):
    """Draw 2 (one noise seed, 50 scenarios): Wilcoxon / Hodges-Lehmann per metric and exact McNemar on success."""
    pe = lambda p, f: np.asarray(p["seeds"][str(ob.NOISE_SEEDS[0])]["per_episode"][f], float)
    out = {}
    for m, direction in ob.PAIRED_METRICS.items():
        a, b = pe(ref_part, m), pe(other_part, m)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        d = a - b
        w = ob.rpb.paired_wilcoxon(a, b)
        hl, lo, hi = ob.hodges_lehmann_ci(d) if np.any(d != 0) else (0.0, 0.0, 0.0)
        floor, floor_def = ob.practical_floor(m, float(np.median(a)))
        eff = max(abs(float(np.median(d))), abs(hl))
        out[m] = {"n_scenarios": int(ok.sum()), "n_scenarios_excluded_undefined": int((~ok).sum()),
                  "unit": "per-scenario value (noise seed 7)", "practical_floor": floor,
                  "practical_floor_definition": floor_def,
                  "practically_negligible": bool(eff < floor) if floor > 0 else bool(eff == 0.0),
                  "median_paired_difference_ref_minus_other": float(np.median(d)),
                  "mean_paired_difference_ref_minus_other": float(np.mean(d)),
                  "hodges_lehmann_estimate": hl, "hodges_lehmann_95ci": [lo, hi],
                  "wilcoxon_p": w["p_value"], "n_nonzero_differences": w["n_nonzero_differences"],
                  "better_direction": "+" if direction > 0 else "-"}
    out["success_mcnemar_exact"] = ob.rpb.mcnemar_exact(pe(ref_part, "success") > 0.5, pe(other_part, "success") > 0.5)
    return out


def _holm_family(comp, pkey):
    """Holm over every (comparator, metric) Wilcoxon test + every McNemar test of one regime."""
    fam = [(o, m) for o in comp for m in ob.PAIRED_METRICS] + [(o, None) for o in comp]
    raw = [comp[o][m][pkey] if m else comp[o]["success_mcnemar_exact_majority" if pkey == "wilcoxon_p_seed_averaged"
                                                else "success_mcnemar_exact"]["p_value"] for o, m in fam]
    for (o, m), pa in zip(fam, ob.holm(raw)):
        e = comp[o][m] if m else comp[o]["success_mcnemar_exact_majority" if pkey == "wilcoxon_p_seed_averaged"
                                          else "success_mcnemar_exact"]
        e["p_holm"] = pa
        e["holm_family_size"] = len(fam)
        if m:
            e["significant_holm_and_practical"] = bool(pa < 0.05 and not e["practically_negligible"])
    return len(fam)


def merge():
    dev_rows, err = dev_table()
    if dev_rows is None:
        sys.exit(err)
    sel = select_from_table(dev_rows)
    if (sel["m_low"], sel["m_high"]) != (SELECTED["m_low"], SELECTED["m_high"]):
        sys.exit(f"SELECTED {SELECTED} differs from the development selection {sel}")
    res = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "5A",
           "controller": {"key": KEY, "label": LABEL, "inner_controller": "mhe_qpcbf (controller 4), unchanged",
                          "framework": {"reference": "Garone, Di Cairano & Kolmanovsky (2017), Automatica 75:306-328",
                                        "doi": "10.1016/j.automatica.2016.08.013",
                                        "note": "hysteretic scalar reference governor in the reference-governor family; "
                                                "no formal invariance guarantee is claimed, safety is measured"},
                          "allowed_signals": list(ALLOWED_SIGNALS),
                          "forbidden_signals": "scenario soil truth (c, phi, w_i), true temperature, true axle loads, "
                                               "scenario id, cobble position or contact, any lookahead",
                          "privileged_sense_keys_never_read_by_the_controller": list(PRIVILEGED_SENSE_KEYS),
                          "initial_reference": "d_ref(0) = d_target (nominal), every episode",
                          "update_law": "m = min(m_tau, m_omega, m_T, m_c); backoff d_ref -= r_down dt (floor d_min) when "
                                        "m < m_low or the QP-CBF intervened at the previous step; recover d_ref += r_up dt "
                                        "(cap d_target) after m > m_high (and no clamp) for t_dwell; hold otherwise",
                          "margins": {"m_tau": "clip(1 - max(tau_pred, tau_m) / 150 N m, 0, 1)",
                                      "m_omega": "clip(min_j omega_meas_j / omega_cmd_prev, 0, 1) (1 if omega_cmd_prev < 1 rad/s)",
                                      "m_T": "clip((T_safe - T_hat - 2 s x max(dT_hat/dt over 1 s, 0)) / 15 K, 0, 1)",
                                      "m_c": "clip((min(N_hat_f, N_hat_r) - 17.5 N) / 17.5 N, 0, 1)"}},
           "parameters": {"selected": {"R1": selected_params(1), "R2": selected_params(2)},
                          "fixed_a_priori": FIXED_PROVENANCE,
                          "tuned_on_development_seed": {"names": ["m_low", "m_high"], "values": SELECTED}},
           "development_tuning": {"dev_seed": DEV_SEED,
                                  "definition": "scenario draw seed 9001 in both regimes and sensor-noise seed 9001 "
                                                "(50 scenarios per regime); disjoint from every evaluation seed",
                                  "evaluation_seeds_never_used_for_tuning": EVAL_SEEDS, "grid": DEV_GRID,
                                  "selection_rule": SELECTION_RULE, "table": dev_rows, "selected": sel},
           "comparators": COMPARATORS, "regimes": {}, "draw2": {"scenario_seeds": ob.SCENARIO_SEEDS_DRAW2,
                                                                "noise_seed": ob.NOISE_SEEDS[0], "regimes": {}}}
    for reg in (1, 2):
        part, dref, params = load_rg_part(reg, 1)
        refs = load_reference_parts(reg, 1)
        parts = dict(refs, **{KEY: part})
        comp = {o: ob.paired(parts, KEY, o) for o in COMPARATORS}
        fam = _holm_family(comp, "wilcoxon_p_seed_averaged")
        S = ob.summarize(part)
        res["regimes"][str(reg)] = {
            "name": ob.REGIMES[reg]["name"], "scenario_seed": ob.SCENARIO_SEEDS[reg], "noise_seeds": ob.NOISE_SEEDS,
            "governor_params": params, KEY: dict(headline(part), governor_activity=governor_activity(part),
                                                 depth_adaptation=depth_telemetry(part, dref, ob.scenarios(reg),
                                                                                  params["d_min"] * 1e3),
                                                 compute=S.get("compute"), per_episode=S.get("per_episode"),
                                                 runtime_s=part["runtime_s"]),
            "comparator_headlines": {o: headline(refs[o]) for o in COMPARATORS},
            "paired_vs_comparators": comp, "holm_family_size": fam,
            "holm_family": "every comparator x (8 paired metrics, Wilcoxon on seed-averaged per-scenario values) + "
                           "every comparator's McNemar majority test (scenario success = >= 3 of 5 seeds)"}
        part2, dref2, params2 = load_rg_part(reg, 2)
        refs2 = load_reference_parts(reg, 2)
        comp2 = {o: paired_draw2(part2, refs2[o]) for o in COMPARATORS}
        fam2 = _holm_family(comp2, "wilcoxon_p")
        res["draw2"]["regimes"][str(reg)] = {
            "scenario_seed": ob.SCENARIO_SEEDS_DRAW2[reg],
            KEY: dict(headline(part2), governor_activity=governor_activity(part2),
                      depth_adaptation=depth_telemetry(part2, dref2, ob.scenarios(reg, seed=ob.SCENARIO_SEEDS_DRAW2[reg]),
                                                       params2["d_min"] * 1e3)),
            "comparator_headlines": {o: headline(refs2[o]) for o in COMPARATORS},
            "paired_vs_comparators": comp2, "holm_family_size": fam2,
            "holm_family": "every comparator x (8 paired metrics, Wilcoxon on per-scenario values) + every comparator's "
                           "exact McNemar test on per-scenario success (n = 50)"}
    for name in ("forensics", "conservation"):
        p = os.path.join(PART_DIR, f"{name}.json")
        res["trace_forensics" if name == "forensics" else "conservation"] = json.load(open(p)) if os.path.isfile(p) else None
    res["sign_convention"] = "paired differences are 4-RG minus comparator (ref = 4-RG)"
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT_JSON)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=int, choices=(1, 2))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--draw", type=int, choices=(1, 2), default=1)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--m-low", type=float)
    ap.add_argument("--m-high", type=float)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--forensics", action="store_true")
    ap.add_argument("--conservation", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    elif a.forensics:
        forensics()
    elif a.conservation:
        conservation()
    elif a.merge:
        merge()
    elif a.dev:
        run_dev(a.regime, a.m_low, a.m_high)
    else:
        for s in a.seeds:
            run_chunk(a.regime, s, a.draw)


if __name__ == "__main__":
    main()
