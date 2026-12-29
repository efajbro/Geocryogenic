"""
Deterministic 9-controller benchmark, 5 sensor-noise seeds, strict safety success metric.

No learned policy is loaded or evaluated. Every controller is deterministic given the sensor-noise seed; the plant is
the shared env/excavation_interface.ExcavationPlant with coupled rover dynamics ON (RASSOR 2.0 opposing front/rear
centreline drums, longitudinal inertia, unilateral axle loads, thermal column with melt / Murphy-Koop guards).

Controllers (design constants fixed before any benchmark run; nominal cutting reference d_nom = scenario target depth,
omega_nom = 14 rad/s for 3-5 and 7). The lunar-weight ground-contact (heave) constraint
F_z1 + F_z2 <= W - N_margin, N_margin = 35 N (20 % of W = 174.96 N), i.e. min(N_f, N_r) >= N_axle,min = 17.5 N, applies to the
constrained controllers 3b, 3c, 4, 5, 7 (brain/safety_shield.GroundContactModel: exact quasi-static axle loads of the
planar rover model, affine in the two drum torques; onboard inputs = boom encoder + both drum torque sensors, or the
true state for the oracle 5); 3a is the same filter without it:
  1  fixed_conservative   open loop: omega = 8 rad/s, depth = min(0.35 d_target, 15 mm)
  2  pid_baseline         classical PID of the original benchmark (torque set point 100 N m, thermocouple term)
  3a mhe_qpcbf_no_contact ablation = controller 4 without the contact barrier: torque + thermal QP-CBF only
  3b continuous_mhe_p     nominal reference x smooth proportional bands: omega scaled by (T_safe - T_hat)/15 K,
                          boom rate blended to full retraction by min(s_tau, s_c), s_tau = (tau_safe - tau_m)/20 N m,
                          s_c = (min(N_hat_f, N_hat_r) - 17.5 N)/17.5 N (ThermocoupleMHE T_hat, tau_m = max of the
                          two drum torque sensors)
  3c mhe_p_cobble_guard   3b (incl. the contact band) + onboard sensor-only cobble detector: latch a full-rate boom
                          retraction for 0.30 s when
                          the drum-torque step tau_m(k) - tau_m(k-1) > 20 N m (10 sigma of the torque sensor), the
                          torque-observer residual step sigma_tau(k) - sigma_tau(k-1) > 10 N m, or the IMU pitch rate
                          |theta_dot_m| > 0.10 rad/s (10 sigma of the IMU rate noise)
  4  mhe_qpcbf            nominal reference filtered by the 2-control active-set QP-CBF on the MHE / observer
                          estimates with three barriers: torque (also takes tau_m = max measured drum torque of this
                          step), thermal and ground contact h_c = min(N_hat_f, N_hat_r) - 17.5 N (gamma_c = gamma_tau)
  5  true_state_qpcbf     same 3-barrier filter fed the TRUE current-step cohesion (max of the two drums), zero
                          residual, the true surface temperature and, for h_c, the true current-step cohesion of each
                          drum at its true previous-step face depth (oracle upper bound)
  6  full_state_rule      privileged rule on true T_s and true cohesion (original oracle rule; no contact term)
  7  mpc_n5               N_p = 5 receding-horizon MPC (SciPy SLSQP, analytic gradients) on the MHE estimates, with
                          min(N_hat_f, N_hat_r) >= 17.5 N imposed at every predicted depth d_1..d_5

Success: an episode succeeds iff stall_steps == 0 AND wheel_liftoff_steps == 0 AND no
ice-bearing cell reached 273.15 K (melt_exceeded == False) AND T_s,max <= T_safe (overtemp_steps == 0, counted
against T_safe = T_limit - 10 K).

evaluate(..., depth_ref="shallow") gives every adaptive controller the depth reference of
controller 1, min(0.35 d_target, 15 mm), with its control law unchanged (scripts/run_optionb_shallow_ref.py);
fallback_frac, immobilised_episodes, liftoff_onsets_at_v_floor_frac and the per-episode observer / true-barrier violation
counts are logged for every controller; the Holm families exclude the throughput_g_s alias (72 tests each).
The plant re-evaluates the pitch/heave-coupled cut depths, planar-wedge resultants and drum motor at every 2 ms rover
sub-step while the controller commands are held over the control step (Regime 1: 1/60 s, Regime 2: 50 ms); torque /
speed sensors, the drum wrench in the trace, heat and excavation credit use step means (RoverDynamics.step(cut=...)).
Per episode the cobble-contact steps and the largest travel speed more than 1 s away from any cobble contact are
logged (cobble-surge diagnostic).

Usage (CPU, one process per regime and controller group in parallel, then merge):
  python3 scripts/run_optionb_benchmark.py --regime 1 --controllers fixed_conservative pid_baseline ...
  python3 scripts/run_optionb_benchmark.py --merge
Per-seed chunks (each run is one controller, regime and noise seed; for memory-limited hosts):
  python3 scripts/run_optionb_benchmark.py --regime 2 --controllers mpc_n5 --seeds 17 [--draw 2] [--depth-ref shallow]
  python3 scripts/run_optionb_benchmark.py --assemble [--draw 2] [--depth-ref shallow]   (seed chunks -> part files)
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

import numpy as np
import scipy.stats
import torch

import geocryo_robot.run_paper_benchmarks as rpb
from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
from geocryo_robot.brain.safety_shield import (
    ContinuousMHEPController, ContinuousMHEPParams, RecedingHorizonMPC, RecedingHorizonMPCParams,
    TorqueThermalQPCBF, TorqueThermalCBFParams, GroundContactModel, TorqueThermalContactQPCBF,
    N_MARGIN_TOTAL, N_AXLE_MIN, AxleLoadObserver,
)
from geocryo_robot.brain.latent_identifier import NoisySensorModel
from geocryo_robot.env import excavation_interface as xi
from geocryo_robot.env.excavation_interface import (
    ExcavationPlant, scenario_tensors, boom_servo_rate, REGIMES, TAU_SAFE, K_UNC, GAMMA_TAU, GAMMA_T,
    D_DOT_MIN, D_DOT_MAX, OMEGA_MAX, D_MAX, BOOM_TAU, CONTACT_AREA, V_ODO_NOISE_STD,
)
from geocryo_robot.physics import rover_dynamics as rd
from geocryo_robot.physics.terramechanics import DRUM_RADIUS
from geocryo_robot.thermo.cryo_thermodynamics import ThermalColumn

DEVICE = "cpu"
OUT_DIR = os.path.join(ROOT, "benchmarks", "results")
PART_DIR = os.path.join(OUT_DIR, ".optionb_parts")
PART_DIR_DRAW2 = os.path.join(OUT_DIR, ".optionb_parts_draw2")
PART_DIR_SHALLOW = os.path.join(OUT_DIR, ".optionb_parts_shallow")      # shallow-reference runs, scripts/run_optionb_shallow_ref.py
PART_DIR_SHALLOW_DRAW2 = os.path.join(OUT_DIR, ".optionb_parts_shallow_draw2")
COBBLE_WINDOW_S = 1.0          # cobble-surge diagnostic: a step counts as "away from the cobble" if no drum touches a cobble within 1 s of it
NOISE_SEEDS = [7, 17, 29, 43, 71]
N_SCEN = 50
SCENARIO_SEEDS = {1: 2026, 2: 2027}            # primary draw
SCENARIO_SEEDS_DRAW2 = {1: 3026, 2: 3027}      # second independent scenario draw (noise seed 7)
# practical-significance floors (differences of 1e-13 mg must never be certified as significant)
PRACTICAL_FLOOR_ABS = {"escaped_water_mg": 0.01, "stall_steps": 1.0, "liftoff_steps": 1.0, "T_s_max_K": 1.0}
PRACTICAL_FLOOR_REL = {"throughput_g_s": 0.01, "regolith_rate_g_s": 0.01, "water_rate_g_s": 0.01,
                       "P_elec_mean_W": 0.01, "specific_energy_J_g": 0.01}
CONTROLLERS = [
    ("fixed_conservative", "1. Fixed conservative"),
    ("pid_baseline", "2. PID baseline"),
    ("mhe_qpcbf_no_contact", "3a. MHE + QP-CBF, no contact barrier (ablation)"),
    ("continuous_mhe_p", "3b. Continuous MHE-P + contact"),
    ("mhe_p_cobble_guard", "3c. Sensor-reactive MHE-P + contact (cobble guard)"),
    ("mhe_qpcbf", "4. MHE + QP-CBF + contact"),
    ("true_state_qpcbf", "5. True-state QP-CBF + contact (oracle)"),
    ("full_state_rule", "6. Full-state rule (oracle)"),
    ("mpc_n5", "7. Receding-horizon MPC (N_p = 5) + contact"),
]
ABLATIONS = []
KEYS = [k for k, _ in CONTROLLERS]
ALL_KEYS = KEYS + [k for k, _ in ABLATIONS]
LABEL = dict(CONTROLLERS + ABLATIONS)
TRACE_SCENARIO = {1: 26, 2: 32}
TRACE_CONTROLLERS = ["fixed_conservative", "pid_baseline", "mhe_qpcbf_no_contact", "continuous_mhe_p",
                     "mhe_p_cobble_guard", "mhe_qpcbf",
                     "true_state_qpcbf", "mpc_n5"]

# design constants (fixed before the benchmark runs)
OMEGA_NOM = 14.0
MHEP_T_BAND_K = 15.0
MHEP_TAU_BAND_NM = 20.0
GUARD_DTAU_NM = 20.0          # 10 x torque-sensor sigma (2 N m)
GUARD_DSIGMA_NM = 10.0        # step of the torque-observer residual
GUARD_PITCH_RATE = 0.10       # rad/s, 10 x IMU rate-noise sigma (0.01 rad/s)
GUARD_HOLD_S = 0.30
MPC_HORIZON = 5
MPC_RATE_WEIGHT = 0.1
# ground-contact (heave) constraint (fixed from the lunar weight before the benchmark runs)
N_MARGIN_N = N_MARGIN_TOTAL                 # 35 N = 20 % of W
N_AXLE_MIN_N = N_AXLE_MIN                   # 17.5 N per axle
ALO_GYRO_GAIN = 0.3                          # axle-load observer gyro injection gain (chosen on held-out scenario seeds
ALO_PITCH_GAIN = 0.05                        # 9001 / 9002, never on the benchmark draws) / IMU-angle injection gain
ALO_DEADBAND = 0.003                         # m, dragged-drum depth deadband of the observer
ALO_FAST = 0.6                               # fast IMU-angle injection gain beyond the 0.35 deg sensor-error band
ALO_SPEED_GAIN = 0.2                         # visual-odometry speed injection gain (Route 1, sigma_v = 0.02 m/s; held-out seeds 9001/9002)
ALO_USE_ODO = os.environ.get("ALO_USE_ODO", "1") == "1"
CONTACT_BAND_N = N_AXLE_MIN                 # MHE-P proportional band: full depth at >= 35 N per axle, retract at 17.5 N
OBS_RMSE_REQ_N = 0.3 * N_MARGIN_TOTAL       # 10.5 N, axle-load observer requirement (RMSE <= 0.3 N_margin)
DEPTH_REFS = ("nominal", "shallow")          # depth reference of the adaptive controllers
ADAPTIVE_KEYS = ("mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf", "true_state_qpcbf",
                 "full_state_rule", "mpc_n5")
CONTACT_KEYS = ("continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf", "true_state_qpcbf", "mpc_n5")


def strength():
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=DEVICE)
    ref = sm.compute_bts(torch.tensor(77.2, device=DEVICE), torch.tensor(0.03, device=DEVICE))
    return sm, ref


def scenarios(regime: int, n: int = N_SCEN, cohesion_multiplier: float = 1.0, seed=None):
    seed = SCENARIO_SEEDS[regime] if seed is None else seed
    sc = rpb.generate_stressing_psr_scenarios(n, seed=seed) if regime == 1 else rpb.generate_regime2_scenarios(n, seed=seed)
    if cohesion_multiplier != 1.0:
        key = "cohesion_dry" if regime == 1 else "cohesion_initial"
        for s in sc:
            s[key] = float(cohesion_multiplier * s[key])
    return sc


def shallow_reference(d_target):
    """Depth reference of controller 1 (fixed_conservative): min(0.35 d_target, 15 mm)."""
    return torch.clamp(d_target * 0.35, max=0.015)


def _longest_run(run, best, flag):
    """Per-env running / longest streak of consecutive True steps."""
    run = torch.where(flag, run + 1.0, torch.zeros_like(run))
    return run, torch.maximum(best, run)


def evaluate(scen_list, key: str, regime_id: int, noise_seed: int, sm, bts_ref, trace_env=None, n_steps=None,
             depth_ref: str = "nominal"):
    """One batched closed-loop run of controller `key` on all scenarios with sensor-noise seed `noise_seed`.
    depth_ref = "shallow" (adaptive controllers only): the controller tracks controller 1's reference depth
    instead of the scenario target depth; nothing else changes (omega_nom, filters, estimators, gains)."""
    if depth_ref not in DEPTH_REFS or (depth_ref != "nominal" and key not in ADAPTIVE_KEYS):
        raise ValueError(f"depth_ref {depth_ref!r} is not defined for {key}")
    regime = dict(REGIMES[regime_id])
    if n_steps is not None:
        regime["n_steps"] = n_steps
    torch.manual_seed(noise_seed)
    scen = scenario_tensors(scen_list, sm, bts_ref, DEVICE, True)
    plant = ExcavationPlant(scen, regime, sm, bts_ref, DEVICE, enable_rover_dynamics=True,
                            thermal_column_cls=ThermalColumn)
    B, dt, n = plant.B, plant.dt, plant.n_steps
    mc = plant.mc
    T_safe = regime["T_safe"]
    zeros = lambda: torch.zeros(B, device=DEVICE)
    interventions, infeasible, solver_fail, overtemp_safe = zeros(), zeros(), zeros(), zeros()
    pid_int = zeros()
    guard_timer = zeros()
    guard_triggers = zeros()
    tau_prev = torch.full((B,), float("nan"), device=DEVICE)
    sig_prev = torch.full((B,), float("nan"), device=DEVICE)
    hit1_step = torch.full((B,), -1, dtype=torch.long)
    hit2_step = torch.full((B,), -1, dtype=torch.long)
    mhep = ContinuousMHEPController(ContinuousMHEPParams(
        T_safe=T_safe, T_band=MHEP_T_BAND_K, tau_safe=TAU_SAFE, tau_band=MHEP_TAU_BAND_NM,
        d_dot_min=D_DOT_MIN, d_dot_max=D_DOT_MAX, omega_max=OMEGA_MAX))
    gcm = GroundContactModel(plant.rover, DRUM_RADIUS, mc["k_c"], mc["k_g"], mc["rho_nominal"], N_AXLE_MIN_N)
    # deployable axle-load observer, run for EVERY controller (logged; used by the contact controllers)
    alo = AxleLoadObserver(B, dt, plant.v_travel, mc["k_c"], mc["k_g"], mc["rho_nominal"], device=DEVICE,
                           gyro_gain=float(os.environ.get("ALO_GYRO_GAIN", ALO_GYRO_GAIN)),
                           pitch_gain=float(os.environ.get("ALO_PITCH_GAIN", ALO_PITCH_GAIN)),
                           drag_deadband=float(os.environ.get("ALO_DEADBAND", ALO_DEADBAND)),
                           fast_gain=float(os.environ.get("ALO_FAST", ALO_FAST)),
                           speed_gain=float(os.environ.get("ALO_SPEED_GAIN", ALO_SPEED_GAIN)),
                           torque_face=os.environ.get("ALO_TORQUE_FACE", "1") == "1",
                           static_hold=os.environ.get("ALO_STATIC_HOLD", "1") == "1")
    nhat_se, nobs_se, n_grounded, viol_steps = zeros(), zeros(), zeros(), zeros()
    qp_c = None
    if key in ("mhe_qpcbf", "true_state_qpcbf"):
        qp_c = TorqueThermalContactQPCBF(B, plant.qp.p, dt=dt, device=DEVICE, log_infeasible=False)
    contact_active = zeros()
    face_prev = None
    mpc = None
    if key == "mpc_n5":
        mpc = RecedingHorizonMPC(B, RecedingHorizonMPCParams(
            N_p=MPC_HORIZON, tau_safe=TAU_SAFE, k_unc=K_UNC, T_safe=T_safe, gamma_T=GAMMA_T, kappa_T=mc["kappa_T"],
            d_dot_min=D_DOT_MIN, d_dot_max=D_DOT_MAX, omega_max=OMEGA_MAX, d_max=D_MAX, boom_tau=BOOM_TAU,
            w_rate=MPC_RATE_WEIGHT, n_axle_min=N_AXLE_MIN_N), dt, mc["k_c"], mc["k_g"], mc["rho_nominal"])
    d_target = plant.d_target if depth_ref == "nominal" else shallow_reference(plant.d_target)
    ctrl_ms = []
    # fallback, progress and cobble-surge diagnostics
    fb_run, fb_best = zeros(), zeros()                       # consecutive emergency-fallback (infeasible) steps
    standstill, deadlock, onsets, onsets_floor, onsets_still = zeros(), zeros(), zeros(), zeros(), zeros()
    v_max, v_floor_steps = zeros(), zeros()
    lift_prev = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    no_fallback = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    v_hist, hit_hist = [], []                                  # cobble-surge diagnostic (speed, cobble contact)
    trace = None
    trace_envs = [] if trace_env is None else ([trace_env] if isinstance(trace_env, int) else list(trace_env))
    if trace_envs:
        trace = {"rover_static_reference": {k: float(v) for k, v in plant.rover.ref.items()},
                 "v_cmd_m_s": plant.v_travel, "dt_s": dt, "controller": key, "noise_seed": noise_seed,
                 "depth_ref": depth_ref}
    tr_rows = {}

    for step in range(n):
        s = plant.sense()
        meas, T_tc, T_hat = s["meas"], s["T_tc"], s["T_hat"]
        c_hat, sigma_tau = s["c_hat"], s["sigma_tau"]
        T_surf, c_dyn, depth = s["T_surf"], s["c_dyn"], s["depth"]
        overtemp_safe += (s["T_hot"] > T_safe).float()          # hotter of the two drums (safety metric only)
        hit1_step = torch.where((hit1_step < 0) & (s["cobble_hit"].cpu() > 0), torch.tensor(step), hit1_step)
        hit2_step = torch.where((hit2_step < 0) & (s["cobble_hit2"].cpu() > 0), torch.tensor(step), hit2_step)
        tau_m = meas["torque"].max(dim=1).values           # both drum torque sensors (sensor-only)
        flag = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        h_c = None
        N_true = s["N_true"]
        N_obs = alo.update(meas["torque"], meas["omega"], depth, c_hat, meas["pitch_rate"], meas["pitch"],
                           meas["v_odo"] if ALO_USE_ODO else None)
        N_hat = N_obs                                           # what the controller (would) use
        if key in CONTACT_KEYS:
            beta_enc = plant.rover.beta_from_depth(depth)       # boom encoder
            if key == "true_state_qpcbf":
                # oracle: TRUE current plant axle loads and payload (unconfounded by the estimator); true current-step
                # cohesion of each drum at its true (previous-step) face depth for the depth gradient
                fd = depth.unsqueeze(-1).expand(B, 2) if face_prev is None else face_prev
                c_true = torch.stack([s["c_dyn1"], s["c_dyn2"]], dim=-1)
                tau_c = mc["k_c"] * c_true * fd + mc["k_g"] * mc["rho_nominal"] * fd * fd
                slopes = mc["k_c"] * c_true + 2.0 * mc["k_g"] * mc["rho_nominal"] * depth.unsqueeze(-1)
                h_c, dh_c, N_hat, a0_c, A_c = gcm.barrier(beta_enc, depth, tau_c, c_dyn, slopes=slopes,
                                                          N_now=N_true, payload=plant.payload)
                c_eff = c_true
            else:
                tau_c = meas["torque"]                          # both drum torque sensors
                slopes, c_eff = gcm.drum_slopes(depth, tau_c, c_hat)
                h_c, dh_c, N_hat, a0_c, A_c = gcm.barrier(beta_enc, depth, tau_c, c_hat, slopes=slopes,
                                                          N_now=N_obs, payload=alo.payload_hat)
        grounded = N_true.min(dim=1).values > 0.0
        nhat_se += torch.where(grounded, ((N_hat.float() - N_true) ** 2).mean(dim=1), torch.zeros_like(grounded, dtype=torch.float32))
        nobs_se += torch.where(grounded, ((N_obs.float() - N_true) ** 2).mean(dim=1), torch.zeros_like(grounded, dtype=torch.float32))
        n_grounded += grounded.float()
        viol_steps += (N_true.min(dim=1).values < N_AXLE_MIN_N).float()
        d_dot = None
        info = None
        fallback = no_fallback
        t0 = time.perf_counter()
        servo_nom = boom_servo_rate(depth, d_target)
        omega_nom = torch.full((B,), OMEGA_NOM, device=DEVICE)

        if key == "fixed_conservative":
            omega = torch.full((B,), 8.0, device=DEVICE)
            d_dot = boom_servo_rate(depth, shallow_reference(d_target))
        elif key == "pid_baseline":
            torque_err = 100.0 - meas["torque"][:, 0]
            t_err = regime["pid_T_set"] - T_tc
            pid_int += torque_err * dt
            omega = torch.clamp(16.0 + 0.08 * torque_err + 0.01 * pid_int + 0.05 * t_err, min=4.0, max=24.0)
            d_dot = servo_nom
        elif key in ("continuous_mhe_p", "mhe_p_cobble_guard"):
            omega, d_dot, cinfo = mhep.command(omega_nom, servo_nom, T_hat, tau_m, h_contact=h_c,
                                               contact_band=CONTACT_BAND_N)
            contact_active += cinfo["contact_active"].float()
            flag = cinfo["torque_active"] | cinfo["thermal_active"] | cinfo["contact_active"]
            if key == "mhe_p_cobble_guard":
                dtau = torch.nan_to_num(tau_m - tau_prev, nan=0.0)
                dsig = torch.nan_to_num(sigma_tau - sig_prev, nan=0.0)
                trig = (dtau > GUARD_DTAU_NM) | (dsig > GUARD_DSIGMA_NM) | (meas["pitch_rate"].abs() > GUARD_PITCH_RATE)
                guard_triggers += trig.float()
                guard_timer = torch.where(trig, torch.full_like(guard_timer, GUARD_HOLD_S), guard_timer)
                active = guard_timer > 0
                d_dot = torch.where(active, torch.full_like(d_dot, D_DOT_MIN), d_dot)
                guard_timer = torch.clamp(guard_timer - dt, min=0.0)
                flag = flag | active
        elif key in ("mhe_qpcbf", "true_state_qpcbf", "mhe_qpcbf_no_contact"):
            u_nom = torch.stack([servo_nom, omega_nom], dim=1)
            if key == "true_state_qpcbf":
                u, info = qp_c.filter(u_nom, plant.depth, c_dyn, torch.zeros_like(sigma_tau), T_surf, plant.observer,
                                      tau_meas=tau_m, contact=(h_c, dh_c))
            elif key == "mhe_qpcbf":
                u, info = qp_c.filter(u_nom, plant.depth, c_hat, sigma_tau, T_hat, plant.observer,
                                      tau_meas=tau_m, contact=(h_c, dh_c))
            else:
                u, info = plant.qp_filter(u_nom, tau_meas=tau_m)
            if "contact_active" in info:
                contact_active += info["contact_active"].float()
            d_dot, omega = u[:, 0], u[:, 1]
            fallback = info["infeasible"]
            flag = info["intervened"]
        elif key == "full_state_rule":
            thermal_margin = torch.clamp(regime["oracle_T_ref"] - T_surf, min=0.0)
            strength_factor = torch.clamp(2500.0 / (c_dyn + 1e-4), min=0.5, max=1.2)
            omega = torch.clamp(8.0 + 0.35 * thermal_margin * strength_factor, min=6.0, max=24.0)
            d_cap = TAU_SAFE / (mc["k_c"] * c_dyn + 1e-6)
            d_dot = boom_servo_rate(depth, torch.minimum(d_target * 0.95, d_cap))
        elif key == "mpc_n5":
            d_dot, omega, minfo = mpc.step(depth, c_hat, sigma_tau, T_hat, d_target, omega_nom,
                                           contact={"a0": a0_c, "A": A_c, "tau": tau_c, "c": c_eff})
            contact_active += minfo["contact_active"].float()
            fallback = minfo["infeasible"]
            solver_fail += minfo["solver_failure"].float()
            flag = minfo["intervened"]
        else:
            raise ValueError(key)
        ctrl_ms.append((time.perf_counter() - t0) * 1e3)
        interventions += flag.float()
        infeasible += fallback.float()
        fb_run, fb_best = _longest_run(fb_run, fb_best, fallback)
        tau_prev, sig_prev = tau_m.clone(), sigma_tau.clone()

        o = plant.actuate(omega, d_dot)
        face_prev = o["face_d"].detach().clone()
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
            rows_e.append({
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
                "depth_ref_m": float(d_target[e]),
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
                "h_contact_N": None if h_c is None else float(h_c[e]),
                "wheel_horizontal_reaction_N": float(ro["wheel_horizontal_reaction"][e]),
                "P_elec_W": float(ro["P_elec"][e]), "stalled": int(o["stall_mask"][e]),
                "intervened": int(flag[e]), "M_escape_cum_mg": float(plant.col.M_escape[e].sum() * CONTACT_AREA * 1e6),
                "melt_flag": bool(plant.phase_change_violation[e]),
            })

    m = plant.metrics()
    ps = plant.power_log.summary()
    melt = plant.phase_change_violation
    stalls, liftoff = plant.stalls, plant.liftoff_steps
    success = (stalls == 0) & (liftoff == 0) & (~melt) & (overtemp_safe == 0)
    T_ep = n * dt
    x_cmd = n * plant.travel
    immobilised = (plant.rover.x < 0.5 * x_cmd) | (standstill > 0.5 * n)
    # cobble-surge diagnostic: largest speed more than COBBLE_WINDOW_S away (either side) from every cobble-contact step of either drum
    V, H = torch.stack(v_hist), torch.stack(hit_hist).float()                     # [n, B]
    w = int(round(COBBLE_WINDOW_S / dt))
    cs = torch.cat([torch.zeros(1, B), torch.cumsum(H, dim=0)])                   # cs[t] = contacts in steps < t
    ti = torch.arange(n)
    near = (cs[torch.clamp(ti + w + 1, max=n)] - cs[torch.clamp(ti - w, min=0)]) > 0.5
    v_away = torch.where(near, torch.zeros_like(V), V).max(dim=0).values
    out = {
        # units: regolith_rate_g_s = captured regolith / T, water_rate_g_s = captured water ice / T;
        # throughput_g_s is kept ONLY as an alias of water_rate_g_s (identical values)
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
        # fallback share / longest latch, progress and lift-off-onset diagnostics
        "fallback_frac": infeasible / n, "fallback_max_consecutive_steps": fb_best,
        "travel_frac": plant.rover.x / x_cmd, "standstill_frac": standstill / n, "immobilised": immobilised.float(),
        "retracted_deadlock_steps": deadlock, "v_x_max_m_s": v_max, "v_floor_steps": v_floor_steps,
        "liftoff_onsets": onsets, "liftoff_onsets_at_v_floor": onsets_floor, "liftoff_onsets_at_standstill": onsets_still,
        "drum1_cobble_first_step": hit1_step.float(), "drum2_cobble_first_step": hit2_step.float(),
        "cobble_contact_steps": H.sum(dim=0), "v_x_max_away_from_cobble_m_s": v_away,
    }
    out = {k: v.detach().cpu().numpy().astype(float) for k, v in out.items()}
    out["compute_batch_ms"] = np.asarray(ctrl_ms)
    out["n_envs"] = B
    out["mpc_solve_ms"] = np.asarray(mpc.solve_ms) if mpc is not None else None
    if trace is not None:
        traces = {}
        for e in trace_envs:
            tr = dict(trace)
            for k in tr_rows[e][0]:
                tr[k] = [r[k] for r in tr_rows[e]]
            tr["scenario"] = scen_list[e]
            # undefined ratios (e.g. f_loss with no water excavated) are stored as None, never as NaN
            tr["episode_metrics"] = {k: (float(v[e]) if np.isfinite(v[e]) else None)
                                     for k, v in out.items() if isinstance(v, np.ndarray) and v.shape == (B,)}
            traces[e] = tr
        if isinstance(trace_env, int):
            out["trace"] = traces[trace_env]
        else:
            out["traces"] = traces
    return out


def single_robot_timing(key, regime_id, sm, ref, n_steps=120):
    """1-env sequential controller latency (B = 1, scenario 0, noise seed 7), first 5 steps discarded."""
    r = evaluate(scenarios(regime_id)[:1], key, regime_id, 7, sm, ref, n_steps=n_steps)
    ms = r["compute_batch_ms"][5:]
    return {"ms_per_single_robot_step_mean": float(np.mean(ms)), "ms_per_single_robot_step_p95": float(np.percentile(ms, 95)),
            "n_steps_timed": int(len(ms))}


# ---------------------------------------------------------------------------
#  Part runs
# ---------------------------------------------------------------------------

def part_dir_of(draw: int = 1, depth_ref: str = "nominal"):
    if depth_ref == "shallow":
        return PART_DIR_SHALLOW if draw == 1 else PART_DIR_SHALLOW_DRAW2
    return PART_DIR if draw == 1 else PART_DIR_DRAW2


def run_part(regime_id: int, keys, seeds=NOISE_SEEDS, n=N_SCEN, draw: int = 1, depth_ref: str = "nominal",
             chunk_seeds=None):
    """One part file per (regime, controller) with all noise seeds; with chunk_seeds, one seed-chunk file per
    (regime, controller, seed) under <part dir>/seeds/ instead (assemble() combines them into the same part file)."""
    part_dir = part_dir_of(draw, depth_ref)
    os.makedirs(part_dir, exist_ok=True)
    sm, ref = strength()
    scen_seed = SCENARIO_SEEDS[regime_id] if draw == 1 else SCENARIO_SEEDS_DRAW2[regime_id]
    sc = scenarios(regime_id, n, seed=scen_seed)
    if draw != 1:
        seeds = [NOISE_SEEDS[0]]
    if chunk_seeds is not None:
        bad = [s for s in chunk_seeds if s not in seeds]
        if bad:
            raise ValueError(f"noise seeds {bad} are not part of this configuration ({seeds})")
        os.makedirs(os.path.join(part_dir, "seeds"), exist_ok=True)
        for key in keys:
            for seed in chunk_seeds:
                t0 = time.time()
                te = TRACE_SCENARIO[regime_id] if (draw == 1 and seed == NOISE_SEEDS[0] and key in TRACE_CONTROLLERS
                                                   and n > TRACE_SCENARIO[regime_id]) else None
                r = evaluate(sc, key, regime_id, seed, sm, ref, trace_env=te, depth_ref=depth_ref)
                trace = r.pop("trace", None)
                comp = {"batch_ms": r.pop("compute_batch_ms").tolist(), "n_envs": r.pop("n_envs")}
                sv = r.pop("mpc_solve_ms")
                comp["mpc_solve_ms"] = sv.tolist() if sv is not None else None
                chunk = {"regime": regime_id, "controller": key, "seed": seed, "draw": draw, "scenario_seed": scen_seed,
                         "option_b_phase": "4", "depth_ref": depth_ref, "trace": trace,
                         "per_episode": {k: v.tolist() for k, v in r.items()}, "compute": comp,
                         "single_robot_timing": (single_robot_timing(key, regime_id, sm, ref)
                                                 if draw == 1 and seed == NOISE_SEEDS[0] else None)}
                chunk["runtime_s"] = time.time() - t0
                path = os.path.join(part_dir, "seeds", f"r{regime_id}_{key}_s{seed}.json")
                with open(path + ".tmp", "w") as f:
                    json.dump(chunk, f)
                os.replace(path + ".tmp", path)
                print(f"  R{regime_id} {key} seed {seed} [{depth_ref}, draw {draw}]: success "
                      f"{100 * np.mean(r['success']):.0f}%, liftoff eps {int(np.sum(r['liftoff_steps'] > 0))}, regolith "
                      f"{np.mean(r['regolith_rate_g_s']):.1f} g/s ({chunk['runtime_s']:.0f} s)", flush=True)
        return
    for key in keys:
        t0 = time.time()
        part = {"regime": regime_id, "controller": key, "seeds": {}, "trace": None, "draw": draw,
                "scenario_seed": scen_seed, "option_b_phase": "4", "depth_ref": depth_ref}
        for seed in seeds:
            te = TRACE_SCENARIO[regime_id] if (draw == 1 and seed == NOISE_SEEDS[0] and key in TRACE_CONTROLLERS
                                               and n > TRACE_SCENARIO[regime_id]) else None
            r = evaluate(sc, key, regime_id, seed, sm, ref, trace_env=te, depth_ref=depth_ref)
            if "trace" in r:
                part["trace"] = r.pop("trace")
            comp = {"batch_ms": r.pop("compute_batch_ms").tolist(), "n_envs": r.pop("n_envs")}
            sv = r.pop("mpc_solve_ms")
            comp["mpc_solve_ms"] = sv.tolist() if sv is not None else None
            part["seeds"][str(seed)] = {"per_episode": {k: v.tolist() for k, v in r.items()}, "compute": comp}
            print(f"  R{regime_id} {key} seed {seed}: success {100 * np.mean(r['success']):.0f}%, "
                  f"stalls {np.mean(r['stall_steps']):.1f}, liftoff eps {int(np.sum(r['liftoff_steps'] > 0))}, "
                  f"melt {int(np.sum(r['melt']))}, regolith {np.mean(r['regolith_rate_g_s']):.1f} g/s, water "
                  f"{np.mean(r['water_rate_g_s']):.2f} g/s, e_spec {np.nanmean(r['specific_energy_J_g']):.2f} J/g, "
                  f"N_hat RMSE {np.sqrt(np.sum(r['N_hat_sq_err_sum']) / max(np.sum(r['grounded_steps']), 1)):.2f} N, "
                  f"viol {int(np.sum(r['true_contact_violation_steps']))} ({time.time() - t0:.0f} s)", flush=True)
        part["single_robot_timing"] = single_robot_timing(key, regime_id, sm, ref) if draw == 1 else None
        part["runtime_s"] = time.time() - t0
        with open(os.path.join(part_dir, f"r{regime_id}_{key}.json"), "w") as f:
            json.dump(part, f)


# ---------------------------------------------------------------------------
#  Statistics
# ---------------------------------------------------------------------------

AGG_METRICS = ["throughput_g_s", "regolith_rate_g_s", "water_rate_g_s", "stall_steps", "T_s_max_K",
               "escaped_water_mg", "P_v_max_Pa", "P_elec_mean_W",
               "P_elec_peak_W", "frac_steps_over_633W", "liftoff_steps", "min_axle_load_N", "a_x_abs_max_m_s2",
               "pitch_peak_deg", "distance_m", "specific_energy_J_g", "specific_energy_drum_mech_J_g", "interventions",
               "P_drum_elec_mean_W", "P_wheel_elec_mean_W", "P_boom_elec_mean_W", "P_avionics_mean_W",
               "excavated_regolith_g", "excavated_water_g", "payload_drum1_final_kg", "payload_drum2_final_kg",
               "spilled_regolith_g", "Q_cut_J", "Q_slide_J", "dragged_steps", "motor_off_steps",
               "N_hat_rmse_grounded_N", "N_obs_rmse_grounded_N", "true_contact_violation_steps",
               "fallback_frac", "fallback_max_consecutive_steps", "travel_frac", "standstill_frac", "v_x_max_m_s",
               "retracted_deadlock_steps"]
# throughput_g_s is an alias of water_rate_g_s (identical values) and is NOT a separate test. 8 metrics +
# the McNemar majority test, times 8 comparisons = 72 tests per (regime, reference) Holm family.
PAIRED_METRICS = {"regolith_rate_g_s": +1, "water_rate_g_s": +1, "stall_steps": -1,
                  "liftoff_steps": -1, "escaped_water_mg": -1, "T_s_max_K": -1, "P_elec_mean_W": -1,
                  "specific_energy_J_g": -1}


def _seeds_of(part):
    return [int(k) for k in part["seeds"]]


def _arr(part, field):
    return np.array([part["seeds"][str(s)]["per_episode"][field] for s in _seeds_of(part)], dtype=float)   # [S, 50]


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1), same order as the input."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def practical_floor(metric, ref_median):
    if metric in PRACTICAL_FLOOR_ABS:
        return PRACTICAL_FLOOR_ABS[metric], f"absolute {PRACTICAL_FLOOR_ABS[metric]}"
    if metric in PRACTICAL_FLOOR_REL:
        return PRACTICAL_FLOOR_REL[metric] * abs(ref_median), f"{100 * PRACTICAL_FLOOR_REL[metric]:.0f} % of the reference median"
    return 0.0, "none"


def _mean_sd_seeds(x):
    per_seed = np.nanmean(x, axis=1)
    return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1))


def _median_iqr_scen(x):
    per_scen = np.nanmean(x, axis=0)
    q1, med, q3 = np.nanpercentile(per_scen, [25, 50, 75])
    return float(med), float(q1), float(q3)


def hodges_lehmann_ci(d, conf=0.95):
    """Hodges-Lehmann estimate (median of Walsh averages) and the distribution-free CI from the signed-rank
    distribution (normal approximation to the Wilcoxon critical value, n = 50)."""
    d = np.asarray(d, float)
    n = len(d)
    w = (d[:, None] + d[None, :]) / 2.0
    walsh = np.sort(w[np.triu_indices(n)])
    M = len(walsh)
    z = scipy.stats.norm.ppf(0.5 + conf / 2.0)
    k = int(math.floor(n * (n + 1) / 4.0 - z * math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)))
    k = max(k, 1)
    return float(np.median(walsh)), float(walsh[k - 1]), float(walsh[M - k])


def summarize(part):
    S = {}
    succ = _arr(part, "success") > 0.5
    stall = _arr(part, "stall_steps"); lift = _arr(part, "liftoff_steps")
    melt = _arr(part, "melt") > 0.5; ot = _arr(part, "overtemp_steps")
    for m in AGG_METRICS:
        x = _arr(part, m)
        mean, sd = _mean_sd_seeds(x)
        med, q1, q3 = _median_iqr_scen(x)
        S[m] = {"mean_over_seeds": mean, "sd_over_seeds": sd, "median_over_scenarios": med, "iqr_over_scenarios": [q1, q3],
                "max_over_all_episodes": float(np.nanmax(x)), "min_over_all_episodes": float(np.nanmin(x))}
    S["stall_steps_mean"] = S["stall_steps"]["mean_over_seeds"]
    pct = lambda b: (float(np.mean(np.mean(b, axis=1)) * 100.0), float(np.std(np.mean(b, axis=1), ddof=1) * 100.0))
    for name, b in (("success_rate_pct", succ), ("stall_free_pct", stall == 0), ("liftoff_free_pct", lift == 0),
                    ("melt_free_pct", ~melt), ("overtemp_free_pct", ot == 0)):
        S[name], S[name.replace("_pct", "_sd_over_seeds_pct")] = pct(b)
    per_seed_counts = lambda b: [int(v) for v in b.sum(axis=1)]
    S["liftoff_episodes"] = {"per_seed": per_seed_counts(lift > 0), "mean_over_seeds": float(np.mean((lift > 0).sum(axis=1))),
                             "total_of_250": int((lift > 0).sum())}
    S["melt_episodes"] = {"per_seed": per_seed_counts(melt), "mean_over_seeds": float(np.mean(melt.sum(axis=1))),
                          "total_of_250": int(melt.sum())}
    S["stall_episodes"] = {"per_seed": per_seed_counts(stall > 0), "total_of_250": int((stall > 0).sum())}
    S["overtemp_episodes"] = {"per_seed": per_seed_counts(ot > 0), "total_of_250": int((ot > 0).sum())}
    # scenario-level Clopper-Pearson (n = 50 independent scenarios; the 5 noise seeds of a scenario are correlated)
    fail = ~succ
    worst = fail.any(axis=0); major = fail.sum(axis=0) >= 3
    S["p_fail_95_scenario_pct"] = rpb.clopper_pearson_upper(int(worst.sum()), N_SCEN) * 100.0
    S["clopper_pearson_scenario_level"] = {
        "n_independent_scenarios": N_SCEN,
        "worst_case_any_seed_fails": {"k_fail": int(worst.sum()), "p_fail_95_upper_pct": S["p_fail_95_scenario_pct"]},
        "majority_of_5_seeds_fail": {"k_fail": int(major.sum()),
                                     "p_fail_95_upper_pct": rpb.clopper_pearson_upper(int(major.sum()), N_SCEN) * 100.0},
        "per_noise_seed_n50": [{"seed": s, "k_fail": int(fail[i].sum()),
                                "p_fail_95_upper_pct": rpb.clopper_pearson_upper(int(fail[i].sum()), N_SCEN) * 100.0}
                               for i, s in enumerate(NOISE_SEEDS)],
        "note": "one-sided exact Clopper-Pearson; the 250 episodes are NOT treated as independent",
    }
    S["escaped_water_mg_exact_max"] = float(np.max(_arr(part, "escaped_water_mg")))
    # axle-load estimator (pooled over every grounded step of all episodes and seeds)
    gs = _arr(part, "grounded_steps").sum()
    S["N_hat_rmse_grounded_N_pooled"] = float(np.sqrt(_arr(part, "N_hat_sq_err_sum").sum() / max(gs, 1.0)))
    S["N_obs_rmse_grounded_N_pooled"] = float(np.sqrt(_arr(part, "N_obs_sq_err_sum").sum() / max(gs, 1.0)))
    S["true_contact_violation_steps_total"] = int(_arr(part, "true_contact_violation_steps").sum())
    S["true_contact_violation_episodes_total"] = int((_arr(part, "true_contact_violation_steps") > 0).sum())
    # true 17.5 N barrier violations and observer-requirement misses, per controller
    viol, obs = _arr(part, "true_contact_violation_steps"), _arr(part, "N_obs_rmse_grounded_N")
    n_eps = int(viol.size)
    S["true_barrier_violation"] = {"threshold_N": N_AXLE_MIN_N, "episodes_total": int((viol > 0).sum()),
                                   "episodes_per_seed": per_seed_counts(viol > 0), "steps_total": int(viol.sum()),
                                   "steps_per_seed": [int(v) for v in viol.sum(axis=1)], "n_episodes": n_eps}
    S["observer_rmse_gt_requirement"] = {"threshold_N": OBS_RMSE_REQ_N, "episodes_total": int((obs > OBS_RMSE_REQ_N).sum()),
                                         "episodes_per_seed": per_seed_counts(obs > OBS_RMSE_REQ_N),
                                         "max_episode_rmse_N": float(obs.max()), "n_episodes": n_eps,
                                         "definition": "per-episode AxleLoadObserver RMSE over the grounded steps"}
    # emergency fallback of the constrained controllers, lift-off onsets, progress
    S["fallback"] = {"fallback_frac": float(_arr(part, "fallback_frac").mean()),
                     "max_consecutive_steps": int(_arr(part, "fallback_max_consecutive_steps").max()),
                     "episodes_with_frac_ge_10pct": int((_arr(part, "fallback_frac") >= 0.10).sum()),
                     "definition": "qp_or_mpc_infeasible_steps / total_steps (pooled over all episodes and seeds)"}
    n_on = _arr(part, "liftoff_onsets").sum()
    frac = lambda f: float(_arr(part, f).sum() / n_on) if n_on > 0 else None
    S["liftoff_onsets"] = {"total": int(n_on), "at_v_floor_frac": frac("liftoff_onsets_at_v_floor"),
                           "at_standstill_frac": frac("liftoff_onsets_at_standstill")}
    S["liftoff_onsets_at_v_floor_frac"] = S["liftoff_onsets"]["at_v_floor_frac"]
    im = _arr(part, "immobilised") > 0.5
    S["immobilised_episodes"] = {"per_seed": per_seed_counts(im), "total": int(im.sum()), "n_episodes": n_eps,
                                 "success_and_not_immobilised_pct": float(np.mean(succ & ~im) * 100.0),
                                 "definition": f"final travel < 0.5 x_cmd OR v_x < {rd.V_STANDSTILL * 1e3:g} mm/s for more "
                                               "than 50 % of the steps (reported next to, not inside, strict success)"}
    if "cobble_contact_steps" in part["seeds"][str(_seeds_of(part)[0])]["per_episode"]:
        v_cmd = REGIMES[part["regime"]]["travel_per_step"] / REGIMES[part["regime"]]["dt"]
        vx, va, hc = _arr(part, "v_x_max_m_s") / v_cmd, _arr(part, "v_x_max_away_from_cobble_m_s") / v_cmd, \
            _arr(part, "cobble_contact_steps") > 0
        q = lambda x: {"max": float(x.max()), "median": float(np.median(x))} if x.size else None
        S["cobble_surge"] = {
            "v_cmd_m_s": v_cmd, "window_s": COBBLE_WINDOW_S, "episodes_with_cobble_contact": int(hc.sum()),
            "episodes_without_cobble_contact": int((~hc).sum()),
            "vmax_over_vcmd_cobble_contact_episodes": q(vx[hc]), "vmax_over_vcmd_no_contact_episodes": q(vx[~hc]),
            "vmax_over_vcmd_away_from_cobble": q(va), "episodes_away_from_cobble_over_1p25": int((va > 1.25).sum()),
            "definition": "max(v_x)/v_cmd per episode; 'away' = steps more than window_s from any cobble contact of "
                          "either drum (the surge while one drum is on the cobble is physical, Phase 4 A4b)"}
    fc1, fc2 = _arr(part, "fill_cap_step_drum1"), _arr(part, "fill_cap_step_drum2")
    S["hopper"] = {"cap_kg_per_drum": rd.PAYLOAD_CAP_KG,
                   "episodes_drum1_reached_cap": int((fc1 >= 0).sum()), "episodes_drum2_reached_cap": int((fc2 >= 0).sum()),
                   "fill_cap_step_drum1_median": float(np.median(fc1[fc1 >= 0])) if (fc1 >= 0).any() else None,
                   "fill_cap_step_drum2_median": float(np.median(fc2[fc2 >= 0])) if (fc2 >= 0).any() else None,
                   "dump_cycles_in_episode": 0,
                   "note": "single excavation pass: no dumping inside an episode; once a drum's hopper reaches the cap the "
                           "regolith it cuts spills back and is not credited (spilled_regolith_g)"}
    e_mean = lambda f: float(np.nanmean(_arr(part, f)))
    S["energy_breakdown"] = {"P_drum_elec_mean_W": e_mean("P_drum_elec_mean_W"),
                             "P_wheel_elec_mean_W": e_mean("P_wheel_elec_mean_W"),
                             "P_boom_elec_mean_W": e_mean("P_boom_elec_mean_W"),
                             "P_avionics_mean_W": e_mean("P_avionics_mean_W"),
                             "P_elec_mean_W": e_mean("P_elec_mean_W"),
                             "specific_energy_J_g": e_mean("specific_energy_J_g"),
                             "specific_energy_drum_mech_J_g": e_mean("specific_energy_drum_mech_J_g"),
                             "regolith_rate_g_s": e_mean("regolith_rate_g_s"), "water_rate_g_s": e_mean("water_rate_g_s")}
    if part["seeds"][str(_seeds_of(part)[0])]["compute"]["batch_ms"] is None or part.get("single_robot_timing") is None:
        return S
    # compute timing
    b = np.concatenate([np.asarray(part["seeds"][str(s)]["compute"]["batch_ms"])[5:] for s in _seeds_of(part)])
    n_env = part["seeds"][str(_seeds_of(part)[0])]["compute"]["n_envs"]
    S["compute"] = {"ms_per_batch_step_mean": float(np.mean(b)), "ms_per_batch_step_p95": float(np.percentile(b, 95)),
                    "n_envs_per_batch": n_env, "ms_per_env_step_mean": float(np.mean(b)) / n_env,
                    **part["single_robot_timing"],
                    "definition": ("controller wall-clock per control step (controller block only, CPU perf_counter); "
                                   "batch = all 50 scenarios in one call; per-env = batch / 50 (amortised); "
                                   "single-robot = a separate B = 1 run (true per-robot latency)")}
    sv = [part["seeds"][str(s)]["compute"]["mpc_solve_ms"] for s in _seeds_of(part)]
    if sv[0] is not None:
        sv = np.concatenate([np.asarray(v) for v in sv])
        S["compute"].update({"mpc_solve_ms_mean": float(np.mean(sv)), "mpc_solve_ms_p95": float(np.percentile(sv, 95))})
    S["solver_failure_steps_total"] = int(_arr(part, "solver_failure_steps").sum())
    S["qp_or_mpc_infeasible_steps_total"] = int(_arr(part, "qp_or_mpc_infeasible_steps").sum())
    S["cobble_guard_triggers_mean"] = float(_arr(part, "cobble_guard_triggers").mean())
    S["contact_constraint_active_steps_mean"] = float(_arr(part, "contact_constraint_active_steps").mean())
    S["overtemp_limit_episodes_total"] = int((_arr(part, "overtemp_limit_steps") > 0).sum())
    S["overburden_episodes_total"] = int((_arr(part, "overburden_exceeded") > 0.5).sum())
    h1 = _arr(part, "drum1_cobble_first_step"); h2 = _arr(part, "drum2_cobble_first_step")
    both = (h1 >= 0) & (h2 >= 0)
    S["cobble_encounters"] = {"drum1_episodes_total": int((h1 >= 0).sum()), "drum2_episodes_total": int((h2 >= 0).sum()),
                              "realised_preview_steps_mean": float(np.mean((h2 - h1)[both])) if both.any() else None}
    S["per_episode"] = {f: _arr(part, f).tolist() for f in ("success", "throughput_g_s", "regolith_rate_g_s",
                                                            "water_rate_g_s", "specific_energy_J_g", "stall_steps",
                                                            "liftoff_steps", "melt", "overtemp_steps", "T_s_max_K",
                                                            "escaped_water_mg", "P_elec_mean_W", "min_axle_load_N",
                                                            "N_hat_rmse_grounded_N", "true_contact_violation_steps",
                                                            "N_obs_rmse_grounded_N", "fallback_frac", "travel_frac",
                                                            "standstill_frac", "immobilised", "v_x_max_m_s")}
    return S


def paired(parts, ref, other):
    out = {}
    for m, direction in PAIRED_METRICS.items():
        a, b = _arr(parts[ref], m), _arr(parts[other], m)
        ok = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)   # e.g. specific energy undefined (0 g excavated)
        a, b = a[:, ok], b[:, ok]
        d = a.mean(axis=0) - b.mean(axis=0)
        w = rpb.paired_wilcoxon(a.mean(axis=0), b.mean(axis=0))
        if np.any(d != 0):
            hl, lo, hi = hodges_lehmann_ci(d)
        else:
            hl = lo = hi = 0.0
        per_seed = []
        for i, s in enumerate(NOISE_SEEDS):
            ws = rpb.paired_wilcoxon(a[i], b[i])
            per_seed.append({"seed": s, "p_value": ws["p_value"], "median_paired_difference": ws["median_paired_difference_ref_minus_other"]})
        floor, floor_def = practical_floor(m, float(np.median(a.mean(axis=0))))
        eff = max(abs(float(np.median(d))), abs(hl))
        out[m] = {"n_scenarios": int(ok.sum()), "n_scenarios_excluded_undefined": int((~ok).sum()),
                  "unit": "seed-averaged per-scenario value (5 noise seeds)",
                  "practical_floor": floor, "practical_floor_definition": floor_def,
                  "practically_negligible": bool(eff < floor) if floor > 0 else bool(eff == 0.0),
                  "median_paired_difference_ref_minus_other": float(np.median(d)),
                  "mean_paired_difference_ref_minus_other": float(np.mean(d)),
                  "hodges_lehmann_estimate": hl, "hodges_lehmann_95ci": [lo, hi],
                  "wilcoxon_p_seed_averaged": w["p_value"], "n_nonzero_differences": w["n_nonzero_differences"],
                  "wilcoxon_p_per_noise_seed": per_seed, "better_direction": "+" if direction > 0 else "-"}
    sa, sb = _arr(parts[ref], "success") > 0.5, _arr(parts[other], "success") > 0.5
    maj = rpb.mcnemar_exact(sa.sum(axis=0) >= 3, sb.sum(axis=0) >= 3)
    maj["definition"] = "scenario success = success in >= 3 of the 5 noise seeds"
    out["success_mcnemar_exact_majority"] = maj
    out["success_mcnemar_exact_per_noise_seed"] = [dict(rpb.mcnemar_exact(sa[i], sb[i]), seed=s) for i, s in enumerate(NOISE_SEEDS)]
    return out


def merge():
    parts = {1: {}, 2: {}}
    for p in glob.glob(os.path.join(PART_DIR, "r*_*.json")):
        d = json.load(open(p))
        parts[d["regime"]][d["controller"]] = d
    bench = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "generated_unix": time.time(),
             "option_b_phase": "4", "learned_policies_used": False, "enable_rover_dynamics": True,
             "scenario_seeds": SCENARIO_SEEDS,
             "unit_definitions": UNIT_DEFINITIONS, "rassor_reconciliation": None,
             "phase3a_physics": PHASE3A_PHYSICS,
             "drum_layout": rd.DRUM_LAYOUT, "static_axle_loads_N": {"front": rd.static_reference()["N_f"],
                                                                     "rear": rd.static_reference()["N_r"]},
             "sensor_noise_seeds": NOISE_SEEDS, "n_scenarios": N_SCEN, "controllers": dict(CONTROLLERS),
             "ablations": dict(ABLATIONS),
             "success_definition": "stall_steps == 0 AND wheel_liftoff_steps == 0 AND melt_exceeded == False AND "
                                   "overtemp_steps == 0 (T_s <= T_safe at every step; T_s = max over the two drum faces)",
             "design_constants": {"omega_nom_rad_s": OMEGA_NOM, "mhep_T_band_K": MHEP_T_BAND_K,
                                  "mhep_tau_band_Nm": MHEP_TAU_BAND_NM, "guard_dtau_Nm": GUARD_DTAU_NM,
                                  "guard_dsigma_Nm": GUARD_DSIGMA_NM, "guard_pitch_rate_rad_s": GUARD_PITCH_RATE,
                                  "guard_hold_s": GUARD_HOLD_S, "tau_safe_Nm": TAU_SAFE,
                                  "mpc_horizon": MPC_HORIZON},
             "ground_contact_constraint": {
                 "W_lunar_N": rd.W_LUNAR, "N_margin_N": N_MARGIN_N, "N_axle_min_N": N_AXLE_MIN_N,
                 "Fz_sum_bound_N": rd.W_LUNAR - N_MARGIN_N, "mhep_contact_band_N": CONTACT_BAND_N,
                 "qpcbf_gamma_contact_per_s": GAMMA_TAU, "applied_to": list(CONTACT_KEYS),
                 "ablation_without_contact": "mhe_qpcbf_no_contact",
                 "model": "exact quasi-static axle loads of the planar rover model, affine in the two drum torques "
                          "(brain/safety_shield.GroundContactModel); symmetric cut: min(N_f, N_r) >= N_margin/2 <=> "
                          "F_z1 + F_z2 <= W - N_margin",
                 "inputs": "deployable controllers: boom encoder + both drum torque sensors (+ c_hat floor for the "
                           "depth gradient); true_state_qpcbf: true current-step cohesion of each drum at its true "
                           "face depth"},
             "preview": {"drum_separation_m": rd.DRUM_SEPARATION_REF,
                         "preview_distance_m": rd.DRUM_SEPARATION_REF,
                         "preview_steps_at_commanded_speed": {str(r): rd.DRUM_SEPARATION_REF / REGIMES[r]["travel_per_step"]
                                                              for r in (1, 2)},
                         "episode_steps": {str(r): REGIMES[r]["n_steps"] for r in (1, 2)},
                         "true_state_qpcbf_uses_preview": False,
                         "note": "drum 1 (front) meets the cobble first; drum 2 (rear, centreline) meets it after the rover "
                                 "travels the drum separation. The true-state QP-CBF uses only the current-step state, "
                                 "so this preview is available physically but not exploited."},
             "regimes": {}}
    paired_out = {"generated_utc": bench["generated_utc"],
                  "references": ["mhe_qpcbf", "continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf_no_contact"],
                  "metrics": PAIRED_METRICS, "regimes": {},
                  "multiplicity_correction": "Holm-Bonferroni step-down within each (regime, reference) family: all "
                                             "comparisons x all paired metrics (Wilcoxon) + McNemar majority tests",
                  "practical_significance": {"absolute_floors": PRACTICAL_FLOOR_ABS, "relative_floors": PRACTICAL_FLOOR_REL,
                                             "rule": "practically_negligible = max(|median d|, |HL|) < floor; "
                                                     "significant_holm_and_practical = p_holm < 0.05 AND NOT negligible"}}
    traces = {"generated_utc": bench["generated_utc"], "noise_seed": NOISE_SEEDS[0], "regimes": {}}
    for reg in (1, 2):
        P = parts[reg]
        missing = [k for k in ALL_KEYS if k not in P]
        rb = {"name": REGIMES[reg]["name"], "T_safe_K": REGIMES[reg]["T_safe"], "T_limit_K": REGIMES[reg]["T_limit"],
              "episode_steps": REGIMES[reg]["n_steps"], "dt_s": REGIMES[reg]["dt"],
              "episode_duration_s": REGIMES[reg]["n_steps"] * REGIMES[reg]["dt"],
              "missing_controllers": missing, "controllers": {}}
        for k in ALL_KEYS:
            if k in P:
                rb["controllers"][k] = dict(summarize(P[k]), label=LABEL[k], runtime_s=P[k]["runtime_s"])
        if reg == 1 and rb["controllers"]:
            rb["escaped_water_exactly_zero_all_controllers"] = all(
                c["escaped_water_mg_exact_max"] == 0.0 for c in rb["controllers"].values())
        bench["regimes"][str(reg)] = rb
        pr = {}
        for ref in paired_out["references"]:
            if ref not in P:
                continue
            pr[ref] = {o: paired(P, ref, o) for o in KEYS if o != ref and o in P}
            # Holm-Bonferroni over the whole family of this (regime, reference): every comparison x every metric
            # (Wilcoxon, seed-averaged) + every McNemar majority test
            fam = [(o, m) for o in pr[ref] for m in PAIRED_METRICS] + [(o, "success_mcnemar_exact_majority") for o in pr[ref]]
            raw = [pr[ref][o][m]["wilcoxon_p_seed_averaged"] if m in PAIRED_METRICS else pr[ref][o][m]["p_value"]
                   for o, m in fam]
            for (o, m), pa in zip(fam, holm(raw)):
                e = pr[ref][o][m]
                e["p_holm"] = pa
                e["holm_family_size"] = len(fam)
                if m in PAIRED_METRICS:
                    e["significant_holm_and_practical"] = bool(pa < 0.05 and not e["practically_negligible"])
        paired_out["regimes"][str(reg)] = pr
        fams = {r: 0 for r in pr}
        pairs = set()
        for r in pr:
            for o in pr[r]:
                fams[r] += len(PAIRED_METRICS) + 1
                pairs.add(frozenset((r, o)))
        paired_out.setdefault("holm_family_summary", {"tests_per_comparison": len(PAIRED_METRICS) + 1, "regimes": {}})
        paired_out["holm_family_summary"]["regimes"][str(reg)] = {
            "family_sizes": fams, "tests_total": sum(fams.values()), "distinct_controller_pairs": len(pairs),
            "distinct_tests": len(pairs) * (len(PAIRED_METRICS) + 1),
            "note": "a pair of two reference controllers appears once in each of their families; distinct_tests counts it "
                    "once"}
        traces["regimes"][str(reg)] = {"scenario_index": TRACE_SCENARIO[reg],
                                       "controllers": {k: P[k]["trace"] for k in TRACE_CONTROLLERS if k in P and P[k]["trace"]}}
    for reg in (1, 2):
        rc = bench["regimes"][str(reg)]["controllers"]
        traces["regimes"][str(reg)]["estimator_summary"] = {
            k: {"N_hat_rmse_grounded_N": rc[k]["N_hat_rmse_grounded_N_pooled"],
                "N_obs_rmse_grounded_N": rc[k]["N_obs_rmse_grounded_N_pooled"],
                "true_contact_violation_steps": rc[k]["true_contact_violation_steps_total"],
                "true_contact_violation_episodes": rc[k]["true_contact_violation_episodes_total"],
                "N_hat_source": ("TRUE plant axle loads (oracle)" if k == "true_state_qpcbf" else
                                 "AxleLoadObserver (deployable)" + ("" if k in CONTACT_KEYS else ", logged only"))}
            for k in rc}
    obs_rmse = [rc["N_obs_rmse_grounded_N_pooled"] for r in ("1", "2") for rc in bench["regimes"][r]["controllers"].values()]
    bench["ground_contact_constraint"]["estimator"] = {
        "N_obs_rmse_grounded_N_max_over_controllers": float(max(obs_rmse)),
        "N_margin_over_rmse": float(N_MARGIN_N / max(obs_rmse)), "N_axle_min_over_rmse": float(N_AXLE_MIN_N / max(obs_rmse)),
        "sizing_rule": "N_margin = 35 N (20 % of W) kept; requirement N_margin >= RMSE / 0.3 (i.e. RMSE <= 0.3 N_margin) for every deployable controller",
        "sensor_suite": {
            "drum_torque": "Gaussian 2.0 N m + bias drift", "drum_encoder": "Gaussian 0.005 rad/s",
            "imu_pitch": "Gaussian 0.002 rad + bias random walk", "imu_rate": "Gaussian 0.01 rad/s",
            "blade_thermocouple": {"lag_s": 2.0, "sigma_T_K": 0.5, "seed": "sensor_noise_seed + "
                                   f"{NoisySensorModel.THERMO_SEED_OFFSET} (dedicated generator; Phase 4, A9)"},
            "visual_odometry_speed": {"sigma_v_m_s": V_ODO_NOISE_STD, "model": "v_odo = v_x + N(0, sigma_v^2)",
                                      "seed": "sensor_noise_seed (dedicated generator; other noise streams unchanged)"}},
        "observer_config": {"gyro_gain": ALO_GYRO_GAIN, "pitch_gain": ALO_PITCH_GAIN, "fast_gain": ALO_FAST,
                            "drag_deadband_m": ALO_DEADBAND, "speed_gain": ALO_SPEED_GAIN,
                            "travel": "odometry-integrated (random walk sigma_v dt sqrt(k))",
                            "rotating_drum_face": "torque-implied depth capped by geometric depth; geometric depth while drum 1 is at stall torque",
                            "standstill_static_hold": "odometry ~0 with wheels commanded: the non-rotating drum on the pitched-down side holds the wheel push (implicit Coulomb)",
                            "tuning": "gains and design variants selected on held-out scenario seeds 9001 / 9002; failure modes were also diagnosed on primary-draw Regime 2 episodes, so the primary draw is not fully blind to the observer structure"}}
    bench["rassor_reconciliation"] = rassor_reconciliation(bench)
    for name, obj in (("optionb_benchmark.json", bench), ("optionb_paired_stats.json", paired_out),
                      ("optionb_fig5_trace.json", traces)):
        with open(os.path.join(OUT_DIR, name), "w") as f:
            json.dump(obj, f, indent=1)
        print("wrote", os.path.join(OUT_DIR, name))


UNIT_DEFINITIONS = {
    "regolith_rate_g_s": "excavated_regolith_g / T_episode; excavated = regolith actually captured in the two drums "
                         "(credited only while the drum rotates faster than 0.5 rad/s, capped at 15 kg per drum)",
    "water_rate_g_s": "excavated_water_g / T_episode; excavated water = captured regolith x surface ice mass fraction",
    "throughput_g_s": "Phase 2 alias of water_rate_g_s (identical values; kept so the Phase 2 tables stay traceable)",
    "specific_energy_J_g": "TOTAL electrical energy over the episode (drums / 0.75 + wheels / 0.75 + boom / 0.70 + 45 W "
                           "avionics) / excavated_regolith_g",
    "specific_energy_drum_mech_J_g": "drum mechanical energy sum |tau omega| dt / excavated_regolith_g (pre-3A "
                                     "definition of specific_energy_J_g)",
}
PHASE3A_PHYSICS = {
    "fee_resultant": "F_x,j = +sigma_j sin(alpha+delta+psi_m) P_j, F_z,j = -cos(alpha+delta+psi_m) P_j, "
                     "psi_m = 0.5 arccos(1 - d/r); rotation sense: down-cutting mirror pair (terramechanics.py)",
    "drag_mode": "omega_cmd = 0 or stalled: zero active drive torque (stalled: motor at stall torque), drum dragged as a "
                 f"passive blade, regularised Coulomb: full resistance x clip(v_x / {rd.V_REG_DRAG:g} m/s, 0, 1), implicit",
    "retracted_boom": f"boom depth <= {rd.DEPTH_RETRACTED:g} m: both drums clear of the soil (face depth 0); the pitch / "
                      f"heave offset of the drum depth is faded out over the last {rd.DEPTH_CLEAR_RAMP * 1e3:g} mm",
    "regime2_travel_speed": "0.06 m/s: commanded stroke 1.80 m < 2.07 m drum separation (no trench re-entry at v_cmd)",
    "sigma_tau_rule": "torque-residual sigma decays to 2 N m once the boom is out of the soil; k_unc sigma <= 0.85 tau_safe",
    "excavation_credit": "per control step: mean cut depth x clip(mean omega_act r / mean v_x, 0, 1), credited only if "
                         "the step-mean omega_act > 0.5 rad/s (means over the 2 ms rover sub-steps)",
    "cutting_substep": "cut depths (boom depth interpolated over the step, pitch, heave, boom angle), planar-wedge "
                       "resultants and drum motor (droop / stall / passive drag) re-evaluated at every 2 ms rover "
                       "sub-step; commands held over the control step (R1 1/60 s, R2 50 ms); terrain updated once per "
                       "step; sensors, trace forces, heat and credit use step means; stalled = stalled in any sub-step",
    "heating": "q_j = [0.85 tau_j omega_j + 0.85 |F_x,j| v_x] / 0.08 m^2",
    "thermal_column": "advective cut-face column refreshed at v_x / L_foot (L_foot = 0.2286 m) with ambient (T0, w0)",
    "payload": "m_pay,j (<= 15 kg) in the vertical balance, pitching moment, pitch inertia and surge mass of Eq. (3)",
    "pitch_surge_coupling": "d'Alembert moment -sum m_i z_i a_x about the elastic centre (was missing)",
}
RASSOR_P_W, RASSOR_RATE_KG_H = 633.0, 112.5


def rassor_reconciliation(bench):
    ref = RASSOR_P_W / (RASSOR_RATE_KG_H * 1000.0 / 3600.0)          # J/g
    out = {"rassor_reference": {"P_elec_W": RASSOR_P_W, "regolith_rate_kg_h": RASSOR_RATE_KG_H,
                                "specific_energy_J_g": ref,
                                "nature": "mission-cycle average (dig + traverse + dump + return), from the 633 W / "
                                          "112.5 kg/h RASSOR 2.0 framing used throughout the paper"},
           "regimes": {}}
    for r, R in bench["regimes"].items():
        out["regimes"][r] = {}
        for k, c in R["controllers"].items():
            eb = c["energy_breakdown"]
            e = eb["specific_energy_J_g"]
            out["regimes"][r][k] = {
                "specific_energy_J_g": e, "ratio_to_rassor_cycle": e / ref if e == e else None,
                "implied_dig_duty_fraction_for_rassor_parity": e / ref if e == e else None,
                "regolith_rate_g_s": eb["regolith_rate_g_s"], "rate_ratio_to_rassor_cycle":
                    eb["regolith_rate_g_s"] / (RASSOR_RATE_KG_H / 3.6)}
    out["interpretation"] = ("the benchmark episodes are single dig passes (no traverse/dump); dig-phase electrical "
                             "specific energy below the RASSOR cycle average is consistent with RASSOR iff the dig "
                             "phase occupies the implied duty fraction of the cycle")
    return out


def merge_draw2():
    """optionb_benchmark_draw2.json: 9 controllers on 50 fresh scenarios per regime (scenario seeds 3026 / 3027,
    noise seed 7) and the ranking stability against the primary draw (same noise seed)."""
    parts = {1: {}, 2: {}}
    for p in glob.glob(os.path.join(PART_DIR_DRAW2, "r*_*.json")):
        d = json.load(open(p))
        parts[d["regime"]][d["controller"]] = d
    prim = {1: {}, 2: {}}
    for p in glob.glob(os.path.join(PART_DIR, "r*_*.json")):
        d = json.load(open(p))
        prim[d["regime"]][d["controller"]] = d
    metrics = {"success_rate_pct": ("success", +1), "regolith_rate_g_s": ("regolith_rate_g_s", +1),
               "water_rate_g_s": ("water_rate_g_s", +1), "liftoff_steps": ("liftoff_steps", -1),
               "stall_steps": ("stall_steps", -1), "escaped_water_mg": ("escaped_water_mg", -1),
               "T_s_max_K": ("T_s_max_K", -1), "specific_energy_J_g": ("specific_energy_J_g", -1)}

    def summ(part, seed):
        pe = part["seeds"][str(seed)]["per_episode"]
        out = {}
        for m, (f, _) in metrics.items():
            v = np.asarray(pe[f], float)
            out[m] = float(np.nanmean(v) * (100.0 if m == "success_rate_pct" else 1.0))
        out["liftoff_free_pct"] = float(np.mean(np.asarray(pe["liftoff_steps"]) == 0) * 100.0)
        out["stall_free_pct"] = float(np.mean(np.asarray(pe["stall_steps"]) == 0) * 100.0)
        out["melt_free_pct"] = float(np.mean(np.asarray(pe["melt"]) < 0.5) * 100.0)
        out["overtemp_free_pct"] = float(np.mean(np.asarray(pe["overtemp_steps"]) == 0) * 100.0)
        gs = float(np.sum(pe["grounded_steps"]))
        out["N_hat_rmse_grounded_N"] = float(np.sqrt(np.sum(pe["N_hat_sq_err_sum"]) / max(gs, 1.0)))
        out["true_contact_violation_steps"] = int(np.sum(pe["true_contact_violation_steps"]))
        return out

    res = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "4",
           "scenario_seeds": SCENARIO_SEEDS_DRAW2, "primary_scenario_seeds": SCENARIO_SEEDS, "noise_seed": NOISE_SEEDS[0],
           "n_scenarios": N_SCEN, "controllers": dict(CONTROLLERS), "regimes": {}}
    for reg in (1, 2):
        D, Pp = parts[reg], prim[reg]
        keys = [k for k in KEYS if k in D]
        s2 = {k: summ(D[k], NOISE_SEEDS[0]) for k in keys}
        s1 = {k: summ(Pp[k], NOISE_SEEDS[0]) for k in keys if k in Pp}
        stab = {}
        for m, (_, direction) in metrics.items():
            common = [k for k in keys if k in s1]
            a = [s1[k][m] for k in common]; b = [s2[k][m] for k in common]
            if len(common) > 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
                rho = scipy.stats.spearmanr(a, b); tau = scipy.stats.kendalltau(a, b)
                stab[m] = {"spearman_rho": float(rho.statistic if hasattr(rho, "statistic") else rho.correlation),
                           "kendall_tau": float(tau.statistic if hasattr(tau, "statistic") else tau.correlation),
                           "ranking_primary": sorted(common, key=lambda k: -direction * s1[k][m]),
                           "ranking_draw2": sorted(common, key=lambda k: -direction * s2[k][m])}
            else:
                stab[m] = {"spearman_rho": None, "kendall_tau": None, "undefined_reason": "constant ranking (all tied)"}
        res["regimes"][str(reg)] = {"name": REGIMES[reg]["name"], "missing_controllers": [k for k in KEYS if k not in D],
                                    "controllers": s2, "primary_draw_noise_seed_7": s1, "ranking_stability": stab}
    path = os.path.join(OUT_DIR, "optionb_benchmark_draw2.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", path)


def assemble(draw: int = 1, depth_ref: str = "nominal"):
    """Combine the seed chunks of run_part(chunk_seeds=...) into one part file per (regime, controller) once every
    noise seed of the configuration is present (same content and layout as an unchunked run_part)."""
    part_dir = part_dir_of(draw, depth_ref)
    seeds = NOISE_SEEDS if draw == 1 else [NOISE_SEEDS[0]]
    chunks = {}
    for p in glob.glob(os.path.join(part_dir, "seeds", "r*_*_s*.json")):
        with open(p) as f:
            c = json.load(f)
        chunks.setdefault((c["regime"], c["controller"]), {})[c["seed"]] = c
    done, waiting = [], []
    for (reg, key), cs in sorted(chunks.items()):
        if any(s not in cs for s in seeds):
            waiting.append(f"r{reg}_{key} (have seeds {sorted(cs)})")
            continue
        c0 = cs[seeds[0]]
        part = {"regime": reg, "controller": key, "seeds": {}, "trace": c0["trace"], "draw": c0["draw"],
                "scenario_seed": c0["scenario_seed"], "option_b_phase": c0["option_b_phase"], "depth_ref": c0["depth_ref"],
                "chunked_by_seed": True}
        for s in seeds:
            part["seeds"][str(s)] = {"per_episode": cs[s]["per_episode"], "compute": cs[s]["compute"]}
        part["single_robot_timing"] = c0["single_robot_timing"]
        part["runtime_s"] = float(sum(cs[s]["runtime_s"] for s in seeds))
        with open(os.path.join(part_dir, f"r{reg}_{key}.json"), "w") as f:
            json.dump(part, f)
        done.append(f"r{reg}_{key}")
    print(f"assembled {len(done)} part files in {part_dir}: {', '.join(done)}")
    if waiting:
        print("incomplete (not assembled): " + "; ".join(waiting))




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=int, choices=(1, 2))
    ap.add_argument("--controllers", nargs="*", default=ALL_KEYS)
    ap.add_argument("--n", type=int, default=N_SCEN)
    ap.add_argument("--draw", type=int, choices=(1, 2), default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--merge-draw2", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="run only these noise seeds, one chunk file each")
    ap.add_argument("--depth-ref", choices=DEPTH_REFS, default="nominal")
    ap.add_argument("--assemble", action="store_true", help="combine seed chunks into part files")
    a = ap.parse_args()
    if a.merge:
        merge()
    elif a.merge_draw2:
        merge_draw2()
    elif a.assemble:
        assemble(a.draw, a.depth_ref)
    else:
        run_part(a.regime, a.controllers, n=a.n, draw=a.draw, depth_ref=a.depth_ref, chunk_seeds=a.seeds)


if __name__ == "__main__":
    main()
