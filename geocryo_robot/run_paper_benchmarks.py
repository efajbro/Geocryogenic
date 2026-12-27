"""
GeoCryo-Dig Gate 5 Standalone Deterministic Benchmark Runner
============================================================
Reproducibility artifact. One command regenerates every result file used by
the manuscript (benchmarks/results/*.json, *.tex):

  calibration_report.json, longfox_crosscheck.json      (Gate 3, validate_empirical.py)
  identifiability_fim.json                              (Gate 4, identifiability_analysis.py)
  gate5_baseline_comparison.json, table_controller_comparison.tex   (Regime 1)
  regime2_thermal_stress.json,   table_regime2_comparison.tex       (Regime 2)
  fig5_trace.json                                       (closed-loop trace for Fig. 5)

Controllers (names below are the exact implementations). All controllers command a depth
target through the same rate-limited boom servo (d_dot in [-0.10, 0.05] m/s) except the
filtered / optimised ones (3b, 3c, 3d, 5, 5a, 5b, 5c, 7), which command the depth rate directly:
  1. Fixed conservative schedule        constant omega = 8 rad/s, depth = min(0.35 d, 15 mm)
  2. Classical PID                      torque/thermal PID on noisy torque + lagged thermocouple
  3. Recurrent PPO + heuristic shield   recurrent PPO nominal; omega x0.15 if thermocouple > heuristic_T
  4. Non-recurrent PPO                  Markovian MLP PPO, no shield
  5. RPPO + MHE + QP-CBF                recurrent PPO nominal u_nom = [d_dot, omega]; exact 2-control
                                        active-set QP-CBF with a torque (stall) barrier on the online
                                        observer estimates (c_hat, sigma_tau) augmented by the raw torque
                                        sensor (h_tau = tau_safe - max(tau_pred + k sigma, tau_m))
                                        and a thermal barrier on the ThermocoupleMHE estimate T_hat
  5c. CBF-RPPO + MHE + QP-CBF (ours)    as 5, nominal from the cbf_rppo policy trained with the QP-CBF in the loop
  6. Full-state rule                    non-optimal hand-written rule with access to true T and true
     (rule-based reference, not a bound) (cobble-inclusive) cohesion; depth capped at tau_safe with the true cohesion
  7. Receding-Horizon MPC (N_p=5)       recurrent PPO nominal (d_nom, omega_nom) tracked by a 10-variable SLSQP MPC
                                        with torque and conduction-free thermal prediction constraints on the
                                        same estimates as 5 (brain/safety_shield.RecedingHorizonMPC)

Evaluation-only ablations (no retraining; stored under "ablations" in the regime JSONs):
  3b. RPPO + depth/speed heuristic      C3 policy and thermal rule; plus boom emergency retract
                                        (d_dot = d_dot_min) whenever measured torque >= tau_safe
  3c. RPPO + depth/speed heuristic    identical to 3b, but the thermal speed-cut rule reads the ThermocoupleMHE
      + ThermocoupleMHE                 de-lagged estimate T_hat instead of the raw lagged thermocouple
  3d. RPPO + continuous MHE-P           C3 policy; omega scaled by clip((T_safe - T_hat)/15 K, 0, 1), d_dot blended
                                        towards d_dot_min by clip((tau_safe - tau_m)/20 N m, 0, 1) (no switching)
  5a. Fixed nominal + QP-CBF            no RL: constant nominal (d_target, 14 rad/s) through the boom servo,
                                        filtered by the same observer + MHE + QP-CBF as C5 (deterministic)
  5b. RPPO + true-state QP-CBF          C5 with the QP-CBF fed the true surface temperature and true
                                        instantaneous (cobble-inclusive) cohesion, sigma_tau = 0

Learned controllers (3, 3b, 3c, 3d, 4, 5, 5b, 5c, 7) are evaluated deterministically (policy mean) with
each of the checkpoints seed 42, 43, 44 on all scenarios; pooled metrics cover
3 x n_scenarios episodes and per-seed metrics are stored as well.
Policy checkpoints (brain/train_ppo.py, >= 500k env steps each, both regimes, coupled rover dynamics):
  C3, 3b, 3c, 3d, 5, 5b, 7   recurrent_ppo_seed{42,43,44}.pt  (GRU, truncated BPTT, trained without a filter)
  C4                         mlp_ppo_seed{42,43,44}.pt        (Markovian MLP)
  C5c                        cbf_rppo_seed{42,43,44}.pt       (GRU trained with observer + MHE + QP-CBF in the loop;
                                                              trained with the model-based barrier, evaluated behind the
                                                              barrier with the instantaneous torque term)
Controller compute: wall-clock ms per control step of the controller block (policy + filter / solver).
Observation, action map and boom servo are the shared objects of env/excavation_interface.py, identical
to training (OBS_SCHEMA; omega_nom = 14 + 10 a1, d_nom = d_tgt (0.6 + 0.4 a2)).

Regimes (see REGIMES):
  Regime 1  T_0 ~ U(77.2, 115) K, c_dry ~ U(1.2, 2.4) kPa scaled by the Liu BTS ratio,
            w_i ~ U(3, 18)%, d ~ U(35, 55) mm, cobble 2.5-3.5x            (seed 2026)
            60 Hz, 300 steps (5 s), 0.30 m/s travel, T_limit 165 K, T_safe 155 K
  Regime 2  T_0 ~ U(175, 205) K, initial effective cohesion c_0 ~ U(5, 18) kPa,
            w_i ~ U(3, 18)%, d ~ U(35, 55) mm, cobble 2.5-3.5x            (seed 2027)
            20 Hz, 600 steps (30 s sustained cut), 0.10 m/s travel, T_limit 220 K, T_safe 210 K

Plant: the cutting force uses the boom (face) depth on every step; the drum removes
terrain only while its tip speed omega_actual * R exceeds the travel speed (fraction
min(1, omega R / v)); a stalled drum removes nothing.

Per-episode metrics:
  E_mech    = sum over both drums of tau * omega_actual * dt                 (J)
  M_exc     = sum over both drums of rho * d_removed * W_foot * dx_cell
              (mass removed from TerrainInventory)                          (g)
  e_spec    = E_mech / M_exc                                                (J/g regolith)
  M_water   = sum of rho * d_removed * W_foot * dx_cell * w_i(surface)       (g)
  M_escape  = Hertz-Knudsen vapor escaped from the thermal column x 0.08 m^2   (g)
  f_loss    = M_escape / (M_water + M_escape)   (undefined if M_water = 0)
  throughput= M_water / episode duration                                    (g/s)
  stalls    = number of steps with tau >= 150 N m
  success   = (stalls == 0) & (no step with T_surface > T_limit) & (f_loss < 15%)
  p_fail_upper_95 = exact one-sided Clopper-Pearson upper bound on failure probability
  P_vapor_max     = max pore vapor pressure in the column over the episode (Pa)
  cbf_torque / cbf_thermal / cbf_total interventions, cbf_infeasible_steps (C5)
"""
import os
import sys
import math
import json
import time
import argparse
import numpy as np
import scipy.stats
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    MOTOR_STALL_TORQUE,
    DRUM_RADIUS,
    DRUM_WIDTH,
    LUNAR_G,
)
from geocryo_robot.physics.regolith_callback import (
    TerrainInventory,
)
from geocryo_robot.physics.rover_dynamics import RoverDynamics, PowerBudgetLogger
from geocryo_robot.thermo.cryo_thermodynamics import (
    ThermalColumn, compute_saturation_pressure, R_GAS, M_H2O, CP_REGOLITH, CP_ICE,
)
from geocryo_robot.benchmarks.validate_empirical import (
    CryogenicStrengthModel, run_gate3_validation, run_longfox_crosscheck,
)
from geocryo_robot.benchmarks.identifiability_analysis import run_identifiability_analysis
from geocryo_robot.brain.safety_shield import (
    TorqueResistanceObserver, TorqueThermalQPCBF, TorqueThermalCBFParams,
    ContinuousMHEPController, ContinuousMHEPParams, RecedingHorizonMPC, RecedingHorizonMPCParams,
)
from geocryo_robot.brain.latent_identifier import NoisySensorModel, ThermocoupleMHE
from geocryo_robot.brain.ppo_models import RecurrentActorCritic, NonRecurrentActorCritic, load_policy_checkpoint
# Shared train/eval interface: the plant, observation builder, action map and boom servo used here
# are the exact objects the PPO trainer uses (env/excavation_interface.py).
from geocryo_robot.env import excavation_interface as xi
from geocryo_robot.env.excavation_interface import (
    ExcavationPlant, scenario_tensors, build_observation, map_policy_action, boom_servo_rate, apply_boom_servo,
    policy_nominal, OBS_SCHEMA, OBS_DIM,
    CONTACT_AREA, FRICTION_HEAT_FRACTION, D_DOT_MIN, D_DOT_MAX, BOOM_TAU, D_MAX, OMEGA_MAX,
    TAU_SAFE, K_UNC, GAMMA_TAU, GAMMA_T, RHO_NOMINAL, W_I_NOMINAL, REGIMES,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks/results")
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain/checkpoints")

F_LOSS_MAX = 0.15            # success-criterion volatile-loss limit
P_PORE_THRESHOLD = 13.685    # Pa, Metzger et al. (2020) Eq. 35 pore-gas threshold

# Regime definitions (REGIMES, imported from the shared interface). T_safe = T_limit - 10 K in both regimes.
# Regime-1 baseline thresholds (heuristic 115 K, PID 130 K, oracle 150 K) are those of the original benchmark;
# in Regime 2 every thermal threshold is set to T_safe so all controllers aim at the same limit.
N_STEPS = REGIMES[1]["n_steps"]
DT = REGIMES[1]["dt"]
POLICY_SEEDS = [42, 43, 44]
EVAL_NOISE_SEED = 7          # common random numbers (sensor noise) across controllers

CONTROLLERS = [
    ("fixed_conservative", "1. Fixed conservative schedule", False),
    ("pid_feedback", "2. Classical PID", False),
    ("rppo_heuristic_shield", "3. Recurrent PPO + heuristic shield", True),
    ("ppo_non_recurrent", "4. Non-recurrent PPO (no shield)", True),
    ("rppo_mhe_qpcbf", "5. RPPO + MHE + QP-CBF", True),
    ("cbf_rppo_mhe_qpcbf", "5c. CBF-RPPO + MHE + QP-CBF (ours, in-loop trained)", True),
    ("oracle_rule", "6. Full-state rule", False),
    ("receding_horizon_mpc", "7. Receding-Horizon MPC (N_p=5)", True),
]

# Evaluation-only ablations (reported separately from the main comparison)
ABLATIONS = [
    ("rppo_depth_speed_heuristic", "3b. RPPO + depth/speed heuristic", True),
    ("rppo_depth_speed_heuristic_mhe", "3c. RPPO + depth/speed heuristic + MHE", True),
    ("rppo_continuous_mhe_p", "3d. RPPO + continuous MHE-P", True),
    ("fixed_nominal_qpcbf", "5a. Fixed nominal + QP-CBF", False),
    ("rppo_truestate_qpcbf", "5b. RPPO + true-state QP-CBF", True),
]
FIXED_NOMINAL_OMEGA = 14.0   # rad/s, ablation 5a nominal drum speed (policy mid-point)

# Which checkpoint family provides the nominal command of each learned controller:
#   recurrent_ppo (trained without a filter): 3, 3b, 3c, 3d, 5, 5b, 7;  mlp_ppo: 4;
#   cbf_rppo (trained with observer + MHE + QP-CBF in the loop, Cheng et al. [13]): 5c.
# evaluate_batch reads the filtered controllers' nominal policy from its cbf_policy argument; run_regime fills it
# with the family below.
POLICY_FAMILY = {
    "rppo_heuristic_shield": "recurrent_ppo", "rppo_depth_speed_heuristic": "recurrent_ppo",
    "rppo_depth_speed_heuristic_mhe": "recurrent_ppo", "rppo_continuous_mhe_p": "recurrent_ppo",
    "rppo_mhe_qpcbf": "recurrent_ppo", "rppo_truestate_qpcbf": "recurrent_ppo", "receding_horizon_mpc": "recurrent_ppo",
    "ppo_non_recurrent": "mlp_ppo", "cbf_rppo_mhe_qpcbf": "cbf_rppo",
}
QPCBF_KEYS = ("rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf", "fixed_nominal_qpcbf", "rppo_truestate_qpcbf")

# Controller 3d design constants (fixed before the benchmark): T band 15 K below T_safe; torque band 20 N m below
# tau_safe (= 10 x the 2 N m torque-sensor noise sigma, so sensor noise alone cannot drive the retraction).
MHEP_T_BAND_K = 15.0
MHEP_TAU_BAND_NM = 20.0
# Controller 7 design constants (fixed before the benchmark): horizon 5 steps, stage weights = the QP-CBF's actuator
# normalisation (1/0.05^2, 1/24^2), rate-smoothness weight 0.1, same tau_safe / k_unc / T_safe / kappa_T as the QP-CBF.
MPC_HORIZON = 5
MPC_RATE_WEIGHT = 0.1

# Trench-geometry export window (TerrainInventory grid coordinates, m)
TRENCH_X_RANGE = (-0.10, 1.60)
TRENCH_Y_RANGE = (-0.30, 0.30)


# ---------------------------------------------------------------------------
#  Scenario generators
# ---------------------------------------------------------------------------

def generate_stressing_psr_scenarios(n_scenarios: int = 50, seed: int = 2026):
    """Regime 1 (unchanged sampling order and ranges from the original benchmark)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    scenarios = []
    for i in range(n_scenarios):
        scenarios.append({
            "id": i,
            "cohesion_dry": float(np.random.uniform(1200.0, 2400.0)),
            "ice_content": float(np.random.uniform(0.03, 0.18)),
            "ambient_temp": float(np.random.uniform(77.2, 115.0)),
            "cut_depth_target": float(np.random.uniform(0.035, 0.055)),
            "phi_deg": float(np.random.uniform(35.0, 42.0)),
            "bulk_density": float(np.random.uniform(1500.0, 1800.0)),
            "cobble_x": float(np.random.uniform(0.35, 1.10)),
            "cobble_intensity": float(np.random.uniform(2.5, 3.5)),
        })
    _add_cobble_offsets(scenarios, seed)
    return scenarios


COBBLE_DX_RANGE = (0.02, 0.05)       # m, drum-1 -> drum-2 cobble encounter offset


def _add_cobble_offsets(scenarios: list, seed: int):
    """Asymmetric cobble encounter: drum 1 meets the cobble Delta-x before drum 2.
    Drawn from an independent stream so the original scenario parameters are unchanged."""
    rng = np.random.RandomState(seed + 7919)
    for s in scenarios:
        s["cobble_dx"] = float(rng.uniform(*COBBLE_DX_RANGE))


def generate_regime2_scenarios(n_scenarios: int = 50, seed: int = 2027):
    """Regime 2: 175-205 K warm crater rim / solar-heated trench, 30 s sustained cut."""
    rng = np.random.RandomState(seed)
    scenarios = []
    for i in range(n_scenarios):
        scenarios.append({
            "id": i,
            "cohesion_initial": float(rng.uniform(5000.0, 18000.0)),
            "ice_content": float(rng.uniform(0.03, 0.18)),
            "ambient_temp": float(rng.uniform(175.0, 205.0)),
            "cut_depth_target": float(rng.uniform(0.035, 0.055)),
            "phi_deg": float(rng.uniform(35.0, 42.0)),
            "bulk_density": float(rng.uniform(1500.0, 1800.0)),
            "cobble_x": float(rng.uniform(0.35, 1.10)),
            "cobble_intensity": float(rng.uniform(2.5, 3.5)),
        })
    _add_cobble_offsets(scenarios, seed)
    return scenarios


# ---------------------------------------------------------------------------
#  Closed-loop episode evaluation (batched)
# ---------------------------------------------------------------------------

def _boom_servo(d_tgt, d):
    """Depth target -> depth-rate command of the rate-limited boom (all controllers; shared interface)."""
    return boom_servo_rate(d, d_tgt)


def controller_model_constants():
    """Model knowledge available to the QP-CBF (see env.excavation_interface.controller_model_constants)."""
    return xi.controller_model_constants(DEVICE)


def evaluate_batch(
    scenarios_batch: list,
    controller_type: str,
    strength_model: CryogenicStrengthModel,
    bts_ref: torch.Tensor,
    regime: dict,
    recurrent_policy: RecurrentActorCritic = None,
    non_recurrent_policy: NonRecurrentActorCritic = None,
    trace_env: int = None,
    enable_rover_dynamics: bool = True,
    cbf_policy: RecurrentActorCritic = None,
    step_hook=None,
):
    """Evaluate a batch of scenarios in parallel. Returns per-episode metric arrays.

    enable_rover_dynamics=True (default): coupled chassis pitch / wheel slip / power model
    (physics/rover_dynamics.py). The rover advance speed is the longitudinal state v_x of the
    rover mass (traction, rolling resistance and the unscaled drum reaction), the real IMU pitch and
    pitch rate (plus sensor noise) fill the policy observation slots, pitch and heave change the
    actual drum cut depth, each drum sees its own (asymmetric, cobble_dx-offset) cobble, and the
    electrical power budget is logged. False reproduces the original prescribed-kinematics plant.

    The plant, the observation, the policy action map and the boom servo are the shared
    objects of env/excavation_interface.py (exactly what the PPO trainer uses). recurrent_policy drives
    C3/3b/3c, non_recurrent_policy C4, and cbf_policy (the CBF-in-the-loop recurrent PPO) drives C5/5b
    (falls back to recurrent_policy if not given). step_hook(step, dict) optionally receives the per-step
    observation, nominal commands and applied boom rate (used by the train/eval parity gate).
    """
    torch.manual_seed(EVAL_NOISE_SEED)
    scen = scenario_tensors(scenarios_batch, strength_model, bts_ref, DEVICE, enable_rover_dynamics)
    plant = ExcavationPlant(scen, regime, strength_model, bts_ref, DEVICE,
                            enable_rover_dynamics=enable_rover_dynamics, thermal_column_cls=ThermalColumn)
    cbf_policy = cbf_policy if cbf_policy is not None else recurrent_policy
    dt, n_steps = plant.dt, plant.n_steps
    v_travel = plant.v_travel
    B = plant.B
    mc = plant.mc
    rover = plant.rover
    d_target = plant.d_target

    interventions = torch.zeros(B, device=DEVICE)
    torque_int = torch.zeros(B, device=DEVICE)
    thermal_int = torch.zeros(B, device=DEVICE)
    infeasible_steps = torch.zeros(B, device=DEVICE)
    solver_fail_steps = torch.zeros(B, device=DEVICE)
    pid_integral = torch.zeros(B, device=DEVICE)
    hx = None
    mhep = ContinuousMHEPController(ContinuousMHEPParams(
        T_safe=regime["T_safe"], T_band=MHEP_T_BAND_K, tau_safe=TAU_SAFE, tau_band=MHEP_TAU_BAND_NM,
        d_dot_min=D_DOT_MIN, d_dot_max=D_DOT_MAX, omega_max=OMEGA_MAX))
    mpc = None
    if controller_type == "receding_horizon_mpc":
        mpc = RecedingHorizonMPC(B, RecedingHorizonMPCParams(
            N_p=MPC_HORIZON, tau_safe=TAU_SAFE, k_unc=K_UNC, T_safe=regime["T_safe"], kappa_T=mc["kappa_T"],
            d_dot_min=D_DOT_MIN, d_dot_max=D_DOT_MAX, omega_max=OMEGA_MAX, d_max=D_MAX, boom_tau=BOOM_TAU,
            w_rate=MPC_RATE_WEIGHT), dt, mc["k_c"], mc["k_g"], mc["rho_nominal"])
    ctrl_ms = []                 # controller wall-clock time per control step (whole batch), ms
    _sync = (lambda: torch.cuda.synchronize()) if str(DEVICE).startswith("cuda") else (lambda: None)
    trace = {k: [] for k in ["t_s", "x_m", "T_true_K", "T_thermocouple_K", "T_mhe_K", "torque_Nm",
                             "depth_m", "depth_target_m", "omega_cmd", "omega_actual", "c_true_Pa", "c_hat_Pa",
                             "sigma_tau_Nm", "torque_active", "thermal_active", "infeasible", "shield_active",
                             "cobble_hit", "M_escape_cum_mg", "stalled"]} if trace_env is not None else None
    ROVER_TRACE_KEYS = ["pitch_deg", "pitch_rate_deg_s", "imu_pitch_meas_deg", "slip", "v_act_m_s", "N_front_N",
                        "N_rear_N", "tip_margin", "P_elec_W", "P_drum_mech_W", "P_boom_mech_W", "P_mob_mech_W",
                        "beta_rad", "depth_cut_m", "P_drum1_N", "P_drum2_N", "Fx_drum1_N", "Fz_drum1_N",
                        "Fx_drum2_N", "Fz_drum2_N", "F_x_net_inertial_N", "F_x_net_drum_frame_N", "M_y_Nm",
                        "tau_drum1_Nm", "tau_drum2_Nm", "omega_drum1", "omega_drum2", "cobble_hit_drum2",
                        "wheel_horizontal_reaction_N", "tau_boom_Nm", "slip_signed", "skid", "wheel_liftoff",
                        "min_axle_load_N", "N_front_demand_N", "N_rear_demand_N", "a_x_abs_max_m_s2"]
    if trace is not None and rover is not None:
        trace.update({k: [] for k in ROVER_TRACE_KEYS})
        trace["rover_static_reference"] = {k: float(v) for k, v in rover.ref.items()}
        trace["v_cmd_m_s"] = v_travel

    for step in range(n_steps):
        s = plant.sense()
        meas, T_tc, T_hat = s["meas"], s["T_tc"], s["T_hat"]
        c_hat, sigma_tau, obs = s["c_hat"], s["sigma_tau"], s["obs"]
        T_surf, c_dyn, depth = s["T_surf"], s["c_dyn"], s["depth"]

        shield_flag = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        d_tgt_now = d_target
        d_dot = None
        nom_omega = nom_depth = None
        _sync()
        t_ctrl0 = time.perf_counter()

        if controller_type == "fixed_conservative":
            omega = torch.full((B,), 8.0, device=DEVICE)
            d_tgt_now = torch.clamp(d_target * 0.35, max=0.015)

        elif controller_type == "pid_feedback":
            torque_err = 100.0 - meas["torque"][:, 0]
            t_err = regime["pid_T_set"] - T_tc
            pid_integral += torque_err * dt
            p_out = 0.08 * torque_err + 0.01 * pid_integral + 0.05 * t_err
            omega = torch.clamp(16.0 + p_out, min=4.0, max=24.0)
            d_tgt_now = d_target

        elif controller_type == "rppo_heuristic_shield":
            omega, d_tgt_now, hx, _ = policy_nominal(recurrent_policy, obs, hx, d_target)
            nom_omega, nom_depth = omega, d_tgt_now
            shield_flag = T_tc > regime["heuristic_T"]
            omega = torch.where(shield_flag, omega * 0.15, omega)

        elif controller_type == "ppo_non_recurrent":
            omega, d_tgt_now, _, _ = policy_nominal(non_recurrent_policy, obs, None, d_target)
            nom_omega, nom_depth = omega, d_tgt_now

        elif controller_type in ("rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf"):
            # C5 (recurrent_ppo nominal) and C5c (cbf_rppo nominal): run_regime passes the family in cbf_policy
            nom_omega, d_tgt_now, hx, _ = policy_nominal(cbf_policy, obs, hx, d_target)
            nom_depth = d_tgt_now
            u_nom = torch.stack([_boom_servo(d_tgt_now, depth), nom_omega], dim=1)
            u, info = plant.qp_filter(u_nom)                    # estimates only
            d_dot, omega = u[:, 0], u[:, 1]
            torque_int += info["torque_active"].float()
            thermal_int += info["thermal_active"].float()
            infeasible_steps += info["infeasible"].float()
            shield_flag = info["intervened"]

        elif controller_type in ("rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe"):
            # Ablation 3b: C3 plus a sensor-only torque threshold acting on the boom (no QP, no margin)
            # Ablation 3c: identical, but the thermal rule reads the ThermocoupleMHE estimate T_hat
            omega, d_tgt_now, hx, _ = policy_nominal(recurrent_policy, obs, hx, d_target)
            nom_omega, nom_depth = omega, d_tgt_now
            T_rule = T_hat if controller_type == "rppo_depth_speed_heuristic_mhe" else T_tc
            thermal_flag = T_rule > regime["heuristic_T"]
            torque_flag = meas["torque"][:, 0] >= TAU_SAFE
            omega = torch.where(thermal_flag, omega * 0.15, omega)
            d_dot = torch.where(torque_flag, torch.full_like(depth, D_DOT_MIN), _boom_servo(d_tgt_now, depth))
            torque_int += torque_flag.float()
            thermal_int += thermal_flag.float()
            shield_flag = thermal_flag | torque_flag

        elif controller_type == "rppo_continuous_mhe_p":
            # Ablation 3d: same policy, T_hat and raw torque sensor as 3c, continuous proportional maps (no switch)
            nom_omega, d_tgt_now, hx, _ = policy_nominal(recurrent_policy, obs, hx, d_target)
            nom_depth = d_tgt_now
            omega, d_dot, cinfo = mhep.command(nom_omega, _boom_servo(d_tgt_now, depth), T_hat, meas["torque"][:, 0])
            torque_int += cinfo["torque_active"].float()
            thermal_int += cinfo["thermal_active"].float()
            shield_flag = cinfo["torque_active"] | cinfo["thermal_active"]

        elif controller_type == "receding_horizon_mpc":
            # Controller 7: recurrent_ppo nominal (d_nom, omega_nom) tracked by the N_p = 5 receding-horizon MPC on
            # the same estimates as C5 (c_hat, sigma_tau, T_hat, boom depth)
            nom_omega, d_tgt_now, hx, _ = policy_nominal(recurrent_policy, obs, hx, d_target)
            nom_depth = d_tgt_now
            d_dot, omega, minfo = mpc.step(depth, c_hat, sigma_tau, T_hat, d_tgt_now, nom_omega)
            torque_int += minfo["torque_active"].float()
            thermal_int += minfo["thermal_active"].float()
            infeasible_steps += minfo["infeasible"].float()
            solver_fail_steps += minfo["solver_failure"].float()
            shield_flag = minfo["intervened"]

        elif controller_type in ("fixed_nominal_qpcbf", "rppo_truestate_qpcbf"):
            if controller_type == "fixed_nominal_qpcbf":
                # Ablation 5a: no RL, constant nominal command, same estimators and filter as C5
                d_tgt_now = d_target
                nom_omega = torch.full((B,), FIXED_NOMINAL_OMEGA, device=DEVICE)
                c_in, s_in, T_in = c_hat, sigma_tau, T_hat
            else:
                # Ablation 5b: C5 policy, filter fed true state (no estimator lag or error)
                nom_omega, d_tgt_now, hx, _ = policy_nominal(cbf_policy, obs, hx, d_target)
                c_in, s_in, T_in = c_dyn, torch.zeros_like(sigma_tau), T_surf
            nom_depth = d_tgt_now
            u_nom = torch.stack([_boom_servo(d_tgt_now, depth), nom_omega], dim=1)
            u, info = plant.qp_filter(u_nom, c_in, s_in, T_in)
            d_dot, omega = u[:, 0], u[:, 1]
            torque_int += info["torque_active"].float()
            thermal_int += info["thermal_active"].float()
            infeasible_steps += info["infeasible"].float()
            shield_flag = info["intervened"]

        elif controller_type == "oracle_rule":
            # privileged: true surface temperature and true (cobble-inclusive) cohesion
            thermal_margin = torch.clamp(regime["oracle_T_ref"] - T_surf, min=0.0)
            strength_factor = torch.clamp(2500.0 / (c_dyn + 1e-4), min=0.5, max=1.2)
            omega = torch.clamp(8.0 + 0.35 * thermal_margin * strength_factor, min=6.0, max=24.0)
            d_cap = TAU_SAFE / (mc["k_c"] * c_dyn + 1e-6)
            d_tgt_now = torch.minimum(d_target * 0.95, d_cap)

        else:
            raise ValueError(controller_type)

        if d_dot is None:
            d_dot = _boom_servo(d_tgt_now, depth)
        _sync()
        ctrl_ms.append((time.perf_counter() - t_ctrl0) * 1e3)
        interventions += shield_flag.float()
        if step_hook is not None:
            step_hook(step, {"obs": obs, "omega_nom": nom_omega, "d_nom": nom_depth, "d_dot": d_dot,
                             "omega": omega, "depth": depth})

        # ---------------- physics (shared plant) ----------------
        o = plant.actuate(omega, d_dot)
        ro, d_cut, stall_mask, actual_omega = o["ro"], o["d_cut"], o["stall_mask"], o["actual_omega"]
        depth = plant.depth

        if trace is not None:
            e = trace_env
            x_vec = s["x_vec"]
            last_torque_d, last_omega_d = plant.last_torque_d, plant.last_omega_d
            if rover is not None:
                fb = ro["F_body"][e]
                for k, v in (("pitch_deg", math.degrees(float(ro["theta"][e]))),
                             ("pitch_rate_deg_s", math.degrees(float(ro["theta_dot"][e]))),
                             ("imu_pitch_meas_deg", math.degrees(float(meas["pitch"][e]))),
                             ("slip", float(ro["slip"][e])), ("v_act_m_s", float(ro["v_act"][e])),
                             ("slip_signed", float(ro["slip_signed"][e])), ("skid", float(ro["skid"][e])),
                             ("wheel_liftoff", bool(ro["wheel_liftoff"][e])),
                             ("min_axle_load_N", float(ro["min_axle_load_N"][e])),
                             ("N_front_demand_N", float(ro["N_front_demand"][e])),
                             ("N_rear_demand_N", float(ro["N_rear_demand"][e])),
                             ("a_x_abs_max_m_s2", float(ro["a_x_abs_max"][e])),
                             ("N_front_N", float(ro["N_front"][e])), ("N_rear_N", float(ro["N_rear"][e])),
                             ("tip_margin", float(ro["tip_margin"][e])), ("P_elec_W", float(ro["P_elec"][e])),
                             ("P_drum_mech_W", float(ro["P_drum_mech"][e])), ("P_boom_mech_W", float(ro["P_boom_mech"][e])),
                             ("P_mob_mech_W", float(ro["P_mob_mech"][e])), ("beta_rad", float(ro["beta"][e])),
                             ("depth_cut_m", float(d_cut[e])),
                             ("P_drum1_N", float(last_torque_d[e, 0]) / DRUM_RADIUS),
                             ("P_drum2_N", float(last_torque_d[e, 1]) / DRUM_RADIUS),
                             ("Fx_drum1_N", float(fb[0, 0])), ("Fz_drum1_N", float(fb[0, 2])),
                             ("Fx_drum2_N", float(fb[1, 0])), ("Fz_drum2_N", float(fb[1, 2])),
                             ("F_x_net_inertial_N", float(ro["F_net"][e, 0])),
                             ("F_x_net_drum_frame_N", float(ro["F_x_net_drum_frame"][e])),
                             ("M_y_Nm", float(ro["M_y"][e])),
                             ("tau_drum1_Nm", float(last_torque_d[e, 0])), ("tau_drum2_Nm", float(last_torque_d[e, 1])),
                             ("omega_drum1", float(last_omega_d[e, 0])), ("omega_drum2", float(last_omega_d[e, 1])),
                             ("cobble_hit_drum2", int(s["cobble_hit2"][e])),
                             ("wheel_horizontal_reaction_N", float(ro["wheel_horizontal_reaction"][e])),
                             ("tau_boom_Nm", float(ro["tau_boom"][e]))):
                    trace[k].append(v)
            trace["t_s"].append(step * dt)
            trace["x_m"].append(float(x_vec[e]))
            trace["T_true_K"].append(float(T_surf[e]))
            trace["T_thermocouple_K"].append(float(T_tc[e]))
            trace["T_mhe_K"].append(float(T_hat[e]))
            trace["torque_Nm"].append(float(plant.last_torque[e]))
            trace["depth_m"].append(float(depth[e]))
            trace["depth_target_m"].append(float(d_tgt_now[e]))
            trace["omega_cmd"].append(float(omega[e]))
            trace["omega_actual"].append(float(actual_omega[e]))
            trace["c_true_Pa"].append(float(c_dyn[e]))
            trace["c_hat_Pa"].append(float(c_hat[e]))
            trace["sigma_tau_Nm"].append(float(sigma_tau[e]))
            if controller_type in QPCBF_KEYS:
                trace["torque_active"].append(int(info["torque_active"][e]))
                trace["thermal_active"].append(int(info["thermal_active"][e]))
                trace["infeasible"].append(int(info["infeasible"][e]))
            trace["shield_active"].append(int(shield_flag[e]))
            trace["cobble_hit"].append(int(s["cobble_hit"][e]))
            trace["M_escape_cum_mg"].append(float(plant.col.M_escape[e].sum() * CONTACT_AREA * 1e6))
            trace["stalled"].append(int(stall_mask[e]))

    m = plant.metrics()
    escaped_g, f_loss, e_spec, throughput = m["escaped_g"], m["f_loss"], m["e_spec"], m["throughput"]
    stalls, overtemps = plant.stalls, plant.overtemps
    success = (stalls == 0) & (overtemps == 0) & (f_loss < F_LOSS_MAX)

    out = {
        "specific_energy": e_spec.cpu().numpy(),
        "energy_J": plant.E_mech.cpu().numpy(),
        "excavated_g": plant.M_exc_g.cpu().numpy(),
        "water_g": plant.M_water_g.cpu().numpy(),
        "escaped_g": escaped_g.cpu().numpy(),
        "f_loss": f_loss.cpu().numpy(),
        "throughput_g_s": throughput.cpu().numpy(),
        "stalls": stalls.cpu().numpy(),
        "overtemp_steps": overtemps.cpu().numpy(),
        "interventions": interventions.cpu().numpy(),
        "torque_interventions": torque_int.cpu().numpy(),
        "thermal_interventions": thermal_int.cpu().numpy(),
        "infeasible": infeasible_steps.cpu().numpy(),
        "solver_failure_steps": solver_fail_steps.cpu().numpy(),
        "success": success.cpu().numpy(),
        "P_vapor_max_Pa": plant.P_vap_max.cpu().numpy(),
        "T_surface_max_K": plant.T_surf_max.cpu().numpy(),
    }
    if rover is not None:
        ps = plant.power_log.summary()
        out.update({
            "P_elec_mean_W": ps["P_elec_mean_W"].cpu().numpy(),
            "P_elec_peak_W": ps["P_elec_peak_W"].cpu().numpy(),
            "frac_steps_over_633W": ps["frac_steps_over_633W"].cpu().numpy(),
            "pitch_peak_deg": torch.rad2deg(plant.pitch_peak).cpu().numpy(),
            "pitch_rate_peak_deg_s": torch.rad2deg(plant.pitch_rate_peak).cpu().numpy(),
            "slip_mean": (plant.slip_sum / n_steps).cpu().numpy(),
            "slip_peak": plant.slip_peak.cpu().numpy(),
            "tip_margin_min": plant.tip_min.cpu().numpy(),
            "wheel_liftoff_steps": plant.liftoff_steps.cpu().numpy(),
            "min_axle_load_N": plant.min_axle_load.cpu().numpy(),
            "a_x_abs_max_m_s2": plant.ax_abs_max.cpu().numpy(),
            "phase_change_violation": plant.phase_change_violation.cpu().numpy(),
            "overburden_exceeded": plant.overburden_exceeded.cpu().numpy(),
            "distance_m": rover.x.cpu().numpy(),
        })
    out["compute"] = {"batch_ms": np.asarray(ctrl_ms), "n_envs": B,
                      "solve_ms": np.asarray(mpc.solve_ms) if mpc is not None else None}
    if trace is not None:
        # Final TerrainInventory heightmap of the traced environment (read-only export for the trench figure)
        terrain, half_cells = plant.terrain, plant.half_cells
        ix0 = int(round((TRENCH_X_RANGE[0] - terrain.x_min) / terrain.res))
        ix1 = int(round((TRENCH_X_RANGE[1] - terrain.x_min) / terrain.res))
        iy0 = int(round((TRENCH_Y_RANGE[0] - terrain.y_min) / terrain.res))
        iy1 = int(round((TRENCH_Y_RANGE[1] - terrain.y_min) / terrain.res))
        h = terrain.h_terrain[trace_env, ix0:ix1 + 1, iy0:iy1 + 1].cpu().numpy()
        trace["terrain"] = {
            "x_m": [round(terrain.x_min + i * terrain.res, 6) for i in range(ix0, ix1 + 1)],
            "y_m": [round(terrain.y_min + j * terrain.res, 6) for j in range(iy0, iy1 + 1)],
            "h_final_m": h.tolist(),                      # [nx, ny], 0 = original surface, negative = cut
            "grid_resolution_m": terrain.res,
            "drum_strip_half_cells": half_cells,
        }
        out["trace"] = trace
    return out


# ---------------------------------------------------------------------------
#  Statistics
# ---------------------------------------------------------------------------

def clopper_pearson_upper(k_fail: int, n: int, conf: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper bound on failure probability."""
    if n == 0:
        return float("nan")
    if k_fail == 0:
        return 1.0 - (1.0 - conf) ** (1.0 / n)
    if k_fail >= n:
        return 1.0
    return float(scipy.stats.beta.ppf(conf, k_fail + 1, n - k_fail))


def _mean_sd(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, int(len(x))


def summarize(runs: list, n_scen: int) -> dict:
    """runs: list of per-seed result dicts (1 for non-learned controllers)."""
    cat = {k: np.concatenate([r[k] for r in runs]) for k in runs[0] if k not in ("trace", "compute")}
    n = len(cat["success"])
    k_fail = int(n - np.sum(cat["success"]))
    es_m, es_sd, es_n = _mean_sd(cat["specific_energy"])
    th_m, th_sd, _ = _mean_sd(cat["throughput_g_s"])
    tcrit = scipy.stats.t.ppf(0.975, max(es_n - 1, 1))
    s = {
        "n_episodes": n,
        "n_policy_seeds": len(runs),
        "throughput_mean_g_s": th_m,
        "throughput_sd_g_s": th_sd,
        "specific_energy_mean_J_g": es_m,
        "specific_energy_sd_J_g": es_sd,
        "specific_energy_ci95_halfwidth_J_g": float(tcrit * es_sd / math.sqrt(es_n)) if es_n > 1 else float("nan"),
        "specific_energy_n_finite": es_n,
        "excavated_mass_mean_g": float(np.mean(cat["excavated_g"])),
        "water_mass_mean_g": float(np.mean(cat["water_g"])),
        "mechanical_energy_mean_J": float(np.mean(cat["energy_J"])),
        "volatile_loss_mean_pct": float(np.nanmean(cat["f_loss"]) * 100.0) if np.isfinite(cat["f_loss"]).any() else float("nan"),
        "volatile_loss_max_pct": float(np.nanmax(cat["f_loss"]) * 100.0) if np.isfinite(cat["f_loss"]).any() else float("nan"),
        "f_loss_undefined_episodes": int(np.sum(~np.isfinite(cat["f_loss"]))),
        "escaped_water_mean_g": float(np.mean(cat["escaped_g"])),
        "escaped_water_mean_mg": float(np.mean(cat["escaped_g"]) * 1e3),
        "escaped_water_mean_ng": float(np.mean(cat["escaped_g"]) * 1e9),
        "episodes_with_f_loss_gt_0": int(np.sum(np.nan_to_num(cat["f_loss"]) > 0)),
        "stall_steps_total": int(np.sum(cat["stalls"])),
        "stall_steps_per_50_scenarios": float(np.mean(cat["stalls"]) * 50.0),
        "episodes_with_stall": int(np.sum(cat["stalls"] > 0)),
        "overtemp_episodes": int(np.sum(cat["overtemp_steps"] > 0)),
        "interventions_total": int(np.sum(cat["interventions"])),
        "interventions_mean_per_episode": float(np.mean(cat["interventions"])),
        "episodes_with_intervention": int(np.sum(cat["interventions"] > 0)),
        "torque_interventions_total": int(np.sum(cat["torque_interventions"])),
        "torque_interventions_mean_per_episode": float(np.mean(cat["torque_interventions"])),
        "thermal_interventions_total": int(np.sum(cat["thermal_interventions"])),
        "thermal_interventions_mean_per_episode": float(np.mean(cat["thermal_interventions"])),
        "qp_infeasible_steps_total": int(np.sum(cat["infeasible"])),
        "qp_infeasible_mean_per_episode": float(np.mean(cat["infeasible"])),
        "success_count": int(np.sum(cat["success"])),
        "success_rate_pct": float(np.mean(cat["success"]) * 100.0),
        "fail_count": k_fail,
        "p_fail_upper_95pct": clopper_pearson_upper(k_fail, n) * 100.0,
        "P_vapor_max_Pa": float(np.max(cat["P_vapor_max_Pa"])),
        "T_surface_max_K": float(np.max(cat["T_surface_max_K"])),
        "T_surface_max_mean_K": float(np.mean(cat["T_surface_max_K"])),
        "per_episode": {
            "throughput_g_s": cat["throughput_g_s"].round(4).tolist(),
            "specific_energy_J_g": [None if not np.isfinite(v) else round(float(v), 4) for v in cat["specific_energy"]],
            "f_loss": [None if not np.isfinite(v) else float(v) for v in cat["f_loss"]],
            "escaped_water_g": cat["escaped_g"].tolist(),
            "stall_steps": cat["stalls"].astype(int).tolist(),
            "cbf_total_interventions": cat["interventions"].astype(int).tolist(),
            "cbf_torque_interventions": cat["torque_interventions"].astype(int).tolist(),
            "cbf_thermal_interventions": cat["thermal_interventions"].astype(int).tolist(),
            "cbf_infeasible_steps": cat["infeasible"].astype(int).tolist(),
            "T_surface_max_K": cat["T_surface_max_K"].round(3).tolist(),
            "P_vapor_max_Pa": cat["P_vapor_max_Pa"].tolist(),
            "success": cat["success"].astype(bool).tolist(),
        },
    }
    if "P_elec_mean_W" in cat:      # coupled rover dynamics
        s["rover_dynamics"] = {
            "P_elec_mean_W": float(np.mean(cat["P_elec_mean_W"])),
            "P_elec_peak_W": float(np.max(cat["P_elec_peak_W"])),
            "frac_steps_over_633W_mean": float(np.mean(cat["frac_steps_over_633W"])),
            "pitch_peak_deg_max": float(np.max(cat["pitch_peak_deg"])),
            "pitch_rate_peak_deg_s_max": float(np.max(cat["pitch_rate_peak_deg_s"])),
            "slip_mean": float(np.mean(cat["slip_mean"])),
            "slip_peak_max": float(np.max(cat["slip_peak"])),
            "tip_margin_min": float(np.min(cat["tip_margin_min"])),
            "episodes_with_wheel_liftoff": int(np.sum(cat["wheel_liftoff_steps"] > 0)),
            # peak-value metrics
            "pitch_peak_deg": float(np.max(cat["pitch_peak_deg"])),
            "pitch_peak_deg_mean": float(np.mean(cat["pitch_peak_deg"])),
            "frac_steps_over_633W": float(np.mean(cat["frac_steps_over_633W"])),
            "wheel_liftoff_episodes": int(np.sum(cat["wheel_liftoff_steps"] > 0)),
            "wheel_liftoff_steps_total": int(np.sum(cat["wheel_liftoff_steps"])),
        }
        s["per_episode"].update({
            "P_elec_mean_W": cat["P_elec_mean_W"].round(3).tolist(),
            "P_elec_peak_W": cat["P_elec_peak_W"].round(3).tolist(),
            "frac_steps_over_633W": cat["frac_steps_over_633W"].round(5).tolist(),
            "pitch_peak_deg": cat["pitch_peak_deg"].round(5).tolist(),
            "slip_mean": cat["slip_mean"].round(6).tolist(),
            "tip_margin_min": cat["tip_margin_min"].round(5).tolist(),
        })
    s["qp_or_mpc_solver_failure_steps_total"] = int(np.sum(cat["solver_failure_steps"]))
    # Controller wall-clock compute: policy forward + safety layer / solver, timed around the controller block of
    # every control step (CPU perf_counter, CUDA synchronised when on GPU); per-environment value = batch time / B.
    comp = [r["compute"] for r in runs if "compute" in r]
    if comp:
        batch = np.concatenate([c["batch_ms"] for c in comp])
        per_env = batch / comp[0]["n_envs"]
        cs = {
            "definition": ("controller wall-clock time per control step (policy forward + filter / MPC solve), measured "
                           "around the controller block; ms_per_step = batch time / number of parallel environments; "
                           "MPC is solved environment by environment, so its batch time is the sum of per-env solves"),
            "ms_per_step_mean": float(np.mean(per_env)), "ms_per_step_p95": float(np.percentile(per_env, 95)),
            "ms_per_batch_step_mean": float(np.mean(batch)), "ms_per_batch_step_p95": float(np.percentile(batch, 95)),
            "n_envs_per_batch": int(comp[0]["n_envs"]), "n_control_steps_timed": int(len(batch)),
        }
        solves = [c["solve_ms"] for c in comp if c.get("solve_ms") is not None]
        if solves:
            sv = np.concatenate(solves)
            cs.update({"mpc_solve_ms_mean": float(np.mean(sv)), "mpc_solve_ms_p95": float(np.percentile(sv, 95)),
                       "mpc_solve_ms_max": float(np.max(sv)), "mpc_n_solves": int(len(sv))})
        s["compute"] = cs
        s["ms_per_step"] = cs["ms_per_step_mean"]
    if len(runs) > 1:
        s["per_seed"] = []
        for seed, r in zip(POLICY_SEEDS, runs):
            kf = int(len(r["success"]) - np.sum(r["success"]))
            s["per_seed"].append({
                "seed": seed,
                "throughput_mean_g_s": float(np.mean(r["throughput_g_s"])),
                "specific_energy_mean_J_g": _mean_sd(r["specific_energy"])[0],
                "stall_steps_total": int(np.sum(r["stalls"])),
                "success_rate_pct": float(np.mean(r["success"]) * 100.0),
                "p_fail_upper_95pct": clopper_pearson_upper(kf, len(r["success"])) * 100.0,
                "interventions_total": int(np.sum(r["interventions"])),
                "torque_interventions_total": int(np.sum(r["torque_interventions"])),
                "thermal_interventions_total": int(np.sum(r["thermal_interventions"])),
                "qp_infeasible_steps_total": int(np.sum(r["infeasible"])),
                "P_elec_mean_W": float(np.mean(r["P_elec_mean_W"])) if "P_elec_mean_W" in r else None,
            })
    return s


def _interv_cell(key: str, s: dict) -> str:
    """Interventions per episode; (torque / thermal / infeasible) breakdown for the constrained controllers."""
    if key in QPCBF_KEYS or key == "receding_horizon_mpc":
        return (f"{s['interventions_mean_per_episode']:.1f} ({s['torque_interventions_mean_per_episode']:.1f}/"
                f"{s['thermal_interventions_mean_per_episode']:.1f}/{s['qp_infeasible_mean_per_episode']:.1f})")
    if key in ("rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe", "rppo_continuous_mhe_p"):
        return (f"{s['interventions_mean_per_episode']:.1f} ({s['torque_interventions_mean_per_episode']:.1f}/"
                f"{s['thermal_interventions_mean_per_episode']:.1f})")
    if key == "rppo_heuristic_shield":
        return f"{s['interventions_mean_per_episode']:.1f}"
    return "--"


def _fmt_ms(x: float) -> str:
    return f"{x:.3f}" if x < 10 else f"{x:.1f}"


def _fmt_pct(x: float) -> str:
    if not np.isfinite(x):
        return "--"
    if x == 0.0:
        return "$0$"
    if x < 1.0:
        m, e = f"{x:.2e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"${x:.2f}$"


ESCAPE_UNITS = (("g", 1.0), ("mg", 1e3), ("\\textmu g", 1e6), ("ng", 1e9))


def escape_unit(rows):
    """Largest unit in which the largest mean escaped mass is >= 1 (deterministic rule)."""
    mx = max(s["escaped_water_mean_g"] for _, _, s in rows)
    for u, f in ESCAPE_UNITS:
        if mx * f >= 1.0:
            return u, f
    return ESCAPE_UNITS[-1]


def _fmt_pa(x: float) -> str:
    """Pore vapor pressure in Pa: 3 significant digits, scientific notation outside [0.01, 1000)."""
    if not np.isfinite(x):
        return "--"
    if x == 0.0:
        return "$0$"
    if 0.01 <= x < 1000.0:
        return f"{x:.0f}" if x >= 100.0 else (f"{x:.1f}" if x >= 10.0 else f"{x:.2f}")
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def write_table(path: str, rows: list, caption_comment: str, pv_col: bool = False):
    unit, fac = "mg", 1e3      # escaped water vapor reported in mg in both regimes
    ncol = 13 if pv_col else 12
    with open(path, "w") as f:
        f.write(f"% Auto-generated by run_paper_benchmarks.py -- {caption_comment}\n")
        f.write("\\begin{tabular}{l" + "r" * ncol + "}\n\\hline\n")
        f.write(f"Controller & $n$ & Throughput (g/s) & $e$ (J/g) & $f_{{\\mathrm{{loss}}}}$ (\\%) & Escaped ({unit}) & "
                "$T_{s,\\max}$ (K) & " + ("$P_{v,\\max}$ (Pa) & " if pv_col else "") +
                "Stall steps$^a$ & Interv./ep.$^b$ & Success (\\%) & $p_{\\mathrm{fail}}^{95}$ (\\%) & "
                "$\\bar P_{\\mathrm{elec}}$ (W) & ms/step$^d$ \\\\\n\\hline\n")
        for key, name, s in rows:
            undef = f"$^{{c,{s['f_loss_undefined_episodes']}}}$" if s["f_loss_undefined_episodes"] else ""
            rd = s.get("rover_dynamics", {})
            f.write(
                f"{name} & {s['n_episodes']} & ${s['throughput_mean_g_s']:.1f} \\pm {s['throughput_sd_g_s']:.1f}$ & "
                f"${s['specific_energy_mean_J_g']:.3f} \\pm {s['specific_energy_sd_J_g']:.3f}$ & "
                f"{_fmt_pct(s['volatile_loss_mean_pct'])}{undef} & {_fmt_pct(s['escaped_water_mean_g'] * fac)} & "
                f"{s['T_surface_max_K']:.1f} & " + (f"{_fmt_pa(s['P_vapor_max_Pa'])} & " if pv_col else "") +
                f"{s['stall_steps_per_50_scenarios']:.1f} & "
                f"{_interv_cell(key, s)} & {s['success_rate_pct']:.1f} & "
                f"{s['p_fail_upper_95pct']:.2f} & {rd.get('P_elec_mean_W', float('nan')):.0f} & "
                f"{_fmt_ms(s['compute']['ms_per_step_mean'])} \\\\\n"
            )
        f.write("\\hline\n\\end{tabular}\n")


def write_ablation_table(path: str, blocks: list):
    """blocks: [(regime_label, [(key, name, summary), ...]), ...] -> compact ablation table rows."""
    with open(path, "w") as f:
        f.write("% Auto-generated by run_paper_benchmarks.py -- ablations (evaluation only, no retraining)\n")
        f.write("\\begin{tabular}{lrrrrrrrrrr}\n\\hline\n")
        f.write("Controller & $n$ & Throughput (g/s) & Escaped (mg) & $T_{s,\\max}$ (K) & $P_{v,\\max}$ (Pa) & "
                "Stall steps$^a$ & Interv./ep.$^b$ & Success (\\%) & $\\bar P_{\\mathrm{elec}}$ (W) & ms/step$^d$ \\\\\n\\hline\n")
        for label, rows in blocks:
            f.write(f"\\multicolumn{{11}}{{l}}{{\\emph{{{label}}}}} \\\\\n")
            for key, name, s in rows:
                rd = s.get("rover_dynamics", {})
                f.write(
                    f"{name} & {s['n_episodes']} & ${s['throughput_mean_g_s']:.1f} \\pm {s['throughput_sd_g_s']:.1f}$ & "
                    f"{_fmt_pct(s['escaped_water_mean_g'] * 1e3)} & {s['T_surface_max_K']:.1f} & "
                    f"{_fmt_pa(s['P_vapor_max_Pa'])} & {s['stall_steps_per_50_scenarios']:.1f} & {_interv_cell(key, s)} & "
                    f"{s['success_rate_pct']:.1f} & {rd.get('P_elec_mean_W', float('nan')):.0f} & "
                    f"{_fmt_ms(s['compute']['ms_per_step_mean'])} \\\\\n"
                )
        f.write("\\hline\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
#  Paired significance tests (common random numbers: identical scenarios and sensor noise)
# ---------------------------------------------------------------------------

PAIRED_REF = "rppo_mhe_qpcbf"
PAIRED_REFS = ["rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf"]
PAIRED_COMPARATORS = ["pid_feedback", "rppo_heuristic_shield", "rppo_depth_speed_heuristic",
                      "rppo_depth_speed_heuristic_mhe", "rppo_continuous_mhe_p", "ppo_non_recurrent",
                      "fixed_nominal_qpcbf", "rppo_truestate_qpcbf", "oracle_rule", "receding_horizon_mpc"]
PAIRED_METRICS = {
    1: [("stall_steps", "stalls"), ("throughput_g_s", "throughput_g_s"), ("P_elec_mean_W", "P_elec_mean_W")],
    2: [("stall_steps", "stalls"), ("escaped_water_mg", "escaped_g"), ("T_surface_max_K", "T_surface_max_K"),
        ("throughput_g_s", "throughput_g_s"), ("P_elec_mean_W", "P_elec_mean_W")],
}


def paired_comparators(ref: str) -> list:
    """Every comparator in PAIRED_COMPARATORS, plus the other reference controller (5 vs 5c)."""
    other_ref = [r for r in PAIRED_REFS if r != ref]
    return PAIRED_COMPARATORS + other_ref


def scenario_means(runs: list, field: str, scale: float = 1.0) -> np.ndarray:
    """Per-scenario value, averaged over policy seeds for learned controllers (N = n_scenarios units)."""
    return np.mean(np.stack([np.asarray(r[field], dtype=float) for r in runs]), axis=0) * scale


def paired_wilcoxon(x_ref: np.ndarray, x_other: np.ndarray) -> dict:
    """Two-sided paired Wilcoxon signed-rank test of ref vs other over matched scenarios."""
    d = x_ref - x_other
    out = {"n_pairs": int(len(d)), "n_nonzero_differences": int(np.sum(d != 0)),
           "median_paired_difference_ref_minus_other": float(np.median(d)),
           "mean_paired_difference_ref_minus_other": float(np.mean(d)),
           "median_ref": float(np.median(x_ref)), "median_other": float(np.median(x_other))}
    if out["n_nonzero_differences"] == 0:
        out.update({"statistic": None, "p_value": 1.0, "note": "all paired differences are zero; test undefined, p := 1"})
        return out
    res = scipy.stats.wilcoxon(x_ref, x_other, zero_method="wilcox", alternative="two-sided")
    out.update({"statistic": float(res.statistic), "p_value": float(res.pvalue)})
    return out


def mcnemar_exact(s_ref: np.ndarray, s_other: np.ndarray) -> dict:
    """Exact (binomial) two-sided McNemar test on paired binary success outcomes."""
    s_ref, s_other = np.asarray(s_ref, dtype=bool), np.asarray(s_other, dtype=bool)
    b = int(np.sum(s_ref & ~s_other))          # ref succeeds, comparator fails
    c = int(np.sum(~s_ref & s_other))          # ref fails, comparator succeeds
    out = {"n_pairs": int(len(s_ref)), "ref_only_success_b": b, "other_only_success_c": c,
           "both_success": int(np.sum(s_ref & s_other)), "both_fail": int(np.sum(~s_ref & ~s_other)),
           "success_rate_ref_pct": float(np.mean(s_ref) * 100.0),
           "success_rate_other_pct": float(np.mean(s_other) * 100.0)}
    if b + c == 0:
        out.update({"p_value": 1.0, "note": "no discordant pairs; exact McNemar p := 1"})
    else:
        out["p_value"] = float(scipy.stats.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return out


def paired_success(ref_runs: list, other_runs: list) -> dict:
    """Episode-success comparison over the 50 matched scenarios:
      (a) exact McNemar on the per-scenario majority outcome (success in >= 2 of 3 seeds; deterministic
          controllers have one outcome per scenario),
      (b) exact McNemar per policy seed (seed i of a learned controller vs seed i or the deterministic run),
      (c) paired two-sided Wilcoxon signed-rank test on the per-scenario seed-averaged success rate."""
    maj = lambda runs: np.mean(np.stack([np.asarray(r["success"], dtype=float) for r in runs]), axis=0) > 0.5
    out = {"mcnemar_exact_majority_vote": mcnemar_exact(maj(ref_runs), maj(other_runs))}
    per_seed = []
    for i, seed in enumerate(POLICY_SEEDS):
        rr = ref_runs[i if len(ref_runs) > 1 else 0]
        oo = other_runs[i if len(other_runs) > 1 else 0]
        t = mcnemar_exact(rr["success"], oo["success"])
        t["seed"] = seed
        per_seed.append(t)
    out["mcnemar_exact_per_seed"] = per_seed
    out["wilcoxon_seed_averaged_success_rate"] = paired_wilcoxon(scenario_means(ref_runs, "success"),
                                                                 scenario_means(other_runs, "success"))
    return out


def paired_stats_payload(regime_results: dict, labels: dict) -> dict:
    """regime_results: {regime_id: {controller_key: [per-seed result dicts]}}."""
    out = {
        "reference_controllers": PAIRED_REFS,
        "reference_controller": PAIRED_REF,
        "test": ("scipy.stats.wilcoxon, two-sided, zero_method='wilcox' (zero differences discarded); "
                 "exact or normal-approximation p-value as selected by scipy for the given n and ties"),
        "success_test": ("exact two-sided McNemar test (scipy.stats.binomtest on the discordant pairs b, c with p=0.5) "
                         "on the per-scenario majority-vote success (>= 2 of 3 seeds), plus per-seed exact McNemar and "
                         "a paired Wilcoxon signed-rank test on the seed-averaged per-scenario success rate"),
        "scipy_version": scipy.__version__,
        "pairing": ("all controllers share the same 50 scenarios and sensor-noise seed (common random numbers); "
                    "for learned controllers each scenario's metric is averaged over policy seeds 42-44 first, "
                    "so every test has N = 50 independent paired units"),
        "difference_sign": "reference (Controller 5 or 5c) minus comparator",
        "controller_names": labels,
        "references": {},
    }
    for ref in PAIRED_REFS:
        regs = {}
        for rid, res in regime_results.items():
            reg = {}
            for mname, field in PAIRED_METRICS[rid]:
                scale = 1e3 if field == "escaped_g" else 1.0
                x_ref = scenario_means(res[ref], field, scale)
                reg[mname] = {k: paired_wilcoxon(x_ref, scenario_means(res[k], field, scale))
                              for k in paired_comparators(ref)}
            reg["episode_success"] = {k: paired_success(res[ref], res[k]) for k in paired_comparators(ref)}
            regs[f"regime{rid}"] = reg
        out["references"][ref] = regs
    out["regimes"] = out["references"][PAIRED_REF]          # backward-compatible view (reference = Controller 5)
    return out


PAIRED_SHORT = {"pid_feedback": "2. Classical PID", "rppo_heuristic_shield": "3. RPPO + heuristic shield",
                "rppo_depth_speed_heuristic": "3b. RPPO + depth/speed heuristic",
                "rppo_depth_speed_heuristic_mhe": "3c. RPPO + depth/speed heuristic + MHE",
                "rppo_continuous_mhe_p": "3d. RPPO + continuous MHE-P",
                "ppo_non_recurrent": "4. Non-recurrent PPO", "fixed_nominal_qpcbf": "5a. Fixed nominal + QP-CBF",
                "rppo_truestate_qpcbf": "5b. RPPO + true-state QP-CBF", "oracle_rule": "6. Full-state rule",
                "receding_horizon_mpc": "7. Receding-Horizon MPC", "rppo_mhe_qpcbf": "5. RPPO + MHE + QP-CBF",
                "cbf_rppo_mhe_qpcbf": "5c. CBF-RPPO + MHE + QP-CBF"}


def _fmt_p(p: float) -> str:
    if p >= 0.01:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _fmt_d(x: float) -> str:
    """Paired mean difference (reference minus comparator), 3 significant digits, signed."""
    if x == 0:
        return "$0$"
    s = f"{x:+.3g}"
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}\\times10^{{{int(e)}}}"
    return f"${s}$"


def write_paired_table(path: str, paired: dict):
    """Paired Wilcoxon p-values with mean paired differences (reference minus comparator) and the exact McNemar
    success test (discordant pairs b/c, p) for references Controller 5 and Controller 5c."""
    cols = [("regime1", "stall_steps"), ("regime1", "throughput_g_s"), ("regime1", "P_elec_mean_W"),
            ("regime1", "episode_success"), ("regime2", "stall_steps"), ("regime2", "escaped_water_mg"),
            ("regime2", "T_surface_max_K"), ("regime2", "throughput_g_s"), ("regime2", "P_elec_mean_W"),
            ("regime2", "episode_success")]
    with open(path, "w") as f:
        f.write("% Auto-generated by run_paper_benchmarks.py -- paired Wilcoxon signed-rank tests and exact McNemar "
                "success tests (paired_stats.json)\n")
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\hline\n")
        f.write("Comparator & R1 stall steps & R1 throughput (g/s) & R1 $\\bar P_{\\mathrm{elec}}$ (W) & R1 success$^e$ & "
                "R2 stall steps & R2 escaped (mg) & R2 $T_{s,\\max}$ (K) & R2 throughput (g/s) & "
                "R2 $\\bar P_{\\mathrm{elec}}$ (W) & R2 success$^e$ \\\\\n\\hline\n")
        for ref in PAIRED_REFS:
            f.write(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{Reference: {PAIRED_SHORT[ref]}}}}} \\\\\n")
            for k in paired_comparators(ref):
                cells = []
                for r, m in cols:
                    t = paired["references"][ref][r][m][k]
                    if m == "episode_success":
                        mc = t["mcnemar_exact_majority_vote"]
                        cells.append(f"{mc['ref_only_success_b']}/{mc['other_only_success_c']} ({_fmt_p(mc['p_value'])})")
                    else:
                        cells.append(f"{_fmt_d(t['mean_paired_difference_ref_minus_other'])} ({_fmt_p(t['p_value'])})")
                f.write(f"{PAIRED_SHORT[k]} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")



# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------

POLICY_FAMILIES = ("recurrent_ppo", "mlp_ppo", "cbf_rppo")


def _load_policies(ckpt_dir: str = CKPT_DIR):
    """Load the policy checkpoints ({"state_dict", "metadata"} dicts, brain/train_ppo.py) for every seed.
    Returns (recurrent PPO, non-recurrent MLP PPO, CBF-in-the-loop recurrent PPO) lists over POLICY_SEEDS.
    The observation schema stored in each checkpoint must equal the shared interface's OBS_SCHEMA."""
    out = {f: [] for f in POLICY_FAMILIES}
    for seed in POLICY_SEEDS:
        for fam in POLICY_FAMILIES:
            model, meta = load_policy_checkpoint(os.path.join(ckpt_dir, f"{fam}_seed{seed}.pt"), device=DEVICE)
            if [f["name"] for f in meta["obs_schema"]] != [f["name"] for f in OBS_SCHEMA]:
                raise ValueError(f"{fam} seed {seed}: checkpoint obs_schema does not match the shared interface")
            out[fam].append(model)
    return out["recurrent_ppo"], out["mlp_ppo"], out["cbf_rppo"]


def run_regime(scenarios, strength_model, bts_ref, regime, rec, nonrec, trace_env=None, trace_keys=(),
               controllers=None, cbf=None):
    """Run the given controllers (default: the main comparison) on all scenarios; every learned controller is
    evaluated with ALL policy seeds. The filtered-policy slot (cbf_policy) gets the family of POLICY_FAMILY.
    Returns {key: [per-seed results]}, traces."""
    results, traces = {}, {}
    for key, name, learned in (CONTROLLERS if controllers is None else controllers):
        runs = []
        seeds = range(len(POLICY_SEEDS)) if learned else [0]
        t_k = time.time()
        for si in seeds:
            want_trace = trace_env is not None and key in trace_keys and si == 0
            fam = POLICY_FAMILY.get(key)
            filt = (cbf[si] if cbf is not None else None) if fam == "cbf_rppo" else rec[si]
            r = evaluate_batch(scenarios, key, strength_model, bts_ref, regime,
                               rec[si], nonrec[si], trace_env=trace_env if want_trace else None,
                               cbf_policy=filt)
            if want_trace:
                traces[key] = r.pop("trace")
            runs.append(r)
        results[key] = runs
        print(f"    {name:<55} {len(runs)} seed(s)  {time.time() - t_k:7.1f} s", flush=True)
    return results, traces


def single_env_compute_timing(scenarios, strength_model, bts_ref, regime, rec, nonrec, cbf, n_steps: int = 120):
    """Single-robot controller latency: every controller run with B = 1 (one scenario, policy seed 42) for n_steps
    control steps; reports mean / p95 ms per step. Separates per-robot latency from the batch-amortised figure."""
    reg = dict(regime, n_steps=n_steps)
    out = {}
    for key, name, learned in CONTROLLERS + ABLATIONS:
        fam = POLICY_FAMILY.get(key)
        filt = cbf[0] if fam == "cbf_rppo" else rec[0]
        r = evaluate_batch(scenarios[:1], key, strength_model, bts_ref, reg, rec[0], nonrec[0], cbf_policy=filt)
        ms = r["compute"]["batch_ms"][5:]               # discard the first steps (allocation / warm-up)
        e = {"controller_name": name, "ms_per_step_mean": float(np.mean(ms)),
             "ms_per_step_p95": float(np.percentile(ms, 95)), "n_steps_timed": int(len(ms))}
        if r["compute"]["solve_ms"] is not None:
            sv = r["compute"]["solve_ms"][5:]
            e.update({"mpc_solve_ms_mean": float(np.mean(sv)), "mpc_solve_ms_p95": float(np.percentile(sv, 95))})
        out[key] = e
    return out


def run_paper_benchmarks(n_scenarios: int = 50):
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 100)
    print("  GEOCRYO-DIG: full artifact regeneration")
    print("=" * 100)

    # ---- Gate 3: calibration + Long-Fox cross-check ----
    cal = run_gate3_validation(DEVICE)
    with open(os.path.join(OUT_DIR, "calibration_report.json"), "w") as f:
        json.dump(cal, f, indent=2)
    lf = run_longfox_crosscheck(DEVICE)
    with open(os.path.join(OUT_DIR, "longfox_crosscheck.json"), "w") as f:
        json.dump(lf, f, indent=2)
    print("  Gate 3 calibration + Long-Fox cross-check written.")

    # ---- Gate 4: Fisher information (benchmark plant, installed sensors, 2.0 s thermocouple lag) ----
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    from identifiability_fim import build_fim_json
    with open(os.path.join(OUT_DIR, "identifiability_fim.json"), "w") as f:
        json.dump(build_fim_json(), f, indent=2)
    print("  Gate 4 identifiability FIM written.")

    rec, nonrec, cbf = _load_policies()
    sm_bi = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=DEVICE)
    ref_bi = sm_bi.compute_bts(torch.tensor(77.2, device=DEVICE), torch.tensor(0.03, device=DEVICE))
    sm_pw = CryogenicStrengthModel(phi_deg=38.0, model_type="power_law", device=DEVICE)
    ref_pw = sm_pw.compute_bts(torch.tensor(77.2, device=DEVICE), torch.tensor(0.03, device=DEVICE))
    keys = [k for k, _, _ in CONTROLLERS]
    trace_keys = ("pid_feedback", "ppo_non_recurrent", "rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf")
    mc = controller_model_constants()

    regime_meta_common = {
        "n_scenarios": n_scenarios,
        "policy_seeds": POLICY_SEEDS,
        "learned_controller_eval": "deterministic policy mean; each seed on all scenarios; pooled n = 3 x n_scenarios",
        "sensor_noise_seed": EVAL_NOISE_SEED,
        "p_fail_upper_method": "exact one-sided Clopper-Pearson 95%: beta.ppf(0.95, k+1, n-k); 1-0.05^(1/n) if k=0",
        "specific_energy_definition": "E_mech (both drums, tau*omega_actual*dt) / excavated regolith mass from TerrainInventory (J/g regolith); mean +/- sample SD over episodes",
        "stall_definition": "number of control steps with resisting torque >= 150 N m (stall_steps_per_50_scenarios = mean per episode x 50)",
        "intervention_definition": ("C5: steps with an active torque barrier (lambda_tau > 0), active thermal barrier "
                                    "(lambda_T > 0) or QP infeasibility (emergency retract); C3: thermocouple above the "
                                    "heuristic threshold (omega x 0.15)"),
        "plant": {
            "cut_face_depth": "boom depth (cutting force uses the uncut face depth every step)",
            "boom": {"d_dot_min_m_s": D_DOT_MIN, "d_dot_max_m_s": D_DOT_MAX, "servo_tau_s": BOOM_TAU, "d_max_m": D_MAX},
            "cut_fraction": "min(1, omega_actual * R / v_travel); stalled drum removes nothing",
            "friction_heat_fraction": FRICTION_HEAT_FRACTION,
        },
        "qpcbf": {
            "control": "u = [d_dot, omega]", "solver": "exact active-set enumeration (22 active sets), lambda >= 0 checked",
            "tau_safe_Nm": TAU_SAFE, "k_unc": K_UNC, "gamma_tau_per_s": GAMMA_TAU, "gamma_T_per_s": GAMMA_T,
            "estimates_used": "T_hat (ThermocoupleMHE), c_hat and sigma_tau (TorqueResistanceObserver), boom depth",
            "model_constants": mc, "rho_nominal": RHO_NOMINAL, "w_i_nominal_heat_capacity": W_I_NOMINAL,
            "infeasible_action": "u = [d_dot_min, 0] (emergency retract), logged",
            "instant_torque_reaction": ("h_tau = tau_safe - max(tau_pred(d, c_hat) + k_unc sigma_tau, tau_m) with "
                                        "tau_m the raw drum-1 torque sensor of the same step; on the measured branch the "
                                        "barrier gradient is dtau/dd at c_m = max(c_hat, (tau_m - k_g rho d^2)/(k_c d))"),
            "used_by": "5 (recurrent_ppo nominal), 5c (cbf_rppo nominal), 5a (fixed nominal), 5b (true-state inputs)",
        },
        "continuous_mhe_p_3d": {
            "policy": "recurrent_ppo seeds 42-44 (same as 3, 3b, 3c, 5)",
            "inputs": "T_hat (ThermocoupleMHE), raw drum-1 torque sensor tau_m",
            "omega": f"omega_nom * clip((T_safe - T_hat) / {MHEP_T_BAND_K} K, 0, 1)",
            "d_dot": (f"s d_dot_servo + (1 - s) d_dot_min, s = clip((tau_safe - tau_m) / {MHEP_TAU_BAND_NM} N m, 0, 1)"),
            "T_band_K": MHEP_T_BAND_K, "tau_band_Nm": MHEP_TAU_BAND_NM, "tau_safe_Nm": TAU_SAFE,
            "constants_rationale": ("15 K thermal band as specified; 20 N m torque band = 10x the 2 N m torque-sensor noise "
                                    "sigma, ending at the QP-CBF's tau_safe; fixed before the benchmark run"),
        },
        "receding_horizon_mpc_7": {
            "policy": "recurrent_ppo seeds 42-44 provide the nominal (d_nom, omega_nom) that the MPC tracks",
            "horizon_steps": MPC_HORIZON, "decision_variables": 2 * MPC_HORIZON,
            "estimates_used": "boom depth, c_hat and sigma_tau (TorqueResistanceObserver), T_hat (ThermocoupleMHE)",
            "prediction": ("d_{k+1} = d_k + d_dot_k dt with 0 <= d_{k+1} <= d_max; tau_pred(d_{k+1}, c_hat) + k_unc sigma "
                           "<= tau_safe; T_{k+1} = T_k + kappa_T tau_pred(d_{k+1}, c_hat) omega_k dt <= T_safe, T_0 = T_hat"),
            "objective": ("sum_k w_d (d_dot_k - d_dot_ref_k)^2 + w_w (omega_k - omega_nom)^2 + w_rate [w_d (Delta d_dot_k)^2 "
                          "+ w_w (Delta omega_k)^2], d_dot_ref = boom-servo rollout towards d_nom, Delta from the last applied u"),
            "weights": {"w_d": 1.0 / 0.05 ** 2, "w_w": 1.0 / 24.0 ** 2, "w_rate": MPC_RATE_WEIGHT},
            "solver": "scipy.optimize.minimize SLSQP per environment, analytic gradients/Jacobians, warm-started, "
                      "maxiter 100, ftol 1e-10; returned plans accepted only if constraint violation <= 1e-6",
            "infeasible_action": "u = [d_dot_min, 0] (emergency retract), counted as infeasible step",
            "uses_instant_torque": False,
        },
        "compute_timing": ("ms/step = controller wall-clock time per control step (policy forward + filter / solver) "
                           "divided by the number of parallel environments; mean and 95th percentile over all steps and "
                           "seeds. compute_timing_single_env (Regime 1 JSON) gives B = 1 single-robot latency."),
        "P_vapor_threshold_Pa": P_PORE_THRESHOLD,
        "P_vapor_threshold_source": "Metzger et al. (2020), Eqs. 35-36 (with 2021 erratum)",
        "pore_gas_conduction": ("Metzger et al. (2020) Eqs. 35-36 with erratum: k(z,T,P_v) = k_vac(z,T) + "
                                "[k_M(nu,Phat,T) - k_M(nu,P0,T)], Phat = max(P_v, P0), nu = porosity 0.45; "
                                "identically zero for P_v <= P0"),
    }

    def regime_meta(reg):
        m = dict(regime_meta_common)
        m.update({
            "episode_steps": reg["n_steps"], "dt_s": reg["dt"], "episode_duration_s": reg["n_steps"] * reg["dt"],
            "travel_speed_m_s": reg["travel_per_step"] / reg["dt"],
            "cut_length_m": reg["travel_per_step"] * reg["n_steps"],
            "thresholds_K": {k: reg[k] for k in ("T_limit", "T_safe", "heuristic_T", "pid_T_set", "oracle_T_ref")},
            "success_criterion": (f"zero stall steps AND T_surface <= {reg['T_limit']} K on every step AND "
                                  f"f_loss < {F_LOSS_MAX*100:.0f}%"),
        })
        return m

    abl_keys = [k for k, _, _ in ABLATIONS]

    def ablation_payload(s_abl, s_main, rt):
        """Ablation summaries plus relative changes vs C5, C5c and C3 (and vs 3b for 3c, vs 3c for 3d)."""
        c5, c5c, c3 = s_main["rppo_mhe_qpcbf"], s_main["cbf_rppo_mhe_qpcbf"], s_main["rppo_heuristic_shield"]

        def rel(a, b):
            return None if b == 0 else 100.0 * (a - b) / b
        out = {"runtime_s": rt, "note": "evaluation only (no retraining); reported separately from the main comparison",
               "fixed_nominal_omega_rad_s": FIXED_NOMINAL_OMEGA, "controllers": [], "checks": {}}
        for key, name, _ in ABLATIONS:
            e = {"controller_key": key, "controller_name": name}
            e.update(s_abl[key])
            out["controllers"].append(e)
            ck = {}
            refs = [("rppo_mhe_qpcbf", c5), ("cbf_rppo_mhe_qpcbf", c5c), ("rppo_heuristic_shield", c3)]
            if key == "rppo_depth_speed_heuristic_mhe":
                refs.append(("rppo_depth_speed_heuristic", s_abl["rppo_depth_speed_heuristic"]))
            if key == "rppo_continuous_mhe_p":
                refs.append(("rppo_depth_speed_heuristic_mhe", s_abl["rppo_depth_speed_heuristic_mhe"]))
            for ref_key, ref in refs:
                ck[f"stall_change_vs_{ref_key}_pct"] = rel(s_abl[key]["stall_steps_per_50_scenarios"],
                                                         ref["stall_steps_per_50_scenarios"])
                ck[f"throughput_change_vs_{ref_key}_pct"] = rel(s_abl[key]["throughput_mean_g_s"],
                                                              ref["throughput_mean_g_s"])
                ck[f"escaped_change_vs_{ref_key}_pct"] = rel(s_abl[key]["escaped_water_mean_g"],
                                                           ref["escaped_water_mean_g"])
                ck[f"success_diff_vs_{ref_key}_pp"] = s_abl[key]["success_rate_pct"] - ref["success_rate_pct"]
            out["checks"][key] = ck
        return out

    def ctrl_checks(s):
        out = {}
        for ref, tag in (("rppo_mhe_qpcbf", ""), ("cbf_rppo_mhe_qpcbf", "c5c_")):
            c5 = s[ref]
            out[f"{tag}qpcbf_stall_steps_per_50"] = c5["stall_steps_per_50_scenarios"]
            for k in ("pid_feedback", "rppo_heuristic_shield", "ppo_non_recurrent", "fixed_conservative", "oracle_rule",
                      "receding_horizon_mpc", "rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf"):
                if k == ref:
                    continue
                b = s[k]["stall_steps_per_50_scenarios"]
                out[f"{tag}stall_reduction_vs_{k}_pct"] = (None if b == 0 else
                                                           100.0 * (b - c5["stall_steps_per_50_scenarios"]) / b)
                out[f"{tag}throughput_change_vs_{k}_pct"] = (
                    (100.0 * (c5["throughput_mean_g_s"] - s[k]["throughput_mean_g_s"]) / s[k]["throughput_mean_g_s"])
                    if s[k]["throughput_mean_g_s"] > 0 else None)
        return out

    def stamp():
        return {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "generated_unix": time.time(),
                "enable_rover_dynamics": True, "pillar": 3}

    # ---- Regime 1 ----
    R1 = REGIMES[1]
    sc1 = generate_stressing_psr_scenarios(n_scenarios)
    T0_1 = np.array([s["ambient_temp"] for s in sc1])
    w_1 = torch.tensor([s["ice_content"] for s in sc1], device=DEVICE)
    c_eff0 = (torch.tensor([s["cohesion_dry"] for s in sc1], device=DEVICE)
              * sm_bi.compute_bts(torch.tensor(T0_1, device=DEVICE, dtype=torch.float32), w_1) / ref_bi).cpu().numpy()
    # Fig. 5a scenario: largest nominal cobble torque k_c * c_eff0 * multiplier * d_target (scenario parameters only)
    cobble_torque = [mc["k_c"] * c_eff0[i] * s["cobble_intensity"] * s["cut_depth_target"] for i, s in enumerate(sc1)]
    tr1 = int(np.argmax(cobble_torque))
    print(f"  Regime 1: {n_scenarios} scenarios (trace scenario {tr1}) ...", flush=True)
    t_r = time.time()
    res1, traces1 = run_regime(sc1, sm_bi, ref_bi, R1, rec, nonrec, trace_env=tr1, trace_keys=trace_keys, cbf=cbf)
    res1_pw, _ = run_regime(sc1, sm_pw, ref_pw, R1, rec, nonrec, cbf=cbf)
    rt1 = time.time() - t_r
    print("  Regime 1 ablations ...", flush=True)
    t_a = time.time()
    abl1, _ = run_regime(sc1, sm_bi, ref_bi, R1, rec, nonrec, controllers=ABLATIONS, cbf=cbf)
    rt1_abl = time.time() - t_a
    print("  Single-environment (B = 1) controller latency ...", flush=True)
    timing1 = single_env_compute_timing(sc1, sm_bi, ref_bi, R1, rec, nonrec, cbf)

    s1 = {k: summarize(res1[k], n_scenarios) for k in keys}
    s1_pw = {k: summarize(res1_pw[k], n_scenarios) for k in keys}
    sp_e = scipy.stats.spearmanr([s1[k]["specific_energy_mean_J_g"] for k in keys],
                                 [s1_pw[k]["specific_energy_mean_J_g"] for k in keys])
    sp_t = scipy.stats.spearmanr([s1[k]["throughput_mean_g_s"] for k in keys],
                                 [s1_pw[k]["throughput_mean_g_s"] for k in keys])

    payload1 = regime_meta(R1)
    payload1.update(stamp())
    payload1.update({
        "regime": R1["name"],
        "compute_timing_single_env": {
            "definition": ("controller wall-clock ms per control step with B = 1 (single robot), Regime 1 scenario 0, "
                           "policy seed 42, 120 steps (first 5 discarded), same machine and device as the benchmark"),
            "controllers": timing1},
        "runtime_s_both_strength_models": rt1,
        "scenario_ranges": {
            "T0_K": [77.2, 115.0], "ice_content": [0.03, 0.18], "cut_depth_m": [0.035, 0.055],
            "cohesion_dry_Pa": [1200.0, 2400.0], "cobble_multiplier": [2.5, 3.5], "seed": 2026,
            "effective_initial_cohesion_Pa_observed": [float(c_eff0.min()), float(c_eff0.max())],
        },
        "spearman_specific_energy_bilinear_vs_powerlaw": {"rho": float(sp_e.correlation), "p": float(sp_e.pvalue)},
        "spearman_throughput_bilinear_vs_powerlaw": {"rho": float(sp_t.correlation), "p": float(sp_t.pvalue)},
        "powerlaw_summary": {k: {kk: s1_pw[k][kk] for kk in ("throughput_mean_g_s", "specific_energy_mean_J_g",
                                                            "stall_steps_per_50_scenarios", "success_rate_pct")} for k in keys},
        "checks": ctrl_checks(s1),
        "controllers": [],
    })
    rows1 = []
    for key, name, _ in CONTROLLERS:
        entry = {"controller_key": key, "controller_name": name}
        entry.update(s1[key])
        payload1["controllers"].append(entry)
        rows1.append((key, name, s1[key]))
    payload1["P_vapor_max_Pa_all_controllers"] = max(s1[k]["P_vapor_max_Pa"] for k in keys)
    payload1["P_vapor_max_below_threshold"] = bool(payload1["P_vapor_max_Pa_all_controllers"] < P_PORE_THRESHOLD)
    s1_abl = {k: summarize(abl1[k], n_scenarios) for k in abl_keys}
    payload1["ablations"] = ablation_payload(s1_abl, s1, rt1_abl)
    with open(os.path.join(OUT_DIR, "gate5_baseline_comparison.json"), "w") as f:
        json.dump(payload1, f, indent=2)
    write_table(os.path.join(OUT_DIR, "table_controller_comparison.tex"), rows1, "Regime 1")

    # ---- Regime 2 ----
    R2 = REGIMES[2]
    sc2 = generate_regime2_scenarios(n_scenarios)
    tr2 = int(np.argmax([s["ambient_temp"] for s in sc2]))
    print(f"  Regime 2: {n_scenarios} scenarios (trace scenario {tr2}) ...", flush=True)
    t_r = time.time()
    res2, traces2 = run_regime(sc2, sm_bi, ref_bi, R2, rec, nonrec, trace_env=tr2, trace_keys=trace_keys, cbf=cbf)
    rt2 = time.time() - t_r
    print("  Regime 2 ablations ...", flush=True)
    t_a = time.time()
    abl2, _ = run_regime(sc2, sm_bi, ref_bi, R2, rec, nonrec, controllers=ABLATIONS, cbf=cbf)
    rt2_abl = time.time() - t_a
    s2 = {k: summarize(res2[k], n_scenarios) for k in keys}
    s2_abl = {k: summarize(abl2[k], n_scenarios) for k in abl_keys}
    payload2 = regime_meta(R2)
    payload2.update(stamp())
    payload2.update({
        "regime": R2["name"],
        "runtime_s": rt2,
        "scenario_ranges": {
            "T0_K": [175.0, 205.0], "ice_content": [0.03, 0.18], "cut_depth_m": [0.035, 0.055],
            "cohesion_initial_Pa": [5000.0, 18000.0], "cobble_multiplier": [2.5, 3.5], "seed": 2027,
        },
        "strength_model_note": ("Liu et al. BTS fit evaluated above its 77-200 K data range for T > 200 K "
                                "(remaining Regime 2 validity caveat; pore-gas conduction above P0 is modeled)"),
        "checks": ctrl_checks(s2),
        "controllers": [],
    })
    rows2 = []
    for key, name, _ in CONTROLLERS:
        entry = {"controller_key": key, "controller_name": name}
        entry.update(s2[key])
        payload2["controllers"].append(entry)
        rows2.append((key, name, s2[key]))
    payload2["P_vapor_max_Pa_all_controllers"] = max(s2[k]["P_vapor_max_Pa"] for k in keys)
    payload2["P_vapor_max_below_threshold"] = bool(payload2["P_vapor_max_Pa_all_controllers"] < P_PORE_THRESHOLD)
    others = ["pid_feedback", "ppo_non_recurrent", "rppo_heuristic_shield", "fixed_conservative", "oracle_rule",
              "receding_horizon_mpc"]
    payload2["checks"].update({
        "f_loss_mean_pct": {k: s2[k]["volatile_loss_mean_pct"] for k in keys},
        "escaped_mean_mg": {k: s2[k]["escaped_water_mean_g"] * 1e3 for k in keys},
        "qpcbf_f_loss_below": {k: bool(s2["rppo_mhe_qpcbf"]["volatile_loss_mean_pct"] < s2[k]["volatile_loss_mean_pct"])
                               for k in others},
        "qpcbf_escaped_below": {k: bool(s2["rppo_mhe_qpcbf"]["escaped_water_mean_g"] < s2[k]["escaped_water_mean_g"])
                                for k in others},
        "c5c_f_loss_below": {k: bool(s2["cbf_rppo_mhe_qpcbf"]["volatile_loss_mean_pct"] < s2[k]["volatile_loss_mean_pct"])
                             for k in others + ["rppo_mhe_qpcbf"]},
        "c5c_escaped_below": {k: bool(s2["cbf_rppo_mhe_qpcbf"]["escaped_water_mean_g"] < s2[k]["escaped_water_mean_g"])
                              for k in others + ["rppo_mhe_qpcbf"]},
    })
    payload2["checks"]["P_vapor_max_Pa"] = {k: s2[k]["P_vapor_max_Pa"] for k in keys}
    payload2["ablations"] = ablation_payload(s2_abl, s2, rt2_abl)
    with open(os.path.join(OUT_DIR, "regime2_thermal_stress.json"), "w") as f:
        json.dump(payload2, f, indent=2)
    write_table(os.path.join(OUT_DIR, "table_regime2_comparison.tex"), rows2, "Regime 2", pv_col=True)
    names = {k: n for k, n, _ in CONTROLLERS + ABLATIONS}
    abl_order = ["rppo_heuristic_shield", "rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe",
                 "rppo_continuous_mhe_p", "rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf", "fixed_nominal_qpcbf",
                 "rppo_truestate_qpcbf", "receding_horizon_mpc"]
    abl_rows = lambda s_main, s_abl: [(k, names[k], s_main[k] if k in s_main else s_abl[k]) for k in abl_order]
    write_ablation_table(os.path.join(OUT_DIR, "table_ablations.tex"),
                         [("Regime 1 (77.2--115 K, 5 s)", abl_rows(s1, s1_abl)),
                          ("Regime 2 (175--205 K, 30 s)", abl_rows(s2, s2_abl))])

    # Paired Wilcoxon signed-rank tests, Controller 5 vs baselines and ablations
    labels = {k: n for k, n, _ in CONTROLLERS + ABLATIONS}
    paired = paired_stats_payload({1: {**res1, **abl1}, 2: {**res2, **abl2}}, labels)
    paired.update(stamp())
    with open(os.path.join(OUT_DIR, "paired_stats.json"), "w") as f:
        json.dump(paired, f, indent=2)
    write_paired_table(os.path.join(OUT_DIR, "table_paired_stats.tex"), paired)

    # Trench geometry (Regime 1 trace scenario, seed 42): exported separately from the Fig. 5 traces
    trench = {"policy_seed": POLICY_SEEDS[0], "regime": 1, "scenario_index": tr1, "scenario": sc1[tr1],
              "travel_per_step_m": R1["travel_per_step"], "n_steps": R1["n_steps"],
              "cobble_halfwidth_m": 0.04, "drum_strip_width_m": None, "controllers": {}}
    for k in list(traces1):
        terr = traces1[k].pop("terrain", None)
        if terr is not None and k in ("pid_feedback", "rppo_mhe_qpcbf"):
            trench["drum_strip_width_m"] = (2 * terr["drum_strip_half_cells"] + 1) * terr["grid_resolution_m"]
            trench["controllers"][k] = {"terrain": terr, "x_m": traces1[k]["x_m"],
                                        "depth_m": traces1[k]["depth_m"],
                                        "depth_target_m": traces1[k]["depth_target_m"],
                                        "stalled": traces1[k]["stalled"]}
    for k in list(traces2):
        traces2[k].pop("terrain", None)
    with open(os.path.join(OUT_DIR, "trench_geometry.json"), "w") as f:
        json.dump(trench, f)

    with open(os.path.join(OUT_DIR, "fig5_trace.json"), "w") as f:
        json.dump({
            "policy_seed": POLICY_SEEDS[0],
            "regime1": {"scenario_index": tr1, "scenario": sc1[tr1], "dt_s": R1["dt"], "T_safe_K": R1["T_safe"],
                        "selection_rule": ("Regime 1 scenario with the largest nominal cobble torque "
                                           "k_c * c_eff0 * cobble multiplier * target depth (replaces the earlier rule "
                                           "'largest cobble multiplier', whose scenario 11 produced no stall for any "
                                           "controller)"),
                        "nominal_cobble_torque_Nm": float(cobble_torque[tr1]), "traces": traces1},
            "regime2": {"scenario_index": tr2, "scenario": sc2[tr2], "dt_s": R2["dt"], "T_safe_K": R2["T_safe"],
                        "selection_rule": "Regime 2 scenario with the highest initial temperature", "traces": traces2},
            "tau_safe_Nm": TAU_SAFE, "stall_torque_Nm": MOTOR_STALL_TORQUE,
        }, f)

    # ---- console summary ----
    for title, s, sa in (("REGIME 1", s1, s1_abl), ("REGIME 2", s2, s2_abl)):
        print("\n" + title)
        print(f"{'Controller':<44}{'n':>4}{'thru g/s':>10}{'e J/g':>8}{'floss %':>11}{'esc mg':>10}{'stall/50':>9}"
              f"{'tauI':>8}{'TI':>8}{'infeas':>7}{'succ %':>7}{'pfail95':>8}{'Tmax K':>8}{'Pv,max Pa':>11}")
        for key, name, _ in CONTROLLERS + ABLATIONS:
            r = s[key] if key in s else sa[key]
            print(f"{name[:43]:<44}{r['n_episodes']:>4}{r['throughput_mean_g_s']:>10.2f}{r['specific_energy_mean_J_g']:>8.3f}"
                  f"{r['volatile_loss_mean_pct']:>11.2e}{r['escaped_water_mean_g']*1e3:>10.4f}"
                  f"{r['stall_steps_per_50_scenarios']:>9.1f}"
                  f"{r['torque_interventions_total']:>8}{r['thermal_interventions_total']:>8}"
                  f"{r['qp_infeasible_steps_total']:>7}{r['success_rate_pct']:>7.1f}"
                  f"{r['p_fail_upper_95pct']:>8.2f}{r['T_surface_max_K']:>8.1f}{r['P_vapor_max_Pa']:>11.3e}")
        print(f"\n{title} -- power, coupled rover dynamics, compute")
        print(f"{'Controller':<44}{'Pel mean W':>11}{'Pel peak W':>11}{'>633W frac':>11}{'pitch deg':>10}{'slip':>8}"
              f"{'tip min':>9}{'liftoff ep':>11}{'ms/step':>9}{'p95':>8}{'batch ms':>9}")
        for key, name, _ in CONTROLLERS + ABLATIONS:
            r = s[key] if key in s else sa[key]
            rd, cp = r["rover_dynamics"], r["compute"]
            print(f"{name[:43]:<44}{rd['P_elec_mean_W']:>11.1f}{rd['P_elec_peak_W']:>11.1f}{rd['frac_steps_over_633W']:>11.4f}"
                  f"{rd['pitch_peak_deg']:>10.3f}{rd['slip_mean']:>8.4f}{rd['tip_margin_min']:>9.3f}"
                  f"{rd['wheel_liftoff_episodes']:>11}{cp['ms_per_step_mean']:>9.4f}{cp['ms_per_step_p95']:>8.4f}"
                  f"{cp['ms_per_batch_step_mean']:>9.3f}")
    print("\nSingle-environment (B = 1) controller latency, Regime 1 (ms/step mean / p95):")
    for k, e in timing1.items():
        extra = (f"   MPC solve {e['mpc_solve_ms_mean']:.3f} / {e['mpc_solve_ms_p95']:.3f}"
                 if "mpc_solve_ms_mean" in e else "")
        print(f"  {e['controller_name'][:52]:<53}{e['ms_per_step_mean']:>8.3f} / {e['ms_per_step_p95']:.3f}{extra}")
    print(f"\nSpearman (bilinear vs power-law), specific energy: rho={sp_e.correlation:.4f} p={sp_e.pvalue:.3e}; "
          f"throughput: rho={sp_t.correlation:.4f} p={sp_t.pvalue:.3e}")
    print(f"Regime 1 runtime {rt1:.1f} s (both strength models); Regime 2 runtime {rt2:.1f} s; "
          f"ablations {rt1_abl:.1f} s + {rt2_abl:.1f} s")
    total = time.time() - t0
    with open(os.path.join(OUT_DIR, "run_info.json"), "w") as f:
        json.dump({"total_runtime_s": total, "regime1_runtime_s_both_strength_models": rt1, "regime2_runtime_s": rt2,
                   "ablation_runtime_s": {"regime1": rt1_abl, "regime2": rt2_abl},
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "torch": torch.__version__}, f, indent=2)
    print(f"Total elapsed: {total:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Accepted for compatibility; no UI is used")
    parser.add_argument("--scenarios", type=int, default=50, help="Number of scenarios per regime")
    args = parser.parse_args()
    run_paper_benchmarks(args.scenarios)
