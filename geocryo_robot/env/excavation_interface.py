"""
GeoCryo-Dig shared train/eval excavation interface
===================================================
Single source of truth for everything the learned controllers see and command. It is imported by
BOTH the PPO trainer (``brain/train_ppo.py`` via ``env/excavation_env.py``) and the benchmark
(``run_paper_benchmarks.py``), so training and evaluation cannot drift apart:

  build_observation(...)      exact normalised observation vector (schema: OBS_SCHEMA)
  map_policy_action(a, d_tgt) exact policy output (a1, a2) -> (omega_nom, d_nom)
  boom_servo_rate / apply_boom_servo
                              exact rate-limited boom servo d_dot = clip((d_tgt - d)/0.1, -0.10, 0.05)
  ExcavationPlant             the batched closed-loop plant (coupled rover dynamics, planar-wedge cutting
                              forces, terrain inventory, thermal column, noisy sensors) together with the
                              online estimators (ThermocoupleMHE, TorqueResistanceObserver) and the
                              2-control TorqueThermalQPCBF. ``sense()`` produces the measurements, estimates
                              and observation of the current step; ``actuate(omega, d_dot)`` advances the
                              physics by one control step.

The per-step physics of ``ExcavationPlant`` is the plant of ``run_paper_benchmarks.evaluate_batch``
moved here verbatim (same operations in the same order, same random-number consumption), so the
benchmark numbers of the non-learned controllers are unchanged by the refactor.
"""
import math
from typing import Dict, Optional

import torch

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    MOTOR_STALL_TORQUE,
    DRUM_RADIUS,
    DRUM_WIDTH,
    LUNAR_G,
)
from geocryo_robot.physics.regolith_callback import TerrainInventory
from geocryo_robot.physics.rover_dynamics import (RoverDynamics, PowerBudgetLogger, DRUM_X_REF, PAYLOAD_CAP_KG,
                                                  OMEGA_MIN_EXC, OMEGA_CMD_ZERO)
from geocryo_robot.thermo.cryo_thermodynamics import ThermalColumn, R_GAS, M_H2O, CP_REGOLITH, CP_ICE
from geocryo_robot.brain.safety_shield import (
    TorqueResistanceObserver, TorqueThermalQPCBF, TorqueThermalCBFParams,
)
from geocryo_robot.brain.latent_identifier import NoisySensorModel, ThermocoupleMHE

# ---------------------------------------------------------------------------
#  Plant / actuator constants (shared by every controller, training and evaluation)
# ---------------------------------------------------------------------------
CONTACT_AREA = 0.08          # m^2, thermal-column footprint
FRICTION_HEAT_FRACTION = 0.85
# Frictional heating of the cut face from the signed mechanical work each drum does on the soil
#   q_j = eta max(tau_j omega_j - F_x,j v_x, 0) / A_contact        (F_x,j = soil force on drum j, + forward)
# (RoverDynamics.step, P_soil_d). The front drum's forward push (F_x > 0) propels the rover and is not heat; the rear
# drum and a dragged drum (F_x < 0) add |F_x| v_x. One partition coefficient eta = eta_cut = eta_slide =
# FRICTION_HEAT_FRACTION.
ETA_CUT = FRICTION_HEAT_FRACTION
ETA_SLIDE = FRICTION_HEAT_FRACTION
# Visual-odometry / chassis-speed measurement v_odo = v_x + N(0, sigma_v^2), drawn from
# a dedicated generator seeded with the sensor-noise seed (torch.initial_seed() after the benchmark's
# torch.manual_seed(noise_seed)), so the existing torque / encoder / IMU / thermocouple noise streams are unchanged
V_ODO_NOISE_STD = 0.02      # m/s
L_FOOT = CONTACT_AREA / DRUM_WIDTH   # m, footprint length along the travel (0.2286 m): column refresh rate v_x / L_FOOT

D_DOT_MIN, D_DOT_MAX = -0.10, 0.05   # m/s retract / plunge limits
BOOM_TAU = 0.10                      # s, servo time constant
D_MAX = 0.06                         # m, maximum boom depth
OMEGA_MAX = 24.0                     # rad/s

# QP-CBF design parameters (fixed before any benchmark run)
TAU_SAFE = 120.0             # N m, 80% of the 150 N m stall torque
K_UNC = 2.0                  # torque-residual sigma multiplier
# Torque-residual floor (= torque-sensor sigma) and cap k_unc sigma_tau <= 0.85 tau_safe
SIGMA_TAU_FLOOR = 2.0                        # N m
SIGMA_TAU_CAP = 0.85 * TAU_SAFE / K_UNC      # N m (51)
GAMMA_TAU = 10.0             # 1/s
GAMMA_T = 0.5                # 1/s
RHO_NOMINAL = 1650.0         # kg/m^3, mid-range prior bulk density
W_I_NOMINAL = 0.105          # mid-range prior ice fraction (heat capacity of the thermal model)

# Regime definitions. T_safe = T_limit - 10 K in both regimes.
REGIMES = {
    1: {"name": "Regime 1 (PSR, 77.2-115 K)", "dt": 1.0 / 60.0, "n_steps": 300, "travel_per_step": 0.005,
        "T_limit": 165.0, "T_safe": 155.0, "heuristic_T": 115.0, "pid_T_set": 130.0, "oracle_T_ref": 150.0},
    2: {"name": "Regime 2 (warm rim / sustained excavation, 175-205 K)", "dt": 0.05, "n_steps": 600,
        # v_cmd = 0.06 m/s: commanded stroke 1.80 m < 2.07 m drum separation, so
        # the rear drum cannot enter the front drum's trench at the commanded speed
        "travel_per_step": 0.003,
        "T_limit": 220.0, "T_safe": 210.0, "heuristic_T": 210.0, "pid_T_set": 210.0, "oracle_T_ref": 210.0},
}

# ---------------------------------------------------------------------------
#  Observation schema (exact; checkpoints store it and the tests compare it)
# ---------------------------------------------------------------------------
# (name, unit, transform). Every feature is (raw - offset) / scale unless the transform says log1p.
OBS_SCHEMA = (
    {"name": "noisy_drum_torque", "unit": "N m", "source": "NoisySensorModel torque, drum 1", "offset": 0.0, "scale": 50.0},
    {"name": "encoder_speed", "unit": "rad/s", "source": "NoisySensorModel encoder, drum 1", "offset": 0.0, "scale": 15.0},
    {"name": "imu_pitch", "unit": "rad", "source": "NoisySensorModel IMU pitch (coupled rover dynamics)", "offset": 0.0, "scale": 0.01},
    {"name": "imu_pitch_rate", "unit": "rad/s", "source": "NoisySensorModel IMU pitch rate", "offset": 0.0, "scale": 0.05},
    {"name": "lagged_thermocouple", "unit": "K", "source": "NoisySensorModel lagged blade thermocouple, drum 1", "offset": 150.0, "scale": 50.0},
    {"name": "cumulative_escaped_vapor", "unit": "ug", "source": "ThermalColumn M_escape x contact area (both drums)",
     "transform": "log1p", "offset": 0.0, "scale": 5.0},
    {"name": "commanded_target_depth", "unit": "m", "source": "mission depth target d_tgt", "offset": 0.0, "scale": 0.05},
    {"name": "thermal_margin", "unit": "K", "source": "regime T_safe - lagged thermocouple", "offset": 0.0, "scale": 25.0},
)
OBS_NAMES = tuple(f["name"] for f in OBS_SCHEMA)
OBS_DIM = len(OBS_SCHEMA)

ACTION_SCHEMA = {
    "action_dim": 2,
    "clip": [-1.0, 1.0],
    "a1": "omega_nom = clamp(14 + 10 * clip(a1, -1, 1), 4, 24) rad/s (drum speed command)",
    "a2": "d_nom = clamp(d_tgt * (0.6 + 0.4 * clip(a2, -1, 1)), 0.005, 0.06) m (boom depth target)",
    "boom": "d_dot = clip((d_nom - d) / 0.10, -0.10, 0.05) m/s (rate-limited servo), d <- clamp(d + d_dot dt, 0, 0.06)",
}
ACTION_DIM = ACTION_SCHEMA["action_dim"]
OMEGA_NOM_CENTER, OMEGA_NOM_HALF, OMEGA_NOM_MIN = 14.0, 10.0, 4.0
DEPTH_FRAC_CENTER, DEPTH_FRAC_HALF, D_NOM_MIN = 0.6, 0.4, 0.005


def build_observation(torque_meas: torch.Tensor, omega_meas: torch.Tensor, pitch_meas: torch.Tensor,
                      pitch_rate_meas: torch.Tensor, T_thermocouple: torch.Tensor, escaped_g: torch.Tensor,
                      d_target: torch.Tensor, T_safe) -> torch.Tensor:
    """Exact observation vector [B, OBS_DIM] (see OBS_SCHEMA). All inputs are [B] measurements:
    noisy drum-1 torque (N m), encoder speed (rad/s), IMU pitch (rad) and pitch rate (rad/s), lagged
    thermocouple (K), cumulative escaped vapor (g, both drums), depth target (m); T_safe is the regime's
    thermal safety level (K, scalar or [B])."""
    escaped_ug = torch.clamp(escaped_g, min=0.0) * 1e6
    raw = (torque_meas, omega_meas, pitch_meas, pitch_rate_meas, T_thermocouple, escaped_ug, d_target,
           T_safe - T_thermocouple)
    feats = []
    for f, x in zip(OBS_SCHEMA, raw):
        if f.get("transform") == "log1p":
            x = torch.log1p(x)
        feats.append((x - f["offset"]) / f["scale"])
    return torch.stack(feats, dim=1).float()


def map_policy_action(raw_action: torch.Tensor, d_tgt: torch.Tensor):
    """Exact mapping of the policy output (a1, a2) [B, 2] to (omega_nom [B] rad/s, d_nom [B] m)."""
    a = torch.clamp(raw_action, -1.0, 1.0)
    omega_nom = torch.clamp(OMEGA_NOM_CENTER + OMEGA_NOM_HALF * a[:, 0], min=OMEGA_NOM_MIN, max=OMEGA_MAX)
    d_nom = torch.clamp(d_tgt * (DEPTH_FRAC_CENTER + DEPTH_FRAC_HALF * a[:, 1]), min=D_NOM_MIN, max=D_MAX)
    return omega_nom, d_nom


def boom_servo_rate(d_curr: torch.Tensor, d_target: torch.Tensor) -> torch.Tensor:
    """Depth target -> depth-rate command of the rate-limited boom (all controllers)."""
    return torch.clamp((d_target - d_curr) / BOOM_TAU, min=D_DOT_MIN, max=D_DOT_MAX)


def integrate_boom(d_curr: torch.Tensor, d_dot: torch.Tensor, dt: float) -> torch.Tensor:
    """Boom depth after one control step with depth rate d_dot."""
    return torch.clamp(d_curr + d_dot * dt, min=0.0, max=D_MAX)


def apply_boom_servo(d_curr: torch.Tensor, d_target: torch.Tensor, dt: float):
    """Exact rate-limited boom servo: returns (d_dot, d_next) with
    d_dot = clip((d_target - d_curr) / 0.1, -0.10, 0.05) and d_next = clamp(d_curr + d_dot dt, 0, 0.06)."""
    d_dot = boom_servo_rate(d_curr, d_target)
    return d_dot, integrate_boom(d_curr, d_dot, dt)


def policy_nominal(policy, obs: torch.Tensor, hx, d_target: torch.Tensor, deterministic: bool = True):
    """Deterministic (benchmark) policy step through the shared action map: (omega_nom, d_nom, hx, raw)."""
    with torch.no_grad():
        act, _, _, hx = policy.forward_step(obs, hx, deterministic=deterministic)
    omega_nom, d_nom = map_policy_action(act, d_target)
    return omega_nom, d_nom, hx, act


_MODEL_CONSTS: Dict[str, Dict[str, float]] = {}


def controller_model_constants(device) -> Dict[str, float]:
    """
    Model knowledge available to the QP-CBF (no scenario ground truth):
      k_c, k_g  torque per (Pa m) and per (kg/m^3 m^2) from Eq. (fee) with the nominal blade geometry
      kappa_T   surface heating rate per unit tau*omega, from the column's surface-cell geometry with
                nominal Hayne surface density and the prior mid-range ice fraction W_I_NOMINAL.
    """
    key = str(device)
    if key not in _MODEL_CONSTS:
        one = torch.ones(1, device=device)
        P_c, _, _, _ = compute_cutting_force_vectorized(alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0,
                                                        cohesion=one, bulk_density=0 * one, cut_depth=one,
                                                        gravity=LUNAR_G, device=device)
        P_g, _, _, _ = compute_cutting_force_vectorized(alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0,
                                                        cohesion=0 * one, bulk_density=one, cut_depth=one,
                                                        gravity=LUNAR_G, device=device)
        col = ThermalColumn(num_envs=1, num_drums=1, n_z=16, device=device)
        C0 = float(col.rho_b[0, 0, 0]) * (CP_REGOLITH + W_I_NOMINAL * CP_ICE)
        dz0 = float(col.dz[0])
        _MODEL_CONSTS[key] = {
            "k_c": float(P_c) * DRUM_RADIUS,
            "k_g": float(P_g) * DRUM_RADIUS,
            "rho_nominal": RHO_NOMINAL,
            "kappa_T": FRICTION_HEAT_FRACTION / (CONTACT_AREA * C0 * dz0),
            "surface_cell_dz_m": dz0,
            "surface_volumetric_heat_capacity_J_m3K": C0,
        }
    return _MODEL_CONSTS[key]


SCENARIO_KEYS = ("T0", "w0", "c_dry", "d_target", "rho", "cobble_x", "cobble_mult", "cobble_dx")


def scenario_tensors(scenarios_batch: list, strength_model, bts_ref, device, enable_rover_dynamics: bool = True):
    """Benchmark scenario dicts -> the tensor dict consumed by ExcavationPlant (same conversions as before)."""
    T0 = torch.tensor([s["ambient_temp"] for s in scenarios_batch], device=device, dtype=torch.float32)
    w0 = torch.tensor([s["ice_content"] for s in scenarios_batch], device=device, dtype=torch.float32)
    if "cohesion_initial" in scenarios_batch[0]:
        # Regime 2: c_dry chosen so that the effective cohesion at (T_0, w_0) equals c_0
        c0 = torch.tensor([s["cohesion_initial"] for s in scenarios_batch], device=device, dtype=torch.float32)
        c_dry = c0 * bts_ref / strength_model.compute_bts(T0, w0)
    else:
        c_dry = torch.tensor([s["cohesion_dry"] for s in scenarios_batch], device=device, dtype=torch.float32)
    return {
        "T0": T0, "w0": w0, "c_dry": c_dry,
        "d_target": torch.tensor([s["cut_depth_target"] for s in scenarios_batch], device=device, dtype=torch.float32),
        "rho": torch.tensor([s["bulk_density"] for s in scenarios_batch], device=device, dtype=torch.float32),
        "cobble_x": torch.tensor([s["cobble_x"] for s in scenarios_batch], device=device, dtype=torch.float32),
        "cobble_mult": torch.tensor([s["cobble_intensity"] for s in scenarios_batch], device=device, dtype=torch.float32),
        "cobble_dx": torch.tensor([s.get("cobble_dx", 0.0) if enable_rover_dynamics else 0.0 for s in scenarios_batch],
                                  device=device, dtype=torch.float32),
    }


class ExcavationPlant:
    """Batched closed-loop excavation plant + online estimators + QP-CBF (shared by training and evaluation).

    Usage per control step:  s = plant.sense();  <controller uses s["obs"], estimates>;  plant.actuate(omega, d_dot)
    """

    def __init__(self, scen: Dict[str, torch.Tensor], regime: dict, strength_model, bts_ref, device,
                 enable_rover_dynamics: bool = True, thermal_column_cls=ThermalColumn,
                 log_qp_infeasible: bool = True):
        self.device = device
        self.regime = regime
        self.strength_model, self.bts_ref = strength_model, bts_ref
        self.dt, self.n_steps, self.travel = regime["dt"], regime["n_steps"], regime["travel_per_step"]
        dt = self.dt
        self.v_travel = self.travel / dt
        B = scen["T0"].shape[0]
        self.B = B
        self.env_ids = torch.arange(B, device=device)
        self.mc = controller_model_constants(device)
        mc = self.mc

        T0, w0 = scen["T0"], scen["w0"]
        self.T0 = T0
        self.w0 = w0
        T_init = T0.double().view(B, 1, 1).expand(B, 2, 16)
        w_ice = w0.double().view(B, 1, 1).expand(B, 2, 16)
        self.c_dry, self.d_target, self.rho = scen["c_dry"], scen["d_target"], scen["rho"]
        self.rho_b = torch.stack([self.rho, self.rho], dim=1)
        self.cobble_x, self.cobble_mult = scen["cobble_x"], scen["cobble_mult"]
        self.rover = RoverDynamics(B, device=device, dtype=torch.float32) if enable_rover_dynamics else None
        self.cobble_dx = scen["cobble_dx"] if enable_rover_dynamics else torch.zeros_like(scen["cobble_dx"])
        self.power_log = PowerBudgetLogger(B, device=device) if self.rover is not None else None
        self.pitch_peak = torch.zeros(B, device=device)
        self.pitch_rate_peak = torch.zeros(B, device=device)
        self.slip_sum = torch.zeros(B, device=device)
        self.slip_peak = torch.zeros(B, device=device)
        self.tip_min = torch.full((B,), float("inf"), device=device)
        self.liftoff_steps = torch.zeros(B, device=device)
        self.min_axle_load = torch.full((B,), float("inf"), device=device)   # N, unilateral (>= 0)
        self.ax_abs_max = torch.zeros(B, device=device)                      # m/s^2, max |dv_x/dt| (sub-steps)
        self.skid_peak = torch.zeros(B, device=device)
        # Thermal guards (sticky per episode, from the thermal column)
        self.phase_change_violation = torch.zeros(B, dtype=torch.bool, device=device)
        self.overburden_exceeded = torch.zeros(B, dtype=torch.bool, device=device)
        self.last_torque_d = torch.zeros(B, 2, device=device)
        self.last_omega_d = torch.zeros(B, 2, device=device)

        col = thermal_column_cls(num_envs=B, num_drums=2, n_z=16, device=device)
        col.T = T_init.clone()
        col.w_i = w_ice.clone()
        col._compute_derived()
        col.reset_reference()          # open-system mass / enthalpy bookkeeping starts from the scenario state
        self.col = col

        # x range covers both drums of the centreline layout (rear drum starts ~1.04 m behind the origin,
        # front drum ends ~1.04 m ahead of the 3 m Regime 2 travel)
        self.terrain = TerrainInventory(num_envs=B, x_range=(-3.0, 5.0), device=device)
        self.half_cells = max(1, int((DRUM_WIDTH / 2.0) / self.terrain.res))
        self.W_foot = (2 * self.half_cells + 1) * self.terrain.res    # m, width of terrain cells removed
        self.dx_cell = self.terrain.res                                # m, cell length along travel

        self.sensor = NoisySensorModel(num_envs=B, num_drums=2, dt=dt, device=device)
        self.odo_seed = int(torch.initial_seed())
        self.odo_gen = torch.Generator(device=device)
        self.odo_gen.manual_seed(self.odo_seed)
        self.sensor.T_sensor[:] = T0.unsqueeze(1)                     # thermocouple starts in equilibrium
        self.mhe = ThermocoupleMHE(num_envs=B, dt=dt, device=device)
        self.mhe.reset(self.sensor.idle_thermocouple(T0, self.mhe.N + 1))     # pre-contact readings, same sensor noise
        self.observer = TorqueResistanceObserver(B, k_c=mc["k_c"], k_g=mc["k_g"], rho_nom=mc["rho_nominal"],
                                                 dt=dt, device=device, sigma_floor=SIGMA_TAU_FLOOR,
                                                 sigma_cap=SIGMA_TAU_CAP)
        self.qp = TorqueThermalQPCBF(B, TorqueThermalCBFParams(
            tau_safe=TAU_SAFE, k_unc=K_UNC, gamma_tau=GAMMA_TAU, T_safe=regime["T_safe"], gamma_T=GAMMA_T,
            kappa_T=mc["kappa_T"], d_dot_min=D_DOT_MIN, d_dot_max=D_DOT_MAX, omega_max=OMEGA_MAX), dt=dt,
            device=device, log_infeasible=log_qp_infeasible)

        self.E_mech = torch.zeros(B, device=device)
        # Electrical energy breakdown (J) and heat partition (J deposited into the columns)
        self.E_elec = torch.zeros(B, device=device)
        self.E_drum_elec = torch.zeros(B, device=device)
        self.E_wheel_elec = torch.zeros(B, device=device)
        self.E_boom_elec = torch.zeros(B, device=device)
        self.E_avionics = torch.zeros(B, device=device)
        self.Q_cut_J = torch.zeros(B, device=device)
        self.Q_slide_J = torch.zeros(B, device=device)          # signed
        # Rover-level mechanical energy balance (J, float64): deposited heat, work on the soil (before eta) and
        # the part removed by max(., 0), signed wheel work T v_w, slip / rolling losses, kinetic, boom
        for k in ("Q_soil_J", "E_soil_J", "E_soil_clip_J", "E_wheel_mech", "E_wheel_slip", "E_rolling", "E_kinetic",
                  "E_v_floor", "E_boom_mech"):
            setattr(self, k, torch.zeros(B, device=device, dtype=torch.float64))
        # Drum payload: regolith retained in each drum, capped at PAYLOAD_CAP_KG
        self.payload = torch.zeros(B, 2, device=device)
        self.spilled_g = torch.zeros(B, device=device)
        self.fill_cap_step = torch.full((B, 2), -1, dtype=torch.long, device=device)
        self.dragged_steps = torch.zeros(B, device=device)
        self.motor_off_steps = torch.zeros(B, device=device)
        self.last_omega_cmd = torch.zeros(B, device=device)
        self.M_exc_g = torch.zeros(B, device=device)
        self.M_water_g = torch.zeros(B, device=device)
        self.stalls = torch.zeros(B, device=device)
        self.overtemps = torch.zeros(B, device=device)
        self.P_vap_max = torch.zeros(B, device=device, dtype=torch.float64)
        self.T_surf_max = torch.zeros(B, device=device)

        self.depth = torch.zeros(B, device=device)          # boom (face) depth, measured by the boom encoder
        self.last_torque = torch.zeros(B, device=device)
        self.last_omega = torch.zeros(B, device=device)
        self.k = 0
        self.s: Optional[dict] = None

    # ------------------------------------------------------------------
    def escaped_g(self) -> torch.Tensor:
        return (self.col.M_escape.sum(dim=-1) * CONTACT_AREA * 1000.0).float()

    def sense(self) -> dict:
        """Measurements, estimates and the shared observation of the current step (privileged truth is
        stored alongside for the reference/ablation controllers and the trace, never in the observation)."""
        B, device, rover, col = self.B, self.device, self.rover, self.col
        x_pos = self.k * self.travel
        x_vec = rover.x.clone() if rover is not None else torch.full((B,), x_pos, device=device)
        T_surf = col.T[:, 0, 0].float()
        # SAFETY METRICS use the hotter of the two drum faces (the rear drum can overheat alone, e.g. while the front
        # drum is stalled); the controller inputs below keep the front-face temperature (sensor suite unchanged)
        T_hot = col.T[:, :, 0].amax(dim=1).float()
        self.T_surf_max = torch.maximum(self.T_surf_max, T_hot)
        ice_surf = col.w_i[:, 0, 0].float()
        bts_val = self.strength_model.compute_bts(T_surf, ice_surf)

        if rover is not None:
            # RASSOR 2.0 centreline layout: the cobble sits at the world position where the FRONT drum
            # (drum 1) meets it when the rover origin is at cobble_x (drum at its 45 mm reference offset). Each drum
            # meets it at its own world position, so the REAR drum (drum 2) reaches it only after the rover has
            # travelled the drum separation (~2.07 m) further; cobble_dx is not used by this layout.
            drum_x = x_vec.unsqueeze(1) + rover.drum_x_offsets()                    # [B, 2] world x of the drums
            X_c = (self.cobble_x + DRUM_X_REF[0]).unsqueeze(1)
            hit = (torch.abs(drum_x - X_c) < 0.04).float()
            cobble_hit, cobble_hit2 = hit[:, 0], hit[:, 1]
        else:
            drum_x = torch.stack([x_vec, x_vec], dim=1)
            # prescribed-kinematics plant (original benchmark): drum 1 at cobble_x, drum 2 cobble_dx later
            cobble_hit = (torch.abs(x_vec - self.cobble_x) < 0.04).float()
            cobble_hit2 = (torch.abs(x_vec - (self.cobble_x + self.cobble_dx)) < 0.04).float()
        c_dyn1 = self.c_dry * (bts_val / self.bts_ref) * (1.0 + (self.cobble_mult - 1.0) * cobble_hit)
        c_dyn2 = self.c_dry * (bts_val / self.bts_ref) * (1.0 + (self.cobble_mult - 1.0) * cobble_hit2)
        c_dyn = torch.maximum(c_dyn1, c_dyn2)      # true (privileged) cohesion of the more loaded drum

        if rover is not None:
            pitch_true, rate_true = rover.theta, rover.theta_dot
        else:
            pitch_true, rate_true = torch.zeros(B, device=device), torch.zeros(B, device=device)
        meas = self.sensor.measure(
            self.last_torque_d,
            self.last_omega_d,
            pitch_true,
            rate_true,
            torch.stack([T_surf, T_surf], dim=1),
        )
        v_true = rover.v_x if rover is not None else torch.full((B,), self.travel / self.dt, device=device)
        meas["v_odo"] = v_true.float() + V_ODO_NOISE_STD * torch.randn(B, device=device, generator=self.odo_gen)
        T_tc = meas["T_sensor"][:, 0]
        T_hat = self.mhe.update(T_tc)
        # measured torque of the previous step was produced at the current boom depth. A drum commanded to
        # stop carries no motor torque, so such steps carry no cohesion information and are skipped
        motor_was_on = (self.last_omega_cmd.abs() > OMEGA_CMD_ZERO) | (self.k == 0)
        c_hat, sigma_tau = self.observer.update(meas["torque"][:, 0], self.depth, valid=motor_was_on)
        escaped_g = self.escaped_g()
        obs = build_observation(meas["torque"][:, 0], meas["omega"][:, 0], meas["pitch"], meas["pitch_rate"],
                                T_tc, escaped_g, self.d_target, self.regime["T_safe"])
        self.s = {
            "obs": obs, "meas": meas, "T_tc": T_tc, "T_hat": T_hat, "c_hat": c_hat, "sigma_tau": sigma_tau,
            "x_vec": x_vec, "T_surf": T_surf, "T_hot": T_hot, "ice_surf": ice_surf, "cobble_hit": cobble_hit,
            "cobble_hit2": cobble_hit2, "drum_x": drum_x, "c_dyn1": c_dyn1, "c_dyn2": c_dyn2, "c_dyn": c_dyn,
            "depth": self.depth, "d_target": self.d_target, "escaped_g": escaped_g,
            "N_true": self.true_axle_loads(),
        }
        return self.s

    def true_axle_loads(self) -> torch.Tensor:
        """TRUE current axle loads [B, 2] (front, rear) of the plant (privileged; oracle / evaluation only)."""
        if self.rover is None:
            return torch.full((self.B, 2), float("nan"), device=self.device)
        if self.rover.last:
            return torch.stack([self.rover.last["N_front"], self.rover.last["N_rear"]], dim=-1).float()
        ref = self.rover.ref
        return torch.tensor([[ref["N_f"], ref["N_r"]]], device=self.device).expand(self.B, 2).clone()

    def qp_filter(self, u_nom: torch.Tensor, c_in=None, s_in=None, T_in=None, tau_meas=None):
        """QP-CBF on u_nom = [d_dot_nom, omega_nom]; default inputs are the online estimates only.
        The torque barrier also takes the raw drum-1 torque sensor reading tau_m of this step
        (h_tau = tau_safe - max(tau_pred + k_unc sigma, tau_m)), so a cobble spike is answered on the same step."""
        s = self.s
        c_in = s["c_hat"] if c_in is None else c_in
        s_in = s["sigma_tau"] if s_in is None else s_in
        T_in = s["T_hat"] if T_in is None else T_in
        tau_meas = s["meas"]["torque"][:, 0] if tau_meas is None else tau_meas
        return self.qp.filter(u_nom, self.depth, c_in, s_in, T_in, self.observer, tau_meas=tau_meas)

    def actuate(self, omega: torch.Tensor, d_dot: torch.Tensor) -> dict:
        """Advance the physics by one control step with drum speed command omega [B] and boom rate d_dot [B]."""
        s = self.s
        B, device, rover, col, dt = self.B, self.device, self.rover, self.col, self.dt
        T_surf, ice_surf, x_vec = s["T_surf"], s["ice_surf"], s["x_vec"]
        escaped_before = s["escaped_g"]
        ro = None

        depth_old = self.depth
        self.depth = integrate_boom(self.depth, d_dot, dt)
        depth = self.depth
        cohesion_t = torch.stack([s["c_dyn1"], s["c_dyn2"]], dim=1)

        def fee(face):
            """Planar-wedge resultant [B, 2] at face depths [B, 2] in the soil state of this step."""
            return compute_cutting_force_vectorized(alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0, cohesion=cohesion_t,
                                                    bulk_density=self.rho_b, cut_depth=face, gravity=LUNAR_G,
                                                    device=device)[0]

        if rover is not None:
            # actual depth of each drum bottom below the ORIGINAL surface: boom depth corrected by the chassis pitch and
            # heave of the coupled model (nose-down pitch deepens the front drum and lifts the rear drum); a retracted
            # boom, depth = 0, is clear of the soil (rover.drum_cut_depths). Face depth actually
            # in soil: the drum enters the cell ahead of it; the rear drum trails in the front drum's trench once it
            # reaches it (TerrainInventory elevation h <= 0 where already cut; the terrain is updated once per step).
            # Cut depths, FEE resultants and the drum motor are re-evaluated at every rover integration
            # sub-step from the current pitch / heave / boom angle (RoverDynamics.step, cut=...); d_cut_d and face_t are
            # the end-of-step values, the excavated depth, heat and energy use the sub-step means.
            ix_ahead, iy0 = self.terrain._pos_to_idx(s["drum_x"] + self.terrain.res,
                                                      torch.zeros_like(s["drum_x"]))
            h_ahead = self.terrain.h_terrain[self.env_ids.unsqueeze(1), ix_ahead, iy0]
            ro = rover.step_from_wedge(None, omega, depth, self.v_travel, dt, payload=self.payload,
                                       cut={"wedge_fn": fee, "h_ahead": h_ahead, "depth_old": depth_old})
            d_cut_d, face_t, P_min = ro["d_cut_end"], ro["face_depth_end"], ro["P_wedge"]
        else:
            d_cut_d = torch.stack([depth, depth], dim=1)
            face_t = d_cut_d
            P_min = fee(face_t)
        d_cut = d_cut_d[:, 0]
        if rover is not None:
            stall_mask = ro["stalled"].any(dim=1)          # a stall of either drum is a stall step
            self.dragged_steps += ro["dragged"].any(dim=1).float()
            self.motor_off_steps += (~ro["motor_on"]).any(dim=1).float()
            self.stalls += stall_mask.float()
            actual_omega_d = ro["omega_act"]
            self.last_torque_d = ro["tau_drum"]
            actual_omega, self.last_torque = actual_omega_d[:, 0], self.last_torque_d[:, 0]
            self.last_omega_d = actual_omega_d
            self.last_omega = actual_omega
            # excavated mass is credited strictly only while the drum rotates (omega > omega_min); a stationary
            # (stalled / commanded-off) drum dragged through the cut ploughs the soil but excavates nothing:
            # exc_depth_d = mean d_cut x clip(mean omega r / mean v_x, 0, 1), credited if mean omega > omega_min
            # (step means over the rover sub-steps; ro["omega_act"] / ro["tau_drum"] are those step means)
            exc_depth_d = ro["d_exc"]
            # signed work balance on the soil: q_cut = shaft part, q_slide = the SIGNED translational part
            # (< 0 for a drum that propels the rover); their sum eta P_soil >= 0 is what is deposited
            q_soil = ETA_CUT * ro["P_soil_d"]
            q_cut = ETA_CUT * ro["P_drum_mech_d"]
            q_slide = q_soil - q_cut
            q_surface = (q_soil / CONTACT_AREA).double()
            self.Q_soil_J += q_soil.double().sum(dim=1) * dt
            self.E_soil_J += ro["P_soil_d"].double().sum(dim=1) * dt
            self.E_soil_clip_J += ro["P_soil_clip_d"].double().sum(dim=1) * dt
            self.E_wheel_mech += ro["P_wheel_mech_signed"].double() * dt
            self.E_wheel_slip += ro["P_wheel_slip_loss"].double() * dt
            self.E_rolling += ro["P_rolling_loss"].double() * dt
            self.E_kinetic += ro["P_kinetic"].double() * dt
            self.E_v_floor += ro["P_v_floor"].double() * dt
            self.E_boom_mech += ro["P_boom_mech"].double() * dt
            self.Q_cut_J += q_cut.sum(dim=1) * dt
            self.Q_slide_J += q_slide.sum(dim=1) * dt
            self.last_q_slide = q_slide
            self.power_log.update(ro["P_elec"])
            self.E_elec += ro["P_elec"] * dt
            self.E_drum_elec += ro["P_drum_elec"] * dt
            self.E_wheel_elec += ro["P_wheel_elec"] * dt
            self.E_boom_elec += ro["P_boom_elec"] * dt
            self.E_avionics += ro["P_avionics"] * dt
            self.pitch_peak = torch.maximum(self.pitch_peak, ro["theta"].abs())
            self.pitch_rate_peak = torch.maximum(self.pitch_rate_peak, ro["theta_dot"].abs())
            self.slip_sum += ro["slip"]
            self.slip_peak = torch.maximum(self.slip_peak, ro["slip"])
            self.tip_min = torch.minimum(self.tip_min, ro["tip_margin"])
            self.liftoff_steps += ro["wheel_liftoff"].float()
            self.min_axle_load = torch.minimum(self.min_axle_load, ro["min_axle_load_N"])
            self.ax_abs_max = torch.maximum(self.ax_abs_max, ro["a_x_abs_max"])
            self.skid_peak = torch.maximum(self.skid_peak, ro["skid"])
        else:
            tau_resist = P_min[:, 0] * DRUM_RADIUS
            stall_mask = tau_resist >= MOTOR_STALL_TORQUE
            self.stalls += stall_mask.float()
            torque_factor = torch.clamp(1.0 - tau_resist / MOTOR_STALL_TORQUE, min=0.0)
            actual_omega = torch.where(stall_mask, torch.zeros_like(omega), omega * torque_factor)
            self.last_torque = torch.minimum(tau_resist, torch.tensor(MOTOR_STALL_TORQUE, device=device))
            self.last_omega = actual_omega
            self.last_torque_d = torch.stack([self.last_torque, self.last_torque], dim=1)
            self.last_omega_d = torch.stack([self.last_omega, self.last_omega], dim=1)
            # cutting requires drum tip speed >= travel speed; a stalled drum removes nothing
            cut_frac = torch.clamp(actual_omega * DRUM_RADIUS / self.v_travel, min=0.0, max=1.0)
            cut_frac_d = torch.stack([cut_frac, cut_frac], dim=1)
            q_friction = FRICTION_HEAT_FRACTION * self.last_torque * actual_omega / CONTACT_AREA
            q_surface = torch.stack([q_friction, q_friction], dim=1).double()

        if rover is not None:
            # each drum excavates its own cell of the centreline strip (actual depth = what is left of the cell)
            ad1 = self.terrain.excavate(self.env_ids, s["drum_x"][:, 0], torch.zeros(B, device=device),
                                        exc_depth_d[:, 0])
            ad2 = self.terrain.excavate(self.env_ids, s["drum_x"][:, 1], torch.zeros(B, device=device),
                                        exc_depth_d[:, 1])
            depth_removed = ad1 + ad2
            # drum payload: cut regolith enters the drum until its hopper is full; the rest spills back (not credited)
            m_cut_kg = torch.stack([ad1, ad2], dim=1) * self.rho.unsqueeze(1) * self.W_foot * self.dx_cell
            room = torch.clamp(PAYLOAD_CAP_KG - self.payload, min=0.0)
            m_cap_kg = torch.minimum(m_cut_kg, room)
            self.payload = self.payload + m_cap_kg
            self.spilled_g += (m_cut_kg - m_cap_kg).sum(dim=1) * 1000.0
            full = self.payload >= PAYLOAD_CAP_KG - 1e-9
            self.fill_cap_step = torch.where((self.fill_cap_step < 0) & full, torch.full_like(self.fill_cap_step, self.k),
                                             self.fill_cap_step)
            col.step(q_surface, dt, enable_sublimation=True, advect_rate=ro["v_act"].double() / L_FOOT,
                     T_in=self.T0, w_in=self.w0)
        else:
            actual_d = self.terrain.excavate(self.env_ids, x_vec, torch.zeros(B, device=device),
                                             d_cut * cut_frac_d[:, 0])
            depth_removed = 2.0 * actual_d
            m_cap_kg = None
            col.step(q_surface, dt, enable_sublimation=True)
        # Melt (273.15 K in an ice-bearing cell) = thermal phase-change violation; overburden flag
        self.phase_change_violation |= col.melt_exceeded.any(dim=1)
        self.overburden_exceeded |= col.overburden_exceeded.any(dim=1)

        # Pore vapor pressure (ideal gas on true pore density)
        P_v = (col.rho_v / col.epsilon_g) * R_GAS * torch.clamp(col.T, min=40.0) / M_H2O
        self.P_vap_max = torch.maximum(self.P_vap_max, P_v.amax(dim=(1, 2)))

        overtemp = s["T_hot"] > self.regime["T_limit"]         # hotter of the two drums
        self.overtemps += overtemp.float()
        P_drum_d = ro["P_drum_mech_d"] if ro is not None else self.last_torque_d * self.last_omega_d
        self.E_mech += P_drum_d.sum(dim=1) * dt                                     # both drums

        if m_cap_kg is not None:
            m_step_g = m_cap_kg.sum(dim=1) * 1000.0          # captured (credited) regolith only
        else:
            m_step_g = self.rho * depth_removed * self.W_foot * self.dx_cell * 1000.0
        self.last_omega_cmd = omega.detach().clone() if omega.dim() == 1 else omega[:, 0].detach().clone()
        self.M_exc_g += m_step_g
        water_step_g = m_step_g * ice_surf
        self.M_water_g += water_step_g
        self.k += 1
        escaped_after = self.escaped_g()
        return {
            "ro": ro, "d_cut": d_cut, "d_cut_d": d_cut_d, "face_d": face_t, "stall_mask": stall_mask, "actual_omega": actual_omega,
            "m_step_g": m_step_g, "water_step_g": water_step_g,
            # frictional heat deposited into the regolith this step (cutting + sliding work, J, both drums)
            "heat_step_J": (q_surface.sum(dim=1) * CONTACT_AREA * dt).float(),
            "escaped_step_g": escaped_after - escaped_before, "escaped_g": escaped_after,
            "overtemp": overtemp, "T_surf_before": T_surf, "T_surf_after": col.T[:, 0, 0].float(),
            "phase_change_violation": self.phase_change_violation.clone(),
            "overburden_exceeded": self.overburden_exceeded.clone(),
            "done": self.k >= self.n_steps,
        }

    def metrics(self) -> dict:
        """Per-episode metric arrays (identical definitions to the original evaluate_batch)."""
        escaped_g = self.escaped_g()
        M_water_g, M_exc_g, E_mech = self.M_water_g, self.M_exc_g, self.E_mech
        # f_loss is undefined when no water was excavated (ratio of two ~0 quantities)
        f_loss = torch.where(M_water_g > 0, escaped_g / torch.clamp(M_water_g + escaped_g, min=1e-12),
                             torch.full_like(escaped_g, float("nan")))
        T_ep = self.n_steps * self.dt
        nan = torch.full_like(E_mech, float("nan"))
        # Specific energy = TOTAL electrical energy (drums / eta_drive + wheels /
        # eta_mob + boom / eta_boom + 45 W avionics) per gram of regolith actually captured in the drums; the drum
        # mechanical-only figure (the pre-3A definition) is kept under its own key.
        e_spec = torch.where(M_exc_g > 0, self.E_elec / torch.clamp(M_exc_g, min=1e-9), nan) if self.rover is not None \
            else torch.where(M_exc_g > 0, E_mech / torch.clamp(M_exc_g, min=1e-9), nan)
        e_spec_mech = torch.where(M_exc_g > 0, E_mech / torch.clamp(M_exc_g, min=1e-9), nan)
        regolith_rate = M_exc_g / T_ep
        water_rate = M_water_g / T_ep
        return {"escaped_g": escaped_g, "f_loss": f_loss, "e_spec": e_spec, "e_spec_drum_mech": e_spec_mech,
                "regolith_rate_g_s": regolith_rate, "water_rate_g_s": water_rate,
                "throughput": water_rate}
