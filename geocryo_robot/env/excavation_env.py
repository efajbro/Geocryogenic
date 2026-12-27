"""
GeoCryo-Dig PPO training environment
=====================================
Vectorised two-regime training environment built on the SAME ``ExcavationPlant``, observation builder,
action map and boom servo as the benchmark (env/excavation_interface.py).

Domain randomisation: a fixed 50/50 mixture of
  Regime-1-like (PSR):        T_0 ~ U(77, 115) K,  60 Hz, 300 steps (5 s),  c_dry ~ U(1.0, 2.6) kPa
  Regime-2-like (warm rim):   T_0 ~ U(175, 205) K, 20 Hz, 600 steps (30 s), c_0 ~ U(4, 19) kPa
both with w_i ~ U(2, 19)%, d_tgt ~ U(30, 58) mm, rho ~ U(1450, 1850) kg/m^3, one cobble per cut at
x_c ~ U(0.30, 1.20) m with multiplier U(2.0, 3.8) and asymmetric drum-2 offset U(0.02, 0.05) m, and the
coupled rover dynamics ON (enable_rover_dynamics=True: real noisy IMU pitch and pitch rate in the
observation). The ranges enclose the benchmark ranges; scenarios are drawn from a private generator
seeded by the training seed (never from the benchmark seeds 2026/2027).

Each regime is one synchronous ExcavationPlant batch (all its envs start and end episodes together;
episodes end only at the fixed horizon). At the horizon the batch is re-sampled and ``done = 1`` is
returned for those envs.

Per-step reward (documented; physically grounded, all terms in physical units):
  r =  W_WATER   * water ice excavated this step [g]
     - W_STALL   * 1[drum torque >= 150 N m on either drum]              (motor stall step)
     - W_OVERT   * 1[T_surface > T_limit]                                 (success-criterion violation)
     - W_TEXCESS * max(0, T_surface - T_safe) [K]                         (approach to the thermal limit)
     - W_VAPOR   * Hertz-Knudsen water vapor escaped this step [mg]
     - W_HEAT    * Q_fric [J] * clip((T_surface,k - (T_safe - 20 K)) / 20 K, 0, 1)        (thermal budget)
     - W_CBF     * [1[QP-CBF intervened] + ||(u_safe - u_nom) / (0.05 m/s, 24 rad/s)||^2]   (cbf_rppo only)
with T_surface the true surface temperature after the step, Q_fric = 0.85 sum_j tau_j omega_j dt the frictional
heat the step's command deposits into the regolith, and T_surface,k the surface temperature when it is applied.
The thermal-budget term charges the *cause* of over-temperature at the step it is commanded: in low-conductivity
regolith the deposited heat lingers for hundreds of steps, far beyond the gamma = 0.99 credit horizon, so the
T_limit / T_safe terms alone arrive too late to be attributed to the heating command. It is zero when the surface
is more than 20 K below T_safe (all of Regime 1) and charges the full deposited energy at T_safe.
"""
from dataclasses import dataclass, asdict, field
from typing import Dict, Optional

import torch

from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
from geocryo_robot.env.excavation_interface import (
    ExcavationPlant, REGIMES, OBS_DIM, ACTION_DIM, map_policy_action, boom_servo_rate, D_DOT_MAX, OMEGA_MAX,
)

TRAIN_RANGES = {
    "common": {"ice_content": (0.02, 0.19), "cut_depth_target_m": (0.030, 0.058), "bulk_density": (1450.0, 1850.0),
               "cobble_x_m": (0.30, 1.20), "cobble_intensity": (2.0, 3.8), "cobble_dx_m": (0.02, 0.05)},
    1: {"ambient_temp_K": (77.0, 115.0), "cohesion_dry_Pa": (1000.0, 2600.0)},
    2: {"ambient_temp_K": (175.0, 205.0), "cohesion_initial_Pa": (4000.0, 19000.0)},
}


@dataclass
class RewardConfig:
    w_water: float = 0.01        # per g of water ice excavated
    w_stall: float = 1.0         # per stall step
    w_overtemp: float = 2.0      # per step above T_limit
    w_texcess: float = 0.2       # per K above T_safe per step (immediate signal for reactive throttling)
    w_vapor: float = 10.0        # per mg of escaped vapor (escape is O(0.1 mg) per warm-rim episode)
    w_heat: float = 0.002        # per J of frictional heat deposited at zero thermal margin
    heat_ramp_K: float = 20.0    # thermal-budget ramp width below T_safe
    w_cbf: float = 0.02          # QP-CBF intervention cost (cbf_rppo only)


def compute_reward(step_out: dict, regime: dict, cfg: RewardConfig, cbf_cost: Optional[torch.Tensor] = None):
    """Per-step reward from an ExcavationPlant.actuate() output (see module docstring)."""
    T_after = step_out["T_surf_after"]
    ramp = torch.clamp((step_out["T_surf_before"] - (regime["T_safe"] - cfg.heat_ramp_K)) / cfg.heat_ramp_K, 0.0, 1.0)
    r = (cfg.w_water * step_out["water_step_g"]
         - cfg.w_stall * step_out["stall_mask"].float()
         - cfg.w_overtemp * (T_after > regime["T_limit"]).float()
         - cfg.w_texcess * torch.clamp(T_after - regime["T_safe"], min=0.0)
         - cfg.w_vapor * step_out["escaped_step_g"] * 1e3
         - cfg.w_heat * step_out["heat_step_J"] * ramp)
    if cbf_cost is not None:
        r = r - cfg.w_cbf * cbf_cost
    return r


def sample_training_scenarios(regime_id: int, n: int, gen: torch.Generator, strength_model, bts_ref, device):
    """Draw n Regime-1-like or Regime-2-like training scenarios (tensor dict for ExcavationPlant)."""
    def U(lo_hi):
        lo, hi = lo_hi
        return (lo + (hi - lo) * torch.rand(n, generator=gen)).to(device=device, dtype=torch.float32)
    c, r = TRAIN_RANGES["common"], TRAIN_RANGES[regime_id]
    T0 = U(r["ambient_temp_K"])
    w0 = U(c["ice_content"])
    if regime_id == 1:
        c_dry = U(r["cohesion_dry_Pa"])
    else:
        c0 = U(r["cohesion_initial_Pa"])
        c_dry = c0 * bts_ref / strength_model.compute_bts(T0, w0)
    return {"T0": T0, "w0": w0, "c_dry": c_dry, "d_target": U(c["cut_depth_target_m"]), "rho": U(c["bulk_density"]),
            "cobble_x": U(c["cobble_x_m"]), "cobble_mult": U(c["cobble_intensity"]), "cobble_dx": U(c["cobble_dx_m"])}


def shared_control(plant: ExcavationPlant, raw_action: torch.Tensor, use_cbf: bool):
    """Policy output -> applied (omega, d_dot) through the shared action map, boom servo and (optionally) the
    online-estimate QP-CBF. Identical to the benchmark's C4 (use_cbf=False) / C5 (use_cbf=True) chain."""
    omega_nom, d_nom = map_policy_action(raw_action, plant.d_target)
    d_dot_nom = boom_servo_rate(plant.depth, d_nom)
    info = None
    if use_cbf:
        u_nom = torch.stack([d_dot_nom, omega_nom], dim=1)
        u, info = plant.qp_filter(u_nom)
        d_dot, omega = u[:, 0], u[:, 1]
    else:
        omega, d_dot = omega_nom, d_dot_nom
    return {"omega": omega, "d_dot": d_dot, "omega_nom": omega_nom, "d_nom": d_nom, "d_dot_nom": d_dot_nom,
            "qp_info": info}


def cbf_intervention_cost(ctrl: dict) -> torch.Tensor:
    info = ctrl["qp_info"]
    dev = torch.stack([(ctrl["d_dot"] - info["u_nom"][:, 0].float()) / D_DOT_MAX,
                       (ctrl["omega"] - info["u_nom"][:, 1].float()) / OMEGA_MAX], dim=1)
    return info["intervened"].float() + (dev ** 2).sum(dim=1)


class ExcavationTrainEnv:
    """Synchronous ExcavationPlant batches presented as one [num_envs] env: ``plants_per_regime`` batches per
    regime, half Regime 1 and half Regime 2. The batches of a regime are phase-staggered (batch j's first
    episode is truncated to (1 - j / plants_per_regime) of the horizon), so every PPO rollout mixes early-,
    mid- and late-episode states instead of one common episode phase."""

    def __init__(self, num_envs: int = 256, seed: int = 42, device="cpu", use_cbf: bool = False,
                 r1_fraction: float = 0.5, reward_cfg: Optional[RewardConfig] = None,
                 enable_rover_dynamics: bool = True, scenario_seed_offset: int = 100_003,
                 plants_per_regime: int = 2):
        self.num_envs, self.device, self.use_cbf = num_envs, device, use_cbf
        self.enable_rover_dynamics = enable_rover_dynamics
        self.reward_cfg = reward_cfg or RewardConfig()
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed) + scenario_seed_offset)
        n1 = int(round(num_envs * r1_fraction))
        self.slots = []                          # (regime id, batch size, stagger fraction)
        for rid, n in ((1, n1), (2, num_envs - n1)):
            k = max(1, min(plants_per_regime, n))
            sizes = [n // k + (1 if j < n % k else 0) for j in range(k)]
            self.slots += [(rid, sizes[j], j / k) for j in range(k)]
        self.sizes = [s[1] for s in self.slots]
        self.regime_ids = [s[0] for s in self.slots]
        self.strength_model = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=device)
        self.bts_ref = self.strength_model.compute_bts(torch.tensor(77.2, device=device),
                                                       torch.tensor(0.03, device=device))
        self.plants = [None] * len(self.slots)
        self.obs_dim, self.act_dim = OBS_DIM, ACTION_DIM
        self.episodes_started = [0] * len(self.slots)

    def make_plant(self, scen: Dict[str, torch.Tensor], regime_id: int, log_qp_infeasible: bool = False,
                   n_steps: Optional[int] = None):
        regime = REGIMES[regime_id] if n_steps is None else dict(REGIMES[regime_id], n_steps=n_steps)
        return ExcavationPlant(scen, regime, self.strength_model, self.bts_ref, self.device,
                               enable_rover_dynamics=self.enable_rover_dynamics,
                               log_qp_infeasible=log_qp_infeasible)

    def _new_plant(self, i: int, first: bool = False):
        rid, n, stagger = self.slots[i]
        scen = sample_training_scenarios(rid, n, self.gen, self.strength_model, self.bts_ref, self.device)
        n_steps = None
        if first and stagger > 0:
            n_steps = max(1, int(round(REGIMES[rid]["n_steps"] * (1.0 - stagger))))
        self.plants[i] = self.make_plant(scen, rid, n_steps=n_steps)
        self.episodes_started[i] += n

    def reset(self) -> torch.Tensor:
        obs = []
        for i in range(len(self.slots)):
            self._new_plant(i, first=True)
            obs.append(self.plants[i].sense()["obs"])
        return torch.cat(obs, dim=0)

    def step(self, raw_action: torch.Tensor):
        obs, rew, done = [], [], []
        info = {k: [] for k in ("stall", "water_g", "escaped_g", "overtemp", "cbf_intervened", "T_surf")}
        a0 = 0
        for i in range(len(self.slots)):
            plant, n = self.plants[i], self.sizes[i]
            a = raw_action[a0:a0 + n]
            a0 += n
            ctrl = shared_control(plant, a, self.use_cbf)
            o = plant.actuate(ctrl["omega"], ctrl["d_dot"])
            cost = cbf_intervention_cost(ctrl) if self.use_cbf else None
            rew.append(compute_reward(o, plant.regime, self.reward_cfg, cost))
            info["stall"].append(o["stall_mask"].float())
            info["water_g"].append(o["water_step_g"])
            info["escaped_g"].append(o["escaped_step_g"])
            info["overtemp"].append(o["overtemp"].float())
            info["T_surf"].append(o["T_surf_after"])
            info["cbf_intervened"].append(ctrl["qp_info"]["intervened"].float() if self.use_cbf
                                          else torch.zeros(n, device=self.device))
            d = torch.full((n,), float(o["done"]), device=self.device)
            done.append(d)
            if o["done"]:
                self._new_plant(i)
            obs.append(self.plants[i].sense()["obs"])
        return (torch.cat(obs, 0), torch.cat(rew, 0), torch.cat(done, 0),
                {k: torch.cat(v, 0) for k, v in info.items()})
