"""
Deterministic scalar reference governor for controller 4 (controller "4-RG", key mhe_qpcbf_rg).

The governor sits strictly OUTSIDE controller 4 (MHE + QP-CBF + contact barrier): it only changes the depth reference
d_ref(t) that controller 4's boom servo tracks; the QP-CBF, its barriers, the observers and omega_nom are unchanged.
Framework: reference governors (Garone, Di Cairano & Kolmanovsky, 2017, Automatica 75:306-328,
DOI 10.1016/j.automatica.2016.08.013). This is a hysteretic scalar governor in that family; it does not carry the formal
invariance guarantee of an explicit reference governor, so its safety is measured, not proven.

Inputs (strictly causal, the signals controller 4 already has; no soil truth, scenario id, cobble position or lookahead):
  tau_m          max of the two drum torque sensors at this step (N m)
  tau_pred       torque-resistance observer prediction tau_pred(d, c_hat) at the encoder depth (N m)
  omega_meas     both drum encoder speeds (rad/s) and omega_cmd_prev, the governor-side copy of the previous command
  T_hat          ThermocoupleMHE contact-temperature estimate (K); its trend is differenced here over t_trend seconds
  h_c            ground-contact barrier of controller 4, min(N_hat_f, N_hat_r) - N_axle_min (deployable observer, N)
  clamp_prev     QP-CBF of controller 4 intervened (any barrier active or emergency fallback) at the previous step
  d_target       the mission depth target (the nominal reference controller 4 tracks)

Normalised margins in [0, 1] (1 = comfortable, 0 = at the limit); bands are hardware limits or existing design constants:
  m_tau   = clip(1 - max(tau_pred, tau_m) / tau_stall, 0, 1)                    tau_stall = 150 N m (motor stall)
  m_omega = clip(min_j omega_meas_j / omega_cmd_prev, 0, 1)                      linear droop omega = omega_cmd (1 - tau/tau_stall);
            = 1 when omega_cmd_prev < omega_min_ref (a stopped drum carries no stall information)
  m_T     = clip((T_safe - T_hat - t_look max(dT_hat/dt, 0)) / T_band, 0, 1)    T_band = 15 K, t_look = 1/gamma_T = 2 s
  m_c     = clip(h_c / N_band, 0, 1)                                             N_band = 17.5 N (full depth at >= 35 N per axle)
  m       = min(m_tau, m_omega, m_T, m_c)

Update law (per control step dt, per environment; d_ref(0) = d_target):
  backoff  if m < m_low or clamp_prev:            d_ref <- max(d_min, d_ref - r_down dt)          (fast, smooth ramp)
  dwell    calm timer += dt while m > m_high and no clamp, else reset to 0
  recover  if not backoff and calm timer >= t_dwell: d_ref <- min(d_target, d_ref + r_up dt)       (slow ramp)
  hold     otherwise

Six governor parameters: d_min, m_low, m_high, r_down, r_up, t_dwell (values and provenance: run_optionb_reference_governor).
"""
from dataclasses import dataclass, asdict
from typing import Dict

import torch

# signals the governor may read (the strict-causality test checks update()'s signature against this tuple)
ALLOWED_SIGNALS = ("tau_m", "tau_pred", "omega_meas", "omega_cmd_prev", "T_hat", "h_c", "clamp_prev", "d_target")


@dataclass(frozen=True)
class ReferenceGovernorParams:
    # the six governor parameters
    d_min: float                 # m, safe depth floor of the reference
    m_low: float                 # backoff threshold on the normalised margin m
    m_high: float                # recovery (upper hysteresis) threshold
    r_down: float                # m/s, backoff ramp of d_ref
    r_up: float                  # m/s, recovery ramp of d_ref
    t_dwell: float               # s, all margins above m_high for this long before recovery
    # normalisation constants: hardware limits / existing design constants (not tuned)
    tau_stall: float = 150.0     # N m, drum motor stall torque (terramechanics.MOTOR_STALL_TORQUE)
    T_safe: float = 155.0        # K, regime thermal safety level (REGIMES[r]["T_safe"])
    T_band: float = 15.0         # K, MHE-P thermal band (run_optionb_benchmark.MHEP_T_BAND_K)
    t_look: float = 2.0          # s, thermal trend lookahead = 1 / gamma_T (excavation_interface.GAMMA_T = 0.5 1/s)
    t_trend: float = 1.0         # s, window of the T_hat trend difference
    N_axle_min: float = 17.5     # N, ground-contact barrier level (safety_shield.N_AXLE_MIN)
    N_band: float = 17.5         # N, MHE-P contact band (run_optionb_benchmark.CONTACT_BAND_N)
    omega_min_ref: float = 1.0   # rad/s, below this previous command the encoder margin is not evaluated

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


class ScalarReferenceGovernor:
    """Batched hysteretic scalar reference governor (see the module docstring)."""

    MODES = ("hold", "backoff", "recover")

    def __init__(self, num_envs: int, dt: float, params: ReferenceGovernorParams, device="cpu"):
        if not (0.0 <= params.m_low < params.m_high <= 1.0):
            raise ValueError("need 0 <= m_low < m_high <= 1")
        self.B, self.dt, self.p, self.device = num_envs, dt, params, device
        self.w_trend = max(1, int(round(params.t_trend / dt)))
        self.d_ref = None
        self.calm = torch.zeros(num_envs, device=device)
        self.T_hist = None                  # [w_trend + 1, B] ring buffer of T_hat
        self.k = 0

    def update(self, tau_m, tau_pred, omega_meas, omega_cmd_prev, T_hat, h_c, clamp_prev, d_target):
        """One control step. Returns (d_ref [B], telemetry dict). All inputs are [B] tensors except omega_meas [B, 2]."""
        p, dt = self.p, self.dt
        if self.d_ref is None:                                   # nominal initialisation: d_ref(0) = d_target
            self.d_ref = d_target.clone().float()
            self.T_hist = T_hat.detach().float().unsqueeze(0).repeat(self.w_trend + 1, 1)
        # torque / stall margin (observer estimate and measured torque vs the motor stall torque)
        tau_load = torch.maximum(tau_pred.float(), tau_m.float())
        m_tau = torch.clamp(1.0 - tau_load / p.tau_stall, 0.0, 1.0)
        # stall onset from the encoders (linear droop): omega_meas / omega_cmd of the previous command
        cmd = omega_cmd_prev.float()
        ratio = omega_meas.float().min(dim=1).values / torch.clamp(cmd, min=p.omega_min_ref)
        m_omega = torch.where(cmd >= p.omega_min_ref, torch.clamp(ratio, 0.0, 1.0), torch.ones_like(ratio))
        # thermal headroom with the T_hat trend over the last t_trend seconds
        self.T_hist = torch.roll(self.T_hist, -1, dims=0)
        self.T_hist[-1] = T_hat.detach().float()
        n_hist = min(self.k, self.w_trend)
        T_rate = (self.T_hist[-1] - self.T_hist[-1 - n_hist]) / (max(n_hist, 1) * dt)
        T_pred = T_hat.float() + p.t_look * torch.clamp(T_rate, min=0.0)
        m_T = torch.clamp((p.T_safe - T_pred) / p.T_band, 0.0, 1.0)
        # ground-contact margin (controller 4's contact barrier value)
        m_c = torch.clamp(h_c.float() / p.N_band, 0.0, 1.0)
        comps = torch.stack([m_tau, m_omega, m_T, m_c], dim=1)
        m, binding = comps.min(dim=1)
        clamp = clamp_prev.bool()
        back = (m < p.m_low) | clamp
        self.d_ref = torch.where(back, torch.clamp(self.d_ref - p.r_down * dt, min=p.d_min), self.d_ref)
        calm_ok = (m > p.m_high) & ~clamp
        self.calm = torch.where(calm_ok, self.calm + dt, torch.zeros_like(self.calm))
        rec = ~back & (self.calm >= p.t_dwell - 1e-9)
        self.d_ref = torch.where(rec, torch.minimum(self.d_ref + p.r_up * dt, d_target.float()), self.d_ref)
        mode = torch.where(back, torch.ones_like(m, dtype=torch.long),
                           torch.where(rec, torch.full_like(m, 2, dtype=torch.long), torch.zeros_like(m, dtype=torch.long)))
        self.k += 1
        return self.d_ref.clone(), {"m": m, "m_tau": m_tau, "m_omega": m_omega, "m_T": m_T, "m_c": m_c,
                                    "binding": binding, "mode": mode, "clamp": clamp}
