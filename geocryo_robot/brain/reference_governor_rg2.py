"""
Start-shallow reference governor for controller 4 (controller "4-RG2", key mhe_qpcbf_rg2).

Like 4-RG (brain/reference_governor.py) it sits outside controller 4 (MHE + QP-CBF + contact barrier) and moves the depth
reference d_ref(t). It differs in four points:
  1  it starts shallow, d_ref(0) = d_min, and deepens toward d_target only while the margins are healthy;
  2  the depth is capped by an explicit cobble reserve: d_res is the depth at which a cobble of cohesion factor k_res in
     the soil estimated online (c_hat) would just reach the motor stall torque,
         k_res k_c c_hat d_res + k_g rho d_res^2 = tau_stall        (closed form);
  3  the cobble guard of controller 3c is integrated: a torque step, a torque-residual step or a pitch-rate spike latches
     a full-rate boom retraction for 0.30 s (thresholds of 3c, unchanged) and sends d_ref back to the floor;
  4  the thermal margin is the approach rate relative to the remaining headroom,
         m_T = clip((T_safe - T_hat - t_look max(dT_hat/dt, 0)) / min(T_band, T_safe - T_hat), 0, 1),
     with t_look = 1 / gamma_T, i.e. the fraction of the QP-CBF's admissible heating rate that is still unused. 4-RG divides
     by T_band = 15 K, so any estimate above T_safe - m_low T_band (199.5 K in Regime 2) holds it at the floor even when
     nothing heats up. Below T_min_headroom the margin is 0.
  Interventions of the thermal row of the QP are not a back-off trigger (they are what m_T measures); torque-row,
  contact-row and infeasible steps are.

Update law (per control step):
  back off   if guard, or min(m_T, m_c) < m_low, or a torque / contact / infeasible QP step before: d_ref -= r_down dt (>= d_min)
  recover    if not backing off and all margins > m_high for t_dwell:                               d_ref += r_up dt (<= d_target)
  reserve    d_ref <- min(d_ref, max(d_res, d_floor))           (d_floor < d_min: very strong soil may need less than d_min)

Strictly causal: inputs are the ALLOWED_SIGNALS below (sensors and controller-4 estimates). It carries no formal invariance
guarantee; its safety is measured.
"""
from dataclasses import dataclass, asdict
from typing import Any, Dict

import torch

ALLOWED_SIGNALS = ("tau_m", "c_hat", "sigma_tau", "pitch_rate", "omega_meas", "omega_cmd_prev", "T_hat", "h_c",
                   "hard_clamp_prev", "d_target")


@dataclass(frozen=True)
class StartShallowParams:
    """Scalars, or [B] tensors for per-environment sweeps."""
    d_min: Any                   # m, start depth and back-off floor                         (tuned)
    k_res: Any                   # -, cohesion factor of the cobble the depth is reserved for (tuned)
    r_up: Any                    # m/s, deepening rate                                        (tuned)
    k_c: float                   # N m per (Pa m), controller torque model
    k_g_rho: float               # N m per m^2
    T_safe: float                # K
    m_low: float = 0.7           # thresholds of 4-RG, not re-tuned
    m_high: float = 0.8
    r_down: float = 0.10         # m/s, boom retract-rate limit
    t_dwell: float = 0.5         # s, residual window of the torque observer
    d_floor: float = 0.003       # m, depth resolution of the axle-load observer (its drag deadband)
    tau_stall: float = 150.0     # N m
    T_band: float = 15.0         # K
    T_min_headroom: float = 1.0  # K, 2 sigma of the thermocouple noise
    t_look: float = 2.0          # s, 1 / gamma_T
    t_trend: float = 1.0         # s
    N_band: float = 17.5         # N
    omega_min_ref: float = 1.0   # rad/s
    guard_dtau: float = 20.0     # N m, controller 3c
    guard_dsigma: float = 10.0   # N m, controller 3c
    guard_pitch_rate: float = 0.10   # rad/s, controller 3c
    guard_hold: float = 0.30     # s, controller 3c

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StartShallowGovernor:
    MODES = ("hold", "backoff", "recover")

    def __init__(self, num_envs: int, dt: float, params: StartShallowParams, device="cpu"):
        if not 0.0 <= params.m_low < params.m_high <= 1.0:
            raise ValueError("need 0 <= m_low < m_high <= 1")
        self.B, self.dt, self.p, self.device = num_envs, dt, params, device
        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device).expand(num_envs).clone()
        self.d_min, self.k_res, self.r_up = t(params.d_min), t(params.k_res), t(params.r_up)
        self.w_trend = max(1, int(round(params.t_trend / dt)))
        self.d_ref = None
        self.calm = torch.zeros(num_envs, device=device)
        self.timer = torch.zeros(num_envs, device=device)
        self.tau_prev = self.sig_prev = self.T_hist = None
        self.k = 0

    def reserve_depth(self, c_hat):
        """Depth at which a cobble of cohesion factor k_res in soil c_hat reaches the stall torque (m)."""
        a = self.k_res * self.p.k_c * torch.clamp(c_hat.float(), min=1.0)
        return 2.0 * self.p.tau_stall / (a + torch.sqrt(a * a + 4.0 * self.p.k_g_rho * self.p.tau_stall))

    def update(self, tau_m, c_hat, sigma_tau, pitch_rate, omega_meas, omega_cmd_prev, T_hat, h_c, hard_clamp_prev, d_target):
        """One control step; [B] tensors, omega_meas [B, 2]. Returns (d_ref [B], guard active [B], telemetry)."""
        p, dt = self.p, self.dt
        if self.d_ref is None:
            self.d_ref = torch.minimum(self.d_min, d_target.float())
            self.T_hist = T_hat.detach().float().unsqueeze(0).repeat(self.w_trend + 1, 1)
            self.tau_prev, self.sig_prev = tau_m.clone(), sigma_tau.clone()
        # cobble guard of controller 3c
        trig = ((tau_m - self.tau_prev > p.guard_dtau) | (sigma_tau - self.sig_prev > p.guard_dsigma)
                | (pitch_rate.abs() > p.guard_pitch_rate))
        self.timer = torch.where(trig, torch.full_like(self.timer, p.guard_hold), self.timer)
        guard = self.timer > 0
        self.timer = torch.clamp(self.timer - dt, min=0.0)
        self.tau_prev, self.sig_prev = tau_m.clone(), sigma_tau.clone()
        # thermal margin: approach rate against the remaining headroom
        self.T_hist = torch.roll(self.T_hist, -1, dims=0)
        self.T_hist[-1] = T_hat.detach().float()
        n_hist = min(self.k, self.w_trend)
        rate = (self.T_hist[-1] - self.T_hist[-1 - n_hist]) / (max(n_hist, 1) * dt)
        head = p.T_safe - T_hat.float()
        m_T = torch.clamp((head - p.t_look * torch.clamp(rate, min=0.0)) / torch.clamp(head, min=p.T_min_headroom, max=p.T_band),
                          0.0, 1.0)
        m_T = torch.where(head < p.T_min_headroom, torch.zeros_like(m_T), m_T)
        m_c = torch.clamp(h_c.float() / p.N_band, 0.0, 1.0)
        # torque and stall margins: telemetry only, the torque side of the law is the reserve depth
        m_tau = torch.clamp(1.0 - tau_m.float() / p.tau_stall, 0.0, 1.0)
        cmd = omega_cmd_prev.float()
        ratio = omega_meas.float().min(dim=1).values / torch.clamp(cmd, min=p.omega_min_ref)
        m_omega = torch.where(cmd >= p.omega_min_ref, torch.clamp(ratio, 0.0, 1.0), torch.ones_like(ratio))
        m = torch.minimum(m_T, m_c)
        hard = hard_clamp_prev.bool()
        back = guard | hard | (m < p.m_low)
        down = torch.minimum(self.d_ref, torch.maximum(self.d_ref - p.r_down * dt, self.d_min))     # never raises d_ref
        self.d_ref = torch.where(back, down, self.d_ref)
        self.calm = torch.where((m > p.m_high) & ~back, self.calm + dt, torch.zeros_like(self.calm))
        rec = ~back & (self.calm >= p.t_dwell - 1e-9)
        self.d_ref = torch.where(rec, torch.minimum(self.d_ref + self.r_up * dt, d_target.float()), self.d_ref)
        d_res = self.reserve_depth(c_hat)
        self.d_ref = torch.minimum(self.d_ref, torch.clamp(d_res, min=p.d_floor))
        mode = back.long() + 2 * rec.long()
        self.k += 1
        binding = torch.where(m_T <= m_c, torch.full_like(mode, 2), torch.full_like(mode, 3))
        return self.d_ref.clone(), guard, {"m": m, "m_tau": m_tau, "m_omega": m_omega, "m_T": m_T, "m_c": m_c,
                                           "binding": binding, "mode": mode, "clamp": hard, "d_res": d_res}
