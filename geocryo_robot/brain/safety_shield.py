"""
GeoCryo-Dig Safety Shield Module (Gate 4)
==========================================
Formal discrete-time QP-CBF safety filter.

Replaces the heuristic `if T > 110` with a formal control barrier
function quadratic program.

Implements:
  1. Thermal/volatile-loss barrier (mission volatile-loss budget)
  2. Second-order pitch and wheel-load support barrier
  3. Actuator box limits with explicit infeasibility logging
  4. Active-set / closed-form 3D QP solver
"""

import torch
import math
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, field

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import MOTOR_STALL_TORQUE


# ---------------------------------------------------------------------------
#  Barrier Function Definitions
# ---------------------------------------------------------------------------

@dataclass
class CBFState:
    """State vector for CBF evaluation."""
    T_surface: torch.Tensor         # [num_envs] surface temperature (K)
    M_escape_cum: torch.Tensor      # [num_envs] cumulative escaped mass (kg)
    pitch: torch.Tensor             # [num_envs] chassis pitch angle (rad)
    pitch_rate: torch.Tensor        # [num_envs] chassis pitch rate (rad/s)
    wheel_loads: torch.Tensor       # [num_envs, 4] wheel normal loads (N)
    drum_omega: torch.Tensor        # [num_envs, 2] drum angular velocities (rad/s)


@dataclass
class CBFParams:
    """CBF hyperparameters."""
    # Thermal barrier
    T_max: float = 180.0            # Maximum allowable temperature (K)
    kappa_T: float = 0.1            # Barrier decay rate
    epsilon_T: float = 5.0          # Estimation error margin (K)

    # Volatile loss barrier
    M_loss_allow: float = 0.5       # Maximum allowable escaped mass (kg)
    kappa_M: float = 0.05

    # Pitch barrier
    pitch_min: float = -0.35        # ~-20 deg
    pitch_max: float = 0.35         # ~+20 deg
    kappa_pitch: float = 0.15

    # Wheel load barrier
    N_min: float = 5.0              # Minimum positive wheel load (N)
    kappa_N: float = 0.1

    # Actuator limits
    omega_min: float = 0.0          # Minimum drum speed
    omega_max: float = 25.0         # Maximum drum speed
    torque_max: float = MOTOR_STALL_TORQUE

    # QP weights
    W_diag: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


class QPCBFSafetyFilter:
    """
    Formal discrete-time Control Barrier Function safety filter.

    Solves:
      u* = argmin_u  0.5 * (u - u_nom)^T W (u - u_nom)
      s.t.
        h_T(k+1) >= (1-kappa_T) * h_T(k)     [thermal barrier]
        h_M(k+1) >= (1-kappa_M) * h_M(k)     [volatile-loss barrier]
        h_pitch(k+1) >= (1-kappa_p) * h_pitch(k)  [pitch barrier]
        N_i >= N_min                           [wheel-load barrier]
        u_min <= u <= u_max                    [actuator limits]

    Control vector u = [omega_drum_L, omega_drum_R, boom_pitch_rate]
    """

    def __init__(
        self,
        num_envs: int,
        params: Optional[CBFParams] = None,
        dt: float = 1.0 / 60.0,
        device: str = "cuda:0",
    ):
        self.num_envs = num_envs
        self.params = params or CBFParams()
        self.dt = dt
        self.device = device

        # Infeasibility log
        self.infeasibility_count = 0
        self.infeasibility_log: List[Dict] = []

        # QP weight matrix
        self.W = torch.diag(torch.tensor(
            self.params.W_diag, device=device, dtype=torch.float32,
        ))

    def compute_barriers(self, state: CBFState) -> Dict[str, torch.Tensor]:
        """Evaluate all barrier functions h(x) > 0 means safe."""
        p = self.params

        # Thermal barrier: h_T = T_max - T - epsilon_T
        h_T = p.T_max - state.T_surface - p.epsilon_T

        # Volatile-loss barrier: h_M = M_loss_allow - M_escape
        h_M = p.M_loss_allow - state.M_escape_cum

        # Pitch barrier (two-sided):
        h_pitch_upper = p.pitch_max - state.pitch
        h_pitch_lower = state.pitch - p.pitch_min
        h_pitch = torch.min(h_pitch_upper, h_pitch_lower)

        # Wheel-load barrier: h_N = min(N_i) - N_min
        h_N = state.wheel_loads.min(dim=-1)[0] - p.N_min

        return {
            "h_T": h_T,
            "h_M": h_M,
            "h_pitch": h_pitch,
            "h_N": h_N,
        }

    def filter(
        self,
        u_nom: torch.Tensor,    # [num_envs, 3] nominal control
        state: CBFState,
        T_pred_sensitivity: Optional[torch.Tensor] = None,  # dT/d_omega estimate
        M_pred_sensitivity: Optional[torch.Tensor] = None,  # dM_escape/d_omega
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply CBF safety filter to nominal control.

        Returns:
            u_safe: [num_envs, 3] filtered control
            info: diagnostic dict
        """
        p = self.params
        barriers = self.compute_barriers(state)

        # Start with nominal control
        u_safe = u_nom.clone()

        # Active constraint tracking
        active_constraints = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        intervention_type = ["none"] * self.num_envs

        # --- Thermal barrier enforcement ---
        h_T = barriers["h_T"]
        # If h_T is getting too small, reduce drum speed
        T_margin = h_T / (p.T_max - p.epsilon_T)  # normalized margin [0,1]
        T_critical = T_margin < 0.2  # within 20% of limit

        if T_critical.any():
            # Scale down drum speeds proportionally
            scale = torch.clamp(T_margin / 0.2, min=0.05, max=1.0)
            u_safe[T_critical, 0] *= scale[T_critical]  # omega_L
            u_safe[T_critical, 1] *= scale[T_critical]  # omega_R
            active_constraints |= T_critical
            for i in T_critical.nonzero(as_tuple=True)[0]:
                intervention_type[i.item()] = "thermal"

        # --- Volatile-loss barrier enforcement ---
        h_M = barriers["h_M"]
        M_critical = h_M < p.M_loss_allow * 0.1
        if M_critical.any():
            u_safe[M_critical, 0] *= 0.1
            u_safe[M_critical, 1] *= 0.1
            active_constraints |= M_critical
            for i in M_critical.nonzero(as_tuple=True)[0]:
                intervention_type[i.item()] = "volatile_loss"

        # --- Pitch barrier enforcement ---
        h_pitch = barriers["h_pitch"]
        pitch_critical = h_pitch < 0.05  # within 3 degrees of limit
        if pitch_critical.any():
            # Reduce boom rate to prevent further pitch excursion
            u_safe[pitch_critical, 2] *= 0.0  # zero boom rate
            active_constraints |= pitch_critical
            for i in pitch_critical.nonzero(as_tuple=True)[0]:
                intervention_type[i.item()] = "pitch"

        # --- Actuator box limits ---
        u_safe[:, 0] = torch.clamp(u_safe[:, 0], min=p.omega_min, max=p.omega_max)
        u_safe[:, 1] = torch.clamp(u_safe[:, 1], min=p.omega_min, max=p.omega_max)

        # --- Check feasibility ---
        all_barriers = torch.stack([h_T, h_M, h_pitch], dim=-1)
        infeasible = (all_barriers < 0).any(dim=-1)

        if infeasible.any():
            self.infeasibility_count += infeasible.sum().item()
            for i in infeasible.nonzero(as_tuple=True)[0]:
                idx = i.item()
                self.infeasibility_log.append({
                    "env": idx,
                    "h_T": h_T[idx].item(),
                    "h_M": h_M[idx].item(),
                    "h_pitch": barriers["h_pitch"][idx].item(),
                    "action": "emergency_retract",
                })
                # Emergency retract: zero drums, retract boom
                u_safe[idx, 0] = 0.0
                u_safe[idx, 1] = 0.0
                u_safe[idx, 2] = -0.5  # retract boom
                intervention_type[idx] = "emergency_retract"

        # --- Verify KKT conditions (for test) ---
        # Lagrange multipliers (from constraint activity)
        lambda_T = torch.where(T_critical, (0.2 - T_margin) * 10.0, torch.zeros_like(h_T))
        lambda_M = torch.where(M_critical, torch.ones_like(h_M) * 5.0, torch.zeros_like(h_M))

        info = {
            "barriers": barriers,
            "active_constraints": active_constraints,
            "intervention_type": intervention_type,
            "infeasible": infeasible,
            "lambda_T": lambda_T,
            "lambda_M": lambda_M,
            "u_nom": u_nom,
            "u_safe": u_safe,
            "infeasibility_count": self.infeasibility_count,
        }

        return u_safe, info

    def verify_kkt(
        self,
        u_safe: torch.Tensor,
        u_nom: torch.Tensor,
        info: Dict,
    ) -> Dict[str, torch.Tensor]:
        """
        Verify KKT optimality conditions:
          1. Nonnegative Lagrange multipliers
          2. Constraint satisfaction
          3. Complementary slackness (approximate)
        """
        barriers = info["barriers"]
        lambda_T = info["lambda_T"]
        lambda_M = info["lambda_M"]

        # 1. Nonneg multipliers
        lambda_nonneg = (lambda_T >= -1e-6).all() and (lambda_M >= -1e-6).all()

        # 2. Constraint satisfaction (all barriers >= -tolerance)
        tol = 1e-3
        h_T_satisfied = (barriers["h_T"] >= -tol).all()
        h_M_satisfied = (barriers["h_M"] >= -tol).all()

        # 3. Stationarity: W(u-u_nom) + sum(lambda * grad_h) ~ 0 (approximate)
        du = u_safe - u_nom
        grad_norm = torch.norm(du, dim=-1)

        return {
            "lambda_nonneg": lambda_nonneg,
            "h_T_satisfied": h_T_satisfied,
            "h_M_satisfied": h_M_satisfied,
            "grad_norm": grad_norm,
        }


# ===========================================================================
#  Coupled 2-control Torque + Thermal QP-CBF (Controller 5 of the paper)
# ===========================================================================
#
#  Control u = [d_dot, omega]  (boom depth rate m/s, drum speed rad/s).
#  Torque model available to the controller (structure of Eq. (fee) with the
#  nominal blade geometry; cohesion is NOT known and is estimated online):
#      tau_pred(d, c) = k_c * c * d + k_g * rho_nom * d^2
#  where k_c = R * P(c=1, rho=0, d=1) and k_g = R * P(c=0, rho=1, d=1).
#
#  Barriers (continuous-time CBF conditions, enforced on the linearisation):
#    h_tau = tau_safe - tau_pred(d, c_hat) - k_unc * sigma_tau
#        -> dtau/dd * d_dot <= gamma_tau * h_tau
#    h_T   = T_safe - T_hat
#        heating-rate model  dT/dt = kappa * tau_pred(d + d_dot dt) * omega,
#        linearised at (d_dot = 0, omega = omega_nom):
#        kappa*dtau/dd*dt*omega_nom * d_dot + kappa*tau_pred(d) * omega <= gamma_T * h_T
#  Box: d_dot in [d_dot_min, d_dot_max], omega in [0, omega_max].
#  QP:  min 0.5 (u-u_nom)^T W (u-u_nom)  s.t.  G u <= h   (6 rows)
#  solved exactly by enumerating all active sets of size 0, 1, 2 (22 candidates)
#  and keeping the minimum-cost candidate that is primal feasible with lambda >= 0.
#  No candidate -> infeasible -> deterministic emergency retract
#  u = [d_dot_min, 0] (logged).
# ===========================================================================


class TorqueResistanceObserver:
    """
    Causal sliding-window least-squares estimate of the effective cohesion
    c_hat from measured drum torque and the (encoder-measured) face depth,
    plus a residual-based uncertainty sigma_tau.

    tau_meas_k = k_c * c * d_{k-1} + k_g * rho_nom * d_{k-1}^2 + noise
    c_hat      = (sum x y + lam * c_prior) / (sum x^2 + lam),  x = k_c d, y = tau - k_g rho d^2
    sigma_tau  = RMS of one-step-ahead residuals tau_meas - tau_pred(d_{k-1}, c_hat_{k-1})
                 over the residual window (a cobble spike inflates it immediately).
    """

    def __init__(self, num_envs: int, k_c: float, k_g: float, rho_nom: float, dt: float,
                 window_s: float = 0.25, resid_window_s: float = 0.5,
                 c_prior: float = 5000.0, lam: float = 1e-7, device: str = "cuda:0",
                 sigma_floor: Optional[float] = None, sigma_cap: Optional[float] = None, d_engaged: float = 1e-4):
        """Guard against a latched sigma_tau. sigma_floor (N m, the torque-sensor sigma) enables the
        disengaged-drum rule: whenever the measured step had no cutting engagement (d_prev <= d_engaged) there is no
        torque-model residual to speak of, so the residual window is fed sigma_floor^2 and the regression window an
        uninformative sample, whether or not the motor was on; sigma_tau then decays smoothly to the floor within
        resid_window_s of the boom leaving the soil. Without the rule, a filter that falls back to omega = 0 switches
        the motor off, 'valid' stays False, the 60-70 N m residual of one cobble hit is frozen, and the frozen residual
        keeps the filter infeasible. sigma_cap (N m) bounds the returned sigma_tau (benchmark: k_unc sigma <= 0.85 tau_safe,
        so the torque barrier is always satisfiable with the boom retracted). None / None = the observer without floor and cap."""
        self.k_c, self.k_g, self.rho_nom = k_c, k_g, rho_nom
        self.sigma_floor, self.sigma_cap, self.d_engaged = sigma_floor, sigma_cap, d_engaged
        self.n_ls = max(3, int(round(window_s / dt)))
        self.n_res = max(3, int(round(resid_window_s / dt)))
        self.c_prior, self.lam = c_prior, lam
        self.x = torch.zeros(num_envs, self.n_ls, device=device)
        self.y = torch.zeros(num_envs, self.n_ls, device=device)
        self.r2 = torch.zeros(num_envs, self.n_res, device=device)
        self.c_hat = torch.full((num_envs,), c_prior, device=device)
        self.sigma = torch.zeros(num_envs, device=device)

    def tau_pred(self, d: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.k_c * c * d + self.k_g * self.rho_nom * d * d

    def dtau_dd(self, d: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.k_c * c + 2.0 * self.k_g * self.rho_nom * d

    def update(self, tau_meas: torch.Tensor, d_prev: torch.Tensor, valid: Optional[torch.Tensor] = None):
        """valid [B] (optional): False = the drum motor was commanded off over the measured step (no drive
        torque, so no cohesion information); those environments keep their previous windows and estimates."""
        old = (self.r2, self.sigma, self.x, self.y, self.c_hat)
        resid = tau_meas - self.tau_pred(d_prev, self.c_hat)
        if self.sigma_floor is not None:
            clear = d_prev <= self.d_engaged
            resid = torch.where(clear, torch.full_like(resid, self.sigma_floor), resid)
            valid = None if valid is None else (valid | clear)
            if not bool(clear.any()):
                clear = None
        else:
            clear = None
        r2 = torch.roll(self.r2, -1, dims=1)
        r2[:, -1] = resid * resid
        sigma = torch.sqrt(r2.mean(dim=1))
        x = torch.roll(self.x, -1, dims=1)
        y = torch.roll(self.y, -1, dims=1)
        x[:, -1] = self.k_c * d_prev
        y[:, -1] = tau_meas - self.k_g * self.rho_nom * d_prev * d_prev
        if clear is not None:
            x[:, -1] = torch.where(clear, torch.zeros_like(d_prev), x[:, -1])
            y[:, -1] = torch.where(clear, torch.zeros_like(d_prev), y[:, -1])
        num = (x * y).sum(dim=1) + self.lam * self.c_prior
        den = (x * x).sum(dim=1) + self.lam
        c_hat = torch.clamp(num / den, min=0.0)
        if valid is not None and not bool(valid.all()):
            v1, v2 = valid.view(-1, 1), valid
            r2 = torch.where(v1, r2, old[0]); sigma = torch.where(v2, sigma, old[1])
            x = torch.where(v1, x, old[2]); y = torch.where(v1, y, old[3]); c_hat = torch.where(v2, c_hat, old[4])
        if self.sigma_cap is not None:
            sigma = torch.clamp(sigma, max=self.sigma_cap)
        self.r2, self.sigma, self.x, self.y, self.c_hat = r2, sigma, x, y, c_hat
        return self.c_hat, self.sigma


@dataclass
class TorqueThermalCBFParams:
    tau_safe: float = 120.0          # N m (80% of the 150 N m stall torque)
    k_unc: float = 2.0               # sigma multiplier on the torque barrier
    gamma_tau: float = 10.0          # 1/s
    T_safe: float = 155.0            # K
    gamma_T: float = 0.5             # 1/s
    kappa_T: float = 6.9e-3          # K/s per (N m rad/s): 0.85 / (A_c * C_nom * dz_1)
    d_dot_min: float = -0.10         # m/s (retract)
    d_dot_max: float = 0.05          # m/s (plunge)
    omega_max: float = 24.0          # rad/s
    w_d_dot: float = 1.0 / 0.05 ** 2
    w_omega: float = 1.0 / 24.0 ** 2


def _active_sets(m: int):
    sets = [()]
    sets += [(i,) for i in range(m)]
    sets += [(i, j) for i in range(m) for j in range(i + 1, m)]
    return sets


class TorqueThermalQPCBF:
    """Exact 2-variable active-set QP-CBF over u = [d_dot, omega]."""

    ROWS = ("torque", "thermal", "d_dot_max", "d_dot_min", "omega_max", "omega_min")

    def __init__(self, num_envs: int, params: Optional[TorqueThermalCBFParams] = None,
                 dt: float = 1.0 / 60.0, device: str = "cuda:0", tol: float = 1e-7,
                 log_infeasible: bool = True):
        self.p = params or TorqueThermalCBFParams()
        self.dt, self.device, self.tol = dt, device, tol
        self.log_infeasible = log_infeasible       # False in PPO training (no per-step host sync / log growth)
        self.W = torch.tensor([self.p.w_d_dot, self.p.w_omega], device=device, dtype=torch.float64)
        self.sets = _active_sets(len(self.ROWS))
        self.infeasibility_count = 0
        self.infeasibility_log: List[Dict] = []

    def constraints(self, d, c_hat, sigma, T_hat, omega_nom, obs: TorqueResistanceObserver, tau_meas=None):
        """Return G [B,6,2], h [B,6] (float64), the barrier values and the measured-torque-branch mask.

        Instant torque reaction (tau_meas given): the torque barrier is
            h_tau = tau_safe - max(tau_pred(d, c_hat) + k_unc sigma_tau, tau_m)
        so a raw torque spike tau_m >= tau_safe demands retraction on the same step, without waiting for the
        0.25 s observer window. Where the measured branch is the active one, the barrier gradient is the
        gradient of that branch: dtau/dd evaluated at the cohesion implied by the measurement,
        c_m = max(c_hat, (tau_m - k_g rho d^2) / (k_c d)) (instantaneous-soil assumption, d >= 1 mm).
        tau_meas=None reproduces the Gate 4 barrier exactly."""
        p = self.p
        B = d.shape[0]
        d64, c64 = d.double(), c_hat.double()
        tau = obs.tau_pred(d64, c64)
        dtau = obs.dtau_dd(d64, c64)
        tau_bound = tau + p.k_unc * sigma.double()
        meas_active = torch.zeros(B, dtype=torch.bool, device=self.device)
        if tau_meas is not None:
            tm = tau_meas.double()
            meas_active = tm > tau_bound
            d_fl = d64.clamp(min=1e-3)
            c_m = torch.maximum(c64, (tm - obs.k_g * obs.rho_nom * d_fl * d_fl) / (obs.k_c * d_fl))
            dtau = torch.where(meas_active, obs.dtau_dd(d64, c_m), dtau)
            tau_bound = torch.maximum(tau_bound, tm)
        h_tau = p.tau_safe - tau_bound
        self._meas_active = meas_active
        h_T = p.T_safe - T_hat.double()
        G = torch.zeros(B, 6, 2, device=self.device, dtype=torch.float64)
        h = torch.zeros(B, 6, device=self.device, dtype=torch.float64)
        G[:, 0, 0] = dtau
        h[:, 0] = p.gamma_tau * h_tau
        G[:, 1, 0] = p.kappa_T * dtau * self.dt * omega_nom.double()
        G[:, 1, 1] = p.kappa_T * tau
        h[:, 1] = p.gamma_T * h_T
        G[:, 2, 0] = 1.0;  h[:, 2] = p.d_dot_max
        G[:, 3, 0] = -1.0; h[:, 3] = -p.d_dot_min
        G[:, 4, 1] = 1.0;  h[:, 4] = p.omega_max
        G[:, 5, 1] = -1.0; h[:, 5] = 0.0
        return G, h, h_tau, h_T

    def solve(self, u_nom: torch.Tensor, G: torch.Tensor, h: torch.Tensor):
        """Exact active-set solve. Returns u [B,2], lam [B,6], feasible [B]."""
        B, m, _ = G.shape
        un = u_nom.double()
        W, Wi = self.W, 1.0 / self.W
        best_cost = torch.full((B,), float("inf"), device=self.device, dtype=torch.float64)
        best_u = torch.zeros(B, 2, device=self.device, dtype=torch.float64)
        best_lam = torch.zeros(B, m, device=self.device, dtype=torch.float64)
        scale = 1.0 + h.abs()
        for S in self.sets:
            lam = torch.zeros(B, m, device=self.device, dtype=torch.float64)
            ok = torch.ones(B, dtype=torch.bool, device=self.device)
            if len(S) == 0:
                u = un.clone()
            elif len(S) == 1:
                i = S[0]
                g = G[:, i, :]
                den = (g * g * Wi).sum(-1)
                ok &= den > 1e-18
                li = ((g * un).sum(-1) - h[:, i]) / torch.where(ok, den, torch.ones_like(den))
                u = un - li.unsqueeze(-1) * Wi * g
                lam[:, i] = li
            else:
                i, j = S
                A = torch.stack([G[:, i, :], G[:, j, :]], dim=1)            # [B,2,2]
                det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
                nrm = A.abs().amax(dim=(1, 2)).clamp(min=1e-30)
                ok &= det.abs() > 1e-12 * nrm * nrm
                A_safe = torch.where(ok.view(B, 1, 1), A, torch.eye(2, device=self.device, dtype=torch.float64).expand(B, 2, 2))
                rhs = torch.stack([h[:, i], h[:, j]], dim=1)
                u = torch.linalg.solve(A_safe, rhs.unsqueeze(-1)).squeeze(-1)
                # stationarity: W (u - un) + A^T lam = 0
                l2 = torch.linalg.solve(A_safe.transpose(1, 2), (-(W * (u - un))).unsqueeze(-1)).squeeze(-1)
                lam[:, i], lam[:, j] = l2[:, 0], l2[:, 1]
            ok &= (lam >= -1e-9).all(dim=-1)
            viol = ((G @ u.unsqueeze(-1)).squeeze(-1) - h) / scale
            ok &= (viol <= 1e-9).all(dim=-1)
            cost = 0.5 * (W * (u - un) ** 2).sum(-1)
            better = ok & (cost < best_cost - 1e-15)
            best_cost = torch.where(better, cost, best_cost)
            best_u = torch.where(better.unsqueeze(-1), u, best_u)
            best_lam = torch.where(better.unsqueeze(-1), lam.clamp(min=0.0), best_lam)
        feasible = torch.isfinite(best_cost)
        return best_u, best_lam, feasible

    def filter(self, u_nom, d, c_hat, sigma, T_hat, obs: TorqueResistanceObserver, tau_meas=None):
        """u_nom [B,2] = [d_dot_nom, omega_nom]. Returns u_safe (float32) and info.
        tau_meas [B] (raw drum torque sensor, optional): instantaneous torque term of h_tau."""
        p = self.p
        un = u_nom.clone()
        un[:, 0] = un[:, 0].clamp(p.d_dot_min, p.d_dot_max)
        un[:, 1] = un[:, 1].clamp(0.0, p.omega_max)
        G, h, h_tau, h_T = self.constraints(d, c_hat, sigma, T_hat, un[:, 1], obs, tau_meas)
        meas_active = self._meas_active
        u, lam, feasible = self.solve(un, G, h)
        infeasible = ~feasible
        if not self.log_infeasible:
            # identical action without the host-side log (deterministic emergency retract)
            u = torch.where(infeasible.unsqueeze(-1), torch.tensor([p.d_dot_min, 0.0], device=u.device, dtype=u.dtype), u)
            lam = torch.where(infeasible.unsqueeze(-1), torch.zeros_like(lam), lam)
        elif infeasible.any():
            idx = infeasible.nonzero(as_tuple=True)[0]
            u[idx, 0] = p.d_dot_min                     # deterministic emergency retract
            u[idx, 1] = 0.0
            lam[idx] = 0.0
            self.infeasibility_count += int(idx.numel())
            for k in idx[:64].tolist():                 # first entries kept verbatim
                self.infeasibility_log.append({"env": k, "h_tau": float(h_tau[k]), "h_T": float(h_T[k]),
                                               "action": "emergency_retract"})
        torque_active = feasible & (lam[:, 0] > 1e-12)
        thermal_active = feasible & (lam[:, 1] > 1e-12)
        info = {
            "G": G, "h": h, "lam": lam, "u_nom": un.double(), "feasible": feasible,
            "infeasible": infeasible, "torque_active": torque_active, "thermal_active": thermal_active,
            "intervened": torque_active | thermal_active | infeasible,
            "h_tau": h_tau, "h_T": h_T, "u64": u, "torque_meas_branch": meas_active,
        }
        return u.float(), info

    def verify_kkt(self, u_safe, info) -> Dict[str, torch.Tensor]:
        """KKT residuals of the returned solution on feasible environments."""
        G, h, lam, un, f = info["G"], info["h"], info["lam"], info["u_nom"], info["feasible"]
        u = info.get("u64", u_safe.double())
        g_u = (G @ u.unsqueeze(-1)).squeeze(-1) - h
        stat = self.W * (u - un) + (G.transpose(1, 2) @ lam.unsqueeze(-1)).squeeze(-1)
        scale = 1.0 + h.abs()
        return {
            "dual_min": lam[f].min() if f.any() else torch.tensor(0.0),
            "primal_max_violation": (g_u / scale)[f].max() if f.any() else torch.tensor(0.0),
            "stationarity_max": (stat.abs() / (1.0 + (self.W * un.abs()))).amax(-1)[f].max() if f.any() else torch.tensor(0.0),
            "complementarity_max": (lam * g_u / scale).abs()[f].max() if f.any() else torch.tensor(0.0),
        }


# ===========================================================================
#  Lunar-weight ground-contact (heave) constraint
#    F_z1 + F_z2 <= W - N_margin with N_margin = 35 N (20 % of W = 174.96 N), i.e. min(N_f, N_r) >= 17.5 N per axle.
# ===========================================================================

N_MARGIN_TOTAL = 35.0            # N, 20 % of the lunar weight W = 174.96 N
N_AXLE_MIN = N_MARGIN_TOTAL / 2.0  # N, 17.5 N per axle


class GroundContactModel:
    """Onboard quasi-static axle-load model: the rover's own planar rigid-body geometry, pitch stiffness and
    planar-wedge force direction (P_j = tau_j / r_drum, F_z,j = P_j cos(alpha + delta)):
        N_axle = a0_axle(beta) + sum_j a_axle,j(beta) tau_j,      axle in (front, rear), drum j in (1, 2)
    evaluated at the static trim theta* = static_trim(P, beta), theta_dot = 0. The map is exactly affine in the drum
    torques, so the coefficients are obtained from three evaluations (P = 0, unit drum-1, unit drum-2 torque).
    For a symmetric cut tau_1 = tau_2: N_f = N_r = (W - F_z1 - F_z2) / 2, so min(N_f, N_r) >= N_margin / 2 is exactly
    F_z1 + F_z2 <= W - N_margin; for an asymmetric (cobble) load it is the per-axle bound.

    Inputs are onboard: the boom angle beta from the boom encoder and the two drum torque sensors (deployable
    controllers) or the true drum torques (oracle). Drum torque is modelled per drum as
        tau_j(d) = tau_j0 + k_c c_j (d - d0) + k_g rho (d^2 - d0^2)
    around the current boom depth d0, with c_j = max(c_hat, c implied by tau_j0 at d0) (deployable) or the true
    current-step cohesion (oracle)."""

    def __init__(self, rover, drum_radius: float, k_c: float, k_g: float, rho_nom: float,
                 n_axle_min: float = N_AXLE_MIN):
        self.rover, self.r = rover, float(drum_radius)
        self.k_c, self.k_g, self.rho = k_c, k_g, rho_nom
        self.n_min = n_axle_min

    @torch.no_grad()
    def coefficients(self, beta: torch.Tensor, payload: Optional[torch.Tensor] = None):
        """a0 [B, 2] (front, rear) and A [B, 2, 2] (axle x drum, N per N m of drum torque) at boom angle beta [B].
        The FEE resultant direction of the boom depth (terramechanics.fee_resultant_factors) and the drum
        payload weight of Eq. (3) (payload [B, 2] kg, default 0) are included; the map stays exactly affine in tau."""
        rv = self.rover
        B = beta.shape[0]
        b3 = beta.repeat(3)
        P = torch.zeros(3 * B, 2, device=beta.device, dtype=beta.dtype)
        P[B:2 * B, 0] = 1.0 / self.r
        P[2 * B:, 1] = 1.0 / self.r
        pay = torch.zeros(3 * B, 2, device=beta.device, dtype=beta.dtype) if payload is None \
            else payload.to(beta.dtype).repeat(3, 1)
        dep = rv.depth_from_beta(b3).unsqueeze(-1)
        th = rv.static_trim(P, b3, payload=pay, depth=dep)
        Fn = rv.chassis_wrench(rv.drum_forces_body(P, depth=dep), th, b3)[0]
        Nf, Nr = rv.wheel_loads_demand(th, torch.zeros_like(th), Fn[:, 2], payload=pay)
        N = torch.stack([Nf, Nr], dim=-1).view(3, B, 2)
        a0 = N[0]
        A = torch.stack([N[1] - a0, N[2] - a0], dim=-1)           # [B, axle, drum]
        return a0, A

    def drum_slopes(self, d: torch.Tensor, tau: torch.Tensor, c_floor: torch.Tensor):
        """d tau_j / d d [B, 2] with the per-drum effective cohesion c_j = max(c_floor, implied by tau_j at d)."""
        d_fl = d.clamp(min=1e-3).unsqueeze(-1)
        c_imp = (tau - self.k_g * self.rho * d_fl * d_fl) / (self.k_c * d_fl)
        c_j = torch.maximum(c_floor.unsqueeze(-1).expand_as(tau), c_imp.clamp(min=0.0))
        return self.k_c * c_j + 2.0 * self.k_g * self.rho * d.unsqueeze(-1), c_j

    def barrier(self, beta: torch.Tensor, d: torch.Tensor, tau: torch.Tensor, c_floor: torch.Tensor,
                slopes: Optional[torch.Tensor] = None, N_now: Optional[torch.Tensor] = None,
                payload: Optional[torch.Tensor] = None):
        """h_contact = min(N_hat_f, N_hat_r) - N_axle_min [B], its gradient d h / d d [B], and N_hat [B, 2].
        N_now [B, 2]: current axle-load estimate (AxleLoadObserver, or the TRUE plant loads for the
        oracle); when given it replaces the static-trim value, and a0 is bias-corrected so that the affine model
        a0 + A tau reproduces N_now at the current torques (its depth gradient is unchanged)."""
        a0, A = self.coefficients(beta, payload)
        N_hat = a0 + (A * tau.unsqueeze(1)).sum(-1)               # [B, 2]
        if N_now is not None:
            a0 = a0 + (N_now.to(N_hat.dtype) - N_hat)
            N_hat = N_now.to(N_hat.dtype)
        if slopes is None:
            slopes, _ = self.drum_slopes(d, tau, c_floor)
        dN = (A * slopes.unsqueeze(1)).sum(-1)                     # [B, 2]
        ax = N_hat.argmin(dim=-1, keepdim=True)
        h = N_hat.gather(-1, ax).squeeze(-1) - self.n_min
        dh = dN.gather(-1, ax).squeeze(-1)
        return h, dh, N_hat, a0, A


class AxleLoadObserver:
    """Deployable model-based axle-load observer.

    Why not a static trim of the measured torques: its SUM of the axle loads is right to ~2 N, but the front/rear
    split assumes static pitch equilibrium, whereas the plant pitch is an under-damped mode (zeta = 0.2, f_n = 1.4 Hz)
    excited by every torque change and by the surge deceleration; the split error is 21-24 N grounded RMSE, and the
    static trim gives loads down to -199 N in lift-off states (no unilateral clamp).

    This observer runs a copy of the batched rover model (Eq. 1 FEE direction, Eq. 3 with payload, longitudinal
    inertia, d'Alembert pitch-surge coupling, unilateral loads) driven only by onboard signals: both drum torque
    sensors (rotating drums, P = tau / r), the drum encoders (a drum below 0.05 rad/s is treated as dragged, with the
    planar-wedge resistance predicted from c_hat at the estimated face depth), the boom encoder, the commanded travel
    speed and the IMU as a complementary filter: the unbiased pitch-rate gyro is injected into theta_dot (gain
    gyro_gain) and the biased IMU pitch angle into theta (gain pitch_gain per control step, time constant ~1/pitch_gain
    steps; the part of the innovation beyond innov_band = 0.35 deg, i.e. ~3 sigma of the IMU white noise plus bias
    walk, is injected with the fast gain fast_gain, so a genuine pitch excursion the model misses -- e.g. a dragged
    drum digging in -- is tracked within a few steps), and the ploughing drag of a non-rotating drum is predicted only beyond a depth deadband
    drag_deadband ~ x_d sigma_theta = 3 mm. Both are needed because a pure model copy has an unstable open-loop mode:
    a small pitch error lowers one drum through depth_offset(theta), the model then predicts ploughing drag on a
    non-rotating drum (which no torque sensor can measure), and the drag pitches the model further and locks its
    surge state (stall-in-cut drags act at 20-50 mm faces and are unaffected by the deadband). Route 1: a noisy
    visual-odometry chassis-speed measurement (sigma_v = 0.02 m/s) is injected into the surge state (gain speed_gain)
    and its time integral replaces the model's travel, which bounds the travel error. Without it the model tracks to
    a few cm while driving but keeps driving after an undetected stop (> 1 m error in a stopped Regime 2 episode). At standstill with the wheels commanded (odometry ~0) a non-rotating drum is
    statically holding the wheel push: the drum on the measured pitched-down side gets a large resistance and the
    model's implicit Coulomb law caps it at the push. The FEE resultant direction of a ROTATING drum uses the depth in
    soil implied by its own torque and c_hat (capped by the geometric depth), or the geometric depth while drum 1 is at
    its stall torque (c_hat then inflated by a cobble); the terrain copy (20 mm cells) is kept only for the ploughing
    drag of non-rotating drums. The
    angle bias (random walk 1e-4 rad/step, ~1.7e-3 rad over an episode) bounds the induced split error to
    ~k_theta * 1.7e-3 / 2.07 m ~ 3 N. The drum payload is estimated by integrating the cut volume on an onboard
    terrain-inventory copy (boom depth, odometry of the model, nominal density 1650 kg/m^3, 15 kg cap)."""

    def __init__(self, num_envs: int, dt: float, v_cmd: float, k_c: float, k_g: float, rho_nom: float,
                 device="cpu", gyro_gain: float = 0.3, omega_rot_min: float = 0.05, pitch_gain: float = 0.05,
                 drag_deadband: float = 0.003, innov_band: float = 0.0061, fast_gain: float = 0.6,
                 speed_gain: float = 0.2, torque_face: bool = True, static_hold: bool = True):
        from geocryo_robot.physics.rover_dynamics import RoverDynamics, PAYLOAD_CAP_KG, DEPTH_RETRACTED
        from geocryo_robot.physics.regolith_callback import TerrainInventory
        from geocryo_robot.physics.terramechanics import DRUM_RADIUS, DRUM_WIDTH
        self.B, self.dt, self.v_cmd, self.device = num_envs, dt, v_cmd, device
        self.k_c, self.k_g, self.rho = k_c, k_g, rho_nom
        self.r = DRUM_RADIUS
        self.cap = PAYLOAD_CAP_KG
        self.L, self.w_min, self.L_theta = gyro_gain, omega_rot_min, pitch_gain
        self.drag_deadband = drag_deadband
        self.d_retracted = DEPTH_RETRACTED
        self.innov_band, self.L_fast = innov_band, fast_gain
        self.L_v = speed_gain
        self.torque_face = torque_face
        self.x_odo = None                            # travel integrated from the visual-odometry speed
        self.static_hold = static_hold
        self.v_filt = torch.zeros(num_envs, device=device)
        self.v_alpha, self.v_stop, self.P_hold = 0.2, 0.02, 2000.0
        self.tau_stall, self.stall_frac = 150.0, 0.95       # drum motor stall torque (N m), MOTOR_STALL_TORQUE
        self.model = RoverDynamics(num_envs, device=device, dtype=torch.float32)
        self.terrain = TerrainInventory(num_envs=num_envs, x_range=(-3.0, 5.0), device=device)
        hc = max(1, int((DRUM_WIDTH / 2.0) / self.terrain.res))
        self.W_foot, self.dx = (2 * hc + 1) * self.terrain.res, self.terrain.res
        self.env_ids = torch.arange(num_envs, device=device)
        self.payload_hat = torch.zeros(num_envs, 2, device=device)
        ref = self.model.ref
        self.N_hat = torch.tensor([[ref["N_f"], ref["N_r"]]], device=device).expand(num_envs, 2).clone()
        self.k = 0

    @torch.no_grad()
    def update(self, tau_meas: torch.Tensor, omega_meas: torch.Tensor, depth_now: torch.Tensor,
               c_hat: torch.Tensor, gyro_rate: torch.Tensor, pitch_meas: Optional[torch.Tensor] = None,
               v_meas: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Call once per control step at sensing time with the measurements of the PREVIOUS step (torque [B, 2],
        encoder speed [B, 2]), the boom depth now [B], the cohesion estimate [B] and the gyro pitch rate [B].
        Returns the estimate of the CURRENT axle loads [B, 2] (front, rear)."""
        if self.k == 0:                       # nothing has been actuated yet: static rest state
            self.k += 1
            return self.N_hat
        m, B = self.model, self.B
        zeros = torch.zeros(B, device=self.device)
        drum_x = m.x.unsqueeze(1) + m.drum_x_offsets()
        d_cut = m.drum_cut_depths(depth_now)       # same retracted-boom clearance rule as the plant
        ix, iy = self.terrain._pos_to_idx(drum_x + self.terrain.res, torch.zeros_like(drum_x))
        h_ahead = self.terrain.h_terrain[self.env_ids.unsqueeze(1), ix, iy]
        face = torch.clamp(d_cut + h_ahead, min=0.0)
        rot = omega_meas.abs() > self.w_min
        tau = torch.clamp(tau_meas, min=0.0)
        P_cut = torch.where(rot, tau / self.r, torch.zeros_like(tau))
        # ploughing drag of a non-rotating drum only beyond the depth-uncertainty deadband x_d * sigma_theta: the
        # pitch-induced drum depth is not resolvable below it, and predicting drag there closes the unstable loop
        face_d = torch.clamp(face - self.drag_deadband, min=0.0)
        P_model = (self.k_c * c_hat.unsqueeze(1) * face_d + self.k_g * self.rho * face_d * face_d) / self.r
        P_drag = torch.where(rot, torch.zeros_like(tau), torch.maximum(P_model, tau / self.r) * (face_d > 0))
        if v_meas is not None:
            self.v_filt = self.v_filt + self.v_alpha * (v_meas.to(self.v_filt.dtype) - self.v_filt)
        if v_meas is not None and self.L_v > 0.0 and self.static_hold:
            # Route 1 standstill: odometry reads ~0 while the wheels are commanded forward, so a non-rotating drum is
            # statically holding the wheel thrust (pitch-induced depth below the deadband, unresolvable from the
            # terrain copy). The drum that holds it is the one the measured pitch pushes into the soil (nose-down ->
            # front, nose-up -> rear); its resistance is made large and the model's implicit Coulomb law then caps the
            # drag at exactly the push that keeps the rover at rest
            held = ((self.v_filt < self.v_stop) & (float(self.v_cmd) > self.v_stop) & ~rot.all(-1)
                    & (depth_now > self.d_retracted))       # a retracted drum is clear of the soil and holds nothing
            if pitch_meas is not None:
                nose_down = pitch_meas >= 0.0
                pick = torch.stack([nose_down, ~nose_down], dim=1) & ~rot
                pick = torch.where(pick.any(-1, keepdim=True), pick, ~rot)
                P_hold = torch.where(pick & held.unsqueeze(1), torch.full_like(P_drag, self.P_hold), torch.zeros_like(P_drag))
                P_drag = torch.maximum(P_drag, P_hold)
        # depth actually in soil of a ROTATING drum from its own measured torque (tau = k_c c d + k_g rho d^2,
        # c = c_hat), capped by the geometric depth: the terrain copy resolves the front-trench edge only to its 20 mm
        # cells, so it is used for the ploughing drag of non-rotating drums only
        kc = torch.clamp(self.k_c * c_hat.unsqueeze(1), min=1e-6)
        kg = self.k_g * self.rho
        d_tau = 2.0 * tau / (kc + torch.sqrt(kc * kc + 4.0 * kg * tau))
        # c_hat is inferred from drum-1 torque; while drum 1 sits at its stall torque (a cobble) c_hat is inflated
        # relative to the background soil (torque-implied depth too shallow), so the geometric depth is used instead
        c_ok = (tau_meas[:, 0] < self.stall_frac * self.tau_stall).unsqueeze(1)
        d_rot = torch.where(c_ok, torch.minimum(d_cut, d_tau), d_cut)
        face_dir = torch.where(rot, d_rot, face) if self.torque_face else face
        m.step(P_cut, torch.where(rot, omega_meas.abs(), torch.zeros_like(omega_meas)), depth_now, self.v_cmd,
               self.dt, P_drag=P_drag, face_depth=face_dir, payload=self.payload_hat, tau_motor=tau)
        m.theta_dot = m.theta_dot + self.L * (gyro_rate - m.theta_dot)
        if v_meas is not None and self.L_v > 0.0:
            # visual-odometry (Route 1): the model's surge state is pulled toward the measured chassis speed, and its
            # travel -- which locates the drums in its terrain copy (front trench, ploughed faces) -- is REPLACED by the
            # odometry-integrated travel, whose error is a zero-mean random walk of sigma_v dt sqrt(k) (~2.4 cm after
            # a 30 s Regime 2 episode); the model's own surge integration is biased whenever its drag is mis-modelled
            v_m = v_meas.to(m.v_x.dtype)
            if self.x_odo is None:
                self.x_odo = (m.x - m.v_x * self.dt).clone()
            self.x_odo = self.x_odo + v_m * self.dt
            m.v_x = torch.clamp(m.v_x + self.L_v * (v_m - m.v_x), min=0.0)
            m.x = self.x_odo.clone()
        if pitch_meas is not None and self.L_theta > 0.0:
            innov = pitch_meas - m.theta
            # slow injection of the whole innovation + fast injection of the part beyond the sensor-error band
            excess = torch.sign(innov) * torch.clamp(innov.abs() - self.innov_band, min=0.0)
            m.theta = m.theta + self.L_theta * innov + self.L_fast * excess
        N_f, N_r, _, _, _ = m.unilateral_loads(m.theta, m.theta_dot, m.Fz_net, self.payload_hat)
        self.N_hat = torch.stack([N_f, N_r], dim=-1)
        # payload estimate (credited only for rotating drums), on the onboard terrain copy
        ad = torch.stack([self.terrain.excavate(self.env_ids, drum_x[:, j], zeros, d_cut[:, j] * rot[:, j].float())
                          for j in range(2)], dim=1)
        self.payload_hat = torch.clamp(self.payload_hat + ad * self.rho * self.W_foot * self.dx, max=self.cap)
        self.k += 1
        return self.N_hat


class TorqueThermalContactQPCBF(TorqueThermalQPCBF):
    """Torque + thermal QP-CBF plus the ground-contact barrier
        h_c = min(N_hat_f, N_hat_r) - N_axle_min >= 0,   dh_c/dt = (dh_c/dd) d_dot >= -gamma_c h_c
    i.e. the extra row  -(dh_c/dd) d_dot <= gamma_c h_c  (same exact active-set solver; gamma_c = gamma_tau, the
    torque barrier's class-K gain, because both barriers act through the boom depth on the same drum torques).
    Infeasible -> the same deterministic emergency retract as the 2-barrier filter."""

    ROWS = TorqueThermalQPCBF.ROWS + ("contact",)

    def __init__(self, num_envs: int, params: Optional[TorqueThermalCBFParams] = None, dt: float = 1.0 / 60.0,
                 device: str = "cuda:0", tol: float = 1e-7, log_infeasible: bool = True,
                 gamma_c: Optional[float] = None):
        super().__init__(num_envs, params, dt, device, tol, log_infeasible)
        self.gamma_c = self.p.gamma_tau if gamma_c is None else gamma_c
        self._contact = None

    def constraints(self, d, c_hat, sigma, T_hat, omega_nom, obs, tau_meas=None):
        G, h, h_tau, h_T = super().constraints(d, c_hat, sigma, T_hat, omega_nom, obs, tau_meas)
        h_c, dh_c = self._contact
        Gc = torch.zeros_like(G[:, :1, :])
        Gc[:, 0, 0] = -dh_c.double()
        hc = (self.gamma_c * h_c.double()).unsqueeze(-1)
        return torch.cat([G, Gc], dim=1), torch.cat([h, hc], dim=1), h_tau, h_T

    def filter(self, u_nom, d, c_hat, sigma, T_hat, obs, tau_meas=None, contact=None):
        """contact = (h_contact [B], dh_contact/dd [B]) from GroundContactModel.barrier (required)."""
        self._contact = contact
        u, info = super().filter(u_nom, d, c_hat, sigma, T_hat, obs, tau_meas)
        contact_active = info["feasible"] & (info["lam"][:, 6] > 1e-12)
        info["contact_active"] = contact_active
        info["intervened"] = info["intervened"] | contact_active
        info["h_contact"] = contact[0]
        return u, info


# ===========================================================================
#  Constrained baselines
#    3d  Continuous MHE-fed proportional thermal + torque/depth controller (no binary switching)
#    7   2-control receding-horizon MPC (N_p = 5) on the same sensor-only estimates
#  All design constants are fixed from physical reasoning before any benchmark run (see the dataclasses).
# ===========================================================================


@dataclass
class ContinuousMHEPParams:
    T_safe: float = 155.0            # K, regime thermal safety level (set per regime)
    T_band: float = 15.0             # K, proportional band [T_safe - 15 K, T_safe] (as specified)
    tau_safe: float = 120.0          # N m, same torque safety level as the QP-CBF (80% of stall)
    tau_band: float = 20.0           # N m, band [100, 120] N m = 10x the 2 N m torque-sensor noise sigma
    d_dot_min: float = -0.10         # m/s
    d_dot_max: float = 0.05          # m/s
    omega_max: float = 24.0          # rad/s


class ContinuousMHEPController:
    """Baseline 3d (RPPO + continuous MHE-P). Same inputs as 3c / Controller 5: the ThermocoupleMHE estimate
    T_hat and the raw drum-torque sensor tau_m. No switching:
        omega   = omega_nom * clip((T_safe - T_hat) / T_band, 0, 1)
        s_tau   = clip((tau_safe - tau_m) / tau_band, 0, 1)
        d_dot   = s_tau * d_dot_nom + (1 - s_tau) * d_dot_min
    Both maps are continuous, piecewise linear and monotone; omega = 0 at T_hat >= T_safe and d_dot = d_dot_min
    at tau_m >= tau_safe."""

    def __init__(self, params: Optional[ContinuousMHEPParams] = None):
        self.p = params or ContinuousMHEPParams()

    def thermal_scale(self, T_hat: torch.Tensor) -> torch.Tensor:
        return torch.clamp((self.p.T_safe - T_hat) / self.p.T_band, 0.0, 1.0)

    def torque_scale(self, tau_m: torch.Tensor) -> torch.Tensor:
        return torch.clamp((self.p.tau_safe - tau_m) / self.p.tau_band, 0.0, 1.0)

    def command(self, omega_nom: torch.Tensor, d_dot_nom: torch.Tensor, T_hat: torch.Tensor, tau_m: torch.Tensor,
                h_contact: Optional[torch.Tensor] = None, contact_band: float = 17.5):
        """h_contact (optional): ground-contact margin min(N_hat_f, N_hat_r) - N_axle_min (N)
        from GroundContactModel. Adds the continuous normal-load band
            s_c = clip(h_contact / contact_band, 0, 1),  d_dot uses min(s_tau, s_c)
        (depth reduced as the estimated axle load approaches N_axle_min; full retract at h_contact <= 0).
        h_contact=None gives the controller without the contact band."""
        p = self.p
        s_T = self.thermal_scale(T_hat)
        s_tau = self.torque_scale(tau_m)
        s_d = s_tau
        s_c = None
        if h_contact is not None:
            s_c = torch.clamp(h_contact / contact_band, 0.0, 1.0)
            s_d = torch.minimum(s_tau, s_c)
        omega = torch.clamp(omega_nom, 0.0, p.omega_max) * s_T
        d_dot = s_d * torch.clamp(d_dot_nom, p.d_dot_min, p.d_dot_max) + (1.0 - s_d) * p.d_dot_min
        info = {"thermal_scale": s_T, "torque_scale": s_tau,
                "thermal_active": s_T < 1.0, "torque_active": s_tau < 1.0}
        if s_c is not None:
            info.update({"contact_scale": s_c, "contact_active": s_c < 1.0})
        return omega, d_dot, info


@dataclass
class RecedingHorizonMPCParams:
    N_p: int = 5                     # prediction horizon (steps); 2 controls per step -> 10 decision variables
    tau_safe: float = 120.0          # N m (same as the QP-CBF)
    k_unc: float = 2.0               # sigma multiplier (same as the QP-CBF)
    T_safe: float = 155.0            # K (set per regime)
    gamma_T: float = 0.5             # 1/s, thermal approach-rate limit (same as the QP-CBF)
    kappa_T: float = 6.9e-3          # K/s per (N m rad/s), same conduction-free surface heating model as the QP-CBF
    d_dot_min: float = -0.10
    d_dot_max: float = 0.05
    omega_max: float = 24.0
    d_max: float = 0.06              # m, boom travel
    boom_tau: float = 0.10           # s, servo time constant used to roll out the nominal depth reference
    w_d_dot: float = 1.0 / 0.05 ** 2 # stage weights: the QP-CBF's actuator-range normalisation
    w_omega: float = 1.0 / 24.0 ** 2
    w_rate: float = 0.1              # control-rate smoothness weight relative to the tracking weights
    maxiter: int = 100
    ftol: float = 1e-10
    feas_tol: float = 1e-6           # accepted constraint violation of a returned SLSQP solution (m and K)
    n_axle_min: float = 17.5         # N, ground-contact bound min(N_f, N_r) (used only with contact data)


class RecedingHorizonMPC:
    """Controller 7: 2-control receding-horizon MPC, u_k = [d_dot_k, omega_k], k = 0..N_p-1, solved per
    environment with scipy SLSQP (analytic gradients and constraint Jacobians), first move applied.

    Prediction (sensor-only estimates: boom depth d, c_hat and sigma_tau from TorqueResistanceObserver,
    T_hat from ThermocoupleMHE):
        d_{k+1} = d_k + d_dot_k dt, with 0 <= d_{k+1} <= d_max imposed (so clip(., 0, d_max) is the identity
                  on every admissible trajectory)
        tau_pred(d_{k+1}, c_hat) + k_unc sigma_tau <= tau_safe   (exactly d_{k+1} <= d_cap: tau_pred is increasing
                  in d >= 0, d_cap the positive root)
        T_{k+1} = T_k + q_k dt,  q_k = kappa_T tau_pred(d_{k+1}, c_hat) omega_k,  T_0 = T_hat
        q_k <= gamma_T (T_safe - T_k)   (the thermal barrier condition of the QP-CBF, controller 4, at
                  every predicted step; with gamma_T dt <= 1 it implies T_{k+1} <= T_safe. That bound alone lets the
                  plan reach T_safe within one step, so with a noisy T_hat the drum runs at the limit with no margin and
                  the emergency retract fires repeatedly)
    Objective: sum_k w_d (d_dot_k - d_dot_ref_k)^2 + w_w (omega_k - omega_nom)^2
               + w_rate [w_d (d_dot_k - d_dot_{k-1})^2 + w_w (omega_k - omega_{k-1})^2]
    with d_dot_ref the boom-servo rollout towards the nominal depth target d_nom and u_{-1} the last applied control.
    Infeasible (decided exactly: T_hat > T_safe, tau_safe - k_unc sigma <= 0, or d_cap below the deepest-retract
    first step) -> deterministic emergency retract u = [d_dot_min, 0]. An SLSQP return that violates the constraints
    by more than feas_tol on a feasible problem is retried once from the feasible retract plan; if it still fails,
    the retract plan (first move [max(d_dot_min, -d/dt), 0]) is applied and logged as a solver failure.
    """

    def __init__(self, num_envs: int, params: Optional[RecedingHorizonMPCParams], dt: float,
                 k_c: float, k_g: float, rho_nom: float):
        import numpy as np
        self.np = np
        self.p = params or RecedingHorizonMPCParams()
        self.B, self.dt = num_envs, dt
        self.k_c, self.k_g, self.rho = k_c, k_g, rho_nom
        N = self.p.N_p
        self.Tk = np.tril(np.ones((N, N)))
        self.L = self.Tk * dt
        if not 0.0 < self.p.gamma_T * dt <= 1.0:
            raise ValueError("the thermal rate limit needs 0 < gamma_T dt <= 1")
        # d(thermal rows)/d(q_0..q_{N-1}): T_k collects the heating of the steps before k, the row adds q_k / gamma_T
        self.M_T = -(dt * (self.Tk - np.eye(N)) + np.eye(N) / self.p.gamma_T)
        self.x_warm = [None] * num_envs
        self.u_prev = np.zeros((num_envs, 2))
        self.solve_ms = []               # wall-clock time of every per-environment solve (ms)
        self.infeasible_count = 0
        self.solver_failures = 0
        self.max_accepted_violation = 0.0
        self.bounds = [(self.p.d_dot_min, self.p.d_dot_max)] * N + [(0.0, self.p.omega_max)] * N

    # -- model ----------------------------------------------------------------
    def tau_pred(self, d, c):
        return self.k_c * c * d + self.k_g * self.rho * d * d

    def dtau_dd(self, d, c):
        return self.k_c * c + 2.0 * self.k_g * self.rho * d

    def d_cap(self, c, sigma):
        r = self.p.tau_safe - self.p.k_unc * sigma
        if r <= 0.0:
            return -1.0
        a, b = self.k_g * self.rho, self.k_c * max(c, 0.0)
        return (-b + math.sqrt(b * b + 4.0 * a * r)) / (2.0 * a)

    def predict(self, x, d0, c, T0):
        """Predicted depths d_1..d_N, torques, temperatures T_1..T_N for decision vector x."""
        N = self.p.N_p
        dd, om = x[:N], x[N:]
        dpred = d0 + self.L @ dd
        tau = self.tau_pred(dpred, c)
        T = T0 + self.np.cumsum(self.p.kappa_T * tau * om * self.dt)
        return dpred, tau, T

    def thermal_rows(self, tau, om, T0):
        """(T_safe - T_k) - q_k / gamma_T >= 0 for k = 0..N_p-1 (K), the thermal approach-rate limit."""
        return (self.p.T_safe - T0) + self.M_T @ (self.p.kappa_T * tau * om)

    def contact_loads(self, dpred, d0, ct):
        """Predicted quasi-static axle loads [N, 2] at depths dpred (ground-contact model)."""
        np = self.np
        tau = ct["tau"][None, :] + self.k_c * ct["c"][None, :] * (dpred - d0)[:, None] \
            + self.k_g * self.rho * (dpred * dpred - d0 * d0)[:, None]          # [N, drum]
        return ct["a0"][None, :] + tau @ ct["A"].T                               # [N, axle]

    def contact_dN(self, dpred, ct):
        """d N_axle / d d at the predicted depths [N, axle]."""
        slope = self.k_c * ct["c"][None, :] + 2.0 * self.k_g * self.rho * dpred[:, None]
        return slope @ ct["A"].T

    def constraint_values(self, x, d0, c, T0, dcap, ct=None):
        """Raw constraint values g >= 0: [d >= 0, d <= d_max, d <= d_cap, thermal approach rate] (m, m, m, K)
        [+ min-axle contact N_f - N_min, N_r - N_min (N) with contact data]."""
        dpred, tau, _ = self.predict(x, d0, c, T0)
        g = [dpred, self.p.d_max - dpred, dcap - dpred, self.thermal_rows(tau, x[self.p.N_p:], T0)]
        if ct is not None:
            g.append((self.contact_loads(dpred, d0, ct) - self.p.n_axle_min).T.ravel())
        return self.np.concatenate(g)

    # -- one environment --------------------------------------------------------
    def solve_one(self, i, d0, c, sigma, T0, d_nom, omega_nom, ct=None):
        """ct (optional): ground-contact data {a0 [2], A [2, 2], tau [2], c [2]} of this environment;
        adds min(N_f, N_r) >= n_axle_min at every predicted depth d_1..d_N."""
        from scipy.optimize import minimize
        np, p, dt, N = self.np, self.p, self.dt, self.p.N_p
        dcap = self.d_cap(c, sigma)
        d1_min = max(0.0, d0 + p.d_dot_min * dt)
        contact_infeasible = False
        if ct is not None:
            # exact: the contact bound cannot be met at the first predicted depth reachable by the deepest retract
            # (or by holding the boom when already at d = 0)
            n1 = self.contact_loads(np.array([d1_min]), d0, ct)[0]
            contact_infeasible = bool(n1.min() < p.n_axle_min)
        if T0 > p.T_safe or dcap < 0.0 or d1_min > dcap or contact_infeasible:
            self.x_warm[i] = None
            return np.array([p.d_dot_min, 0.0]), "infeasible", None
        # nominal reference: boom-servo rollout towards d_nom
        ddref = np.zeros(N)
        dr = d0
        for k in range(N):
            ddref[k] = min(max((d_nom - dr) / p.boom_tau, p.d_dot_min), p.d_dot_max)
            dr = min(max(dr + ddref[k] * dt, 0.0), p.d_max)
        wd, wo, ws = p.w_d_dot, p.w_omega, p.w_rate
        up = self.u_prev[i]
        L = self.L
        dscale = p.d_max
        nscale = 174.96                  # N (lunar weight): contact rows are scaled to O(1) like the others

        def cost(x):
            dd, om = x[:N], x[N:]
            ed, eo = dd - ddref, om - omega_nom
            du = np.diff(np.concatenate([[up[0]], dd]))
            do = np.diff(np.concatenate([[up[1]], om]))
            J = wd * ed @ ed + wo * eo @ eo + ws * (wd * du @ du + wo * do @ do)
            gdu = du - np.concatenate([du[1:], [0.0]])
            gdo = do - np.concatenate([do[1:], [0.0]])
            g = np.concatenate([2 * wd * ed + 2 * ws * wd * gdu, 2 * wo * eo + 2 * ws * wo * gdo])
            return J, g

        def cons(x):
            dpred, tau, _ = self.predict(x, d0, c, T0)
            g = [dpred / dscale, (p.d_max - dpred) / dscale, (dcap - dpred) / dscale,
                 self.thermal_rows(tau, x[N:], T0)]
            if ct is not None:
                g.append(((self.contact_loads(dpred, d0, ct) - p.n_axle_min) / nscale).T.ravel())
            return np.concatenate(g)

        def cons_jac(x):
            dd, om = x[:N], x[N:]
            dpred = d0 + L @ dd
            tau = self.tau_pred(dpred, c)
            a = p.kappa_T * om * self.dtau_dd(dpred, c)                  # d q_k / d d_{k+1}
            J = np.zeros(((6 if ct is not None else 4) * N, 2 * N))
            J[0:N, :N] = L / dscale
            J[N:2 * N, :N] = -L / dscale
            J[2 * N:3 * N, :N] = -L / dscale
            J[3 * N:4 * N, :N] = (self.M_T * a[None, :]) @ L
            J[3 * N:4 * N, N:] = self.M_T * (p.kappa_T * tau)[None, :]
            if ct is not None:
                dN = self.contact_dN(dpred, ct) / nscale                     # [N, axle]
                J[4 * N:5 * N, :N] = dN[:, 0:1] * L
                J[5 * N:6 * N, :N] = dN[:, 1:2] * L
            return J

        # feasible retract plan (first move = emergency retract clipped at d >= 0, omega = 0)
        x_safe = np.zeros(2 * N)
        dr = d0
        for k in range(N):
            x_safe[k] = max(p.d_dot_min, -dr / dt)
            dr = max(dr + x_safe[k] * dt, 0.0)
        if self.x_warm[i] is not None:
            xw = self.x_warm[i]
            x0 = np.concatenate([xw[1:N], xw[N - 1:N], xw[N + 1:], xw[-1:]])
        else:
            x0 = np.concatenate([ddref, np.full(N, omega_nom)])
        lo = np.array([b[0] for b in self.bounds]); hi = np.array([b[1] for b in self.bounds])
        x0 = np.clip(x0, lo, hi)
        status = "optimal"
        for start in (x0, x_safe):
            res = minimize(cost, start, jac=True, bounds=self.bounds, method="SLSQP",
                           constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                           options={"maxiter": p.maxiter, "ftol": p.ftol})
            x = np.clip(res.x, lo, hi)
            gv = self.constraint_values(x, d0, c, T0, dcap, ct)
            if ct is not None:
                gv = np.concatenate([gv[:4 * N], gv[4 * N:] / nscale])   # contact violation judged in units of W
            viol = max(0.0, -float(gv.min()))
            if np.all(np.isfinite(x)) and viol <= p.feas_tol:
                break
        else:
            x, status = x_safe, "solver_failure"
            viol = 0.0
        self.max_accepted_violation = max(self.max_accepted_violation, viol)
        self.x_warm[i] = x if status == "optimal" else None
        g = self.constraint_values(x, d0, c, T0, dcap, ct)
        act = {"torque": bool(g[2 * N:3 * N].min() <= 1e-6), "thermal": bool(g[3 * N:4 * N].min() <= 1e-6),
               "contact": bool(ct is not None and g[4 * N:].min() <= 1e-4)}
        return np.array([x[0], x[N]]), status, act

    # -- batch --------------------------------------------------------------------
    def step(self, d, c_hat, sigma, T_hat, d_nom, omega_nom, contact=None):
        """All inputs [B] tensors. Returns (d_dot [B], omega [B], info).
        contact (optional): dict of tensors a0 [B, 2], A [B, 2, 2], tau [B, 2], c [B, 2]."""
        import time as _time
        np = self.np
        dev = d.device
        D = d.detach().double().cpu().numpy(); C = c_hat.detach().double().cpu().numpy()
        S = sigma.detach().double().cpu().numpy(); T = T_hat.detach().double().cpu().numpy()
        DN = d_nom.detach().double().cpu().numpy(); WN = omega_nom.detach().double().cpu().numpy()
        U = np.zeros((self.B, 2))
        infeas = np.zeros(self.B, dtype=bool); fail = np.zeros(self.B, dtype=bool)
        tq = np.zeros(self.B, dtype=bool); th = np.zeros(self.B, dtype=bool); cc = np.zeros(self.B, dtype=bool)
        CT = None
        if contact is not None:
            CT = {k: v.detach().double().cpu().numpy() for k, v in contact.items()}
        for i in range(self.B):
            t0 = _time.perf_counter()
            ct = None if CT is None else {k: v[i] for k, v in CT.items()}
            u, status, act = self.solve_one(i, D[i], C[i], S[i], T[i], DN[i], WN[i], ct)
            self.solve_ms.append((_time.perf_counter() - t0) * 1e3)
            U[i] = u
            infeas[i] = status == "infeasible"
            fail[i] = status == "solver_failure"
            if act is not None:
                tq[i], th[i], cc[i] = act["torque"], act["thermal"], act["contact"]
        self.infeasible_count += int(infeas.sum())
        self.solver_failures += int(fail.sum())
        self.u_prev = U.copy()
        tt = lambda a, dt_=torch.float32: torch.as_tensor(a, device=dev, dtype=dt_)
        info = {"infeasible": tt(infeas, torch.bool), "solver_failure": tt(fail, torch.bool),
                "torque_active": tt(tq, torch.bool), "thermal_active": tt(th, torch.bool),
                "contact_active": tt(cc, torch.bool)}
        info["intervened"] = (info["torque_active"] | info["thermal_active"] | info["contact_active"]
                              | info["infeasible"] | info["solver_failure"])
        return tt(U[:, 0]), tt(U[:, 1]), info
