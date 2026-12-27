"""
GeoCryo-Dig Dimensionless Fisher Information & Identifiability Analysis (Gate 4)
================================================================================
Reproducibility Artifact for Acta Astronautica / ASCE J. Aerospace Engineering

Implements:
  1. Dimensionless parameter normalization: theta_tilde = theta / theta_nom
  2. Dimensionless nuisance parameter normalization: psi_tilde = psi / psi_nom
  3. Sensor noise normalization: y_tilde = y / sigma_y
  4. Dimensionless Jacobians: S_theta = d(y_tilde) / d(theta_tilde)
  5. Effective Fisher Information Matrix (accounting for nuisance parameters):
       I_eff = I_tt - I_tp * (I_pp + W_psi_prior)^(-1) * I_pt
  6. Cramér-Rao Lower Bounds (CRLB) and dimensionless condition numbers
  7. Physical observability analysis: single-depth (weakly identifiable) vs.
     multi-depth + controlled thermal pulse excitation (full rank recovery).
"""

import math
import sys
import os
from typing import Dict, Tuple, Optional
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    DRUM_RADIUS,
    DRUM_WIDTH,
    LUNAR_G,
)

# Nominal physical parameters
THETA_NOM = {
    "cohesion_Pa": 2000.0,
    "phi_deg": 38.0,
    "ice_content": 0.05,
}

PSI_NOM = {
    "bulk_density": 1600.0,
    "k_eff": 1e-3,
    "eta_soil": 0.85,
}

# Sensor noise standard deviations from NoisySensorModel
SIGMA_OBS = {
    "torque_Nm": 2.0,
    "normal_force_N": 5.0,
    "delta_T_K": 0.5,
}

# Prior uncertainties on nuisance parameters (relative standard deviation)
PSI_PRIOR_REL_STD = {
    "bulk_density": 0.10,   # 10% density variability
    "k_eff": 0.25,          # 25% dry regolith conductivity uncertainty
    "eta_soil": 0.10,       # 10% drivetrain friction fraction uncertainty
}


def forward_observation_model(  # LEGACY (pre-Option-B)
    theta: torch.Tensor,       # [c, phi, w_i]
    psi: torch.Tensor,         # [rho, k_eff, eta]
    cut_depth: float = 0.03,
    omega: float = 12.0,
    T_ambient: float = 80.0,
    device: str = "cuda:0",
) -> torch.Tensor:
    """
    Physical observation mapping: [theta, psi] -> [torque, F_z, delta_T].
    Includes ice cementation strength scaling and contact thermal inertia physics.
    """
    c, phi, w_i = theta[0], theta[1], theta[2]
    rho, k_eff, eta = psi[0], psi[1], psi[2]

    # Effective cohesion including cryogenic ice cementation
    c_eff = c * (1.0 + 15.0 * w_i)

    c_t = c_eff.unsqueeze(0).unsqueeze(0)
    rho_t = rho.unsqueeze(0).unsqueeze(0)
    d_t = torch.tensor([[cut_depth]], device=device, dtype=theta.dtype)

    P, Fx, Fz, _ = compute_cutting_force_vectorized(
        alpha_deg=60.0,
        delta_deg=20.0,
        phi_deg=float(phi.item()),
        cohesion=c_t,
        bulk_density=rho_t,
        cut_depth=d_t,
        gravity=LUNAR_G,
        device=device,
    )
    torque = P[0, 0] * DRUM_RADIUS
    fz = Fz[0, 0]

    # Contact surface frictional heating & transient conduction
    contact_area = 0.08  # m^2
    q_flux = eta * torch.clamp(torque, max=150.0) * omega / contact_area

    # Ice saturation enhances conductivity and heat capacity
    c_p = 800.0 + 1500.0 * w_i
    k_soil = k_eff * (1.0 + 20.0 * w_i)
    gamma_thermal = torch.sqrt(torch.clamp(k_soil * rho * c_p, min=1e-6))
    t_contact = 0.15  # seconds
    delta_T = 2.0 * q_flux * math.sqrt(t_contact / math.pi) / gamma_thermal

    return torch.stack([torque, fz, delta_T])


def compute_dimensionless_jacobian(
    theta_nom: torch.Tensor,
    psi_nom: torch.Tensor,
    sigma_obs: torch.Tensor,
    cut_depth: float,
    omega: float = 12.0,
    T_ambient: float = 80.0,
    epsilon: float = 1e-4,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute dimensionless Jacobians:
      S_theta_ij = d(y_i / sigma_i) / d(theta_j / theta_nom_j)
      S_psi_ik   = d(y_i / sigma_i) / d(psi_k / psi_nom_k)
    """
    n_theta = len(theta_nom)
    n_psi = len(psi_nom)
    n_obs = len(sigma_obs)

    S_theta = torch.zeros(n_obs, n_theta, device=device, dtype=theta_nom.dtype)
    for j in range(n_theta):
        th_plus = theta_nom.clone()
        th_minus = theta_nom.clone()
        th_plus[j] *= (1.0 + epsilon)
        th_minus[j] *= (1.0 - epsilon)
        y_plus = forward_observation_model(th_plus, psi_nom, cut_depth, omega, T_ambient, device)
        y_minus = forward_observation_model(th_minus, psi_nom, cut_depth, omega, T_ambient, device)
        S_theta[:, j] = (y_plus - y_minus) / (2.0 * epsilon * sigma_obs)

    S_psi = torch.zeros(n_obs, n_psi, device=device, dtype=theta_nom.dtype)
    for k in range(n_psi):
        ps_plus = psi_nom.clone()
        ps_minus = psi_nom.clone()
        ps_plus[k] *= (1.0 + epsilon)
        ps_minus[k] *= (1.0 - epsilon)
        y_plus = forward_observation_model(theta_nom, ps_plus, cut_depth, omega, T_ambient, device)
        y_minus = forward_observation_model(theta_nom, ps_minus, cut_depth, omega, T_ambient, device)
        S_psi[:, k] = (y_plus - y_minus) / (2.0 * epsilon * sigma_obs)

    return S_theta, S_psi


def compute_effective_fisher(
    S_theta: torch.Tensor,
    S_psi: torch.Tensor,
    W_psi_prior: torch.Tensor,
    theta_nom: torch.Tensor,
) -> Dict:
    """
    Compute effective dimensionless Fisher Information Matrix:
      I_eff = I_tt - I_tp * (I_pp + W_psi_prior)^(-1) * I_pt
    """
    I_tt = S_theta.T @ S_theta
    I_tp = S_theta.T @ S_psi
    I_pp = S_psi.T @ S_psi + W_psi_prior

    I_pp_inv = torch.linalg.inv(I_pp)
    I_eff = I_tt - I_tp @ I_pp_inv @ I_tp.T

    eigvals = torch.linalg.eigvalsh(I_eff).sort(descending=True)[0]
    pos_eigvals = eigvals[eigvals > 1e-12]
    cond = (pos_eigvals[0] / pos_eigvals[-1]).item() if len(pos_eigvals) > 1 else float('inf')

    # CRLB in physical units
    try:
        cov_theta = torch.linalg.inv(I_eff)
        var_theta = torch.clamp(torch.diag(cov_theta), min=0.0)
        crlb = torch.sqrt(var_theta) * theta_nom
    except RuntimeError:
        crlb = torch.full_like(theta_nom, float('nan'))

    threshold = 1e-6 * eigvals[0] if eigvals[0] > 0 else 1e-6
    rank = int((eigvals > threshold).sum().item())

    return {
        "I_eff": I_eff,
        "eigenvalues": eigvals.tolist(),
        "condition_number": cond,
        "rank": rank,
        "crlb": crlb.tolist(),
    }


def run_legacy_identifiability_analysis(device: str = "cuda:0") -> Dict:
    """
    LEGACY (pre-Option-B) analysis: c(1 + 15 w_i), analytic un-lagged 0.15 s pulse, normal-force channel.
    Run complete dimensionless Fisher Information Identifiability Analysis.
    Compares single-depth unexcited cutting against multi-depth + thermal-pulse probing.
    """
    theta_nom = torch.tensor(
        [THETA_NOM["cohesion_Pa"], THETA_NOM["phi_deg"], THETA_NOM["ice_content"]],
        device=device, dtype=torch.float64,
    )
    psi_nom = torch.tensor(
        [PSI_NOM["bulk_density"], PSI_NOM["k_eff"], PSI_NOM["eta_soil"]],
        device=device, dtype=torch.float64,
    )
    sigma_obs = torch.tensor(
        [SIGMA_OBS["torque_Nm"], SIGMA_OBS["normal_force_N"], SIGMA_OBS["delta_T_K"]],
        device=device, dtype=torch.float64,
    )
    psi_prior_rel = torch.tensor(
        [PSI_PRIOR_REL_STD["bulk_density"], PSI_PRIOR_REL_STD["k_eff"], PSI_PRIOR_REL_STD["eta_soil"]],
        device=device, dtype=torch.float64,
    )
    W_psi_prior = torch.diag(1.0 / psi_prior_rel**2)

    # 1. Single-depth steady cutting (d=30mm, omega=12 rad/s)
    S_th_s, S_ps_s = compute_dimensionless_jacobian(
        theta_nom, psi_nom, sigma_obs, cut_depth=0.030, omega=12.0, device=device,
    )
    res_single = compute_effective_fisher(S_th_s, S_ps_s, W_psi_prior, theta_nom)

    # 2. Multi-depth + controlled thermal-pulse probing excitation
    regimes = [
        (0.015, 8.0),   # shallow slow cut
        (0.035, 14.0),  # nominal working cut
        (0.055, 20.0),  # deep high-torque cut
        (0.025, 24.0),  # high-speed thermal pulse
    ]
    S_th_list, S_ps_list = [], []
    for d, om in regimes:
        st, sp = compute_dimensionless_jacobian(
            theta_nom, psi_nom, sigma_obs, cut_depth=d, omega=om, device=device,
        )
        S_th_list.append(st)
        S_ps_list.append(sp)

    S_th_m = torch.cat(S_th_list, dim=0)
    S_ps_m = torch.cat(S_ps_list, dim=0)
    res_multi = compute_effective_fisher(S_th_m, S_ps_m, W_psi_prior, theta_nom)

    return {
        "single_depth": res_single,
        "multi_depth": res_multi,
        "nominal_values": THETA_NOM,
    }

# Backward compatibility aliases
compute_observation_jacobian = compute_dimensionless_jacobian
compute_fisher_information = compute_effective_fisher

# =============================================================================================================
#  FIM on the benchmark plant with the installed sensors
# =============================================================================================================
#
#  The functions above (forward_observation_model, run_legacy_identifiability_analysis) are the pre-Option-B
#  analysis: effective cohesion c (1 + 15 w_i), an analytic semi-infinite thermal response with ad hoc heat
#  capacity/conductivity laws, an un-lagged 0.15 s surface-temperature pulse and a normal-force channel that no
#  installed sensor measures. They are kept, clearly labelled LEGACY, only for reference.
#
#  The benchmark-plant forward model below uses exactly what the benchmark simulates and measures:
#    cohesion     c(T_s, w_i) = c_dry sigma_BTS(T_s, w_i) / sigma_BTS(77.2 K, 3 %)   (CryogenicStrengthModel, bilinear)
#    cutting      planar-wedge FEE resultant at depth d (compute_cutting_force_vectorized, alpha 60, delta 20 deg)
#    torque       tau = P r_drum (NoisySensorModel torque channel, sigma 2 N m)
#    heating      q = eta tau omega / A_contact into the benchmark ThermalColumn (16-cell FV enthalpy column,
#                 Hayne profiles, ice-bridge conductivity, sublimation), column density scaled by rho / rho_nom,
#                 conductivity scaled by k_eff / k_eff,nom
#    thermocouple first-order lag tau_tc = 2.0 s (NoisySensorModel.thermo_lag_tau), observed at the end of the
#                 heating pulse; sigma 0.5 K (assumed: the installed sensor model applies the lag but no noise)
#  Excitations: (a) the original 0.15 s pulse, (b) a 3.0 s dwell (realistic multi-second excitation; PRIMARY).
#  Designs: single depth (30 mm, 12 rad/s) and multi-depth (15/8, 35/14, 55/20, 25/24 mm / rad/s).
#  Sensor sets: 'installed' = {torque, lagged thermocouple} (canonical); 'hypothetical_Fz' adds a normal-force
#  load cell (sigma 5 N) that the rover does NOT carry, for comparison with the legacy analysis.

TAU_TC_S = 2.0
T_AMBIENT_FIM_K = 80.0
PULSES_S = {"pulse_0p15s": 0.15, "dwell_3s": 3.0}
PRIMARY_PULSE = "dwell_3s"
SINGLE_DESIGN = [(0.030, 12.0)]
MULTI_DESIGN = [(0.015, 8.0), (0.035, 14.0), (0.055, 20.0), (0.025, 24.0)]
SIGMA_INSTALLED = {"torque_Nm": 2.0, "thermocouple_K": 0.5}
SIGMA_FZ_N = 5.0
FRICTION_HEAT_FRACTION_NOM = 0.85
CONTACT_AREA_FIM = 0.08
THETA_NOM_B = {"cohesion_dry_Pa": 2000.0, "phi_deg": 38.0, "ice_content": 0.05}
PSI_NOM_B = {"bulk_density": 1600.0, "k_eff_scale": 1.0, "eta_friction_heat": FRICTION_HEAT_FRACTION_NOM}
PSI_PRIOR_REL_STD_B = {"bulk_density": 0.10, "k_eff_scale": 0.25, "eta_friction_heat": 0.10}
# FIM numerics: pure float64 forward model, 2001-angle beta* grid, central differences
# with relative step h = 1e-4, convergence checked against h / 2; practical identifiability: CRLB <= 30 % of nominal
N_BETA_FIM = 2001
FD_EPS = 1e-4
PRACTICAL_CRLB_PCT = 30.0


def _strength_model():
    from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
    return CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device="cpu")


def benchmark_cohesion(c_dry, T_s, w_i, sm=None):
    """Benchmark cohesion law c(T_s, w_i) = c_dry sigma_BTS(T_s, w_i) / sigma_BTS(77.2 K, 0.03)."""
    sm = sm or _strength_model()
    ref = sm.compute_bts(torch.tensor(77.2, dtype=torch.float64), torch.tensor(0.03, dtype=torch.float64))
    return c_dry * sm.compute_bts(torch.as_tensor(T_s, dtype=torch.float64), w_i) / ref


class _FIMColumn:
    """Benchmark ThermalColumn with density / conductivity scaled by the nuisance parameters."""

    def __new__(cls, T0, w0, rho_scale, k_scale):
        from geocryo_robot.thermo.cryo_thermodynamics import ThermalColumn

        class Scaled(ThermalColumn):
            def conductivity(self):
                return super().conductivity() * k_scale

        col = Scaled(num_envs=1, num_drums=1, n_z=16, initial_T=float(T0), initial_ice_wt=0.0, device="cpu")
        col.rho_b = col.rho_b * rho_scale
        col.w_i = torch.full_like(col.T, 0.0) + w0
        col._compute_derived()
        col.M_ice_initial = col._total_ice_mass().clone()
        return col


def benchmark_forward_observation(theta, psi, cut_depth, omega, t_pulse, tau_tc=TAU_TC_S,
                                  T_ambient=T_AMBIENT_FIM_K, sm=None, return_details=False, n_beta=N_BETA_FIM):
    """[theta = (c_dry, phi, w_i), psi = (rho, k_scale, eta)] -> (torque, F_z, lagged thermocouple rise).
    float64 throughout; F_z is the vertical component of the FEE resultant on the rotating drum in the benchmark's
    rotation sense (terramechanics.fee_resultant_factors), F_z = fz(d) P."""
    from geocryo_robot.physics.terramechanics import (compute_cutting_force_vectorized, DRUM_RADIUS, LUNAR_G,
                                                      fee_resultant_factors)
    c_dry, phi, w_i = theta[0], theta[1], theta[2]
    rho, k_scale, eta = psi[0], psi[1], psi[2]
    c = benchmark_cohesion(c_dry, T_ambient, w_i, sm)
    P, _, _, beta_star = compute_cutting_force_vectorized(
        alpha_deg=60.0, delta_deg=20.0, phi_deg=float(phi), cohesion=c.view(1, 1).double(),
        bulk_density=rho.view(1, 1).double(), cut_depth=torch.tensor([[cut_depth]], dtype=torch.float64),
        gravity=LUNAR_G, device="cpu", n_beta=n_beta)
    _, fz, _ = fee_resultant_factors(float(cut_depth), 60.0, 20.0)
    Fz = P * fz
    torque = P[0, 0] * DRUM_RADIUS
    q = eta * torch.clamp(torque, max=150.0) * omega / CONTACT_AREA_FIM
    col = _FIMColumn(T_ambient, w_i, rho / PSI_NOM_B["bulk_density"], k_scale)
    n = max(15, int(math.ceil(t_pulse / 0.05)))
    dt = t_pulse / n
    # exact first-order lag over one step (piecewise-constant input); tau_tc = 0 is the zero-lag counterfactual
    a = 1.0 - math.exp(-dt / tau_tc) if tau_tc > 0.0 else 1.0
    T_tc = torch.tensor(float(T_ambient), dtype=torch.float64)
    T_s = T_tc
    for _ in range(n):
        col.step(q.view(1, 1), dt, enable_sublimation=True)
        T_s = col.T[0, 0, 0]
        T_tc = T_tc + a * (T_s - T_tc)
    y = torch.stack([torque, Fz[0, 0], T_tc - T_ambient])
    if return_details:
        return y, {"dtype_P": str(P.dtype), "dtype_column_T": str(col.T.dtype), "dtype_y": str(y.dtype),
                   "beta_star_deg": float(beta_star[0, 0]) * 180.0 / math.pi, "n_beta": n_beta,"surface_rise_K": float(T_s - T_ambient), "thermocouple_rise_K": float(T_tc - T_ambient),
                   "lag_attenuation": float((T_tc - T_ambient) / (T_s - T_ambient)) if float(T_s - T_ambient) else None,
                   "q_W_m2": float(q), "torque_Nm": float(torque), "cohesion_Pa": float(c),
                   "melt_exceeded": bool(col.melt_exceeded.any())}
    return y


def _jacobians(theta, psi, design, t_pulse, sigma, rows, sm, eps=FD_EPS, n_beta=N_BETA_FIM):
    S_th, S_ps = [], []
    for d, om in design:
        def f(th, ps):
            return benchmark_forward_observation(th, ps, d, om, t_pulse, sm=sm, n_beta=n_beta)[rows]
        st = torch.zeros(len(rows), 3, dtype=torch.float64)
        sp = torch.zeros(len(rows), 3, dtype=torch.float64)
        for j in range(3):
            tp, tm = theta.clone(), theta.clone()
            tp[j] *= 1 + eps; tm[j] *= 1 - eps
            st[:, j] = (f(tp, psi) - f(tm, psi)) / (2 * eps * sigma)
            pp, pm = psi.clone(), psi.clone()
            pp[j] *= 1 + eps; pm[j] *= 1 - eps
            sp[:, j] = (f(theta, pp) - f(theta, pm)) / (2 * eps * sigma)
        S_th.append(st); S_ps.append(sp)
    return torch.cat(S_th), torch.cat(S_ps)


def canonical_fisher(S_theta, S_psi, W_psi_prior, theta_nom):
    """Effective FIM I_eff = I_tt - I_tp (I_pp + W)^-1 I_pt with ONE eigen-decomposition (numpy eigh of the
    symmetrised matrix); every reported eigenvalue / eigenvector / rank / kappa / CRLB derives from it."""
    import numpy as np
    I_tt = S_theta.T @ S_theta
    I_tp = S_theta.T @ S_psi
    I_pp = S_psi.T @ S_psi + W_psi_prior
    I_eff = I_tt - I_tp @ torch.linalg.solve(I_pp, I_tp.T)
    M = 0.5 * (I_eff + I_eff.T).cpu().numpy()
    ev, V = np.linalg.eigh(M)                       # ascending
    order = np.argsort(ev)[::-1]                    # descending
    ev, V = ev[order], V[:, order]
    tol = 1e-9 * max(ev[0], 1e-300)
    rank = int((ev > tol).sum())
    kappa = float(ev[0] / ev[rank - 1]) if rank >= 1 else float("inf")
    kappa_full = float(ev[0] / ev[-1]) if ev[-1] > 0 else float("inf")
    nom = theta_nom.cpu().numpy()
    if rank == len(ev):
        cov = (V / ev) @ V.T
        rel = np.sqrt(np.clip(np.diag(cov), 0, None))
        crlb = (rel * nom).tolist()
        rel_pct = (100 * rel).tolist()
        note = "full rank: CRLB = sqrt(diag(I_eff^-1)) x nominal"
    else:
        null = V[:, rank:]
        null_comp = np.sqrt((null ** 2).sum(axis=1))
        cov = (V[:, :rank] / ev[:rank]) @ V[:, :rank].T
        rel = np.sqrt(np.clip(np.diag(cov), 0, None))
        rel_pct = [None if null_comp[j] > 1e-2 else float(100 * rel[j]) for j in range(len(nom))]
        crlb = [None if r is None else r / 100 * nom[j] for j, r in enumerate(rel_pct)]
        note = "rank-deficient: null = unbounded (parameter axis has a null-space component > 0.01)"
    return {"I_eff": M.tolist(), "eigenvalues_descending": ev.tolist(),
            "eigenvectors_columns_c_phi_wi": V.tolist(), "rank": rank, "rank_tolerance": tol,
            "condition_number": kappa, "condition_number_full": kappa_full,
            "crlb": crlb, "crlb_relative_pct": rel_pct, "crlb_note": note,
            "practically_identifiable": [bool(r is not None and r <= PRACTICAL_CRLB_PCT) for r in rel_pct],
            "practical_identifiability_rule": f"crlb_relative_pct <= {PRACTICAL_CRLB_PCT:g} % of the nominal value"}


def _rel_diff(a, b, floor=1e-300):
    """Largest relative difference; values below `floor` in magnitude (e.g. numerically-zero eigenvalues of a
    rank-deficient FIM, below its rank tolerance 1e-9 lambda_max) are compared against the floor."""
    out = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            if (x is None) != (y is None):
                return float("inf")
            continue
        out = max(out, abs(x - y) / max(abs(x), abs(y), floor))
    return out


def run_benchmark_plant_fim(eps=FD_EPS, n_beta=N_BETA_FIM, check_convergence=True):
    """All cases: pulses x sensor sets x designs (benchmark plant, tau_tc = 2.0 s). With check_convergence, every case
    is recomputed with step h / 2 and the largest relative change of its eigenvalues and CRLBs is logged."""
    sm = _strength_model()
    theta = torch.tensor([THETA_NOM_B["cohesion_dry_Pa"], THETA_NOM_B["phi_deg"], THETA_NOM_B["ice_content"]],
                         dtype=torch.float64)
    psi = torch.tensor([PSI_NOM_B["bulk_density"], PSI_NOM_B["k_eff_scale"], PSI_NOM_B["eta_friction_heat"]],
                       dtype=torch.float64)
    W = torch.diag(1.0 / torch.tensor(list(PSI_PRIOR_REL_STD_B.values()), dtype=torch.float64) ** 2)
    sets = {"installed": ([0, 2], torch.tensor([SIGMA_INSTALLED["torque_Nm"], SIGMA_INSTALLED["thermocouple_K"]],
                                               dtype=torch.float64)),
            "hypothetical_Fz": ([0, 1, 2], torch.tensor([SIGMA_INSTALLED["torque_Nm"], SIGMA_FZ_N,
                                                          SIGMA_INSTALLED["thermocouple_K"]], dtype=torch.float64))}
    out = {}
    for pname, tp in PULSES_S.items():
        out[pname] = {}
        _, det = benchmark_forward_observation(theta, psi, 0.030, 12.0, tp, sm=sm, return_details=True)
        out[pname]["nominal_response_30mm_12rad_s"] = det
        for sname, (rows, sig) in sets.items():
            out[pname][sname] = {}
            for dname, design in (("single_depth", SINGLE_DESIGN), ("multi_depth", MULTI_DESIGN)):
                S_t, S_p = _jacobians(theta, psi, design, tp, sig, rows, sm, eps=eps, n_beta=n_beta)
                c = canonical_fisher(S_t, S_p, W, theta)
                c["numerics"] = {"dtype": str(S_t.dtype), "fd_scheme": "central", "h_relative": eps,
                                 "beta_grid_size": n_beta}
                if check_convergence:
                    S_t2, S_p2 = _jacobians(theta, psi, design, tp, sig, rows, sm, eps=eps / 2, n_beta=n_beta)
                    c2 = canonical_fisher(S_t2, S_p2, W, theta)
                    c["numerics"].update({
                        "h_half": eps / 2,
                        "eigenvalues_descending_h_half": c2["eigenvalues_descending"],
                        "crlb_relative_pct_h_half": c2["crlb_relative_pct"],
                        "max_rel_diff_eigenvalues_h_vs_half_h": _rel_diff(c["eigenvalues_descending"],
                                                                          c2["eigenvalues_descending"],
                                                                          floor=c["rank_tolerance"]),
                        "rank_h_half": c2["rank"],
                        "max_rel_diff_crlb_h_vs_half_h": _rel_diff(c["crlb_relative_pct"], c2["crlb_relative_pct"]),
                        "max_rel_diff_jacobian_h_vs_half_h": float(
                            (torch.cat([S_t, S_p], 1) - torch.cat([S_t2, S_p2], 1)).abs().max()
                            / torch.cat([S_t, S_p], 1).abs().max())})
                    c["numerics"]["max_rel_diff_h_vs_half_h"] = max(
                        c["numerics"]["max_rel_diff_eigenvalues_h_vs_half_h"], c["numerics"]["max_rel_diff_crlb_h_vs_half_h"])
                out[pname][sname][dname] = c
    return out


# =============================================================================================================
#  Full 60 Hz telemetry FIM and the tau_tc = 0 counterfactual
# =============================================================================================================
#
#  The cases above keep ONE torque and ONE thermocouple sample per depth. Here every depth contributes the whole 3 s
#  dwell sampled at the control rate (180 samples per channel), for tau_tc = 2.0 s (installed) and tau_tc = 0 s (the
#  thermocouple reads the contact temperature without lag). Comparing the four combinations separates what the
#  excitation design makes structurally identifiable (rank) from what the sensor lag and the sample count cost (kappa,
#  CRLB). In the time series the drum torque follows the benchmark plant: c = c(T_s(t), w_i) is re-evaluated at every
#  sample, so the torque channel also sees the softening of the heated face. frozen_cohesion = True reproduces the
#  one-sample model (c at the ambient temperature) and is used to validate the batched simulator against it.
#
#  Noise models (per channel, over the concatenated dwells of a design, R = covariance of the stacked samples):
#    white            R = sigma^2 I                               torque 2.0 N m, thermocouple 0.5 K
#    installed_drift  exactly NoisySensorModel: white + torque bias random walk of 0.01 N m per sample (bias 0 at the
#                     start), thermocouple white only
#    bias_drift       conservative, ASSUMED: white + random walk (torque 0.01 N m, thermocouple 0.0025 K per sample, the
#                     same walk / white ratio) + an unknown constant offset per channel with a 1-sigma prior equal to the
#                     white sigma (2.0 N m, 0.5 K). Averaging cannot remove the offset.

FS_TELEMETRY_HZ = 60.0
DWELL_S = 3.0
TAU_TC_CASES = (0.0, TAU_TC_S)
NOISE_MODELS = {
    "white": {"torque_Nm": {"sigma": 2.0, "walk": 0.0, "offset": 0.0},
              "thermocouple_K": {"sigma": 0.5, "walk": 0.0, "offset": 0.0}},
    "installed_drift": {"torque_Nm": {"sigma": 2.0, "walk": 0.01, "offset": 0.0},
                        "thermocouple_K": {"sigma": 0.5, "walk": 0.0, "offset": 0.0}},
    "bias_drift": {"torque_Nm": {"sigma": 2.0, "walk": 0.01, "offset": 2.0},
                   "thermocouple_K": {"sigma": 0.5, "walk": 0.0025, "offset": 0.5}},
}


def simulate_dwell(thetas, psis, depths, omegas, t_dwell=DWELL_S, fs=FS_TELEMETRY_HZ, frozen_cohesion=False,
                   n_beta=N_BETA_FIM, T_ambient=T_AMBIENT_FIM_K):
    """Batched float64 dwell simulation of E independent cases (thetas [E, 3], psis [E, 3], depths [E], omegas [E]).
    Returns (torque [n_t, E] N m, T_s [n_t, E] K), sampled at fs; torque sample k uses the cohesion at the contact
    temperature at the start of step k (plant order), temperature sample k is taken at its end."""
    from geocryo_robot.thermo.cryo_thermodynamics import ThermalColumn
    E = thetas.shape[0]
    dt = 1.0 / fs
    n_t = int(round(t_dwell * fs))
    sm = _strength_model()
    k_scale = psis[:, 1].view(E, 1, 1)

    class Scaled(ThermalColumn):
        def conductivity(self):
            return super().conductivity() * k_scale

    col = Scaled(num_envs=E, num_drums=1, n_z=16, initial_T=float(T_ambient), initial_ice_wt=0.0, device="cpu")
    col.rho_b = col.rho_b * (psis[:, 0] / PSI_NOM_B["bulk_density"]).view(E, 1, 1)
    col.w_i = torch.zeros_like(col.T) + thetas[:, 2].view(E, 1, 1)
    col.reset_reference()
    phis = thetas[:, 1]
    groups = [(float(p), (phis == p).nonzero(as_tuple=True)[0]) for p in torch.unique(phis)]

    def torque_of(T_s):
        c = benchmark_cohesion(thetas[:, 0], T_s, thetas[:, 2], sm)
        out = torch.empty(E, dtype=torch.float64)
        for p, idx in groups:
            P, _, _, _ = compute_cutting_force_vectorized(
                alpha_deg=60.0, delta_deg=20.0, phi_deg=p, cohesion=c[idx], bulk_density=psis[idx, 0],
                cut_depth=depths[idx], gravity=LUNAR_G, device="cpu", n_beta=n_beta)
            out[idx] = P * DRUM_RADIUS
        return out

    T_s = torch.full((E,), float(T_ambient), dtype=torch.float64)
    tau = torque_of(T_s)
    taus, temps = [], []
    for k in range(n_t):
        if k > 0 and not frozen_cohesion:
            tau = torque_of(T_s)
        q = psis[:, 2] * torch.clamp(tau, max=150.0) * omegas / CONTACT_AREA_FIM
        col.step(q.view(E, 1), dt, enable_sublimation=True)
        T_s = col.T[:, 0, 0].clone()
        taus.append(tau.clone()); temps.append(T_s)
    return torch.stack(taus), torch.stack(temps)


def thermocouple_response(T_s, tau_tc, fs=FS_TELEMETRY_HZ, T_ambient=T_AMBIENT_FIM_K):
    """First-order-lagged thermocouple reading [n_t, E] of the contact temperature; tau_tc = 0 returns it unchanged."""
    if tau_tc <= 0.0:
        return T_s.clone()
    a = 1.0 - math.exp(-1.0 / (fs * tau_tc))
    y = torch.full_like(T_s[0], float(T_ambient))
    out = []
    for row in T_s:
        y = y + a * (row - y)
        out.append(y.clone())
    return torch.stack(out)


def noise_cholesky(n, sigma, walk, offset):
    """Lower Cholesky factor of R = sigma^2 I + walk^2 min(i, j) + offset^2 (n x n, float64)."""
    i = torch.arange(1, n + 1, dtype=torch.float64)
    R = sigma ** 2 * torch.eye(n, dtype=torch.float64) + walk ** 2 * torch.minimum(i.view(-1, 1), i.view(1, -1)) \
        + offset ** 2
    return torch.linalg.cholesky(R)


def _telemetry_jacobians(design, eps, frozen_cohesion=False):
    """Central-difference sensitivities of the raw channels w.r.t. the 6 relative parameters, all depths in one batch:
    {"torque": [n_t, n_depth, 6], "T_s": [n_t, n_depth, 6]} plus the nominal responses. The lag filter is linear, so the
    thermocouple sensitivities follow by filtering those of T_s."""
    nom = torch.tensor(list(THETA_NOM_B.values()) + list(PSI_NOM_B.values()), dtype=torch.float64)
    P = [nom] + [nom * (1 + s * eps * (torch.arange(6) == j)) for j in range(6) for s in (1.0, -1.0)]
    P = torch.stack(P)                                                             # [13, 6]
    nd = len(design)
    th = P[:, :3].repeat(nd, 1); ps = P[:, 3:].repeat(nd, 1)
    d = torch.tensor([x[0] for x in design], dtype=torch.float64).repeat_interleave(13)
    om = torch.tensor([x[1] for x in design], dtype=torch.float64).repeat_interleave(13)
    tau, T_s = simulate_dwell(th, ps, d, om, frozen_cohesion=frozen_cohesion)
    out = {}
    for name, Y in (("torque", tau), ("T_s", T_s)):
        Y = Y.view(-1, nd, 13)
        out[name] = (Y[:, :, 1::2] - Y[:, :, 2::2]) / (2 * eps)
        out[name + "_nominal"] = Y[:, :, 0]
    return out


def _telemetry_fisher(J, tau_tc, noise, one_sample=False):
    """Effective FIM from the stacked telemetry of all depths (dwells consecutive in time) under a noise model.
    one_sample = True keeps only the last sample of every dwell (white noise)."""
    n_t, nd, _ = J["torque"].shape
    S_tc = thermocouple_response(J["T_s"].reshape(n_t, -1), tau_tc, T_ambient=0.0).view(n_t, nd, 6)
    rows = []
    for ch, S in (("torque_Nm", J["torque"]), ("thermocouple_K", S_tc)):
        m = NOISE_MODELS[noise][ch]
        if one_sample:
            rows.append(S[-1] / m["sigma"])
            continue
        S = S.transpose(0, 1).reshape(n_t * nd, 6)                                  # depth 1 dwell, then depth 2, ...
        rows.append(torch.linalg.solve_triangular(noise_cholesky(n_t * nd, **m), S, upper=False))
    S = torch.cat(rows)
    W = torch.diag(1.0 / torch.tensor(list(PSI_PRIOR_REL_STD_B.values()), dtype=torch.float64) ** 2)
    return canonical_fisher(S[:, :3], S[:, 3:], W, torch.tensor(list(THETA_NOM_B.values()), dtype=torch.float64))


def run_telemetry_fim(eps=FD_EPS) -> Dict:
    """{telemetry: {tau_tc: {design: {noise model: canonical_fisher}}}} for the 60 Hz dwell and the
    one-sample-per-depth reduction of the same simulation, each with an h vs h / 2 convergence check."""
    cases, conv, nominal = {"full_60hz": {}, "one_sample_per_depth": {}}, 0.0, {}
    for dname, design in (("single_depth", SINGLE_DESIGN), ("multi_depth", MULTI_DESIGN)):
        J, J2 = _telemetry_jacobians(design, eps), _telemetry_jacobians(design, eps / 2)
        n_t = J["torque"].shape[0]
        nominal[dname] = [{
            "depth_m": d, "omega_rad_s": om, "torque_first_Nm": float(J["torque_nominal"][0, i]),
            "torque_last_Nm": float(J["torque_nominal"][-1, i]),
            "surface_rise_end_K": float(J["T_s_nominal"][-1, i] - T_AMBIENT_FIM_K),
            "thermocouple_rise_end_K": {f"{t:g}": float(thermocouple_response(J["T_s_nominal"], t)[-1, i] - T_AMBIENT_FIM_K)
                                        for t in TAU_TC_CASES}} for i, (d, om) in enumerate(design)]
        for tau_tc in TAU_TC_CASES:
            for tel, noises, one in (("full_60hz", NOISE_MODELS, False), ("one_sample_per_depth", ("white",), True)):
                dst = cases[tel].setdefault(f"tau_tc_{tau_tc:g}s", {}).setdefault(dname, {})
                for noise in noises:
                    c = _telemetry_fisher(J, tau_tc, noise, one)
                    c2 = _telemetry_fisher(J2, tau_tc, noise, one)
                    r = max(_rel_diff(c["eigenvalues_descending"], c2["eigenvalues_descending"], floor=c["rank_tolerance"]),
                            _rel_diff(c["crlb_relative_pct"], c2["crlb_relative_pct"]))
                    c["numerics"] = {"dtype": str(J["torque"].dtype), "h_relative": eps, "beta_grid_size": N_BETA_FIM,
                                     "max_rel_diff_h_vs_half_h": r, "rank_h_half": c2["rank"]}
                    c["samples_per_channel"] = len(design) if one else n_t * len(design)
                    conv = max(conv, r)
                    dst[noise] = c
    # validation: frozen cohesion + last sample + tau_tc = 2 s must reproduce the one-sample model of the cases above
    Jf = _telemetry_jacobians(MULTI_DESIGN, eps, frozen_cohesion=True)
    vf = _telemetry_fisher(Jf, TAU_TC_S, "white", True)
    return {"cases": cases, "nominal_response": nominal, "max_rel_diff_h_vs_half_h": conv,
            "frozen_cohesion_multi_depth_one_sample": {k: vf[k] for k in ("eigenvalues_descending", "rank", "condition_number",
                                                                          "crlb_relative_pct")}}


def run_identifiability_analysis(device: str = "cpu", pulse: str = PRIMARY_PULSE) -> Dict:
    """Canonical Gate 4 identifiability analysis: benchmark plant, installed sensors, tau_tc = 2.0 s.
    Returns {'single_depth', 'multi_depth', 'nominal_values', 'pulse'} for the given excitation (default: the
    primary 3.0 s dwell). Keys 'eigenvalues' (descending), 'condition_number', 'rank', 'crlb' are kept for the
    Gate 4 test; they are the same numbers as the canonical eigen-decomposition."""
    cases = run_benchmark_plant_fim()
    res = {"nominal_values": THETA_NOM_B, "pulse": pulse, "pulse_s": PULSES_S[pulse], "all_cases": cases}
    for dname in ("single_depth", "multi_depth"):
        c = dict(cases[pulse]["installed"][dname])
        c["eigenvalues"] = c["eigenvalues_descending"]
        c["crlb"] = [float("inf") if v is None else v for v in c["crlb"]]
        res[dname] = c
    return res


