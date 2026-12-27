"""
GeoCryo-Dig Terramechanics Module (Gate 1 Refactored)
=====================================================
Implements:
  1. Angle-dependent planar-wedge cutting model (replaces hardcoded N_gamma, N_c)
  2. Signed Janosi-Hanamoto longitudinal shear
  3. Load-consistent Bekker normal pressure (n=1.0 fixed)
  4. GPU-vectorized failure-plane minimization (branch-free)

All functions are fully vectorized PyTorch CUDA tensors.

References:
  - Reece (1965), McKyes and Ali (1977) planar wedge analysis
  - Janosi and Hanamoto (1961) shear-displacement model
  - Bekker (1969) pressure-sinkage model
"""

import torch
import math
from typing import Tuple, Optional

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------
DRUM_RADIUS = 0.225       # m
DRUM_WIDTH = 0.35         # m
MOTOR_STALL_TORQUE = 150.0  # N*m
LUNAR_G = 1.62            # m/s^2
EARTH_G = 9.81            # m/s^2


# ---------------------------------------------------------------------------
#  1. ANGLE-DEPENDENT PLANAR-WEDGE CUTTING MODEL
# ---------------------------------------------------------------------------

def _deg2rad(deg: float) -> float:
    return deg * math.pi / 180.0


def compute_wedge_bearing_capacity_factors(
    alpha_rad: torch.Tensor,
    delta_rad: torch.Tensor,
    phi_rad: torch.Tensor,
    beta_rad: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute N_gamma, N_q, N_c as functions of blade rake angle alpha,
    external friction angle delta, soil friction angle phi, and
    failure plane angle beta.

    All inputs are broadcastable tensors in RADIANS.

    Equations:
      A = alpha + delta
      D(beta) = cos(A) + sin(A) * cot(beta + phi)
      N_gamma(beta) = (cot(alpha) + cot(beta)) / (2 * D(beta))
      N_q(beta) = (cot(alpha) + cot(beta)) / D(beta)
      N_c(beta) = cos(phi) / (sin(beta) * sin(beta+phi) * D(beta))

    Returns (N_gamma, N_q, N_c) tensors.
    """
    A = alpha_rad + delta_rad

    # D(beta) = cos(A) + sin(A) * cot(beta + phi)
    beta_phi = beta_rad + phi_rad
    sin_beta_phi = torch.sin(beta_phi)
    sin_beta_phi = torch.where(
        sin_beta_phi.abs() < 1e-12,
        torch.full_like(sin_beta_phi, 1e-12),
        sin_beta_phi,
    )
    cot_beta_phi = torch.cos(beta_phi) / sin_beta_phi

    D = torch.cos(A) + torch.sin(A) * cot_beta_phi
    D = torch.where(D.abs() < 1e-12, torch.full_like(D, 1e-12), D)

    # cot(alpha) and cot(beta)
    sin_alpha = torch.sin(alpha_rad)
    sin_alpha = torch.where(
        sin_alpha.abs() < 1e-12,
        torch.full_like(sin_alpha, 1e-12),
        sin_alpha,
    )
    cot_alpha = torch.cos(alpha_rad) / sin_alpha

    sin_beta = torch.sin(beta_rad)
    sin_beta = torch.where(
        sin_beta.abs() < 1e-12,
        torch.full_like(sin_beta, 1e-12),
        sin_beta,
    )
    cot_beta = torch.cos(beta_rad) / sin_beta

    cot_sum = cot_alpha + cot_beta

    N_gamma = cot_sum / (2.0 * D)
    N_q = cot_sum / D
    N_c = torch.cos(phi_rad) / (sin_beta * sin_beta_phi * D)

    return N_gamma, N_q, N_c


def compute_cutting_force_vectorized(
    alpha_deg: float,
    delta_deg: float,
    phi_deg: float,
    cohesion: torch.Tensor,
    bulk_density: torch.Tensor,
    cut_depth: torch.Tensor,
    blade_width: float = DRUM_WIDTH,
    surcharge: float = 0.0,
    gravity: float = LUNAR_G,
    n_beta: int = 64,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU-vectorized planar-wedge cutting force computation.

    Minimizes P(beta) over n_beta candidate failure plane angles
    in [5 deg, 85 deg] using branch-free argmin on a tensor grid.

    Args:
        alpha_deg: Blade rake angle (degrees)
        delta_deg: Tool-soil external friction angle (degrees)
        phi_deg: Soil internal friction angle (degrees)
        cohesion: Soil cohesion [num_envs, ...] (Pa)
        bulk_density: Soil bulk density [num_envs, ...] (kg/m^3)
        cut_depth: Cut depth [num_envs, ...] (m), must be >= 0
        blade_width: Blade/drum width (m)
        surcharge: Surcharge pressure (Pa)
        gravity: Gravitational acceleration (m/s^2)
        n_beta: Number of candidate beta angles for minimization
        device: Torch device

    Returns:
        P_min: Minimum resultant cutting force (N)
        F_x: Horizontal force component (N)
        F_z: Vertical force component (N)
        beta_star: Optimal failure plane angle (radians)
    """
    if device is None:
        device = cut_depth.device

    d = torch.clamp(cut_depth, min=0.0)

    # Angles follow the input precision (float64 inputs -> float64 solve; default float32)
    fdtype = d.dtype if d.dtype in (torch.float32, torch.float64) else torch.float32
    alpha_rad = torch.tensor(_deg2rad(alpha_deg), device=device, dtype=fdtype)
    delta_rad = torch.tensor(_deg2rad(delta_deg), device=device, dtype=fdtype)
    phi_rad = torch.tensor(_deg2rad(phi_deg), device=device, dtype=fdtype)

    # Beta grid: [n_beta] in (5 deg, 85 deg)
    beta_deg_grid = torch.linspace(5.0, 85.0, n_beta, device=device, dtype=fdtype)
    beta_rad = beta_deg_grid * (math.pi / 180.0)  # shape [n_beta]

    # Expand beta for broadcasting: [1, ..., n_beta]
    n_leading = len(d.shape)
    beta_shape = [1] * n_leading + [n_beta]
    beta_expanded = beta_rad.view(*beta_shape)

    alpha_expanded = alpha_rad.view(*([1] * (n_leading + 1)))
    delta_expanded = delta_rad.view(*([1] * (n_leading + 1)))
    phi_expanded = phi_rad.view(*([1] * (n_leading + 1)))

    N_gamma, N_q, N_c = compute_wedge_bearing_capacity_factors(
        alpha_expanded, delta_expanded, phi_expanded, beta_expanded,
    )

    d_exp = d.unsqueeze(-1)
    c_exp = cohesion.unsqueeze(-1)
    rho_exp = bulk_density.unsqueeze(-1)

    # P(beta) = w * [rho*g*d^2*N_gamma + c*d*N_c + q*d*N_q]
    P = blade_width * (
        rho_exp * gravity * d_exp**2 * N_gamma
        + c_exp * d_exp * N_c
        + surcharge * d_exp * N_q
    )

    # Only consider positive P values for minimization (physical solutions)
    P_positive = torch.where(P > 0, P, torch.full_like(P, float('inf')))
    P_min_vals, min_indices = torch.min(P_positive, dim=-1)

    # Handle inf (all negative P => set to zero)
    P_min_vals = torch.where(
        torch.isinf(P_min_vals), torch.zeros_like(P_min_vals), P_min_vals
    )

    beta_star = beta_rad[min_indices]

    # Zero force when depth is zero
    zero_mask = (d < 1e-10)
    P_min_vals = torch.where(zero_mask, torch.zeros_like(P_min_vals), P_min_vals)

    # Decompose into horizontal and vertical components
    A_angle = alpha_rad + delta_rad
    F_x = P_min_vals * torch.sin(A_angle)
    F_z = P_min_vals * torch.cos(A_angle)

    return P_min_vals, F_x, F_z, beta_star


# ---------------------------------------------------------------------------
#  1b. FEE RESULTANT DIRECTION ON A ROTATING BUCKET DRUM
# ---------------------------------------------------------------------------
#  Straight blade (McKyes 1985), rake angle alpha to the cutting direction t, blade-soil friction delta. Resolving the
#  blade-face normal force N_b and the friction N_b tan(delta) (soil slides up the face) gives the soil force ON THE
#  BLADE
#        F = -P sin(alpha + delta) t  -  P cos(alpha + delta) u,
#  u = unit normal from the tool tip towards the layer being cut (away from the uncut mass). For alpha + delta < 90 deg
#  the second term pulls the tool INTO the uncut soil (the classic penetration / suction force of low-rake tools);
#  for alpha + delta > 90 deg it pushes the tool out. The failure-plane angle beta* (minimiser of P(beta)) sets only the
#  MAGNITUDE P through N_gamma, N_c; the DIRECTION of P on the blade is fixed by alpha and delta.
#
#  Rotating drum (RASSOR 2.0): the bucket lip cuts along the drum circumference, so the cutting direction t is the drum
#  tangent at the engagement point. The bucket engages the soil between the drum bottom (psi = 0) and the surface
#  entry psi_e = arccos(1 - d / r) on the drum's leading arc; the resultant is applied at the mean engagement angle
#  psi_m = psi_e / 2. The uncut mass lies radially outward, e_r = (sin psi, -cos psi) (front drum, front arc), and the
#  thrust term pulls the tool towards it (u = -e_r). Two rotation senses (front drum; the rear drum is its mirror image,
#  F_x -> -F_x, F_z unchanged, so equal loads cancel horizontally = the RASSOR counter-rotation principle):
#    up-cutting   (bottom moves forward, buckets rise up the face, t = (cos psi, sin psi)):
#        F_x = -P sin(alpha + delta - psi_m),   F_z = -P cos(alpha + delta - psi_m)    (pulled DOWN, 0.47 P at 45 mm)
#    down-cutting (bottom moves rearward, buckets sweep down the face and under, t = -(cos psi, sin psi)):
#        F_x = +P sin(alpha + delta + psi_m),   F_z = -P cos(alpha + delta + psi_m)    (pushed UP for psi_m > 10 deg,
#                                                                                       i.e. d > 13.6 mm; 0.15 P at 45 mm)
#  BENCHMARK SENSE = DOWN-CUTTING (FEE_ROTATION_SENSE). Reason (quantified in
#  benchmarks/results/optionb_resultant_angle_sensitivity.json): with the boom geometry of the rover (contact points at
#  x = +/-1.04 m, pitch-to-depth gain dd/dtheta = x_d) an up-cutting mirror pair makes the pitch / cut-depth loop
#  statically DIVERGENT -- a nose dip deepens the front cut and lifts the rear one, and the downward pulls add a
#  destabilising pitch stiffness 2 x_d^2 cos(alpha+delta-psi_m) dP/dd ~ 1e4-3e4 N m/rad >> k_theta = 3.6e3 N m/rad at
#  the benchmark cohesions (the batched rover nose-dives into the trench within 0.5 s); the down-cutting pair is
#  self-stabilising (a deeper drum is pushed up). The pre-Phase-3A model used F_x = -P sin(alpha+delta) with
#  F_z = +P cos(alpha+delta): the up-cutting horizontal sign combined with an upward vertical sign, a combination no
#  single rotation sense produces.
FEE_ROTATION_SENSE = "down_cutting_mirror_pair"
FEE_SENSES = ("down_cutting_mirror_pair", "up_cutting_mirror_pair")


def drum_engagement_angle(depth, drum_radius: float = DRUM_RADIUS):
    """Mean bucket engagement angle psi_m = 0.5 arccos(1 - d / r) (rad) for cut depth d (tensor or float)."""
    if isinstance(depth, torch.Tensor):
        x = torch.clamp(1.0 - torch.clamp(depth, min=0.0) / drum_radius, -1.0, 1.0)
        return 0.5 * torch.acos(x)
    x = max(-1.0, min(1.0, 1.0 - max(float(depth), 0.0) / drum_radius))
    return 0.5 * math.acos(x)


def fee_resultant_factors(depth, alpha_deg: float = 60.0, delta_deg: float = 20.0,
                          drum_radius: float = DRUM_RADIUS, sense: str = FEE_ROTATION_SENSE):
    """Unit-force components of the FEE resultant on the FRONT drum at cut depth d: returns (fx, fz, psi_m) with
    F_x = fx P (signed, +x forward) and F_z = fz P (signed, z up); the rear drum is the mirror image (-fx, fz).
    Works for tensors and floats."""
    psi = drum_engagement_angle(depth, drum_radius)
    A = math.radians(alpha_deg + delta_deg)
    sgn = 1.0 if sense == "down_cutting_mirror_pair" else -1.0
    if sense not in FEE_SENSES:
        raise ValueError(sense)
    ang = A + sgn * psi
    if isinstance(psi, torch.Tensor):
        return sgn * torch.sin(ang), -torch.cos(ang), psi
    return sgn * math.sin(ang), -math.cos(ang), psi


# ---------------------------------------------------------------------------
#  2. SIGNED JANOSI-HANAMOTO SHEAR MODEL
# ---------------------------------------------------------------------------

def compute_signed_janosi_shear(
    slip_displacement: torch.Tensor,
    normal_stress: torch.Tensor,
    cohesion: torch.Tensor,
    phi_rad: float,
    shear_deformation_modulus: float = 0.015,
) -> torch.Tensor:
    """
    Signed Janosi-Hanamoto longitudinal shear stress (Pa).

    tau = (c + sigma_n * tan(phi)) * (1 - exp(-|j|/K)) * sign(j)

    Correctly produces:
      - Positive traction for positive slip (driving)
      - Negative traction for negative slip (braking/reversing)
    """
    tau_max = cohesion + normal_stress * math.tan(phi_rad)
    j_abs = torch.abs(slip_displacement)
    j_sign = torch.sign(slip_displacement)
    tau = tau_max * (1.0 - torch.exp(-j_abs / shear_deformation_modulus)) * j_sign
    return tau


# ---------------------------------------------------------------------------
#  3. LOAD-CONSISTENT BEKKER PRESSURE-SINKAGE
# ---------------------------------------------------------------------------

def compute_bekker_pressure(
    sinkage: torch.Tensor,
    wheel_width: float = 0.15,
    k_c: float = 1400.0,     # N/m^2
    k_phi: float = 820000.0, # N/m^3
    n: float = 1.0,          # FIXED exponent for dimensional consistency
) -> torch.Tensor:
    """
    Bekker pressure-sinkage model (Pa).
    p = (k_c / b + k_phi) * z^n
    n is fixed at 1.0 to maintain dimensional consistency.
    """
    z = torch.clamp(sinkage, min=0.0)
    return (k_c / wheel_width + k_phi) * torch.pow(z, n)


# ---------------------------------------------------------------------------
#  4. STALL LIMITER
# ---------------------------------------------------------------------------

def apply_motor_stall(
    resistance_torque: torch.Tensor,
    commanded_omega: torch.Tensor,
    stall_torque: float = MOTOR_STALL_TORQUE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Enforce hard motor stall limit.
    When resistance >= stall_torque, omega drops to exactly 0.
    No infinite-power servo leakage.

    Returns:
        actual_omega: Tensor of actual angular velocities
        stalled: Boolean tensor indicating stall
    """
    stalled = resistance_torque >= stall_torque
    # Linear torque-speed droop below stall (simple DC motor model)
    droop_factor = torch.clamp(1.0 - resistance_torque / stall_torque, min=0.0, max=1.0)
    actual_omega = commanded_omega * droop_factor
    actual_omega = torch.where(stalled, torch.zeros_like(actual_omega), actual_omega)
    return actual_omega, stalled


# ---------------------------------------------------------------------------
#  5. 3D WRENCH COMPUTATION FOR ISAAC LAB INJECTION
# ---------------------------------------------------------------------------

def compute_drum_external_wrench(
    F_x: torch.Tensor,
    F_z: torch.Tensor,
    drum_omega: torch.Tensor,
    drum_pos_local: torch.Tensor,
    chassis_com: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute full 3D external force and torque vectors for drum rigid bodies.

    The cutting force opposes the direction of drum motion:
      F_body = [-F_x * sign(omega), 0, F_z]

    Args:
        F_x: Horizontal cutting force magnitude [num_envs, num_drums]
        F_z: Vertical cutting force magnitude [num_envs, num_drums]
        drum_omega: Drum angular velocity [num_envs, num_drums]
        drum_pos_local: Drum position in chassis frame [num_envs, num_drums, 3]
        chassis_com: Chassis COM position [num_envs, 3]

    Returns:
        force_3d: [num_envs, num_drums, 3] external force vectors
        torque_3d: [num_envs, num_drums, 3] external torque vectors
    """
    num_envs = F_x.shape[0]
    num_drums = F_x.shape[1] if F_x.dim() > 1 else 1

    omega_sign = torch.sign(drum_omega)

    force_3d = torch.zeros(num_envs, num_drums, 3, device=F_x.device)
    force_3d[..., 0] = -F_x * omega_sign  # Horizontal opposition
    force_3d[..., 2] = F_z                 # Vertical reaction

    if drum_pos_local.dim() == 2:
        r = drum_pos_local - chassis_com
        r = r.unsqueeze(1).expand(-1, num_drums, -1)
    else:
        r = drum_pos_local - chassis_com.unsqueeze(1)

    torque_3d = torch.cross(r, force_3d, dim=-1)

    return force_3d, torque_3d


# ---------------------------------------------------------------------------
#  LEGACY COMPATIBILITY WRAPPERS (deprecated, for mission_control.py)
# ---------------------------------------------------------------------------

def calculate_bekker_pressure(sinkage, wheel_width=0.15, k_c=1400.0, k_phi=820000.0, n=1.0):
    """Legacy wrapper."""
    return compute_bekker_pressure(sinkage, wheel_width, k_c, k_phi, n)

def calculate_janosi_shear(slip_disp, normal_stress, cohesion=1000.0,
                           friction_angle_deg=38.0, shear_modulus_K=0.015):
    """Legacy wrapper."""
    phi_rad = _deg2rad(friction_angle_deg)
    if isinstance(cohesion, (int, float)):
        cohesion = torch.full_like(normal_stress, cohesion)
    return compute_signed_janosi_shear(slip_disp, normal_stress, cohesion, phi_rad, shear_modulus_K)

def calculate_reece_mckyes_cutting(cut_depth, drum_width=0.35, drum_radius=0.225,
                                   bulk_density=1600.0, cohesion=1000.0,
                                   gravity=1.62, N_gamma=2.0, N_c=4.0):
    """Legacy wrapper preserved for backward compatibility."""
    d = torch.clamp(cut_depth, min=0.0)
    if isinstance(cohesion, torch.Tensor):
        coh = cohesion
    else:
        coh = cohesion
    grav_term = bulk_density * gravity * d**2 * N_gamma
    coh_term = coh * d * N_c
    force = (grav_term + coh_term) * drum_width
    torque = force * drum_radius
    return force, torque
