"""
GeoCryo-Dig coupled rover dynamics
==================================
GPU-batched (``[num_envs]``) coupled chassis-pitch / wheel-soil / power model of the 108 kg
dual counter-rotating bucket-drum excavator. Every quantity below is evaluated from the
rigid-body and terramechanics equations at every time step; nothing is prescribed.

Geometry and mass properties are those of Table 1 and of ``urdf/geocryo_rover.urdf`` /
``usd/geocryo_rover.usd`` (chassis-link frame: x forward, y left, z up; origin at the wheel-axle
height). Pitch ``theta`` is the rotation about +y (right-handed), i.e. **positive = nose down**,
measured from the static rest attitude (drums resting on the surface, d = 0, no cutting load).

0. Drum layout: RASSOR 2.0 opposing front-and-rear centreline drums.
   Drum 1 sits on the FRONT boom (pivot at x = +0.50 m, boom pointing +x), drum 2 on the REAR boom
   (pivot at x = -0.50 m, boom pointing -x); both at y_d = 0. The two booms are mirror images and are
   driven to the same boom angle beta by the single depth servo. The chassis COM is centred (x = 0), so
   the static lunar axle loads are 50 % / 50 %. (A side-by-side layout, drums at y = +/-0.22 m on a
   single front boom with a rear-biased chassis COM at x = -0.38 m, produces front-axle porpoising and a
   67 N m structural yaw couple; it is kept only as ``LAYOUT_PHASE1`` for reference.)
   Each boom carries half of the 8 kg boom mass, so the 108 kg total is unchanged.

1. Dual-drum reaction wrench (paper Eq. 1)
   Drum j (sense sigma_j = +1 front / -1 rear, counter-rotating) receives the soil force (exact FEE
   resultant direction on a rotating bucket drum, terramechanics.fee_resultant_factors, down-cutting mirror pair)
       F_j^drum = [sigma_j P_j sin(alpha+delta+psi_m), 0, -P_j cos(alpha+delta+psi_m)],  psi_m = 0.5 acos(1 - d_j / r)
   (pre-3A: [-sigma_j P_j sin(alpha+delta), 0, +P_j cos(alpha+delta)], a sign combination no rotation sense produces);
   a non-rotating (commanded-off or stalled) drum dragged through the cut receives the implicit-Coulomb ploughing
   resistance [-sin(alpha+delta), 0, -cos(alpha+delta)] P_drag (travel direction, both drums)
   in the drum (= chassis) frame, applied at the drum contact point (bottom of the drum).
   Feed limit of the forward push: the soil can push a drum FORWARD only while its buckets sweep rearward
   faster than the rover advances. With g_j = sigma_j sin(alpha+delta+psi_m) > 0 (the drum the soil pushes forward) and
   the relative cutting speed u_j = r_drum omega_j - v_x g_j,
       F_x,j = g_j P_j tanh(u_j / V_REG_CUT),
   i.e. the full push for u_j >> V_REG_CUT (normal cutting), zero at u_j = 0 and a resistance for a drum that turns
   slower than the rover advances; F_z,j and the rearward-pushed drum are unchanged. Its power on the soil,
   P_j (r omega_j - v_x g_j tanh(u_j / V_REG_CUT)), is >= 0 for every omega_j, v_x >= 0, so a drum can no longer be an
   energy source of the rover. Forces are
   rotated into the inertial frame with R_y(theta) and summed into the chassis wrench (F_c, M_c). For
   identical P_1 = P_2 the horizontal components cancel bit-exactly; because both drums are on the
   centreline (y_d = 0) there is no yaw or roll couple, and because the contact points are mirror images
   (x = +/-x_d, same height) the vertical components produce no pitching moment either: a symmetric cut
   only heaves the rover (zero static trim). Asymmetric loads (a cobble under one drum) make P_1 != P_2
   and produce a net horizontal force and a pitching moment. The rear drum trails the front drum by the
   drum separation 2 x_d(beta) ~ 2.07 m along the same centreline track.

2. Pitch dynamics (planar, about the elastic centre E of the wheel-soil springs)
   With the boom angle beta(t) kinematically driven by the depth servo, the angular momentum of
   the rover about E is H = A(beta) theta_dot + C(beta) beta_dot, so
       A theta_ddot = M_c,y(E) + W (x_cg cos theta + z_cg sin theta) - W x_cg,ref
                      - k_theta theta - c_theta theta_dot - A'(beta) beta_dot theta_dot - C'(beta) beta_dot^2
   (W z_cg sin theta is the destabilising gravity term M_grav(theta); C beta_ddot enters as the
   exact angular impulse  Delta theta_dot = -C Delta beta_dot / A  at control-step boundaries).
   A, C, A' = dA/dbeta, C' = dC/dbeta and the CG are recomputed every step from the component masses
   (60 kg chassis, 4 x 4 kg wheels, 2 x 4 kg booms, 2 x 12 kg drums) at the current boom angle; for the
   mirrored booms the front and rear contributions to C and C' cancel exactly.
   k_theta = k_f k_r L^2 / (k_f + k_r) is the linearisation of the Bekker rigid-wheel load-sinkage
   law  N = (2/3)(k_c + b k_phi) sqrt(2 r) z^{3/2}  (n = 1, lunar k_c, k_phi of terramechanics.py)
   at the static axle loads; c_theta = 2 zeta sqrt(k_theta A_ref) with an assumed soil damping
   ratio zeta = 0.2 (stiffness-proportional, the same time constant is used per wheel in the
   MuJoCo cross-check). Integration: semi-implicit Euler with sub-steps <= 2 ms.
   Additions to Eq. (3): the drum payloads m_pay,j (point masses at the drum axles, <= 15 kg each)
   enter the vertical balance (N_f + N_r = W + g sum m_pay,j - F_c,z), the pitching moment g sum m_pay,j (x_j cos theta
   + z_j sin theta), the pitch inertia A and the surge mass; and the d'Alembert moment of the surge acceleration about
   the moving elastic centre, -(sum_i m_i z_i,world) a_x, is included (it was missing: a cobble deceleration of
   ~5 m/s^2 then pitched the batched model opposite to MuJoCo, Trajectory A r = -0.85).

   Wheel normal loads (quasi-static heave; generalises N_f,r = (W+F_cz)/2 -/+ M/L to E != mid-axle):
       N_f + N_r = W - F_c,z ,   N_f (x_f - x_e) + N_r (x_r - x_e) = W x_cg,ref + k_theta theta + c_theta theta_dot
   The soil can only push (unilateral contact). The loads demanded by the linear springs are
   clamped to N_f, N_r >= 0 (N_f + N_r = max(W - F_c,z, 0) is kept), and the pitch equation uses the
   restoring moment of the *clamped* loads, so a lifted axle exerts no tensile pull and contributes no
   stiffness. With both axles in contact this is identical to the linear k_theta model. Every step logs
   wheel_liftoff = (N_f <= 0) or (N_r <= 0), min_axle_load_N, and the unclamped spring demand.
   Tip-over margin = min(N_f, N_r) / W  (= 0 when a wheel pair has lifted off).

   Static CoG: chassis COM at x = 0 with the mirrored drum/boom pair gives a rover CG at x = 0 and
   static axle loads of W/2 = 87.48 N per axle (106.1 / 68.8 N for the side-by-side layout with the
   chassis COM at x = -0.38 m).

3. Wheel-soil traction and longitudinal dynamics (Janosi-Hanamoto over the contact patch, Wong 2008)
       T_i(s) = (b l_i c + N_i tan phi) [1 - K/(|s| l_i) (1 - exp(-|s| l_i / K))] sign(s),  l_i = sqrt(2 r z_i)
   rolling (compaction) resistance  R_i = (k_c + b k_phi) z_i^2 / 2, opposing the motion.
   The chassis longitudinal velocity v_x is a state with the full rover mass,
       m dv_x/dt = sum_i T_i(s) - sum_i R_i tanh(v_x / 0.01 m/s) + F_c,x
   integrated with the pitch dynamics in sub-steps <= 2 ms (semi-implicit Euler). F_c,x is the
   inertial-frame horizontal drum reaction (signed, forward positive) of the quasi-static planar-wedge
   (Reece / McKyes) force at the actual cut depth; it is NOT scaled by any slip or feed factor, so the
   drum torque rises monotonically with soil cohesion at fixed depth and drum speed. The wheels are
   speed-servoed to the commanded peripheral speed v_w = v_cmd; the longitudinal slip is
       s = (v_w - v_x) / max(v_w, v_x, eps)   in [-1, 1]
   (s > 0: driving slip, s < 0: skid; the wheels brake a rover pushed faster than v_w). The reported
   'slip' is the driving slip max(s, 0) in [0, 1] and 'skid' = max(-s, 0). v_x is clamped at >= 0 (no
   backward travel: a rover pushed back harder than its wheels can hold stops in place). The episode
   starts at cruise, v_x = v_cmd. The pre-Option-B algebraic bisection on s (zero longitudinal inertia,
   drum forces scaled by (1 - s)) is kept below only as ``solve_slip`` / ``solve_slip_reference``
   (LEGACY) for the vectorisation regression test; it is not used by the plant.

4. Electrical power (RASSOR 2.0 633 W framing, Ikeya et al. 2025)
       P_elec = (|tau_1 w_1| + |tau_2 w_2|)/eta_drive + sum_booms |tau_boom,i beta_dot|/eta_boom
                + (sum_i T_i) v_cmd / eta_mob + P_base
   eta_drive = 0.75, eta_boom = 0.70, eta_mob = 0.75, P_base = 45 W (avionics/thermal hotel load).
   |tau_boom beta_dot| is the boom actuator power |F_boom d_dot| written with the joint torque.
   Limitation (documented, not hidden): a constant-efficiency model gives zero drum electrical power
   at stall; real DC motors dissipate stall copper loss I^2 R, which this model does not include.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

from geocryo_robot.physics.terramechanics import (DRUM_RADIUS, DRUM_WIDTH, LUNAR_G, MOTOR_STALL_TORQUE,
                                                  fee_resultant_factors, FEE_ROTATION_SENSE)

# ---------------------------------------------------------------------------
#  Table 1 / URDF / USD parameters
# ---------------------------------------------------------------------------
M_CHASSIS = 60.0
M_WHEEL = 4.0
M_BOOM = 8.0
M_DRUM = 12.0
M_TOTAL = M_CHASSIS + 4 * M_WHEEL + M_BOOM + 2 * M_DRUM          # 108 kg
W_LUNAR = M_TOTAL * LUNAR_G                                       # 174.96 N

WHEEL_RADIUS = 0.20
WHEEL_WIDTH = 0.15
WHEEL_X = 0.35                     # +/- x of the axles (wheelbase 0.70 m)
WHEEL_Y = 0.38
WHEELBASE = 2.0 * WHEEL_X

CHASSIS_COM = (0.0, 0.0, 0.10)     # centred (mirrored drum pair -> 50/50 static axle loads)
CHASSIS_COM_PHASE1 = (-0.38, 0.0, 0.10)       # rear-biased COM of the side-by-side layout, reference only
CHASSIS_COM_PRE_OPTION_B = (0.0, 0.0, 0.10)
CHASSIS_SIZE = (1.0, 0.6, 0.3)
CHASSIS_INERTIA = (2.4, 5.5, 6.8)
WHEEL_INERTIA = (0.045, 0.08, 0.045)

DRUM_LAYOUT = "opposing_front_rear_centerline"   # RASSOR 2.0: drum 1 front boom, drum 2 rear boom, y_d = 0
LAYOUT_PHASE1 = "side_by_side_single_front_boom_y_pm_0.22"
BOOM_PIVOT = (0.50, 0.0, 0.15)     # front boom pivot (drum 1); the rear boom pivot is its mirror image
BOOM_DIR = (1.0, -1.0)             # boom i points along BOOM_DIR[i] * x (drum 1 front, drum 2 rear)
BOOM_PIVOTS = tuple((d * BOOM_PIVOT[0], BOOM_PIVOT[1], BOOM_PIVOT[2]) for d in BOOM_DIR)
BOOM_LENGTH = 0.55                 # pivot -> drum axle
BOOM_COM = 0.25                    # pivot -> boom COM
M_BOOM_EACH = M_BOOM / 2.0         # 2 x 4 kg booms (total boom mass unchanged)
BOOM_INERTIA = (0.05, 0.4, 0.4)    # total of both booms (each boom carries half)
BOOM_INERTIA_EACH = tuple(v / 2.0 for v in BOOM_INERTIA)
BOOM_LIMITS = (-0.61, 0.785)       # rad (URDF)
DRUM_Y = 0.0                       # lateral offset of both drums (centreline); the side-by-side layout used +/-0.22 m
DRUM_Y_PHASE1 = 0.22
DRUM_INERTIA = (0.25, 0.32, 0.25)

# Cutting geometry of the benchmark (planar wedge, Eq. fee)
ALPHA_DEG = 60.0
DELTA_DEG = 20.0
A_CUT = math.radians(ALPHA_DEG + DELTA_DEG)

# Lunar soil (Bekker 1969 / Wong 2008: k_c = 1.4 kN/m^2, k_phi = 820 kN/m^3, n = 1, c = 0.17 kPa,
# phi = 35 deg); shear deformation modulus K as in terramechanics.compute_signed_janosi_shear
K_C = 1400.0
K_PHI = 820000.0
C_SURF = 170.0
PHI_SURF_DEG = 35.0
K_SHEAR = 0.015
SOIL_DAMPING_RATIO = 0.2           # assumed pitch-mode damping ratio of the wheel-soil contact
V_REG = 0.01                       # m/s, regularisation of the rolling-resistance direction (same as MuJoCo)
V_EPS = 1e-3                       # m/s, slip denominator floor

# Power model constants
ETA_DRIVE = 0.75
ETA_BOOM = 0.70
ETA_MOB = 0.75
P_BASE = 45.0
P_RASSOR_W = 633.0

DRUM_SIGN = (1.0, -1.0)            # counter-rotation senses of drum 1 / drum 2

# drum payload and motor
PAYLOAD_CAP_KG = 15.0              # per-drum hopper capacity (RASSOR-class bucket drum; assumed, logged)
OMEGA_MIN_EXC = 0.5                # rad/s, excavated mass is credited only while the drum actually rotates faster
OMEGA_CMD_ZERO = 1e-3              # rad/s, |omega_cmd| <= this = drum commanded to stop: motor drive torque is zero

# passive drum drag, retracted boom and standstill
V_REG_DRAG = V_REG                 # m/s, half-width of the linear ramp of the passive (Coulomb) drum drag around v_x = 0
# Speed scale of the tanh that reverses the forward cutting force of a drum turning slower than the advance.
# Fixed a priori by the explicit 2 ms sub-step: h P_max / (M V_REG_CUT) = 0.002 x (150 N m / r_drum) / (108 kg x 0.02 m/s)
# ~ 0.6 < 1, so the velocity feedback of the force is monotone (no numerical chatter); small against r omega in normal cutting
V_REG_CUT = 0.02                   # m/s
DEPTH_RETRACTED = 1e-4             # m, boom depth <= this = boom retracted: both drums are clear of the soil
DEPTH_CLEAR_RAMP = 0.010           # m, boom depth over which the pitch / heave offset of the drum depth is faded out
V_STANDSTILL = 5e-3                # m/s, |v_x| below this counts as standstill (evaluation metrics only)


def bekker_K() -> float:
    return K_C + WHEEL_WIDTH * K_PHI


def bekker_wheel_load(z):
    """Rigid-wheel Bekker load for sinkage z (n = 1): N = (2/3) K sqrt(2r) z^1.5."""
    if isinstance(z, torch.Tensor):
        return (2.0 / 3.0) * bekker_K() * math.sqrt(2.0 * WHEEL_RADIUS) * torch.clamp(z, min=0.0) ** 1.5
    return (2.0 / 3.0) * bekker_K() * math.sqrt(2.0 * WHEEL_RADIUS) * max(z, 0.0) ** 1.5


def bekker_wheel_sinkage(N):
    """Inverse of bekker_wheel_load (N <= 0 -> z = 0)."""
    c = 1.5 / (bekker_K() * math.sqrt(2.0 * WHEEL_RADIUS))
    if isinstance(N, torch.Tensor):
        return (c * torch.clamp(N, min=0.0)) ** (2.0 / 3.0)
    return (c * max(N, 0.0)) ** (2.0 / 3.0)


def rolling_resistance(z):
    """Bekker compaction resistance per wheel, R = (k_c + b k_phi) z^2 / 2."""
    return 0.5 * bekker_K() * z ** 2


def janosi_wheel_traction(s, N, z, c=C_SURF, phi_deg=PHI_SURF_DEG, K=K_SHEAR):
    """Janosi-Hanamoto thrust integrated over the contact length l = sqrt(2 r z) (signed in s)."""
    l = torch.sqrt(2.0 * WHEEL_RADIUS * torch.clamp(z, min=0.0))
    tau_max_force = WHEEL_WIDTH * l * c + torch.clamp(N, min=0.0) * math.tan(math.radians(phi_deg))
    x = torch.abs(s) * l / K
    # 1 - (1 - e^-x)/x, with its series x/2 - x^2/6 for small x
    frac = torch.where(x > 1e-4, 1.0 - (1.0 - torch.exp(-x)) / torch.clamp(x, min=1e-12), 0.5 * x - x * x / 6.0)
    frac = torch.where(N > 0, frac, torch.zeros_like(frac))
    return torch.sign(s) * tau_max_force * frac


# ---------------------------------------------------------------------------
#  Geometry helpers (scalar, also used to build the MuJoCo model 1-to-1)
# ---------------------------------------------------------------------------

def static_reference() -> Dict[str, float]:
    """Static rest state (d = 0): axle loads, sinkages, stiffnesses, elastic centre, k_theta."""
    z_mean = None
    for _ in range(3):                                # fixed point on the mean static sinkage
        beta0 = boom_angle_for_depth_scalar(0.0, z_sink=z_mean)
        xcg, _ = _cg_scalar(beta0)
        N_f = W_LUNAR * (WHEEL_X + xcg) / WHEELBASE
        N_r = W_LUNAR - N_f
        z_f = bekker_wheel_sinkage(N_f / 2.0)
        z_r = bekker_wheel_sinkage(N_r / 2.0)
        k_f = 2.0 * 1.5 * (N_f / 2.0) / z_f          # axle stiffness dN/dz
        k_r = 2.0 * 1.5 * (N_r / 2.0) / z_r
        x_e = (k_f * WHEEL_X - k_r * WHEEL_X) / (k_f + k_r)
        z_mean = (k_f * z_f + k_r * z_r) / (k_f + k_r)
    k_theta = k_f * k_r * WHEELBASE ** 2 / (k_f + k_r)
    return {"beta0": beta0, "N_f": N_f, "N_r": N_r, "z_f": z_f, "z_r": z_r, "k_f": k_f, "k_r": k_r,
            "x_e": x_e, "z_e": -WHEEL_RADIUS + z_mean, "z_sink_mean": z_mean, "k_theta": k_theta,
            "rest_pitch_rad": (z_f - z_r) / WHEELBASE}


def mass_points(beta: float):
    """Component point masses (m, x, z) in the chassis frame at boom angle beta (both booms at beta)."""
    cb, sb = math.cos(beta), math.sin(beta)
    pts = [(M_CHASSIS, CHASSIS_COM[0], CHASSIS_COM[2])] + [(M_WHEEL, 0.0, 0.0)] * 4
    for e, (ox, _, oz) in zip(BOOM_DIR, BOOM_PIVOTS):
        pts.append((M_BOOM_EACH, ox + e * BOOM_COM * cb, oz - BOOM_COM * sb))
        pts.append((M_DRUM, ox + e * BOOM_LENGTH * cb, oz - BOOM_LENGTH * sb))
    return pts


def drum_x_offsets(beta: float):
    """Body-frame x of the two drum axles (= contact points) at boom angle beta: (+x_d, -x_d)."""
    return tuple(ox + e * BOOM_LENGTH * math.cos(beta) for e, (ox, _, _) in zip(BOOM_DIR, BOOM_PIVOTS))


def _cg_scalar(beta: float):
    pts = mass_points(beta)
    return sum(m * x for m, x, _ in pts) / M_TOTAL, sum(m * z for m, _, z in pts) / M_TOTAL


def boom_angle_for_depth_scalar(d: float, z_sink: Optional[float]) -> float:
    """Boom angle that puts the drum bottom d below the original surface (chassis at rest)."""
    if z_sink is None:   # first pass: use a representative 9 mm sinkage to locate the CG
        z_sink = 0.009
    h_pivot = (WHEEL_RADIUS - z_sink) + BOOM_PIVOT[2]      # pivot height above the surface
    s = (h_pivot - DRUM_RADIUS + d) / BOOM_LENGTH
    return math.asin(max(-1.0, min(1.0, s)))


# Reference drum positions (cobble placement, preview distance): drum axles at the 45 mm mid-range depth
D_REF_CUT = 0.045
DRUM_X_REF = drum_x_offsets(boom_angle_for_depth_scalar(D_REF_CUT, static_reference()["z_sink_mean"]))
DRUM_SEPARATION_REF = DRUM_X_REF[0] - DRUM_X_REF[1]     # m, rear drum trails the front drum by this distance


# ---------------------------------------------------------------------------
#  Batched coupled dynamics
# ---------------------------------------------------------------------------

@dataclass
class RoverDynamicsParams:
    k_theta_scale: float = 1.0
    damping_ratio: float = SOIL_DAMPING_RATIO
    max_substep: float = 0.002
    slip_bisection_iters: int = 40
    slip_kary_levels: int = 4         # bisection levels resolved per batched evaluation of g
    couple_depth: bool = True          # pitch/heave change the actual drum cut depth
    v_reg_cut: Optional[float] = V_REG_CUT   # m/s, feed limit of the forward push ; None = the force without the reversal


class RoverDynamics:
    """Batched coupled chassis pitch, wheel traction/slip and electrical power model."""

    def __init__(self, num_envs: int, device="cpu", dtype=torch.float32,
                 params: Optional[RoverDynamicsParams] = None):
        self.B = num_envs
        self.device = device
        self.dtype = dtype
        self.p = params or RoverDynamicsParams()
        ref = static_reference()
        # refine the boom reference with the actual mean static sinkage
        self.z_sink = ref["z_sink_mean"]
        self.ref = ref
        self.beta0 = boom_angle_for_depth_scalar(0.0, self.z_sink)
        self.x_e, self.z_e = ref["x_e"], ref["z_e"]
        self.k_f, self.k_r = ref["k_f"], ref["k_r"]
        self.k_theta = ref["k_theta"] * self.p.k_theta_scale
        xcg0, zcg0 = self._cg(torch.tensor(self.beta0, dtype=dtype))
        self.x_cg_ref = float(xcg0)                         # relative to E
        A0 = float(self._inertia_terms(torch.tensor(self.beta0, dtype=dtype))[0])
        self.A_ref = A0
        self.c_theta = 2.0 * self.p.damping_ratio * math.sqrt(self.k_theta * A0)
        self.tau_d = self.c_theta / self.k_theta            # stiffness-proportional damping time constant
        self.sinA, self.cosA = math.sin(A_CUT), math.cos(A_CUT)
        self.drum_sign = torch.tensor(DRUM_SIGN, device=device, dtype=dtype)
        self.fee_sense = FEE_ROTATION_SENSE
        self.reset()

    # ---- state ----
    def reset(self, depth0: Optional[torch.Tensor] = None):
        z = lambda: torch.zeros(self.B, device=self.device, dtype=self.dtype)
        self.theta, self.theta_dot = z(), z()
        self.x = z()
        self.v_x = z()
        self._v_initialised = False          # v_x is set to v_cmd (cruise) on the first step
        self.slip = z()
        d0 = depth0 if depth0 is not None else z()
        self.beta = self.beta_from_depth(d0)
        self.beta_dot = z()
        self.Fz_net = z()
        self.payload = torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)   # kg per drum (Eq. 3)
        self.face_depth = torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)  # m, cut depth (FEE direction)
        self.last = {}

    def beta_from_depth(self, d: torch.Tensor) -> torch.Tensor:
        h_pivot = (WHEEL_RADIUS - self.z_sink) + BOOM_PIVOT[2]
        return torch.asin(torch.clamp((h_pivot - DRUM_RADIUS + d) / BOOM_LENGTH, -1.0, 1.0))

    def depth_from_beta(self, beta: torch.Tensor) -> torch.Tensor:
        """Inverse of beta_from_depth: boom (face) depth of the drum bottom below the surface at rest (m, >= 0)."""
        h_pivot = (WHEEL_RADIUS - self.z_sink) + BOOM_PIVOT[2]
        return torch.clamp(BOOM_LENGTH * torch.sin(beta) - h_pivot + DRUM_RADIUS, min=0.0)

    # ---- payload ----
    def payload_points(self, beta):
        """Drum-axle positions relative to E, body frame: px [..., 2], pz [..., 1] (payload sits at the drum axle)."""
        cb = torch.cos(beta).unsqueeze(-1)
        ox = torch.tensor([p[0] for p in BOOM_PIVOTS], device=beta.device, dtype=beta.dtype)
        e = torch.tensor(BOOM_DIR, device=beta.device, dtype=beta.dtype)
        px = ox + e * BOOM_LENGTH * cb - self.x_e
        pz = (BOOM_PIVOT[2] - BOOM_LENGTH * torch.sin(beta) - self.z_e).unsqueeze(-1)
        return px, pz

    def _payload(self, payload):
        return self.payload if payload is None else payload

    def payload_weight(self, payload=None):
        """Lunar weight of the drum payloads [..] (N)."""
        return LUNAR_G * self._payload(payload).sum(-1)

    # ---- mass properties (relative to E, body frame) ----
    def _cg(self, beta):
        cb, sb = torch.cos(beta), torch.sin(beta)
        xe, ze = self.x_e, self.z_e
        mx = M_CHASSIS * CHASSIS_COM[0] + torch.zeros_like(beta)
        mz = M_CHASSIS * CHASSIS_COM[2] + torch.zeros_like(beta)
        for e, (ox, _, oz) in zip(BOOM_DIR, BOOM_PIVOTS):
            mx = mx + M_BOOM_EACH * (ox + e * BOOM_COM * cb) + M_DRUM * (ox + e * BOOM_LENGTH * cb)
            mz = mz + M_BOOM_EACH * (oz - BOOM_COM * sb) + M_DRUM * (oz - BOOM_LENGTH * sb)
        return mx / M_TOTAL - xe, mz / M_TOTAL - ze

    def _inertia_terms(self, beta, payload=None):
        """Planar pitch-equation terms about E for the two mirrored booms (both at boom angle beta).

        Returns (A, C, A_prime, C_prime, I_O): A = pitch inertia, C = theta-beta coupling of the angular
        momentum H = A theta_dot + C beta_dot, A' = dA/dbeta, C' = dC/dbeta (velocity-product terms
        -A' beta_dot theta_dot - C' beta_dot^2 of the pitch equation), I_O [.., 2] = inertia of each boom
        (boom + drum) about its own pivot. Boom i (direction e_i = +/-1) places a point at
        p = O_i + (e_i l cos beta, -l sin beta); increasing beta lowers both drums, so the absolute rotation
        rate of boom i about +y is theta_dot + e_i beta_dot (front boom +beta_dot, rear boom -beta_dot)."""
        cb, sb = torch.cos(beta), torch.sin(beta)
        xe, ze = self.x_e, self.z_e
        A = (CHASSIS_INERTIA[1] + M_CHASSIS * ((CHASSIS_COM[0] - xe) ** 2 + (CHASSIS_COM[2] - ze) ** 2)
             + 4 * WHEEL_INERTIA[1] + 2 * M_WHEEL * ((WHEEL_X - xe) ** 2 + ze ** 2)
             + 2 * M_WHEEL * ((-WHEEL_X - xe) ** 2 + ze ** 2)) + torch.zeros_like(beta)
        C = torch.zeros_like(beta)
        Ap = torch.zeros_like(beta)
        Cp = torch.zeros_like(beta)
        I_O = []
        pay = None if payload is None else payload
        for i, (e, (ox, _, oz)) in enumerate(zip(BOOM_DIR, BOOM_PIVOTS)):
            Ox, Oz = ox - xe, oz - ze
            Ii = torch.zeros_like(beta)
            m_drum = M_DRUM if pay is None else M_DRUM + pay[..., i]       # payload = point mass at the drum axle
            for m, I, ell in ((M_BOOM_EACH, BOOM_INERTIA_EACH[1], BOOM_COM), (m_drum, DRUM_INERTIA[1], BOOM_LENGTH)):
                px, pz = Ox + e * ell * cb, Oz - ell * sb                 # point
                dpx, dpz = -e * ell * sb, -ell * cb                       # d p / d beta
                ddpx, ddpz = -e * ell * cb, ell * sb                      # d^2 p / d beta^2
                A = A + I + m * (px ** 2 + pz ** 2)
                # (p x dp/dbeta)_y = p_z dp_x - p_x dp_z ; own rotation rate e beta_dot
                C = C + e * I + m * (pz * dpx - px * dpz)
                Ap = Ap + 2.0 * m * (px * dpx + pz * dpz)
                Cp = Cp + m * (pz * ddpx - px * ddpz)
                Ii = Ii + I + m * ell ** 2
            I_O.append(Ii)
        return A, C, Ap, Cp, torch.stack(I_O, dim=-1)

    def contact_points(self, beta):
        """Drum contact points (bottom of each drum) relative to E, body frame: px [..., 2], pz [...]."""
        cb = torch.cos(beta).unsqueeze(-1)
        ox = torch.tensor([p[0] for p in BOOM_PIVOTS], device=beta.device, dtype=beta.dtype)
        e = torch.tensor(BOOM_DIR, device=beta.device, dtype=beta.dtype)
        px = ox + e * BOOM_LENGTH * cb - self.x_e
        pz = BOOM_PIVOT[2] - BOOM_LENGTH * torch.sin(beta) - DRUM_RADIUS - self.z_e
        return px, pz

    def drum_x_offsets(self, beta=None):
        """Body-frame x of the two drum contact points relative to the chassis origin [B, 2] (front +, rear -)."""
        beta = self.beta if beta is None else beta
        px, _ = self.contact_points(beta)
        return px + self.x_e

    # ---- wrench (Eq. 1) ----
    def drum_forces_body(self, P: torch.Tensor, depth: Optional[torch.Tensor] = None,
                         P_drag: Optional[torch.Tensor] = None, omega: Optional[torch.Tensor] = None,
                         v_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Soil force on each drum in the drum/chassis frame: [.., 2, 3].

        Rotating (cutting) drum j, resultant P_j of the planar-wedge FEE at its cut depth d_j: exact FEE direction on a
        rotating bucket drum (terramechanics.fee_resultant_factors, rotation sense FEE_ROTATION_SENSE = down-cutting
        mirror pair):  F_x,j = sigma_j fx(d_j) P_j,  F_z,j = fz(d_j) P_j,  fx = sin(alpha+delta+psi_m),
        fz = -cos(alpha+delta+psi_m)  (front drum pushed forward / rear drum backward, both pushed up for
        d > 13.6 mm). Non-rotating drum dragged through the cut
        (P_drag_j > 0: commanded to stop or stalled): passive straight-blade ploughing resistance in the TRAVEL
        direction for both drums, F_x = -sin(alpha+delta) P_drag, F_z = -cos(alpha+delta) P_drag.
        depth defaults to the current per-drum cut depth self.face_depth.
        omega [.., 2] (drum speed) and v_x [..] (travel speed): feed limit of the forward push (module docstring
        item 1); without them the force is that of a drum cutting faster than the rover advances (static models)."""
        d = self.face_depth if depth is None else depth
        d = d.expand_as(P) if d.shape != P.shape else d
        fx, fz, _ = fee_resultant_factors(d, ALPHA_DEG, DELTA_DEG, sense=self.fee_sense)
        F = torch.zeros(*P.shape, 3, device=P.device, dtype=P.dtype)
        gx = self.drum_sign * fx
        if omega is not None and self.p.v_reg_cut is not None:
            u = omega.abs() * DRUM_RADIUS - v_x.unsqueeze(-1) * gx                # relative cutting speed (m/s)
            gx = torch.where(gx > 0.0, gx * torch.tanh(u / self.p.v_reg_cut), gx)
        F[..., 0] = P * gx
        F[..., 2] = P * fz
        if P_drag is not None:
            F[..., 0] = F[..., 0] - P_drag * self.sinA
            F[..., 2] = F[..., 2] - P_drag * self.cosA
        return F

    def chassis_wrench(self, F_body: torch.Tensor, theta: torch.Tensor, beta: torch.Tensor):
        """Net force (inertial) and moment about E of the two drum forces; plus the horizontal-only
        and vertical-only parts of the pitching moment."""
        px, pz = self.contact_points(beta)
        ct, st = torch.cos(theta), torch.sin(theta)
        # rotate into the inertial frame (rotation about y): x' = x c + z s, z' = -x s + z c
        Fx_w = F_body[..., 0] * ct.unsqueeze(-1) + F_body[..., 2] * st.unsqueeze(-1)
        Fz_w = -F_body[..., 0] * st.unsqueeze(-1) + F_body[..., 2] * ct.unsqueeze(-1)
        F_net = torch.stack([Fx_w.sum(-1), torch.zeros_like(theta), Fz_w.sum(-1)], dim=-1)
        # (r x F)_y = r_z F_x - r_x F_z is invariant under the common rotation about y
        My_h = (pz.unsqueeze(-1) * F_body[..., 0]).sum(-1)
        My_v = (-px * F_body[..., 2]).sum(-1)
        # roll / yaw moments of the drum pair (reported; the planar model does not integrate them).
        # Both drums are on the centreline (y_d = 0), so these are identically zero for this layout.
        y = torch.tensor([DRUM_Y, -DRUM_Y], device=F_body.device, dtype=F_body.dtype)
        Mx = (y * F_body[..., 2]).sum(-1)
        Mz = (-y * F_body[..., 0]).sum(-1)
        return F_net, My_h + My_v, My_h, My_v, Mx, Mz

    # ---- wheel loads / slip ----
    def wheel_loads_demand(self, theta, theta_dot, Fz_net, payload=None):
        """Axle loads demanded by the linear wheel-soil springs (may be negative = tensile). The vertical balance of
        Eq. (3) includes the drum payload weight: N_f + N_r = W + g (m_pay,1 + m_pay,2) - F_c,z."""
        V = W_LUNAR + self.payload_weight(payload) - Fz_net
        M_soil = W_LUNAR * self.x_cg_ref + self.k_theta * theta + self.c_theta * theta_dot
        xr = -WHEEL_X - self.x_e
        N_f = (M_soil - V * xr) / WHEELBASE
        N_r = V - N_f
        return N_f, N_r

    def unilateral_loads(self, theta, theta_dot, Fz_net, payload=None):
        """Unilateral axle loads N_f, N_r >= 0 and the soil restoring moment about E they exert.

        Returns (N_f, N_r, M_spring_eff, N_f_demand, N_r_demand). M_spring_eff replaces
        k_theta theta + c_theta theta_dot in the pitch equation; it equals it exactly while both axles are in
        contact and is limited to what compressive wheel loads can supply once an axle lifts off."""
        N_f_d, N_r_d = self.wheel_loads_demand(theta, theta_dot, Fz_net, payload)
        V_lin = W_LUNAR + self.payload_weight(payload) - Fz_net
        V = torch.clamp(V_lin, min=0.0)
        N_f = torch.minimum(torch.clamp(N_f_d, min=0.0), V)
        N_r = V - N_f
        xr = -WHEEL_X - self.x_e
        both = (N_f_d > 0) & (N_r_d > 0) & (V_lin > 0)
        M_lin = self.k_theta * theta + self.c_theta * theta_dot
        M_eff = N_f * WHEELBASE + V * xr - W_LUNAR * self.x_cg_ref
        M_spring = torch.where(both, M_lin, M_eff)
        N_f = torch.where(both, N_f_d, N_f)
        N_r = torch.where(both, N_r_d, N_r)
        return N_f, N_r, M_spring, N_f_d, N_r_d

    def wheel_loads(self, theta, theta_dot, Fz_net):
        """Unilateral (compressive-only) axle loads."""
        N_f, N_r, _, _, _ = self.unilateral_loads(theta, theta_dot, Fz_net)
        return N_f, N_r

    def longitudinal_slip(self, v_w, v_x):
        """Signed slip s = (v_w - v_x) / max(v_w, v_x, eps) in [-1, 1]."""
        return torch.clamp((v_w - v_x) / torch.clamp(torch.maximum(v_w, v_x), min=V_EPS), -1.0, 1.0)

    def _traction_terms(self, N_f, N_r):
        Nw = torch.stack([N_f / 2.0, N_r / 2.0], dim=-1)      # per wheel, front / rear
        z = bekker_wheel_sinkage(Nw)
        R = torch.where(Nw > 0, rolling_resistance(z), torch.zeros_like(z))
        return Nw, z, R

    def total_traction(self, s, Nw, z):
        return 2.0 * janosi_wheel_traction(s.unsqueeze(-1).expand_as(Nw), Nw, z).sum(-1)

    def _slip_residual_fn(self, P_wedge: torch.Tensor, P_cap: float, N_f, N_r):
        """g(s) = sum T(s) - sum R + F_c,x(s) for a batch of candidate slips s [B, K] -> [B, K].

        Element-wise identical to evaluating ``total_traction`` / the drum-force expression at each
        candidate separately (same operations in the same order), so g values agree with the
        per-env evaluation of ``solve_slip_reference`` up to element-wise kernel rounding."""
        Nw, z, R = self._traction_terms(N_f, N_r)
        R_tot = (2.0 * R.sum(-1)).unsqueeze(-1)                     # [B, 1]
        ct, st = torch.cos(self.theta).unsqueeze(-1), torch.sin(self.theta).unsqueeze(-1)
        Nw_k, z_k = Nw.unsqueeze(1), z.unsqueeze(1)                 # [B, 1, 2]
        Pw_k = P_wedge.unsqueeze(1)                                 # [B, 1, 2]

        def g(s):                                                   # s [B, K]
            P = torch.clamp(Pw_k * (1.0 - s).unsqueeze(-1), max=P_cap)
            Fx_net = (-self.drum_sign * P * self.sinA).sum(-1) * ct + (P * self.cosA).sum(-1) * st
            T = 2.0 * janosi_wheel_traction(s.unsqueeze(-1).expand(*s.shape, 2), Nw_k, z_k).sum(-1)
            return T - R_tot + Fx_net
        return g

    def solve_slip(self, P_wedge: torch.Tensor, P_cap: float, N_f, N_r):
        """LEGACY (pre-Option-B, not used by the plant): algebraic slip s in [0, 1] with
        sum T(s) = sum R - F_c,x(s), drum forces scaled by (1 - s), zero longitudinal inertia.
        Retained only for the vectorisation regression test (test_vectorized_slip_solver_matches_reference).

        Batched k-ary evaluation of the *same* bisection: each round builds
        the full binary tree of the next L bisection midpoints with the identical float operations
        (mid = 0.5 (lo + hi)), evaluates g on all 2^L - 1 of them in one batched call, then walks the
        L bisection decisions with gathers. The returned s follows the decision path of the sequential
        ``slip_bisection_iters``-step bisection (``solve_slip_reference``; agreement < 1e-5 is a
        verification gate) with ~L times fewer dependent evaluations of g."""
        g = self._slip_residual_fn(P_wedge, P_cap, N_f, N_r)
        n_iter = self.p.slip_bisection_iters
        L_max = max(1, int(self.p.slip_kary_levels))
        lo = torch.zeros(self.B, device=self.device, dtype=self.dtype)
        hi = torch.ones_like(lo)
        g0 = g1 = None
        done = 0
        while done < n_iter:
            L = min(L_max, n_iter - done)
            n = 1 << L
            pts = torch.empty(self.B, n + 1, device=self.device, dtype=self.dtype)
            pts[:, 0], pts[:, n] = lo, hi
            step = n
            while step > 1:                                        # tree level by level
                half = step // 2
                pts[:, half::step] = 0.5 * (pts[:, 0:n - half:step] + pts[:, step::step])
                step = half
            if g0 is None:                                         # first round: endpoints too
                gv = g(pts)
                g0, g1 = gv[:, 0], gv[:, n]
            else:
                gv = torch.zeros_like(pts)
                gv[:, 1:n] = g(pts[:, 1:n])
            lo_i = torch.zeros(self.B, dtype=torch.long, device=self.device)
            hi_i = torch.full_like(lo_i, n)
            for _ in range(L):
                mid_i = (lo_i + hi_i) // 2
                pos = gv.gather(1, mid_i.unsqueeze(1)).squeeze(1) >= 0
                hi_i = torch.where(pos, mid_i, hi_i)
                lo_i = torch.where(pos, lo_i, mid_i)
            lo = pts.gather(1, lo_i.unsqueeze(1)).squeeze(1)
            hi = pts.gather(1, hi_i.unsqueeze(1)).squeeze(1)
            done += L
        s = 0.5 * (lo + hi)
        s = torch.where(g0 >= 0, torch.zeros_like(s), s)
        s = torch.where(g1 < 0, torch.ones_like(s), s)
        return s

    def solve_slip_reference(self, P_wedge: torch.Tensor, P_cap: float, N_f, N_r):
        """LEGACY: original sequential bisection, the reference for the legacy vectorised solver."""
        Nw, z, R = self._traction_terms(N_f, N_r)
        R_tot = 2.0 * R.sum(-1)

        ct, st = torch.cos(self.theta), torch.sin(self.theta)

        def g(s):
            P = torch.clamp(P_wedge * (1.0 - s).unsqueeze(-1), max=P_cap)
            # inertial-frame horizontal drum force (drum-frame forces rotated by the current pitch)
            Fx_net = (-self.drum_sign * P * self.sinA).sum(-1) * ct + (P * self.cosA).sum(-1) * st
            return self.total_traction(s, Nw, z) - R_tot + Fx_net

        lo = torch.zeros(self.B, device=self.device, dtype=self.dtype)
        hi = torch.ones_like(lo)
        g0, g1 = g(lo), g(hi)
        for _ in range(self.p.slip_bisection_iters):
            mid = 0.5 * (lo + hi)
            pos = g(mid) >= 0
            hi = torch.where(pos, mid, hi)
            lo = torch.where(pos, lo, mid)
        s = 0.5 * (lo + hi)
        s = torch.where(g0 >= 0, torch.zeros_like(s), s)
        s = torch.where(g1 < 0, torch.ones_like(s), s)
        return s

    def depth_offset(self, theta: Optional[torch.Tensor] = None, beta: Optional[torch.Tensor] = None,
                     Fz_net: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Change of the actual cut depth of each drum caused by pitch and heave (positive = deeper): [B, 2].
        Nose-down pitch deepens the front drum and lifts the rear drum. theta / beta / Fz_net default to the stored
        state (the sub-step cutting model of step() passes its intermediate state)."""
        if not self.p.couple_depth:
            return torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)
        theta = self.theta if theta is None else theta
        px, pz = self.contact_points(self.beta if beta is None else beta)
        heave = ((self.Fz_net if Fz_net is None else Fz_net) / (self.k_f + self.k_r)).unsqueeze(-1)
        return (px * torch.sin(theta).unsqueeze(-1)
                - (pz * (1.0 - torch.cos(theta))).unsqueeze(-1) - heave)

    def drum_cut_depths(self, depth: torch.Tensor, theta: Optional[torch.Tensor] = None,
                        beta: Optional[torch.Tensor] = None, Fz_net: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Depth of each drum bottom below the original surface [B, 2] (m, >= 0) at boom depth `depth` [B].

        d_j = max(depth + w(depth) offset_j, 0) with the pitch / heave offset of
        depth_offset() and w = clip(depth / DEPTH_CLEAR_RAMP, 0, 1); d_j = 0 exactly for depth <= DEPTH_RETRACTED.
        Modelling rule: depth = 0 is the STOWED boom, i.e. the boom is raised clear of the soil whatever the chassis
        pitch (the joint has ~0.6 rad of upward travel left there), and the last 10 mm of retraction blend into it
        continuously. Before this rule a nose-down rover kept a 'fully retracted' drum up to 52 mm deep in the cut and
        its static drag held the rover at v_x = 0 for the rest of the episode. Working depths (>= 10 mm) are
        unaffected."""
        w = torch.clamp(depth / DEPTH_CLEAR_RAMP, 0.0, 1.0).unsqueeze(-1)
        d = torch.clamp(depth.unsqueeze(-1) + w * self.depth_offset(theta, beta, Fz_net), min=0.0)
        return torch.where((depth <= DEPTH_RETRACTED).unsqueeze(-1), torch.zeros_like(d), d)

    # ---- one control step ----
    def step(self, P_applied: torch.Tensor, omega_abs: torch.Tensor, depth_new: torch.Tensor,
             v_cmd, dt: float, slip: Optional[torch.Tensor] = None, P_drag: Optional[torch.Tensor] = None,
             face_depth: Optional[torch.Tensor] = None, payload: Optional[torch.Tensor] = None,
             tau_motor: Optional[torch.Tensor] = None, cut: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        """
        Advance the coupled rover state (pitch, boom, longitudinal velocity) over one control step.

        cut (sub-step cutting model; None = drum loads held over the control step as given):
            {"wedge_fn": face depth [B, 2] -> planar-wedge resultant P_wedge [B, 2] (the soil state of the step),
             "h_ahead": [B, 2] terrain elevation ahead of each drum (<= 0 in an existing trench), "depth_old": [B] boom
             depth at the start of the step, "omega_cmd": [B, 2], "stall_torque": float}.
            At every integration sub-step the boom depth is interpolated linearly between depth_old and depth_new, each
            drum's cut depth is recomputed from the CURRENT pitch, boom angle and heave (drum_cut_depths), and the FEE
            resultant and the drum motor (droop / stall / passive drag, drum_motor) are re-evaluated. The pitch -> cut
            depth -> drum force loop is thus closed at the sub-step instead of once per control step (a 50 ms hold in
            Regime 2 drove a spurious surge / lift-off limit cycle). With one sub-step it reduces to a
            start-of-step evaluation. Additional outputs: step means (sub-step averages) of the drum wrench F_body
            (impulse-equivalent; the end value is F_body_end), drum shaft power P_drum_mech_d = mean(tau omega), the
            mechanical power each drum delivers to the soil P_soil_d (below), drum speed omega_act_mean, motor
            torque tau_motor_mean, cut depth and
            travel speed; the excavated depth of the step d_exc = mean(d_cut) clip(omega_act_mean r / v_mean, 0, 1),
            credited only if omega_act_mean > OMEGA_MIN_EXC (the per-step rule of the hold model, on step means);
            any-sub-step stall / drag flags; and the end-of-step cut depths, face depths and drum motor state.

            Signed work balance on the soil. F_x,j is the soil force ON drum j (inertial, + forward), so the
            drum does the work -F_x,j v_x on the soil by translating, in addition to its shaft work:
                P_soil,j = max(tau_j omega_j - F_x,j v_x, 0).
            Front (down-cutting) drum, F_x > 0: the soil pushes the rover forward, that share of the shaft work leaves the
            soil again as propulsive work and is subtracted. Rear drum, F_x < 0: the rover drives the drum into the cut,
            |F_x| v_x is added. Dragged (stalled / commanded-off) drum: tau omega = 0 and F_x < 0, so P_soil = |F_x| v_x.
            The form tau omega + |F_x| v_x would count the front drum's propulsive work as heat instead of removing it.
            v_x is the sub-step midpoint speed, for which the kinetic-energy change of the semi-implicit update is exact;
            the surge energy balance then closes to round-off:
                sum_j tau_j omega_j + T v_w = sum_j (tau_j omega_j - F_x,j v_x) + T (v_w - v_x) + R v_x + dE_kin/dt - P_floor
            (wheel slip loss, rolling loss, kinetic energy, and P_floor = power of the v_x >= 0 constraint, zero at rest).
            The two drums' vertical / boom work is not part of q (reported separately as P_boom_mech). A negative raw value
            needed omega r < v_x sin(...), i.e. a drum about to stall that is pushed through the cut faster than it turns;
            the force of such a drum resists the advance (drum_forces_body) and only round-off and the small
            pitch projection of F_z are left. The removed power is returned as P_soil_clip_d.

        P_applied:  [B, 2] FEE resultants transmitted by ROTATING drums (N); direction from the cut depth (Eq. 1)
        omega_abs:  [B, 2] actual drum speeds (rad/s, magnitudes)
        depth_new:  [B] boom (face) depth at the end of the step (m); beta follows the boom kinematics
        v_cmd:      commanded travel (wheel peripheral) speed v_w (m/s), scalar or [B]
        slip:       deprecated and ignored
        P_drag:     [B, 2] full passive ploughing resistance of NON-rotating drums dragged through the cut (N, >= 0).
                    Regularised Coulomb friction F = P_drag-resistance * clip(v_x /
                    V_REG_DRAG, 0, 1), a continuous function of the travel speed, evaluated at the END-of-sub-step
                    speed (implicit, closed form), so it is unconditionally stable. It decelerates a moving rover with
                    the full resistance, balances a smaller push at a creep speed < V_REG_DRAG = 10 mm/s, never drives
                    the rover backwards and has no static / kinetic switch at v_x = 0.
        face_depth: [B, 2] actual per-drum cut depth used for the FEE direction (default: unchanged)
        payload:    [B, 2] regolith mass in each drum (kg), enters Eq. (3) (vertical balance, pitching moment,
                    pitch inertia, longitudinal mass)
        tau_motor:  [B, 2] motor drive torque (N m) for the electrical power model (default P_applied * r_drum)
        """
        v_cmd = torch.as_tensor(v_cmd, device=self.device, dtype=self.dtype).expand(self.B)
        if not self._v_initialised:                      # episode starts at cruise speed
            self.v_x = v_cmd.clone()
            self._v_initialised = True
        if face_depth is not None:
            self.face_depth = face_depth.to(self.dtype)
        if payload is not None:
            self.payload = payload.to(self.dtype)
        pay = self.payload
        m_pay_tot = pay.sum(-1)
        M_eff = M_TOTAL + m_pay_tot                     # longitudinal mass incl. payload
        W_pay_j = LUNAR_G * pay                         # [B, 2]
        beta_old = self.beta
        beta_new = self.beta_from_depth(depth_new)
        beta_dot_new = (beta_new - beta_old) / dt
        A, C, Ap, Cp, I_O = self._inertia_terms(beta_old, pay)
        # exact angular impulse of the step change of boom rate
        self.theta_dot = self.theta_dot - C * (beta_dot_new - self.beta_dot) / A
        dbeta = beta_dot_new - self.beta_dot
        self.beta_dot = beta_dot_new

        F_cut = self.drum_forces_body(P_applied, omega=omega_abs, v_x=self.v_x)    # rotating drums
        if P_drag is None:
            P_drag = torch.zeros_like(P_applied)
        drag_on = P_drag > 0.0
        F_drag_full = self.drum_forces_body(torch.zeros_like(P_drag), P_drag=P_drag)   # dragged drums, full resistance
        n_sub = max(1, int(math.ceil(dt / self.p.max_substep)))
        h = dt / n_sub
        theta_dd = torch.zeros_like(self.theta)
        beta = beta_old
        v_start = self.v_x.clone()
        a_abs_max = torch.zeros_like(self.theta)
        a_newton_abs_max = torch.zeros_like(self.theta)     # max |sum F_x| / m over the sub-steps (diagnostic only)
        v_floor_hit = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        liftoff_any = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        min_load = torch.full_like(self.theta, float("inf"))
        dalembert_abs_max = torch.zeros_like(self.theta)
        a_dal_sum = torch.zeros_like(self.theta)            # acceleration recovered from the applied d'Alembert moment
        drag_scale = torch.ones_like(self.theta)
        F_body = F_cut + F_drag_full
        any_drag = bool(drag_on.any())
        sub = self._cut_init(cut, depth_new) if cut is not None else None
        for k_sub in range(n_sub):
            A, C, Ap, Cp, I_O = self._inertia_terms(beta, pay)
            xcg, zcg = self._cg(beta)
            ct, st = torch.cos(self.theta), torch.sin(self.theta)
            if sub is not None:
                F_cut, F_drag_full, drag_on, any_drag = self._cut_substep(sub, k_sub, n_sub, beta)
                F_body = F_cut + F_drag_full
            else:                                           # held resultant; its feed limit follows the travel speed
                F_cut = self.drum_forces_body(P_applied, omega=omega_abs, v_x=self.v_x)
                F_body = F_cut + F_drag_full
            # regularised Coulomb drag of non-rotating drums: full while moving, linear ramp in v_x below V_REG_DRAG
            if any_drag:
                F_cut_net = self.chassis_wrench(F_cut, self.theta, beta)[0]
                F_drag_net = self.chassis_wrench(F_drag_full, self.theta, beta)[0]
                Fd_full_x = -F_drag_net[:, 0]                                                    # >= 0 magnitude
                s0 = self.longitudinal_slip(v_cmd, self.v_x)
                # implicit ramp: v' = v + h (push - Fd clip(v' / V_REG_DRAG, 0, 1)) / M has the closed-form solution
                # scale = clip(v_free / (V_REG_DRAG + h Fd / M), 0, 1), v_free = v + h push / M (continuous in v, push
                # and Fd; -> the previous stop-within-the-sub-step law for V_REG_DRAG -> 0); fixed point because the
                # drag's vertical part changes the wheel loads and hence the push
                for _it in range(3):
                    Fz_guess = F_cut_net[:, 2] + drag_scale * F_drag_net[:, 2]
                    N_f0, N_r0, _, _, _ = self.unilateral_loads(self.theta, self.theta_dot, Fz_guess, pay)
                    Nw0, zw0, Rw0 = self._traction_terms(N_f0, N_r0)
                    push = (self.total_traction(s0, Nw0, zw0) - 2.0 * Rw0.sum(-1) * torch.tanh(self.v_x / V_REG)
                            + F_cut_net[:, 0])
                    v_free = self.v_x + h * push / M_eff
                    drag_scale = torch.where(drag_on.any(-1),
                                             torch.clamp(v_free / (V_REG_DRAG + h * torch.clamp(Fd_full_x, min=0.0)
                                                                   / M_eff), 0.0, 1.0),
                                             torch.ones_like(push))
                F_body = F_cut + F_drag_full * drag_scale.view(-1, 1, 1)
            F_net_s, My, _, _, _, _ = self.chassis_wrench(F_body, self.theta, beta)
            # unilateral wheel loads (incl. payload weight) and the restoring moment they actually exert
            N_f_s, N_r_s, M_spring, _, _ = self.unilateral_loads(self.theta, self.theta_dot, F_net_s[:, 2], pay)
            liftoff_any = liftoff_any | (N_f_s <= 0.0) | (N_r_s <= 0.0)
            min_load = torch.minimum(min_load, torch.minimum(N_f_s, N_r_s))
            # longitudinal dynamics: (m + m_pay) dv/dt = sum T(s) - sum R + F_c,x
            Nw, zw, Rw = self._traction_terms(N_f_s, N_r_s)
            s_signed = self.longitudinal_slip(v_cmd, self.v_x)
            T_s = self.total_traction(s_signed, Nw, zw)
            R_s = 2.0 * Rw.sum(-1) * torch.tanh(self.v_x / V_REG)
            a_x = (T_s - R_s + F_net_s[:, 0]) / M_eff
            v_new = torch.clamp(self.v_x + h * a_x, min=0.0)
            v_floor_hit = v_floor_hit | (self.v_x + h * a_x < -1e-12)
            a_newton_abs_max = torch.maximum(a_newton_abs_max, torch.abs(a_x))
            a_real = (v_new - self.v_x) / h
            a_abs_max = torch.maximum(a_abs_max, torch.abs(a_real))
            # pitch about E (moving with the rover): rigid-body + payload gravity, soil springs, boom velocity terms
            # and the d'Alembert moment of the surge acceleration, -sum_i m_i z_i,world a_x (without this pitch-surge
            # coupling a cobble deceleration pitches the batched model the wrong way vs MuJoCo)
            ppx, ppz = self.payload_points(beta)
            M_pay = (W_pay_j * (ppx * ct.unsqueeze(-1) + ppz * st.unsqueeze(-1))).sum(-1)
            zw_cg = -xcg * st + zcg * ct
            zw_pay = (-ppx * st.unsqueeze(-1) + ppz * ct.unsqueeze(-1))
            mz = M_TOTAL * zw_cg + (pay * zw_pay).sum(-1)
            M_dal = -mz * a_real                     # a_real = (v_{k+1} - v_k) / h: the kinematic one, NOT a_x
            a_dal_sum = a_dal_sum - M_dal / mz
            dalembert_abs_max = torch.maximum(dalembert_abs_max, torch.abs(M_dal))
            M = (My + W_LUNAR * (xcg * ct + zcg * st) - W_LUNAR * self.x_cg_ref + M_pay
                 - M_spring - Ap * self.beta_dot * self.theta_dot - Cp * self.beta_dot ** 2 + M_dal)
            theta_dd = M / A
            v_mid = 0.5 * (self.v_x + v_new)         # exact work of a constant force over the semi-implicit sub-step
            self.v_x = v_new
            self.x = self.x + h * self.v_x
            self.theta_dot = self.theta_dot + h * theta_dd
            self.theta = self.theta + h * self.theta_dot
            beta = beta + h * self.beta_dot
            if sub is not None:
                Fx_w = F_body[..., 0] * ct.unsqueeze(-1) + F_body[..., 2] * st.unsqueeze(-1)     # inertial, per drum
                self._cut_accumulate(sub, F_body, F_net_s[:, 2], self.v_x, Fx_w, v_mid)
                sub["P_wheel"] += T_s * v_cmd
                sub["P_slip"] += T_s * (v_cmd - v_mid)
                sub["P_roll"] += R_s * v_mid
                sub["P_kin"] += M_eff * a_real * v_mid
                sub["P_floor"] += M_eff * (a_real - a_x) * v_mid
        self.beta = beta_new

        F_net, My, My_h, My_v, Mx, Mz = self.chassis_wrench(F_body, self.theta, self.beta)
        self.Fz_net = F_net[:, 2]
        N_f, N_r, _, N_f_d, N_r_d = self.unilateral_loads(self.theta, self.theta_dot, self.Fz_net, pay)
        liftoff_any = liftoff_any | (N_f <= 0.0) | (N_r <= 0.0)
        min_load = torch.minimum(min_load, torch.minimum(N_f, N_r))
        s_signed = self.longitudinal_slip(v_cmd, self.v_x)
        slip_drive = torch.clamp(s_signed, min=0.0)
        self.slip = slip_drive
        Nw, z, R = self._traction_terms(N_f, N_r)
        T_tot = self.total_traction(s_signed, Nw, z)
        R_tot = 2.0 * R.sum(-1) * torch.tanh(self.v_x / V_REG)
        v_act = self.v_x.clone()

        # boom joint torques (each about its own pivot O_i, in the boom's lowering sense e_i about +y) and power
        cb, sb = torch.cos(self.beta), torch.sin(self.beta)
        ct, st = torch.cos(self.theta), torch.sin(self.theta)
        e = torch.tensor(BOOM_DIR, device=self.device, dtype=self.dtype)
        m_arm = (M_BOOM_EACH * BOOM_COM + (M_DRUM + pay) * BOOM_LENGTH)                        # [B, 2]
        qxm = e * m_arm * cb.unsqueeze(-1)
        qzm = -m_arm * sb.unsqueeze(-1)
        M_O_grav = LUNAR_G * (qxm * ct.unsqueeze(-1) + qzm * st.unsqueeze(-1))
        cx = e * BOOM_LENGTH * cb.unsqueeze(-1)
        cz = (-BOOM_LENGTH * sb - DRUM_RADIUS).unsqueeze(-1)
        M_O_soil = cz * F_body[..., 0] - cx * F_body[..., 2]                                    # [B, 2]
        tau_boom_d = e * (I_O * theta_dd.unsqueeze(-1) - M_O_grav - M_O_soil)
        P_boom_mech = torch.abs(tau_boom_d * self.beta_dot.unsqueeze(-1)
                                + I_O * (self.beta_dot * dbeta / dt).unsqueeze(-1)).sum(-1)
        tau_boom = tau_boom_d.sum(-1)

        if sub is not None:
            P_drum_mech = sub["P_dm"].sum(-1) / n_sub                  # sub-step mean of the drum shaft power
        else:
            tau_drum = P_applied * DRUM_RADIUS if tau_motor is None else tau_motor
            P_drum_mech = (torch.abs(tau_drum * omega_abs)).sum(-1)
        P_mob_mech = torch.clamp(T_tot, min=0.0) * v_cmd       # wheel shaft power: thrust x peripheral speed
        P_drum_elec, P_boom_elec, P_wheel_elec = P_drum_mech / ETA_DRIVE, P_boom_mech / ETA_BOOM, P_mob_mech / ETA_MOB
        P_elec = P_drum_elec + P_boom_elec + P_wheel_elec + P_BASE

        out = {
            "theta": self.theta.clone(), "theta_dot": self.theta_dot.clone(), "theta_ddot": theta_dd,
            "beta": self.beta.clone(), "beta_dot": self.beta_dot.clone(),
            "slip": slip_drive.clone(), "skid": torch.clamp(-s_signed, min=0.0), "slip_signed": s_signed.clone(),
            "v_act": v_act, "v_x": v_act, "x": self.x.clone(),
            "a_x_step": (self.v_x - v_start) / dt, "a_x_abs_max": a_abs_max,
            # step-mean surge acceleration that entered the pitch equation, recovered from the d'Alembert moment itself
            "a_x_dalembert_step": a_dal_sum / n_sub,
            # horizontal passive drag of the non-rotating drums applied in the last sub-step (N, <= 0)
            "F_drag_x": (F_drag_full[..., 0] * drag_scale.unsqueeze(-1)).sum(-1) if any_drag
            else torch.zeros_like(self.theta),
            "a_x_newton_abs_max": a_newton_abs_max, "v_floor_hit": v_floor_hit,
            "N_front": N_f, "N_rear": N_r, "N_front_demand": N_f_d, "N_rear_demand": N_r_d,
            "wheel_liftoff": liftoff_any, "min_axle_load_N": min_load,
            "tip_margin": torch.minimum(N_f, N_r) / (W_LUNAR + LUNAR_G * m_pay_tot),
            "F_net": F_net, "F_x_net_drum_frame": F_body[..., 0].sum(-1), "M_y": My, "M_y_horizontal": My_h, "M_y_vertical": My_v, "M_x": Mx, "M_z": Mz,
            "F_body": F_body, "traction_total": T_tot, "rolling_resistance_total": R_tot,
            "wheel_horizontal_reaction": T_tot - R_tot,
            "tau_boom": tau_boom, "tau_boom_d": tau_boom_d, "P_drum_mech": P_drum_mech, "P_boom_mech": P_boom_mech,
            "P_mob_mech": P_mob_mech, "P_elec": P_elec,
            "P_drum_elec": P_drum_elec, "P_boom_elec": P_boom_elec, "P_wheel_elec": P_wheel_elec,
            "P_avionics": torch.full_like(P_elec, P_BASE),
            "payload_kg": pay.clone(), "M_dalembert_abs_max": dalembert_abs_max, "drag_scale": drag_scale,
        }
        if sub is not None:
            out.update(self._cut_finish(sub, n_sub, depth_new, F_body))
        self.last = out
        return out

    # ---- sub-step cutting model ----
    def _cut_init(self, cut, depth_new):
        z2 = torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)
        om = torch.as_tensor(cut["omega_cmd"], device=self.device, dtype=self.dtype)
        return {"wedge_fn": cut["wedge_fn"], "h_ahead": cut["h_ahead"].to(self.dtype),
                "d0": cut["depth_old"].to(self.dtype), "d1": depth_new.to(self.dtype),
                "omega_cmd": om.unsqueeze(-1).expand(self.B, 2) if om.dim() == 1 else om,
                "stall_torque": cut.get("stall_torque", MOTOR_STALL_TORQUE), "Fz": self.Fz_net.clone(),
                "F_sum": torch.zeros(self.B, 2, 3, device=self.device, dtype=self.dtype), "P_dm": z2.clone(),
                "P_soil": z2.clone(), "P_clip": z2.clone(),
                **{k: torch.zeros(self.B, device=self.device, dtype=self.dtype)
                   for k in ("P_wheel", "P_slip", "P_roll", "P_kin", "P_floor")}, "om": z2.clone(), "tau": z2.clone(), "dcut": z2.clone(),
                "v": torch.zeros(self.B, device=self.device, dtype=self.dtype),
                "stalled": torch.zeros_like(z2, dtype=torch.bool),
                "dragged": torch.zeros_like(z2, dtype=torch.bool), "cur": None}

    def _cut_state(self, sub, depth, theta, beta, Fz):
        """Cut depths, face depths and drum motor state at one instant of the step."""
        d_cut = self.drum_cut_depths(depth, theta=theta, beta=beta, Fz_net=Fz)
        face = torch.clamp(d_cut + sub["h_ahead"], min=0.0)
        m = drum_motor(sub["wedge_fn"](face).to(self.dtype), sub["omega_cmd"], sub["stall_torque"])
        return d_cut, face, m

    def _cut_substep(self, sub, k, n, beta):
        depth = sub["d0"] + (k / n) * (sub["d1"] - sub["d0"])            # boom depth at the start of the sub-step
        d_cut, face, m = self._cut_state(sub, depth, self.theta, beta, sub["Fz"])
        self.face_depth = face                                           # FEE direction of drum_forces_body
        sub["cur"] = (d_cut, m)
        F_cut = self.drum_forces_body(m["P_cut"], omega=m["omega_act"], v_x=self.v_x)
        F_drag_full = self.drum_forces_body(torch.zeros_like(m["P_cut"]), P_drag=m["P_drag"])
        drag_on = m["P_drag"] > 0.0
        return F_cut, F_drag_full, drag_on, bool(drag_on.any())

    def _cut_accumulate(self, sub, F_body, Fz, v, Fx_w, v_mid):
        d_cut, m = sub["cur"]
        sub["F_sum"] += F_body
        P_shaft = (m["tau_motor"] * m["omega_act"]).abs()
        P_raw = P_shaft - Fx_w * v_mid.unsqueeze(-1)                      # signed mechanical work rate on the soil
        sub["P_dm"] += P_shaft
        sub["P_soil"] += torch.clamp(P_raw, min=0.0)
        sub["P_clip"] += torch.clamp(-P_raw, min=0.0)
        sub["om"] += m["omega_act"]
        sub["tau"] += m["tau_motor"]
        sub["dcut"] += d_cut
        sub["v"] += v
        sub["stalled"] |= m["stalled"]
        sub["dragged"] |= m["dragged"]
        sub["Fz"] = Fz                                                    # heave of the next sub-step

    def _cut_finish(self, sub, n, depth_new, F_end):
        d_cut, face, m = self._cut_state(sub, depth_new, self.theta, self.beta, self.Fz_net)    # end of the step
        self.face_depth = face
        F_mean = sub["F_sum"] / n
        om, d_mean, v_mean = sub["om"] / n, sub["dcut"] / n, sub["v"] / n
        frac = torch.where(om > OMEGA_MIN_EXC,
                           torch.clamp(om * DRUM_RADIUS / torch.clamp(v_mean, min=1e-6).unsqueeze(-1), min=0.0, max=1.0),
                           torch.zeros_like(om))
        return {"F_body": F_mean, "F_body_end": F_end, "F_x_net_drum_frame": F_mean[..., 0].sum(-1),
                "d_cut_end": d_cut, "face_depth_end": face, "d_cut_mean": d_mean, "v_mean": v_mean,
                "d_exc": d_mean * frac, "omega_act_mean": om, "tau_motor_mean": sub["tau"] / n,
                "P_drum_mech_d": sub["P_dm"] / n, "P_soil_d": sub["P_soil"] / n, "P_soil_clip_d": sub["P_clip"] / n,
                "P_wheel_mech_signed": sub["P_wheel"] / n, "P_wheel_slip_loss": sub["P_slip"] / n,
                "P_rolling_loss": sub["P_roll"] / n, "P_kinetic": sub["P_kin"] / n, "P_v_floor": sub["P_floor"] / n,
                "P_wedge_end": m["P_wedge"], "tau_motor_end": m["tau_motor"], "omega_act_end": m["omega_act"],
                "stalled_end": m["stalled"], "stalled_any": sub["stalled"], "dragged_any": sub["dragged"],
                "n_cut_substeps": n}

    def current_loads(self):
        return self.wheel_loads(self.theta, self.theta_dot, self.Fz_net)

    def step_from_wedge(self, P_wedge: Optional[torch.Tensor], omega_cmd: torch.Tensor, depth_new: torch.Tensor,
                        v_cmd, dt: float, stall_torque: float = MOTOR_STALL_TORQUE,
                        face_depth: Optional[torch.Tensor] = None,
                        payload: Optional[torch.Tensor] = None, cut: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        """
        Full coupled chain for one control step, from the quasi-static planar-wedge resultant P_wedge [B, 2] at the
        actual cut depth. The wedge force is NOT scaled by the slip, so tau_resist = P_wedge r_drum is
        strictly increasing in the soil cohesion at fixed depth and drum speed.

        Speed-servoed drum motor:
          * commanded to stop (|omega_cmd| <= OMEGA_CMD_ZERO): the servo error is zero, so the ACTIVE motor drive
            torque is 0 (no 150 N m stall hold), the drum does not rotate, no stall is counted; the drum is a passive
            blade dragged through the cut (P_drag = P_wedge, Coulomb-type, see step()), which vanishes once the
            rover stops pushing or the boom has retracted out of the soil (P_wedge = 0 at zero depth);
          * commanded to rotate: torque-speed droop omega = omega_cmd (1 - tau / tau_stall); at
            tau_resist >= tau_stall the drum stalls (omega = 0, motor at its stall torque, counted as a stall) and is
            then likewise dragged through the cut by the advancing rover.
        cut: sub-step cutting model of step() (P_wedge and face_depth are then not used). The returned
        tau_drum / omega_act are the step means over the sub-steps (what an interval-averaged 20 Hz torque sensor /
        encoder reports; the end-of-step values are tau_motor_end / omega_act_end), P_wedge is the end-of-step resultant,
        stalled / dragged flag a stall / drag during any sub-step of the step.
        """
        if cut is not None:
            om = omega_cmd.unsqueeze(-1).expand(self.B, 2) if omega_cmd.dim() == 1 else omega_cmd
            z = torch.zeros(self.B, 2, device=self.device, dtype=self.dtype)
            out = self.step(z, z, depth_new, v_cmd, dt, payload=payload,
                            cut=dict(cut, omega_cmd=om, stall_torque=stall_torque))
            out.update({"P_wedge": out["P_wedge_end"], "feed": torch.ones_like(out["slip"]),
                        "tau_resist": out["P_wedge_end"] * DRUM_RADIUS, "tau_drum": out["tau_motor_mean"],
                        "stalled": out["stalled_any"], "omega_act": out["omega_act_mean"],
                        "motor_on": om.abs() > OMEGA_CMD_ZERO, "dragged": out["dragged_any"]})
            return out
        if omega_cmd.dim() == 1:
            omega_cmd = omega_cmd.unsqueeze(-1).expand_as(P_wedge)
        m = drum_motor(P_wedge, omega_cmd, stall_torque)
        out = self.step(m["P_cut"], m["omega_act"], depth_new, v_cmd, dt, P_drag=m["P_drag"], face_depth=face_depth,
                        payload=payload, tau_motor=m["tau_motor"])
        out.update({"P_wedge": P_wedge, "feed": torch.ones_like(out["slip"]), "tau_resist": m["tau_resist"],
                    "tau_drum": m["tau_motor"], "stalled": m["stalled"], "omega_act": m["omega_act"],
                    "motor_on": m["motor_on"], "dragged": m["dragged"]})
        return out

    # ---- analytic static trim (used by the verification gate and the ground-contact model) ----
    def static_trim(self, P: torch.Tensor, beta: torch.Tensor, payload: Optional[torch.Tensor] = None,
                    depth: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Linearised static pitch for constant drum loads P (rotating drums) at boom angle beta, incl. the payload
        moment of Eq. (3). depth (default: boom depth from beta) sets the FEE resultant direction."""
        if depth is None:
            depth = self.depth_from_beta(beta).unsqueeze(-1)
        F_body = self.drum_forces_body(P, depth=depth)
        _, My, _, _, _, _ = self.chassis_wrench(F_body, torch.zeros_like(beta), beta)
        xcg, zcg = self._cg(beta)
        num = My + W_LUNAR * (xcg - self.x_cg_ref)
        den = self.k_theta - W_LUNAR * zcg
        if payload is not None:
            ppx, ppz = self.payload_points(beta)
            num = num + LUNAR_G * (payload * ppx).sum(-1)
            den = den - LUNAR_G * (payload * ppz).sum(-1)
        return num / den


def drum_motor(P_wedge: torch.Tensor, omega_cmd: torch.Tensor, stall_torque: float = MOTOR_STALL_TORQUE):
    """Speed-servoed drum motor of step_from_wedge for wedge resultants P_wedge [B, 2] and commands omega_cmd [B, 2]."""
    motor_on = omega_cmd.abs() > OMEGA_CMD_ZERO
    tau_resist = P_wedge * DRUM_RADIUS
    stalled = motor_on & (tau_resist >= stall_torque)
    rotating = motor_on & ~stalled
    omega_act = torch.where(rotating, omega_cmd * torch.clamp(1.0 - tau_resist / stall_torque, min=0.0),
                            torch.zeros_like(omega_cmd))
    tau_motor = torch.where(motor_on, torch.clamp(tau_resist, max=stall_torque), torch.zeros_like(tau_resist))
    P_cut = torch.where(rotating, tau_resist / DRUM_RADIUS, torch.zeros_like(P_wedge))
    P_drag = torch.where(rotating, torch.zeros_like(P_wedge), P_wedge)
    return {"P_wedge": P_wedge, "tau_resist": tau_resist, "motor_on": motor_on, "stalled": stalled,
            "rotating": rotating, "omega_act": omega_act, "tau_motor": tau_motor, "P_cut": P_cut, "P_drag": P_drag,
            "dragged": ~rotating & (P_wedge > 0.0)}


class PowerBudgetLogger:
    """Per-episode electrical power statistics against the RASSOR 2.0 633 W budget."""

    def __init__(self, num_envs: int, device="cpu", budget_W: float = P_RASSOR_W):
        self.budget = budget_W
        self.sum = torch.zeros(num_envs, device=device)
        self.peak = torch.zeros(num_envs, device=device)
        self.n_over = torch.zeros(num_envs, device=device)
        self.n = 0

    def update(self, P_elec: torch.Tensor):
        P = P_elec.float()
        self.sum += P
        self.peak = torch.maximum(self.peak, P)
        self.n_over += (P > self.budget).float()
        self.n += 1

    def summary(self) -> Dict[str, torch.Tensor]:
        n = max(self.n, 1)
        return {"P_elec_mean_W": self.sum / n, "P_elec_peak_W": self.peak, "frac_steps_over_633W": self.n_over / n}
