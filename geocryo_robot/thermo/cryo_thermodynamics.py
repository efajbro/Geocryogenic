"""
GeoCryo-Dig Cryogenic Thermodynamics Module (Gate 2 Refactored)
================================================================
Replaces the arbitrary 0.05 kg lumped mass and 18(T-40) W cooling
sink with a conservative PDE solver.

Implements:
  1. 1D multi-layer finite-volume enthalpy column (batched on GPU)
  2. Hayne-type lunar regolith thermal properties
  3. Murphy-Koop saturation pressure with low-T extrapolation warning
  4. Backpressure-aware Hertz-Knudsen sublimation/recondensation
  5. Knudsen + Darcy porous vapor transport
  6. Strict mass and energy conservation tracking

References:
  - Hayne et al. (2017) lunar regolith thermal model
  - Murphy & Koop (2005) ice saturation pressure
  - Hertz-Knudsen kinetic sublimation theory
  - Knudsen diffusion in porous media
"""

import torch
import math
from typing import Tuple, Optional, Dict

# ---------------------------------------------------------------------------
#  Physical Constants
# ---------------------------------------------------------------------------
M_H2O = 0.018015          # Molar mass of water (kg/mol)
R_GAS = 8.314              # Universal gas constant (J/(mol*K))
L_SUB = 2.83e6             # Latent heat of ice sublimation (J/kg)
RHO_ICE = 917.0            # Density of ice (kg/m^3)
CP_ICE = 2090.0            # Specific heat of ice (J/(kg*K))

# Hayne-type lunar regolith parameters
RHO_SURFACE = 1100.0       # Surface density (kg/m^3)
RHO_DEEP = 1800.0          # Deep density (kg/m^3)
K_SURFACE = 7.4e-4         # Surface conductivity (W/(m*K))
K_DEEP = 3.4e-3            # Deep conductivity (W/(m*K))
CP_REGOLITH = 400.0        # Specific heat of cold regolith (J/(kg*K))
POROSITY_0 = 0.45          # Reference porosity
TORTUOSITY = 3.0           # Pore tortuosity factor

# Default radiative conductivity coefficient
K_RAD_COEFF = 1.0e-11      # W/(m*K^4) for radiative conductivity

# Validity limits of the sublimation model
MURPHY_KOOP_T_MIN = 110.0          # K, lower validity limit of the Murphy & Koop (2005) ice parameterisation
T_MELT = 273.15                    # K, ice melting point (phase-change guard)
P_TRIPLE = 611.657                 # Pa, triple-point vapor pressure of water (Murphy & Koop 2005)
LUNAR_G_THERMO = 1.62              # m/s^2, overburden check P_v > rho_b g z
STICKING_COEFF_DEFAULT = 1.0       # alpha_s, Hertz-Knudsen sticking (sublimation) coefficient
PORE_RADIUS_DEFAULT = 50e-6        # m, mean pore radius r_p (pore diameter d_p = 2 r_p = 100 um)

# Metzger, Zacny & Morrison (2020) Eqs. 35-36, as corrected by the 2021 erratum
# (constants transcribed from the author's final draft with the erratum incorporated).
#   k(nu, P, T) = -k1 exp(-k4 nu) (1 - k5 T^3)
#                 + k6 Phat^(k2 - k3 nu) exp(-k7 nu + (k8 nu - k9) ln^2 Phat)     [mW/(m K)]
#   Phat = max(P, P0),  nu = porosity,  T in K,  P in Pa.
METZGER_P0 = 13.68508622330367   # Pa, Eq. 36 floor
METZGER_K = {
    "k1": 3.419683995668, "k2": 1.3409114952195769, "k3": 0.680957757428219,
    "k4": 2.8543969429430347, "k5": 0.000000037037037037, "k6": 0.799089591748905,
    "k7": 2.637142687697802, "k8": 0.024344154876476995, "k9": 0.04793741867125248,
}


# ---------------------------------------------------------------------------
#  Hayne-Type Depth-Dependent Properties
# ---------------------------------------------------------------------------

def compute_hayne_density(depth: torch.Tensor, rho_s: float = RHO_SURFACE,
                          rho_d: float = RHO_DEEP, H: float = 0.06) -> torch.Tensor:
    """Depth-dependent regolith bulk density (Hayne et al. 2017)."""
    return rho_d - (rho_d - rho_s) * torch.exp(-depth / H)


def compute_hayne_conductivity(depth: torch.Tensor, T: torch.Tensor,
                                k_s: float = K_SURFACE, k_d: float = K_DEEP,
                                H: float = 0.06) -> torch.Tensor:
    """Depth-dependent solid conductivity + radiative conductivity k_rad(T)."""
    k_solid = k_d - (k_d - k_s) * torch.exp(-depth / H)
    k_rad = K_RAD_COEFF * T**3
    return k_solid + k_rad


def compute_effective_conductivity(k_dry: torch.Tensor, S_i: torch.Tensor,
                                    rho_b: torch.Tensor) -> torch.Tensor:
    """Ice-saturation enhancement of thermal conductivity."""
    # Simple mixing model: k_eff = k_dry * (1 + f * S_i)
    # where f accounts for ice bridges enhancing heat transfer
    k_ice_factor = 2.0  # Ice conductivity enhancement factor
    return k_dry * (1.0 + k_ice_factor * S_i)


def _metzger_gas_term(P_hat: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    """Pressure-dependent term of Metzger Eq. 35 (mW/(m K)): k6 Phat^(k2-k3 nu) exp(-k7 nu + (k8 nu - k9) ln^2 Phat)."""
    c = METZGER_K
    lnP = torch.log(P_hat)
    return c["k6"] * torch.exp((c["k2"] - c["k3"] * nu) * lnP - c["k7"] * nu + (c["k8"] * nu - c["k9"]) * lnP * lnP)


def compute_pore_gas_conductivity(P_pore: torch.Tensor, porosity: torch.Tensor) -> torch.Tensor:
    """
    Pore-gas conduction enhancement Delta k (W/(m K)) from Metzger et al. (2020) Eqs. 35-36 (with erratum):
        Delta k = k(nu, Phat, T) - k(nu, P0, T),   Phat = max(P, P0).
    The T^3 term of Eq. 35 cancels in the difference, so Delta k depends on (P, nu) only. It is exactly zero
    for P <= P0 (the vacuum k(z, T) of the column is then used unchanged) and increases monotonically with P
    above P0 (for ln P < (k2 - k3 nu) / (2 (k9 - k8 nu)), i.e. P < ~1e6 Pa at nu = 0.45).
    """
    P_hat = torch.clamp(P_pore, min=METZGER_P0)
    P0 = torch.full_like(P_hat, METZGER_P0)
    dk = 1.0e-3 * (_metzger_gas_term(P_hat, porosity) - _metzger_gas_term(P0, porosity))
    return torch.where(P_pore > METZGER_P0, torch.clamp(dk, min=0.0), torch.zeros_like(dk))


# ---------------------------------------------------------------------------
#  Murphy-Koop Saturation Pressure
# ---------------------------------------------------------------------------

def compute_saturation_pressure(T: torch.Tensor) -> torch.Tensor:
    """
    Murphy & Koop (2005) ice saturation vapor pressure (Pa).

    ln(P_sat) = 9.550426 - 5723.265/T + 3.53068*ln(T) - 0.00728332*T

    Valid 110 K <= T <= 273.16 K. Below 110 K this function returns the exponential (Clausius-Clapeyron)
    extrapolation for display only: the column's sublimation step does NOT use it there (continuum
    sublimation is clamped to zero below MURPHY_KOOP_T_MIN, see ThermalColumn._sublimation_step).
    At and above the melting point (T >= 273.15 K) solid ice cannot exist; P_sat is clamped at the
    triple-point pressure 611.657 Pa (phase-change guard; the column flags melt_exceeded).
    """
    T_safe = torch.clamp(T, min=50.0)

    log_p = (9.550426
             - 5723.265 / T_safe
             + 3.53068 * torch.log(T_safe)
             - 0.00728332 * T_safe)
    p_sat = torch.exp(log_p)

    # Below 110 K: asymptotic floor (P_sat essentially negligible)
    low_T_mask = T < 110.0
    # Use exponential extrapolation from 110 K value
    p_110 = math.exp(9.550426 - 5723.265 / 110.0 + 3.53068 * math.log(110.0) - 0.00728332 * 110.0)
    # Scale down exponentially below 110 K
    p_extrapolated = p_110 * torch.exp(-5723.265 * (1.0 / T_safe - 1.0 / 110.0))
    p_sat = torch.where(low_T_mask, p_extrapolated, p_sat)
    # Melt guard: no solid-ice vapor pressure above the triple point
    p_sat = torch.where(T >= T_MELT, torch.full_like(p_sat, P_TRIPLE), p_sat)

    return p_sat


# ---------------------------------------------------------------------------
#  1D Finite-Volume Thermal Column
# ---------------------------------------------------------------------------

class ThermalColumn:
    """
    Batched 1D finite-volume enthalpy column for thermal diffusion,
    sublimation, and vapor transport beneath drum contact footprints.

    Shape: [num_envs, num_drums, N_z]
    """

    def __init__(
        self,
        num_envs: int,
        num_drums: int = 2,
        n_z: int = 16,
        total_depth: float = 0.5,     # meters
        initial_T: float = 100.0,     # K (ambient lunar subsurface)
        initial_ice_wt: float = 0.05, # 5% wet-basis ice content
        device: str = "cuda:0",
        stretch_factor: float = 1.3,  # Cell stretching ratio
        enable_gas_conduction: bool = True,  # Metzger Eqs. 35-36 pore-gas term above P0
    ):
        self.enable_gas_conduction = enable_gas_conduction
        self.num_envs = num_envs
        self.num_drums = num_drums
        self.n_z = n_z
        self.device = device

        self.dtype = torch.float64
        # Build stretched grid: finest at surface, coarser at depth
        dz_base = total_depth / sum(stretch_factor**i for i in range(n_z))
        self.dz = torch.tensor(
            [dz_base * stretch_factor**i for i in range(n_z)],
            device=device, dtype=self.dtype,
        )  # [n_z]

        # Cell center depths
        self.z_center = torch.cumsum(self.dz, dim=0) - self.dz / 2.0  # [n_z]

        # State arrays: [num_envs, num_drums, n_z]
        shape = (num_envs, num_drums, n_z)
        self.T = torch.full(shape, initial_T, device=device, dtype=self.dtype)
        self.w_i = torch.full(shape, initial_ice_wt, device=device, dtype=self.dtype)  # wet-basis ice fraction
        self.rho_v = torch.zeros(shape, device=device, dtype=self.dtype)  # bulk vapor density (kg/m^3)

        # Depth-dependent bulk density
        z_exp = self.z_center.unsqueeze(0).unsqueeze(0).expand(*shape)
        self.rho_b = compute_hayne_density(z_exp).to(self.dtype)

        # Porosity (depth-dependent)
        self.epsilon_0 = POROSITY_0 * torch.ones(shape, device=device, dtype=self.dtype)

        # Tracking variables for conservation
        self.M_escape = torch.zeros(num_envs, num_drums, device=device, dtype=self.dtype)
        self.M_captured = torch.zeros(num_envs, num_drums, device=device, dtype=self.dtype)
        # Melt / overburden guards (sticky until reset)
        self.melt_exceeded = torch.zeros(num_envs, num_drums, dtype=torch.bool, device=device)
        self.overburden_exceeded = torch.zeros(num_envs, num_drums, dtype=torch.bool, device=device)
        self.below_continuum_validity = torch.zeros(num_envs, num_drums, dtype=torch.bool, device=device)
        self.sublimation_clamped_mass = torch.zeros(num_envs, num_drums, device=device, dtype=self.dtype)
        self.E_in_total = torch.zeros(num_envs, num_drums, device=device, dtype=self.dtype)
        self.E_latent_total = torch.zeros(num_envs, num_drums, device=device, dtype=self.dtype)

        # Store initial ice mass for conservation check
        self._compute_derived()
        self.reset_reference()

    def reset_reference(self):
        """(Re)start the open-system mass / enthalpy bookkeeping from the CURRENT state (call after overwriting
        T / w_i / rho_v from outside, as ExcavationPlant does). Enthalpy per unit column area is
            H = sum_cells C(w_i) (T - T_ref) dz,   C = rho_b (c_p,reg + w_i c_p,ice),  T_ref = the reference state's T,
        and every exchange is booked so that, to round-off,
            H - H_ref = E_in - E_latent - E_vapor_sensible + E_adv_in - E_adv_out + E_clamp
            M_ice + M_vap + M_escape + M_captured = M_ice,ref + M_vap,ref + M_adv_in - M_adv_out."""
        self._compute_derived()
        z = lambda: torch.zeros(self.num_envs, self.num_drums, device=self.device, dtype=self.dtype)
        self.T_ref = self.T.clone()
        self.H_ref = self.enthalpy()
        self.M_ice_initial = self._total_ice_mass().clone()
        self.M_vapor_initial = self._total_vapor_mass().clone()
        self.M_escape = z(); self.M_captured = z()
        self.E_in_total = z(); self.E_latent_total = z(); self.E_vapor_sensible_total = z()
        self.E_adv_in = z(); self.E_adv_out = z(); self.E_clamp_total = z()
        self.M_adv_in = z(); self.M_adv_out = z(); self.M_adv_net = z()
        self.sublimation_clamped_mass = z()

    def heat_capacity(self) -> torch.Tensor:
        """Volumetric heat capacity C = rho_b (c_p,reg + w_i c_p,ice) (J m^-3 K^-1), the one used by every step."""
        return self.rho_b * CP_REGOLITH + self.rho_b * self.w_i * CP_ICE

    def enthalpy(self) -> torch.Tensor:
        """Sensible enthalpy per unit area relative to T_ref (J/m^2)."""
        dz = self.dz.view(1, 1, -1)
        return (self.heat_capacity() * (self.T - self.T_ref) * dz).sum(dim=-1)

    def compute_energy_residual(self):
        """(|residual| J/m^2 [E, D], residual in % of the cumulative boundary heat input) of the open-system
        enthalpy balance documented in reset_reference."""
        rhs = (self.E_in_total - self.E_latent_total - self.E_vapor_sensible_total + self.E_adv_in - self.E_adv_out
               + self.E_clamp_total)
        res = torch.abs(self.enthalpy() - self.H_ref - rhs)
        return res, 100.0 * res / (torch.abs(self.E_in_total) + 1e-30)

    def advect_refresh(self, frac: torch.Tensor, T_in: torch.Tensor, w_in: torch.Tensor):
        """Advective cut-face column: the fraction frac [E] or [E, D] of every cell
        is replaced by fresh ambient regolith (T_in, w_in [E]), vapor-free; mass and enthalpy of the outgoing and
        incoming parcels are booked exactly (mixing at constant enthalpy)."""
        f = frac.to(self.dtype)
        f = f.view(self.num_envs, -1, 1) if f.dim() > 0 else f
        f = f.expand(self.num_envs, self.num_drums, 1) if f.dim() == 3 else f
        Tin = T_in.to(self.dtype).view(-1, 1, 1)
        win = w_in.to(self.dtype).view(-1, 1, 1)
        dz = self.dz.view(1, 1, -1)
        C_old = self.heat_capacity()
        C_in = self.rho_b * (CP_REGOLITH + win * CP_ICE)
        m_out = (f * (self.rho_b * self.w_i + self.rho_v) * dz).sum(-1)
        m_in = (f * self.rho_b * win * dz).sum(-1).expand_as(self.M_adv_in)
        self.M_adv_out += m_out
        self.M_adv_in += m_in
        # net exchange per cell first (in and out nearly cancel), so the cumulative sum carries little round-off
        self.M_adv_net += (f * (self.rho_b * (win - self.w_i) - self.rho_v) * dz).sum(-1)
        self.E_adv_out += (f * C_old * (self.T - self.T_ref) * dz).sum(-1)
        self.E_adv_in += (f * C_in * (Tin - self.T_ref) * dz).sum(-1)
        HT = (1.0 - f) * C_old * self.T + f * C_in * Tin
        self.w_i = (1.0 - f) * self.w_i + f * win
        self.rho_v = (1.0 - f) * self.rho_v
        self.T = HT / self.heat_capacity()
        self._compute_derived()

    def _compute_derived(self):
        """Compute derived quantities from state."""
        # Ice saturation: S_i = (rho_b * w_i) / (epsilon_0 * rho_ice)
        self.S_i = (self.rho_b * self.w_i) / (self.epsilon_0 * RHO_ICE)
        self.S_i = torch.clamp(self.S_i, min=0.0, max=1.0)

        # Gas-filled porosity
        self.epsilon_g = self.epsilon_0 * (1.0 - self.S_i)
        self.epsilon_g = torch.clamp(self.epsilon_g, min=1e-8)

    def _total_ice_mass(self) -> torch.Tensor:
        """Total ice mass per env per drum (kg). Sum over column cells."""
        # mass_per_cell = rho_b * w_i * A * dz  (A=1 for unit area)
        dz_exp = self.dz.unsqueeze(0).unsqueeze(0)  # [1,1,n_z]
        return (self.rho_b * self.w_i * dz_exp).sum(dim=-1)

    def _total_vapor_mass(self) -> torch.Tensor:
        """Total pore vapor mass per env per drum (kg/m^2)."""
        dz_exp = self.dz.unsqueeze(0).unsqueeze(0)
        return (self.rho_v * dz_exp).sum(dim=-1)

    def reset(self, env_ids: Optional[torch.Tensor] = None,
              initial_T: float = 100.0, initial_ice_wt: float = 0.05):
        if env_ids is None:
            self.T.fill_(initial_T)
            self.w_i.fill_(initial_ice_wt)
            self.rho_v.zero_()
            self.M_escape.zero_()
            self.M_captured.zero_()
            self.E_in_total.zero_()
            self.E_latent_total.zero_()
            self.melt_exceeded.zero_()
            self.overburden_exceeded.zero_()
            self.below_continuum_validity.zero_()
            self.sublimation_clamped_mass.zero_()
        else:
            self.T[env_ids] = initial_T
            self.w_i[env_ids] = initial_ice_wt
            self.rho_v[env_ids] = 0.0
            self.M_escape[env_ids] = 0.0
            self.M_captured[env_ids] = 0.0
            self.E_in_total[env_ids] = 0.0
            self.E_latent_total[env_ids] = 0.0
            self.melt_exceeded[env_ids] = False
            self.overburden_exceeded[env_ids] = False
            self.below_continuum_validity[env_ids] = False
            self.sublimation_clamped_mass[env_ids] = 0.0

        self.reset_reference()

    def step(
        self,
        q_surface: torch.Tensor,       # [num_envs, num_drums] surface heat flux (W/m^2)
        dt: float,
        contact_area: float = 0.08,    # m^2 footprint area
        sticking_coeff: float = STICKING_COEFF_DEFAULT,
        pore_radius: float = PORE_RADIUS_DEFAULT,    # 50 um mean pore radius
        enable_sublimation: bool = True,
        n_subcycles: int = 4,
        advect_rate: Optional[torch.Tensor] = None,
        T_in: Optional[torch.Tensor] = None,
        w_in: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Conservative coupled thermal + vapor transport step (fully implicit backward-Euler diffusion per sub-cycle).

        advect_rate [E] (1/s, optional): the column is an advective cut-face column -- every sub-cycle a
        fraction 1 - exp(-advect_rate sub_dt) of each cell is replaced by fresh ambient regolith (T_in, w_in), the
        exact solution of a continuous refresh at rate v_x / L_foot.
        """
        sub_dt = dt / n_subcycles

        for _ in range(n_subcycles):
            self._compute_derived()
            if advect_rate is not None:
                frac = 1.0 - torch.exp(-torch.clamp(advect_rate.to(self.dtype), min=0.0) * sub_dt)
                self.advect_refresh(frac, T_in, w_in)
            self._thermal_diffusion_step(q_surface, sub_dt)

            if enable_sublimation:
                self._sublimation_step(sub_dt, sticking_coeff, pore_radius)
            self._update_guards()

        # Track cumulative energy input per unit area (J/m^2)
        self.E_in_total += q_surface * dt

        return self._get_diagnostics()

    def _update_guards(self):
        """Sticky guard flags: melting of an ice-bearing cell and pore pressure above the overburden."""
        ice = self.w_i > 0.0
        self.melt_exceeded |= ((self.T >= T_MELT) & ice).any(dim=-1)
        z_exp = self.z_center.view(1, 1, -1)
        overburden = self.rho_b * LUNAR_G_THERMO * z_exp
        self.overburden_exceeded |= (self.pore_pressure() > overburden).any(dim=-1)

    def pore_pressure(self) -> torch.Tensor:
        """Pore vapor pressure (Pa), ideal gas on the true pore density rho_v / epsilon_g."""
        return (self.rho_v / self.epsilon_g) * R_GAS * torch.clamp(self.T, min=40.0) / M_H2O

    def vacuum_conductivity(self) -> torch.Tensor:
        """Vacuum conductivity k(z, T) with ice-bridge enhancement (W/(m K))."""
        z_exp = self.z_center.unsqueeze(0).unsqueeze(0).expand_as(self.T)
        k = compute_hayne_conductivity(z_exp, self.T)
        return compute_effective_conductivity(k, self.S_i, self.rho_b)

    def conductivity(self) -> torch.Tensor:
        """k(z, T, P_v): vacuum conductivity plus the Metzger Eq. 35-36 pore-gas term (zero for P_v <= P0)."""
        k = self.vacuum_conductivity()
        if not self.enable_gas_conduction:
            return k
        P_v = self.pore_pressure()
        mask = P_v > METZGER_P0
        if not bool(mask.any()):
            return k
        dk = compute_pore_gas_conductivity(P_v, self.epsilon_0)
        return torch.where(mask, k + dk, k)

    def _thermal_diffusion_step(self, q_surface: torch.Tensor, dt: float):
        """
        Fully implicit backward-Euler 1D thermal diffusion.
        Uses Thomas algorithm tridiagonal solver in PyTorch.
        Unconditionally stable for any dt.
        """
        k = self.conductivity()

        # Volumetric heat capacity (J/(m^3*K))
        C = self.rho_b * CP_REGOLITH + self.rho_b * self.w_i * CP_ICE

        dz = self.dz  # [n_z]
        n_z = self.n_z

        # Interface conductivities using harmonic mean
        k_left = k[..., :-1]
        k_right = k[..., 1:]
        dz_mid = (dz[:-1] + dz[1:]) / 2.0  # distance between cell centers

        k_interface = 2.0 * k_left * k_right / (k_left + k_right + 1e-30)

        # Diffusion coefficients: lambda_{j+1/2} = k_{j+1/2} / dz_mid_{j}
        lam = k_interface / dz_mid  # [E, D, n_z-1]

        # Build tridiagonal: C_j * dz_j * (T^{n+1}_j - T^n_j)/dt =
        #   lam_{j-1/2}*(T^{n+1}_{j-1} - T^{n+1}_j) - lam_{j+1/2}*(T^{n+1}_j - T^{n+1}_{j+1})
        #   + sources

        # Sub-diagonal a[j] (coefficient of T_{j-1}): dt*lam_{j-1/2} / (C_j*dz_j)
        # Super-diagonal c[j] (coefficient of T_{j+1}): dt*lam_{j+1/2} / (C_j*dz_j)
        # Main diagonal b[j] = 1 + a[j] + c[j]

        a_coeff = torch.zeros_like(self.T)
        c_coeff = torch.zeros_like(self.T)

        for j in range(1, n_z):
            a_coeff[..., j] = dt * lam[..., j-1] / (C[..., j] * dz[j])
        for j in range(n_z - 1):
            c_coeff[..., j] = dt * lam[..., j] / (C[..., j] * dz[j])

        b_coeff = 1.0 + a_coeff + c_coeff

        # RHS = T^n + dt * source / (C * dz)
        rhs = self.T.clone()
        # Surface heat flux into cell 0
        rhs[..., 0] += dt * q_surface / (C[..., 0] * dz[0])

        self.T = self._thomas_solve(a_coeff, b_coeff, c_coeff, rhs)

    def _thomas_solve(self, a: torch.Tensor, b: torch.Tensor,
                      c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """
        Vectorized Thomas algorithm for the standard diffusion system:
          - a_i * T_{i-1} + b_i * T_i - c_i * T_{i+1} = d_i
        where a_i >= 0, c_i >= 0, b_i = 1 + a_i + c_i > 0 (strictly diagonally dominant).

        Forward relations:
          T_i = cp_i * T_{i+1} + dp_i
          cp_0 = c_0 / b_0,  dp_0 = d_0 / b_0
          cp_i = c_i / (b_i - a_i * cp_{i-1})
          dp_i = (d_i + a_i * dp_{i-1}) / (b_i - a_i * cp_{i-1})

        Back substitution:
          T_{n-1} = dp_{n-1}
          T_i = cp_i * T_{i+1} + dp_i
        """
        n = self.n_z

        cp = torch.zeros_like(c)
        dp = torch.zeros_like(d)

        # i = 0
        b0_safe = torch.clamp(b[..., 0], min=1e-30)
        cp[..., 0] = c[..., 0] / b0_safe
        dp[..., 0] = d[..., 0] / b0_safe

        # Forward sweep: i = 1 .. n-1
        for i in range(1, n):
            denom = torch.clamp(b[..., i] - a[..., i] * cp[..., i-1], min=1e-30)
            cp[..., i] = c[..., i] / denom
            dp[..., i] = (d[..., i] + a[..., i] * dp[..., i-1]) / denom

        # Back substitution
        x = torch.zeros_like(d)
        x[..., n-1] = dp[..., n-1]
        for i in range(n-2, -1, -1):
            x[..., i] = cp[..., i] * x[..., i+1] + dp[..., i]

        return x

    def _sublimation_step(self, dt: float, gamma_s: float, r_p: float):
        """
        Coupled Hertz-Knudsen sublimation and Knudsen+Darcy vapor transport.

        Guarantees exact local and global mass conservation between ice,
        internal pore vapor, and escaped vapor.
        """
        T_safe = torch.clamp(self.T, min=40.0)
        # Pore vapor pressure from ideal gas (using true pore density = rho_v / epsilon_g)
        pore_rho_v = self.rho_v / self.epsilon_g
        P_v = pore_rho_v * R_GAS * T_safe / M_H2O

        # Saturation pressure (Murphy-Koop; triple-point clamp at T >= 273.15 K)
        P_sat = compute_saturation_pressure(T_safe)

        # Kinetic phase change rate per bulk volume (kg/(m^3_bulk * s))
        kinetic_factor = gamma_s * torch.sqrt(M_H2O / (2.0 * math.pi * R_GAS * T_safe))
        S_pc = self.S_i * kinetic_factor * (P_sat - P_v)
        # Below the Murphy-Koop validity floor (110 K) continuum sublimation is clamped to exactly zero
        # (no extrapolation to sub-molecular fluxes); deposition of vapor already present is still allowed.
        cold = self.T < MURPHY_KOOP_T_MIN
        self.below_continuum_validity |= cold.any(dim=-1)
        S_pc = torch.where(cold & (S_pc > 0), torch.zeros_like(S_pc), S_pc)

        # Conservative bounds:
        # Cannot sublimate more ice than exists
        max_sub = self.rho_b * self.w_i / dt
        # Cannot recondense more vapor than exists
        max_cond = self.rho_v / dt
        S_pc = torch.maximum(torch.minimum(S_pc, max_sub), -max_cond)

        # Thermal limitation: latent cooling cannot drop T below 40 K
        cp_eff = self.rho_b * CP_REGOLITH
        max_sub_thermal = torch.clamp((self.T - 40.0) * cp_eff / (L_SUB * dt), min=0.0)
        S_pc = torch.where(S_pc > 0, torch.minimum(S_pc, max_sub_thermal), S_pc)

        # Knudsen diffusion coefficient
        D_K = (2.0 * r_p / 3.0) * torch.sqrt(8.0 * R_GAS * T_safe / (math.pi * M_H2O))
        D_eff = (self.epsilon_g / TORTUOSITY) * D_K

        # Finite-volume conservative flux between cells
        dz = self.dz
        n_z = self.n_z

        # Conservative outflow budget: vapor a cell can export this step without going negative,
        # after any recondensation (S_pc < 0) it undergoes. Each cell has two faces, so each
        # outgoing face flux is limited to half the budget; rho_v then stays >= 0 without clipping.
        dz_exp = dz.view(1, 1, n_z)
        face_budget = torch.clamp(self.rho_v + torch.clamp(S_pc, max=0.0) * dt, min=0.0) * dz_exp / (2.0 * dt)

        # J_interface: mass flux (kg/(m^2 * s)) across interior faces (float64, same as the state)
        J_interface = torch.zeros(self.num_envs, self.num_drums, n_z - 1, device=self.device, dtype=self.dtype)
        for j in range(n_z - 1):
            dz_half = (dz[j] + dz[j+1]) / 2.0
            D_avg = (D_eff[..., j] + D_eff[..., j+1]) / 2.0
            # Fickian diffusion: from high rho_v to low rho_v
            # positive J means flow from j to j+1
            grad = (self.rho_v[..., j] - self.rho_v[..., j+1]) / dz_half
            flux = D_avg * grad
            # Limit by the budget of the donor cell (j for J > 0, j+1 for J < 0)
            J_interface[..., j] = torch.maximum(torch.minimum(flux, face_budget[..., j]), -face_budget[..., j+1])

        # Face 0 to vacuum: P_v_vacuum = 0, so outflow to surface
        D_surf = D_eff[..., 0]
        flux_escape = D_surf * (self.rho_v[..., 0] / (dz[0] / 2.0))
        # Limit escape flux by the surface cell's face budget
        flux_escape = torch.clamp(flux_escape, min=0.0)
        flux_escape = torch.minimum(flux_escape, face_budget[..., 0])

        # Accumulate divergence: div_J per cell volume (kg/(m^3 * s))
        div_J = torch.zeros_like(self.rho_v)
        # Cell 0: loss to vacuum + loss to cell 1
        div_J[..., 0] = -(flux_escape + J_interface[..., 0]) / dz[0]
        # Interior cells: inflow from j-1, outflow to j+1
        for j in range(1, n_z - 1):
            div_J[..., j] = (J_interface[..., j-1] - J_interface[..., j]) / dz[j]
        # Bottom cell: inflow from n_z-2, zero flux at bottom
        div_J[..., n_z - 1] = J_interface[..., n_z - 2] / dz[n_z - 1]

        # Exact mass tracking:
        # Escaped mass per unit area (kg/m^2)
        dm_escape = flux_escape * dt
        self.M_escape += dm_escape

        # Update bulk vapor density: drho_v = (S_pc + div_J) * dt
        self.rho_v += (S_pc + div_J) * dt
        # Enthalpy bookkeeping: the sublimated ice leaves the solid phase with its sensible enthalpy
        # c_p,ice (T - T_ref) (deposited vapor brings it back); booked so that H closes to round-off
        dz_e = dz.view(1, 1, n_z)
        self.E_vapor_sensible_total += (S_pc * dt * CP_ICE * (self.T - self.T_ref) * dz_e).sum(dim=-1)
        # Update ice mass fraction: dm_ice = -S_pc * dt
        dw_i = -S_pc * dt / self.rho_b
        self.w_i += dw_i
        # The flux limiters keep rho_v and w_i >= 0 up to float64 round-off; the non-negativity clamps below
        # can only add round-off-level mass, which is accounted for explicitly (sublimation_clamped_mass).
        added = (torch.clamp(-self.rho_v, min=0.0) + self.rho_b * torch.clamp(-self.w_i, min=0.0)) * dz_exp
        self.sublimation_clamped_mass += added.sum(dim=-1)
        self.rho_v = torch.clamp(self.rho_v, min=0.0)
        self.w_i = torch.clamp(self.w_i, min=0.0)

        # Latent heat update: S_pc > 0 absorbs latent heat, S_pc < 0 releases it. Divided by the FULL
        # post-exchange heat capacity C = rho_b (c_p,reg + w_i c_p,ice) (the diffusion step's C), not rho_b c_p,reg
        # alone -- the pre-3A mismatch was the 0.45-0.49 % hot-column energy residual.
        q_latent_vol = S_pc * L_SUB  # W/m^3
        C_new = self.heat_capacity()
        self.T -= q_latent_vol * dt / C_new
        T_un = self.T
        self.T = torch.clamp(self.T, min=40.0)
        self.E_clamp_total += (C_new * (self.T - T_un) * dz_e).sum(dim=-1)

        # Energy tracking: latent heat absorbed across column (J/m^2)
        dz_exp = self.dz.unsqueeze(0).unsqueeze(0)
        self.E_latent_total += (q_latent_vol * dz_exp * dt).sum(dim=-1)

    def _get_diagnostics(self) -> Dict[str, torch.Tensor]:
        """Return diagnostic quantities for conservation checking."""
        self._compute_derived()
        return {
            "T_surface": self.T[..., 0],
            "T_profile": self.T,
            "w_i_surface": self.w_i[..., 0],
            "w_i_profile": self.w_i,
            "S_i_profile": self.S_i,
            "rho_v_surface": self.rho_v[..., 0],
            "M_ice": self._total_ice_mass(),
            "M_vapor": self._total_vapor_mass(),
            "M_escape": self.M_escape,
            "M_captured": self.M_captured,
            "E_in_total": self.E_in_total,
        }

    def compute_mass_balance_residual(self) -> torch.Tensor:
        """
        |M_ice_0 + M_vapor_0 - (M_ice + M_vapor + M_escape + M_captured)|
        Should be < 1e-7 kg.
        """
        M_ice = self._total_ice_mass()
        M_vapor = self._total_vapor_mass()
        residual = torch.abs(
            self.M_ice_initial + self.M_vapor_initial + self.M_adv_net
            - (M_ice + M_vapor + self.M_escape + self.M_captured)
        )
        return residual


class ThermalColumnSimple:
    """
    Simplified 1D FV solver for analytical verification (Gate 2 Test 1).
    Constant properties, no sublimation.
    Uses explicit forward Euler with Fourier number stability check.
    """

    def __init__(self, n_z: int = 16, total_depth: float = 0.5,
                 k: float = 1e-3, rho: float = 1500.0, cp: float = 400.0,
                 initial_T: float = 100.0, device: str = "cuda:0"):
        self.n_z = n_z
        self.k = k
        self.rho = rho
        self.cp = cp
        self.alpha = k / (rho * cp)  # thermal diffusivity
        self.device = device

        # Uniform grid
        self.dz = total_depth / n_z
        self.T = torch.full((n_z,), initial_T, device=device, dtype=torch.float64)

    def step(self, q_surface: float, dt: float):
        """Explicit FV step with surface flux q_surface (W/m^2)."""
        # Fourier number check
        Fo = self.alpha * dt / self.dz**2
        if Fo > 0.5:
            # Sub-cycle for stability
            n_sub = int(math.ceil(Fo / 0.4))
            sub_dt = dt / n_sub
            for _ in range(n_sub):
                self._explicit_step(q_surface, sub_dt)
        else:
            self._explicit_step(q_surface, dt)

    def _explicit_step(self, q_surface: float, dt: float):
        T = self.T
        n = self.n_z
        alpha_dt_dz2 = self.alpha * dt / self.dz**2  # Fourier number

        # Vectorized interior: T_new[1:-1] = T[1:-1] + Fo*(T[0:-2] - 2*T[1:-1] + T[2:])
        T_new = T.clone()
        T_new[1:-1] = T[1:-1] + alpha_dt_dz2 * (T[:-2] - 2.0 * T[1:-1] + T[2:])

        # Surface cell (j=0): flux from above = q_surface, flux from below = k*(T[1]-T[0])/dz
        T_new[0] = T[0] + dt / (self.rho * self.cp * self.dz) * q_surface + alpha_dt_dz2 * (T[1] - T[0])

        # Bottom cell (j=n-1): zero flux below
        T_new[n-1] = T[n-1] + alpha_dt_dz2 * (T[n-2] - T[n-1])

        self.T = T_new


# ---------------------------------------------------------------------------
#  LEGACY COMPATIBILITY (for mission_control.py)
# ---------------------------------------------------------------------------

def calculate_saturation_pressure(temperature: torch.Tensor) -> torch.Tensor:
    """Legacy wrapper."""
    return compute_saturation_pressure(temperature)

def calculate_hertz_knudsen_sublimation(temperature, ice_fraction,
                                        contact_area=0.15, sticking_coeff=1.0):
    """Legacy wrapper."""
    T_safe = torch.clamp(temperature, min=20.0, max=273.15)
    p_sat = compute_saturation_pressure(T_safe)
    flux = sticking_coeff * p_sat * torch.sqrt(M_H2O / (2.0 * math.pi * R_GAS * T_safe))
    mass_loss_rate = flux * contact_area * (ice_fraction / 0.10)
    return mass_loss_rate

def calculate_thermal_cohesion_coupling(temperature, ice_fraction,
                                        c_dry=1000.0, c_ice_initial=8000.0,
                                        initial_ice_fraction=0.10, T_ref=30.0):
    """Legacy wrapper (to be replaced by Gate 3 calibrated model)."""
    T_delta = torch.clamp(temperature - 40.0, min=0.0)
    ice_ratio = torch.clamp(ice_fraction / initial_ice_fraction, min=0.0, max=1.0)
    cohesion = c_dry + c_ice_initial * ice_ratio * torch.exp(-T_delta / T_ref)
    return cohesion
