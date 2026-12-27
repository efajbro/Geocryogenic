"""
GeoCryo-Dig Empirical Calibration Module (Gate 3)
==================================================
Replaces the heuristic exponential cohesion law with a calibrated
bivariate linear-saturation constitutive model anchored to
W. Liu et al., 2024, ASCE J. Aerosp. Eng.

Implements:
  1. Bivariate cryogenic strength surface c(T, w_i)
  2. Mohr-Coulomb cohesion conversion from UCS/BTS
  3. Terrestrial cutting-force benchmark validation
  4. Alternative constitutive model toggle (power-law vs bilinear)
"""

import torch
import math
import json
import os
from typing import Tuple, Optional, Dict

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    compute_wedge_bearing_capacity_factors,
    EARTH_G,
    LUNAR_G,
)


# ---------------------------------------------------------------------------
#  Constants from W. Liu et al. (2024) ASCE J. Aerosp. Eng.
# ---------------------------------------------------------------------------
# BTS data points (Brazilian Tensile Strength in MPa):
#   ice=3%, T=77.2K => 1.16 MPa
#   ice=6%, T=77.2K => 2.06 MPa
#   ice=9%, T=77.2K => 3.00 MPa
#   ice=6%, T=143.2K => 1.86 MPa
# Temperature range: 77.2K to 143.2K (66K span)
# Temperature effect: ~9.7% drop over 66K at 6% ice
# Ice effect: strong linear scaling

BTS_DATA = {
    # (ice_wt_pct, T_K): BTS_MPa
    (3.0, 77.2): 1.16,
    (6.0, 77.2): 2.06,
    (9.0, 77.2): 3.00,
    (6.0, 143.2): 1.86,
}


# ---------------------------------------------------------------------------
#  Bivariate Linear-Saturation Constitutive Model
# ---------------------------------------------------------------------------

class CryogenicStrengthModel:
    """
    Calibrated bivariate constitutive model for cryogenic regolith strength.

    sigma_BTS(T, w_i) = a0 + a1 * w_i + a2 * T + a3 * w_i * T

    Converted to Mohr-Coulomb cohesion via:
      c = sigma_UCS * (1 - sin(phi)) / (2 * cos(phi))

    For BTS -> UCS conversion, we use sigma_UCS ~ 8 * sigma_BTS
    (typical for cemented granular materials).
    """

    def __init__(
        self,
        phi_deg: float = 38.0,
        model_type: str = "bilinear",  # "bilinear" or "power_law"
        uncertainty_band: float = 0.15,  # +/- 15% fabric uncertainty
        device: str = "cuda:0",
    ):
        self.phi_deg = phi_deg
        self.phi_rad = phi_deg * math.pi / 180.0
        self.model_type = model_type
        self.uncertainty_band = uncertainty_band
        self.device = device

        # Calibrate from BTS data
        self._calibrate()

    def _calibrate(self):
        """Fit bivariate model to published BTS data:
        At T_ref = 77.2 K:
          w=0.03 -> 1.16 MPa
          w=0.06 -> 2.06 MPa
          w=0.09 -> 3.00 MPa
        Linear in w: BTS_ref(w) = b0 + b1 * w
          b1 = (3.00 - 1.16) / (0.09 - 0.03) = 30.6667 MPa
          b0 = 1.16 - b1 * 0.03 = 0.24 MPa
        Temperature scaling: at w=0.06, BTS drops from 2.06 to 1.86 over 66 K:
          rel_drop = (2.06 - 1.86) / (2.06 * (143.2 - 77.2)) = 0.001471 K^-1
          BTS(T, w) = (b0 + b1*w) * (1 - lambda_T * (T - 77.2))
        Expanded: BTS = a0 + a1*w + a2*T + a3*w*T
        """
        b0 = 0.24
        b1 = 30.6666667
        lambda_T = (2.06 - 1.86) / (2.06 * (143.2 - 77.2))  # ~0.001471 K^-1
        T_ref = 77.2

        factor = 1.0 + lambda_T * T_ref
        self.a0 = b0 * factor
        self.a1 = b1 * factor
        self.a2 = -b0 * lambda_T
        self.a3 = -b1 * lambda_T

        # Power-law alternative: BTS = c0 * w_i^c1 * exp(c2 * (T - 77.2))
        if self.model_type == "power_law":
            w_vals = [0.03, 0.06, 0.09]
            bts_vals = [1.16, 2.06, 3.00]
            log_w = [math.log(w) for w in w_vals]
            log_bts = [math.log(b) for b in bts_vals]
            n = len(log_w)
            sum_x = sum(log_w)
            sum_y = sum(log_bts)
            sum_xy = sum(x*y for x, y in zip(log_w, log_bts))
            sum_x2 = sum(x**2 for x in log_w)
            self.pw_c1 = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x**2)
            self.pw_logc0 = (sum_y - self.pw_c1 * sum_x) / n
            self.pw_c0 = math.exp(self.pw_logc0)
            self.pw_c2 = math.log(1.86 / 2.06) / (143.2 - 77.2)

    def compute_bts(self, T: torch.Tensor, w_i: torch.Tensor) -> torch.Tensor:
        """
        Compute Brazilian Tensile Strength (MPa) from temperature and ice content.

        Args:
            T: Temperature (K) [any shape]
            w_i: Ice weight fraction (0-1) [same shape]

        Returns:
            BTS in MPa [same shape]
        """
        if self.model_type == "bilinear":
            bts = self.a0 + self.a1 * w_i + self.a2 * T + self.a3 * w_i * T
        elif self.model_type == "power_law":
            w_safe = torch.clamp(w_i, min=1e-6)
            bts = self.pw_c0 * torch.pow(w_safe, self.pw_c1) * torch.exp(
                torch.tensor(self.pw_c2, device=T.device) * (T - 77.2)
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return torch.clamp(bts, min=0.0)

    def compute_cohesion(self, T: torch.Tensor, w_i: torch.Tensor,
                         extrapolation_flag: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Mohr-Coulomb cohesion (Pa) from BTS.

        c = sigma_UCS * (1 - sin(phi)) / (2 * cos(phi))
        sigma_UCS ~ 8 * sigma_BTS (cemented granular estimate)

        Returns:
            cohesion: (Pa) [same shape as T]
            uncertainty: +/- band (Pa)
        """
        bts = self.compute_bts(T, w_i)  # MPa

        # BTS to UCS conversion
        sigma_ucs = 8.0 * bts  # MPa (conservative estimate)

        # Mohr-Coulomb cohesion
        sin_phi = math.sin(self.phi_rad)
        cos_phi = math.cos(self.phi_rad)
        c_mpa = sigma_ucs * (1.0 - sin_phi) / (2.0 * cos_phi)

        # Convert to Pa
        cohesion_pa = c_mpa * 1e6

        # Uncertainty band
        uncertainty = cohesion_pa * self.uncertainty_band

        # Extrapolation warning below 77K
        if extrapolation_flag:
            below_77 = T < 77.0
            # Flag but don't clip — user should be aware
            if below_77.any():
                pass  # Warning logged externally

        return cohesion_pa, uncertainty

    def verify_temperature_sensitivity(self) -> Dict[str, float]:
        """
        Verify that heating from 77K to 130K without removing ice
        reduces cohesion by less than 12%.
        """
        T_cold = torch.tensor(77.2, device=self.device)
        T_warm = torch.tensor(130.0, device=self.device)
        w_i = torch.tensor(0.06, device=self.device)

        c_cold, _ = self.compute_cohesion(T_cold, w_i)
        c_warm, _ = self.compute_cohesion(T_warm, w_i)

        pct_drop = (1.0 - c_warm / c_cold).item() * 100.0

        return {
            "c_at_77K_Pa": c_cold.item(),
            "c_at_130K_Pa": c_warm.item(),
            "pct_reduction": pct_drop,
            "passes_12pct_threshold": pct_drop < 12.0,
        }


# ---------------------------------------------------------------------------
#  Terrestrial Cutting-Force Benchmark (Green et al. 2013 JSC-1A data)
# ---------------------------------------------------------------------------

# Measured mean / max horizontal excavation forces at 30/50/70 mm depth.
MEASURED_FORCE_PROVENANCE = (
    "Digitized steady-state mean horizontal excavation forces of the static (non-percussive) "
    "JSC-1A tests of Green et al. (2013), J. Aerosp. Eng. 26(1), as plotted in Long-Fox et al. "
    "(2024), Acta Astronautica 225, Figs. 2-4 (30, 50, 70 mm). Provenance as stated by the author; "
    "the values are digitized from figures, not tabulated in either paper."
)

# Long-Fox et al. (2024) Table 1: medium relative-density JSC-1A forward-model inputs.
LONGFOX_TABLE1 = {
    0.030: {"cohesion_Pa": 819.46, "phi_deg": 44.42, "rho_kg_m3": 1775.0},
    0.050: {"cohesion_Pa": 755.03, "phi_deg": 43.67, "rho_kg_m3": 1756.0},
    0.070: {"cohesion_Pa": 713.88, "phi_deg": 43.16, "rho_kg_m3": 1743.0},
}
LONGFOX_RAKE_DEG = 70.0
LONGFOX_DELTA_OVER_PHI = 0.67
# Prescribed failure-plane angles of the Long-Fox Table 1 forward model (30/50/70 mm).
LONGFOX_FIXED_BETA_DEG = {0.030: 33.0, 0.050: 35.0, 0.070: 37.0}
# Blade width: Surveyor III SMSS scoop, 2.0 in = 0.0508 m (Green et al. 2013; value as
# stated by the author). Force per unit width (N/m) is also reported.
ASSUMED_BLADE_WIDTH_M = 0.0508
WIDTH_STATUS = "Surveyor III SMSS scoop width 2.0 in (Green et al. 2013, as stated by the author)"
N_BETA_FINE = 2001          # 0.04 deg resolution on [5, 85] deg for calibration work


def _force(alpha, delta, phi, c, rho, d, width, device):
    P, _, _, beta = compute_cutting_force_vectorized(
        alpha, delta, phi,
        torch.as_tensor(c, device=device, dtype=torch.float32).reshape(-1),
        torch.as_tensor(rho, device=device, dtype=torch.float32).reshape(-1),
        torch.full((1,), d, device=device, dtype=torch.float32).expand(
            torch.as_tensor(c).reshape(-1).shape[0]).clone(),
        blade_width=width, gravity=EARTH_G, n_beta=N_BETA_FINE, device=device,
    )
    return P, beta


def force_metrics(depths, preds, actuals, label: str) -> Dict:
    """Per-depth errors plus RMSE / bias / R^2 over the listed depths (descriptive)."""
    n = len(actuals)
    mean_a = sum(actuals) / n
    ss_res = sum((a - p) ** 2 for a, p in zip(actuals, preds))
    ss_tot = sum((a - mean_a) ** 2 for a in actuals)
    return {
        "label": label,
        "depths_m": list(depths),
        "predicted_N": [float(p) for p in preds],
        "measured_mean_N": list(actuals),
        "relative_error_pct": [100.0 * (p - a) / a for a, p in zip(actuals, preds)],
        "RMSE_N": math.sqrt(ss_res / n),
        "bias_N": sum(p - a for a, p in zip(actuals, preds)) / n,
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


class TerrestrialBenchmark:
    """
    Two-point calibration of the planar-wedge surrogate on the 30 and 70 mm
    Green et al. (2013) mean forces, with the 50 mm case held out.

    Geometry follows the Long-Fox et al. (2024) forward model of the same tests:
    rake 70 deg, delta = 0.67 phi, per-depth densities from their Table 1,
    blade width ASSUMED_BLADE_WIDTH_M. Free parameters: (c, phi), fitted by
    exhaustive grid search minimising the sum of squared relative errors at
    30 and 70 mm. beta* is minimised on a 2001-point grid for every evaluation.
    """

    BENCHMARK_DATA = {
        0.030: {"mean": 31.59, "max": 66.50},
        0.050: {"mean": 67.67, "max": 105.21},
        0.070: {"mean": 192.69, "max": 384.56},
    }
    FIT_DEPTHS = (0.030, 0.070)
    HOLDOUT_DEPTHS = (0.050,)

    def __init__(self, device: str = "cuda:0", blade_width: float = ASSUMED_BLADE_WIDTH_M):
        self.device = device
        self.blade_width = blade_width
        self.calibrated_params = {}

    def _pred(self, c, phi, d):
        rho = LONGFOX_TABLE1[d]["rho_kg_m3"]
        c = torch.as_tensor(c, dtype=torch.float32).reshape(-1)
        P, beta = _force(LONGFOX_RAKE_DEG, LONGFOX_DELTA_OVER_PHI * phi, phi, c,
                         torch.full_like(c, rho), d, self.blade_width, self.device)
        return P, beta

    def calibrate(self) -> Dict[str, float]:
        c_grid = torch.linspace(0.0, 30000.0, 601)          # 50 Pa steps
        phi_grid = [20.0 + 0.25 * i for i in range(141)]     # 20-55 deg, 0.25 deg steps
        best = (float("inf"), None, None)
        for phi in phi_grid:
            err = torch.zeros(len(c_grid), device=self.device)
            for d in self.FIT_DEPTHS:
                P, _ = self._pred(c_grid, phi, d)
                F = self.BENCHMARK_DATA[d]["mean"]
                err += ((P - F) / F) ** 2
            i = int(torch.argmin(err))
            if float(err[i]) < best[0]:
                best = (float(err[i]), float(c_grid[i]), phi)
        _, c_best, phi_best = best
        on_boundary = (c_best in (0.0, 30000.0)) or (phi_best in (phi_grid[0], phi_grid[-1]))
        self.calibrated_params = {
            "free_parameters": ["cohesion_Pa", "phi_deg"],
            "cohesion_Pa": c_best,
            "phi_deg": phi_best,
            "alpha_deg": LONGFOX_RAKE_DEG,
            "delta_deg": LONGFOX_DELTA_OVER_PHI * phi_best,
            "bulk_density_kg_m3": {str(d): LONGFOX_TABLE1[d]["rho_kg_m3"] for d in LONGFOX_TABLE1},
            "blade_width_m": self.blade_width,
            "blade_width_status": WIDTH_STATUS,
            "objective": "sum of squared relative errors at 30 and 70 mm",
            "objective_value": best[0],
            "search_box": {"cohesion_Pa": [0.0, 30000.0], "phi_deg": [20.0, 55.0]},
            "solution_on_search_boundary": bool(on_boundary),
            "n_beta": N_BETA_FINE,
        }
        return self.calibrated_params

    def predict_holdout(self) -> Dict:
        p = self.calibrated_params
        depths = sorted(self.BENCHMARK_DATA)
        preds, betas = [], []
        for d in depths:
            P, b = self._pred([p["cohesion_Pa"]], p["phi_deg"], d)
            preds.append(float(P[0]))
            betas.append(float(b[0]) * 180.0 / math.pi)
        meas = [self.BENCHMARK_DATA[d]["mean"] for d in depths]
        fit_idx = [depths.index(d) for d in self.FIT_DEPTHS]
        ho_idx = [depths.index(d) for d in self.HOLDOUT_DEPTHS]
        return {
            "beta_star_deg": betas,
            "fit_set": force_metrics([depths[i] for i in fit_idx], [preds[i] for i in fit_idx],
                                     [meas[i] for i in fit_idx], "in-sample (calibration points)"),
            "holdout": {
                "label": "held-out (not used in calibration)",
                "depths_m": [depths[i] for i in ho_idx],
                "predicted_N": [preds[i] for i in ho_idx],
                "measured_mean_N": [meas[i] for i in ho_idx],
                "relative_error_pct": [100.0 * (preds[i] - meas[i]) / meas[i] for i in ho_idx],
            },
            "all_depths_descriptive": force_metrics(
                depths, preds, meas,
                "descriptive over 2 calibration points + 1 held-out point; NOT a held-out score"),
        }


def evaluate_legacy_draft_configuration(device: str) -> Dict:
    """Forward evaluation of the configuration reported in the first draft
    (alpha=60, delta=15, phi=38, c=5000 Pa, rho=2000, width 0.15 m), kept for traceability.
    That configuration came from a coarse grid whose optimum sat on the grid corner."""
    depths = [0.030, 0.050, 0.070]
    preds = []
    for d in depths:
        P, _ = _force(60.0, 15.0, 38.0, [5000.0], [2000.0], d, 0.15, device)
        preds.append(float(P[0]))
    meas = [TerrestrialBenchmark.BENCHMARK_DATA[d]["mean"] for d in depths]
    out = force_metrics(depths, preds, meas,
                        "legacy draft configuration; 30/70 mm were calibration points; NOT a held-out score")
    out["parameters"] = {"alpha_deg": 60.0, "delta_deg": 15.0, "phi_deg": 38.0, "cohesion_Pa": 5000.0,
                         "bulk_density_kg_m3": 2000.0, "blade_width_m": 0.15,
                         "note": "c=5000 Pa and rho=2000 kg/m^3 were the upper edges of the legacy search grid"}
    return out


def run_longfox_crosscheck(device: str = "cuda:0", blade_width: float = ASSUMED_BLADE_WIDTH_M) -> Dict:
    """Forward (no fitting) prediction with the Long-Fox et al. (2024) Table 1 inputs."""
    depths = sorted(LONGFOX_TABLE1)
    per_width, preds, betas, w_match = [], [], [], []
    meas = [TerrestrialBenchmark.BENCHMARK_DATA[d]["mean"] for d in depths]
    for d, F in zip(depths, meas):
        row = LONGFOX_TABLE1[d]
        P1, b = _force(LONGFOX_RAKE_DEG, LONGFOX_DELTA_OVER_PHI * row["phi_deg"], row["phi_deg"],
                       [row["cohesion_Pa"]], [row["rho_kg_m3"]], d, 1.0, device)
        per_width.append(float(P1[0]))
        preds.append(blade_width * float(P1[0]))
        betas.append(float(b[0]) * 180.0 / math.pi)
        w_match.append(F / float(P1[0]))
    out = force_metrics(depths, preds, meas,
                        "forward prediction, no parameters fitted to the force data (out-of-sample for our solver)")
    out.update({
        "source": "Long-Fox et al. (2024), Acta Astronautica 225:16-26, Table 1 (medium relative density JSC-1A)",
        "inputs": {str(d): dict(LONGFOX_TABLE1[d], delta_deg=LONGFOX_DELTA_OVER_PHI * LONGFOX_TABLE1[d]["phi_deg"])
                   for d in depths},
        "rake_deg": LONGFOX_RAKE_DEG,
        "delta_over_phi": LONGFOX_DELTA_OVER_PHI,
        "gravity_m_s2": EARTH_G,
        "surcharge_Pa": 0.0,
        "adhesion_Pa": 0.0,
        "blade_width_m": blade_width,
        "blade_width_status": WIDTH_STATUS,
        "force_per_unit_width_N_m": per_width,
        "beta_star_deg": betas,
        "blade_width_required_to_match_m": w_match,
        "n_beta": N_BETA_FINE,
        "measured_force_provenance": MEASURED_FORCE_PROVENANCE,
    })

    # ---- Fixed-beta evaluation with the prescribed Table 1 failure-plane angles ----
    fb_pred, fb_D, fb_sens = [], [], []
    for d in depths:
        row = LONGFOX_TABLE1[d]
        beta = LONGFOX_FIXED_BETA_DEG[d]
        fb_pred.append(blade_width * fixed_beta_force_per_width(row, d, beta))
        A = math.radians(LONGFOX_RAKE_DEG + LONGFOX_DELTA_OVER_PHI * row["phi_deg"])
        fb_D.append(math.cos(A) + math.sin(A) / math.tan(math.radians(beta + row["phi_deg"])))
        pair = []
        for db in (-1.0, 1.0):
            Ab = math.cos(A) + math.sin(A) / math.tan(math.radians(beta + db + row["phi_deg"]))
            pair.append(None if Ab <= 0 else blade_width * fixed_beta_force_per_width(row, d, beta + db))
        fb_sens.append(pair)                                       # [F(beta-1), F(beta+1)], None = pole crossed
    fixed = force_metrics(depths, fb_pred, meas, "fixed beta = Long-Fox Table 1 angles (no fitting)")
    fixed.update({
        "beta_deg": [LONGFOX_FIXED_BETA_DEG[d] for d in depths],
        "denominator_D": fb_D,
        "force_at_beta_minus1_plus1_N": fb_sens,
        "sensitivity_note": "None = D <= 0 at that angle (FEE pole crossed; no physical solution)",
    })
    out["fixed_beta"] = fixed
    out["beta_star_minimized"] = {k: out[k] for k in ("label", "predicted_N", "relative_error_pct",
                                                       "RMSE_N", "bias_N", "R2", "beta_star_deg")}
    out["nc_identity_max_rel_diff"] = nc_identity_check()
    # Rake-convention check: the same fixed-beta evaluation with the complementary angle (20 deg),
    # i.e. the rake measured from the vertical instead of the horizontal.
    alt = []
    for d in depths:
        row = LONGFOX_TABLE1[d]
        alt.append(blade_width * fixed_beta_force_per_width(row, d, LONGFOX_FIXED_BETA_DEG[d], rake_deg=20.0))
    out["fixed_beta_rake20_convention_check"] = force_metrics(
        depths, alt, meas, "fixed beta, rake 20 deg (complementary convention), no fitting")
    out["explanation"] = (
        "Both runs use the same FEE (N_c = (1 + cot b cot(b+phi))/D, algebraically identical to "
        "cos(phi)/(sin b sin(b+phi) D), verified numerically). beta* is the failure plane that "
        "minimizes P (passive failure); it lies near 17-18 deg here. The prescribed Table 1 angles "
        "33/35/37 deg lie close to the pole of the FEE, where D = cos(rho+delta) + sin(rho+delta) "
        "cot(beta+phi) -> 0 because rho+delta is about 99 deg; there the force is far above the "
        "minimum and changes by tens of percent per degree of beta. Neither variant reproduces the "
        "measured means with these inputs: beta* under-predicts, fixed beta over-predicts."
    )
    return out


def fixed_beta_force_per_width(row: Dict, d: float, beta_deg: float, rake_deg: float = LONGFOX_RAKE_DEG) -> float:
    """FEE force per unit width (N/m) at a prescribed failure-plane angle (float64, no surcharge)."""
    f64 = lambda x: torch.tensor(math.radians(x), dtype=torch.float64)
    Ng, _, Nc = compute_wedge_bearing_capacity_factors(
        f64(rake_deg), f64(LONGFOX_DELTA_OVER_PHI * row["phi_deg"]), f64(row["phi_deg"]), f64(beta_deg))
    return float(row["cohesion_Pa"] * d * Nc + row["rho_kg_m3"] * EARTH_G * d ** 2 * Ng)


def nc_identity_check() -> float:
    """Max relative difference between cos(phi)/(sin b sin(b+phi)) and 1 + cot b cot(b+phi)."""
    mx = 0.0
    for b in range(6, 85, 2):
        for p in range(0, 50, 2):
            B, P = math.radians(b), math.radians(p)
            if B + P >= math.pi:
                continue
            a = math.cos(P) / (math.sin(B) * math.sin(B + P))
            c = 1.0 + 1.0 / (math.tan(B) * math.tan(B + P))
            mx = max(mx, abs(a - c) / abs(c))
    return mx


def bts_fit_report(device: str) -> Dict:
    """Liu et al. (2024) BTS data, fitted values and curves (for Fig. 2 left)."""
    bi = CryogenicStrengthModel(model_type="bilinear", device=device)
    pw = CryogenicStrengthModel(model_type="power_law", device=device)
    pts = []
    for (w_pct, T_K), bts in BTS_DATA.items():
        T = torch.tensor(T_K, device=device)
        w = torch.tensor(w_pct / 100.0, device=device)
        c_bi, _ = bi.compute_cohesion(T, w)
        pts.append({"ice_wt_pct": w_pct, "T_K": T_K, "BTS_measured_MPa": bts,
                    "BTS_bilinear_MPa": float(bi.compute_bts(T, w)),
                    "BTS_powerlaw_MPa": float(pw.compute_bts(T, w)),
                    "cohesion_bilinear_Pa": float(c_bi)})
    w_grid = [0.01 + 0.0025 * i for i in range(69)]          # 1-18 %
    curves = {}
    for T_K in (77.2, 130.0, 143.2):
        T = torch.full((len(w_grid),), T_K, device=device)
        w = torch.tensor(w_grid, device=device)
        curves[str(T_K)] = {
            "BTS_bilinear_MPa": bi.compute_bts(T, w).tolist(),
            "BTS_powerlaw_MPa": pw.compute_bts(T, w).tolist(),
            "cohesion_bilinear_Pa": bi.compute_cohesion(T, w)[0].tolist(),
        }
    T6 = torch.tensor(130.0, device=device)
    w6 = torch.tensor(0.06, device=device)
    return {
        "source": "W. Liu et al. (2024), ASCE J. Aerosp. Eng.; BTS points as encoded in BTS_DATA",
        "data_points": pts,
        "w_grid": w_grid,
        "curves": curves,
        "ucs_over_bts": 8.0,
        "phi_deg_for_cohesion": bi.phi_deg,
        "cohesion_130K_6pct_bilinear_Pa": float(bi.compute_cohesion(T6, w6)[0]),
        "cohesion_130K_6pct_powerlaw_Pa": float(pw.compute_cohesion(T6, w6)[0]),
    }


def run_gate3_validation(device: str = "cuda:0") -> Dict:
    """Run complete Gate 3 validation and generate calibration report."""
    results = {}

    model = CryogenicStrengthModel(device=device)
    temp_check = model.verify_temperature_sensitivity()
    results["temperature_sensitivity"] = temp_check
    results["cohesion_drop_pct"] = temp_check["pct_reduction"]
    results["passes_12pct_check"] = temp_check["passes_12pct_threshold"]
    results["bilinear_coeffs"] = {"a0": model.a0, "a1": model.a1, "a2": model.a2, "a3": model.a3}
    results["bts_fit"] = bts_fit_report(device)

    bench = TerrestrialBenchmark(device=device)
    results["calibration"] = bench.calibrate()
    results["holdout_prediction"] = bench.predict_holdout()
    results["legacy_draft_configuration"] = evaluate_legacy_draft_configuration(device)
    results["measured_force_provenance"] = MEASURED_FORCE_PROVENANCE
    results["measured_forces_N"] = {str(d): v for d, v in TerrestrialBenchmark.BENCHMARK_DATA.items()}
    # calibration summary (hold-out prediction, fit set, beta*), collected in one place
    hp = results["holdout_prediction"]
    betas = [float(b) for b in hp["beta_star_deg"]]
    depths = sorted(TerrestrialBenchmark.BENCHMARK_DATA)
    ratios = {f"{int(round(1000 * d))}mm": TerrestrialBenchmark.BENCHMARK_DATA[d]["max"]
              / TerrestrialBenchmark.BENCHMARK_DATA[d]["mean"] for d in depths}
    results["manuscript_summary"] = {
        "beta_star_deg": {f"{int(round(1000 * d))}mm": b for d, b in zip(depths, betas)},
        "beta_star_deg_mean": sum(betas) / len(betas),
        "fit_set": {"depths_m": hp["fit_set"]["depths_m"], "R2": hp["fit_set"]["R2"],
                    "RMSE_N": hp["fit_set"]["RMSE_N"], "bias_N": hp["fit_set"]["bias_N"],
                    "relative_error_pct": hp["fit_set"]["relative_error_pct"]},
        "holdout_50mm": {"predicted_N": hp["holdout"]["predicted_N"][0], "measured_mean_N": hp["holdout"]["measured_mean_N"][0],
                         "relative_error_pct": hp["holdout"]["relative_error_pct"][0]},
        "measured_max_over_mean_force_ratio": ratios,
        "measured_max_over_mean_force_ratio_range": [min(ratios.values()), max(ratios.values())],
        "calibrated_parameters": {k: results["calibration"][k] for k in ("cohesion_Pa", "phi_deg", "alpha_deg", "delta_deg")},
        "solution_on_search_boundary": results["calibration"]["solution_on_search_boundary"],
        "note": "beta* = critical failure-plane angle of the calibrated planar wedge at 30/50/70 mm; fit_set = the two "
                "calibration depths (in-sample); measured max/mean = peak over steady mean digitized force",
    }
    return results


if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks/results")
    os.makedirs(out_dir, exist_ok=True)
    results = run_gate3_validation(device)
    with open(os.path.join(out_dir, "calibration_report.json"), "w") as f:
        json.dump(results, f, indent=2)
    lf = run_longfox_crosscheck(device)
    with open(os.path.join(out_dir, "longfox_crosscheck.json"), "w") as f:
        json.dump(lf, f, indent=2)
    print(json.dumps({"calibration": results["calibration"], "holdout": results["holdout_prediction"],
                      "longfox": {k: lf[k] for k in ("predicted_N", "measured_mean_N", "relative_error_pct",
                                                     "RMSE_N", "R2", "force_per_unit_width_N_m")}}, indent=2))
