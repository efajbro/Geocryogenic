"""
Thermal / vapor conservation audit and constants export.

Writes
  benchmarks/results/thermal_conservation_audit.json
      hot-column mass residual (kg per m^2 of column and kg per drum footprint) and energy residual (%),
      for (a) the Gate 2 hot run (T0 = 200 K, w_i = 10 %, q = 4 kW/m^2, 600 x 0.05 s, pore-gas term active)
      and (b) a Regime-2-like hot run at the uncontrolled-PID heat flux that drives the column to the melting
      point (phase-change guard); plus (c) a Regime 1 cold column (T0 = 77.2 K) that must vent exactly zero
      (Murphy-Koop validity floor 110 K).
      The cold Regime 1 audit is run at the OPERATIONAL cut-face flux (1.3e4 W/m^2, the
      friction heat flux of a drum at ~150 N m x ~7 rad/s / 0.08 m^2) (c1) over the operational residence time of a
      soil element under the footprint, L_foot / v_x = 0.2286 / 0.30 = 0.76 s, (c2) with the advective cut-face column
      of the benchmark (refresh rate v_x / L_foot) over a 5 s episode and (c3) as a stationary column for 5 s (worst
      case, no advection); and (d) a Regime-2-like advective hot column. The energy residual is the open-system
      enthalpy balance of ThermalColumn.compute_energy_residual (boundary heat, latent heat, sensible enthalpy of the
      escaping vapor, advected enthalpy, clamp corrections); its pre-3A 0.49 % value came from a latent-heat update
      that divided by rho_b cp_reg instead of the full C = rho_b (cp_reg + w_i cp_ice) and from the unbooked sensible
      enthalpy of the sublimated ice.
  benchmarks/results/thermal_constants.json
      every thermal / sublimation constant of the column, for verbatim tabulation.

    python3 scripts/thermal_conservation_audit.py
"""
import datetime
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))

from geocryo_robot.thermo import cryo_thermodynamics as ct  # noqa: E402
from geocryo_robot.env.excavation_interface import CONTACT_AREA, ETA_CUT, ETA_SLIDE, L_FOOT  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")
DEVICE = "cpu"


REQ_ENERGY_RESIDUAL_PCT = 0.05
REQ_MASS_RESIDUAL_KG = 1e-13          # kg per drum footprint (hot columns)
Q_OPERATIONAL = 1.3e4                 # W/m^2, operational cut-face flux
V_TRAVEL = 0.30                       # m/s


def energy_residual_pct(col, T_init=None):
    """Open-system enthalpy residual in % of the cumulative boundary heat (ThermalColumn.compute_energy_residual)."""
    _, pct = col.compute_energy_residual()
    return pct.max().item()


def energy_residual_abs(col):
    a, _ = col.compute_energy_residual()
    return a.max().item()


def run_column(T0, w0, q, dt, n_steps, n_envs=2, advect_rate=None):
    col = ct.ThermalColumn(num_envs=n_envs, num_drums=2, n_z=16, initial_T=T0, initial_ice_wt=w0, device=DEVICE)
    T_init = col.T.clone()
    qt = torch.full((n_envs, 2), q, dtype=torch.float64)
    P_max, T_max = 0.0, 0.0
    t_melt = None
    kw = {}
    if advect_rate is not None:
        kw = dict(advect_rate=torch.full((n_envs,), advect_rate, dtype=torch.float64),
                  T_in=torch.full((n_envs,), T0, dtype=torch.float64), w_in=torch.full((n_envs,), w0, dtype=torch.float64))
    for k in range(n_steps):
        col.step(qt, dt, enable_sublimation=True, **kw)
        P_max = max(P_max, col.pore_pressure().max().item())
        T_max = max(T_max, col.T.max().item())
        if t_melt is None and bool(col.melt_exceeded.any()):
            t_melt = (k + 1) * dt
    res_area = col.compute_mass_balance_residual()                 # kg per m^2 of column
    return {
        "T0_K": T0, "w_i0": w0, "q_surface_W_m2": q, "dt_s": dt, "n_steps": n_steps,
        "mass_residual_kg_per_m2": res_area.max().item(),
        "mass_residual_kg_per_footprint": res_area.max().item() * CONTACT_AREA,
        "clamp_added_mass_kg_per_m2": col.sublimation_clamped_mass.max().item(),
        "energy_residual_pct": energy_residual_pct(col, T_init),
        "energy_residual_abs_J_per_m2": energy_residual_abs(col),
        "energy_in_J_per_m2": col.E_in_total.max().item(),
        "advect_rate_per_s": advect_rate, "duration_s": n_steps * dt,
        "advected_mass_in_kg_per_m2": col.M_adv_in.max().item() if advect_rate is not None else 0.0,
        "mass_residual_relative_to_throughput": res_area.max().item() / (col.M_ice_initial.max().item()
                                                                         + col.M_adv_in.max().item()),
        "T_surface_final_K": col.T[..., 0].max().item(),
        "escaped_vapor_kg_per_m2": col.M_escape.max().item(),
        "escaped_vapor_kg_per_footprint": col.M_escape.max().item() * CONTACT_AREA,
        "initial_ice_kg_per_m2": col.M_ice_initial.max().item(),
        "P_v_max_Pa": P_max, "T_max_K": T_max,
        "melt_exceeded": bool(col.melt_exceeded.any()), "time_to_melt_s": t_melt,
        "overburden_exceeded": bool(col.overburden_exceeded.any()),
        "below_continuum_validity": bool(col.below_continuum_validity.any()),
    }


def regime2_min_vapor_difference_kg():
    """Smallest non-zero difference of the per-episode mean escaped vapor between Regime-2 controllers (kg),
    from the existing benchmark JSON (reference scale for the residual requirement)."""
    p = os.path.join(RES, "regime2_thermal_stress.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    vals = sorted(c["escaped_water_mean_mg"] * 1e-6 for c in d["controllers"] + d["ablations"]["controllers"])
    diffs = [b - a for a, b in zip(vals, vals[1:]) if b - a > 0]
    return min(diffs) if diffs else None


def constants():
    return {
        "alpha_s": ct.STICKING_COEFF_DEFAULT,
        "alpha_s_note": "Hertz-Knudsen sticking (sublimation/deposition) coefficient used by ThermalColumn.step",
        "r_p_m": ct.PORE_RADIUS_DEFAULT, "d_p_m": 2.0 * ct.PORE_RADIUS_DEFAULT,
        "L_s_J_per_kg": ct.L_SUB,
        "D_K_formula_or_ref": "D_K = (2 r_p / 3) sqrt(8 R T / (pi M_H2O)) (Knudsen diffusion in a cylindrical pore); "
                              "D_eff = (epsilon_g / tau) D_K, tortuosity tau = 3",
        "tortuosity": ct.TORTUOSITY,
        "P0_Pa": ct.METZGER_P0,
        "P0_note": "Metzger et al. (2020) Eq. 36 pressure floor of the pore-gas conduction term",
        "metzger_coefficients": ct.METZGER_K,
        "murphy_koop_T_min_K": ct.MURPHY_KOOP_T_MIN,
        "murphy_koop_formula": "ln P_sat = 9.550426 - 5723.265/T + 3.53068 ln T - 0.00728332 T (Murphy & Koop 2005)",
        "T_melt_K": ct.T_MELT, "P_triple_Pa": ct.P_TRIPLE,
        "M_H2O_kg_per_mol": ct.M_H2O, "R_J_per_mol_K": ct.R_GAS,
        "rho_ice_kg_m3": ct.RHO_ICE, "cp_ice_J_kgK": ct.CP_ICE, "cp_regolith_J_kgK": ct.CP_REGOLITH,
        "rho_surface_kg_m3": ct.RHO_SURFACE, "rho_deep_kg_m3": ct.RHO_DEEP, "density_scale_H_m": 0.06,
        "k_surface_W_mK": ct.K_SURFACE, "k_deep_W_mK": ct.K_DEEP, "k_rad_coeff_W_mK4": ct.K_RAD_COEFF,
        "ice_bridge_conductivity_factor": 2.0, "porosity": ct.POROSITY_0,
        "column": {"n_z": 16, "total_depth_m": 0.5, "stretch_factor": 1.3, "n_subcycles": 4,
                   "solver": "backward-Euler diffusion (Thomas) + conservative Hertz-Knudsen / Knudsen FV vapor step"},
        "contact_area_m2": CONTACT_AREA, "lunar_g_overburden_m_s2": ct.LUNAR_G_THERMO,
        "eta_cut": ETA_CUT, "eta_slide": ETA_SLIDE,
        "frictional_heating_formula": "q_j = eta max(tau_j omega_j - F_x,j v_x, 0) / A_contact "
                                      "(A_contact = 0.08 m^2; F_x,j = soil force on drum j, + forward); eta = eta_cut = "
                                      "eta_slide",
        "excavation_credit_omega_min_rad_s": 0.5,
        "advective_column": {"L_foot_m": L_FOOT, "refresh_rate": "v_x / L_foot",
                             "inflow": "ambient (T0, w_i0), vapor-free; open-system mass and enthalpy booked"},
    }


def main():
    t0 = time.time()
    hot_gate2 = run_column(200.0, 0.10, 4000.0, 0.05, 600)
    # uncontrolled-PID-scale flux (Regime 2 PID mean P_elec ~ 1.8 kW, friction heat ~ 0.85 tau omega / 0.08 m^2)
    hot_melt = run_column(205.0, 0.10, 12000.0, 0.05, 600)
    cold_r1 = run_column(77.2, 0.10, 200.0, 1.0 / 60.0, 300)
    t_res = L_FOOT / V_TRAVEL
    n_res = int(round(t_res * 60.0))
    cold_op_res = run_column(77.2, 0.10, Q_OPERATIONAL, 1.0 / 60.0, n_res)
    cold_op_adv = run_column(77.2, 0.10, Q_OPERATIONAL, 1.0 / 60.0, 300, advect_rate=V_TRAVEL / L_FOOT)
    cold_op_stat = run_column(77.2, 0.10, Q_OPERATIONAL, 1.0 / 60.0, 300)
    hot_adv = run_column(205.0, 0.10, Q_OPERATIONAL, 0.05, 600, advect_rate=0.10 / L_FOOT)
    dmin = regime2_min_vapor_difference_kg()
    audit = {
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "generated_unix": time.time(),
        "option_b_phase": "3A",
        "residual_definition": "|M_ice0 + M_vap0 - (M_ice + M_vap + M_escape)| from float64 column totals; kg per m^2 of "
                               "column, and x contact area 0.08 m^2 = kg per drum footprint",
        "hot_column_gate2": hot_gate2,
        "hot_column_melt_guard": hot_melt,
        "cold_column_regime1": cold_r1,
        "cold_column_regime1_operational_residence": cold_op_res,
        "cold_column_regime1_operational_advective": cold_op_adv,
        "cold_column_regime1_operational_stationary_5s": cold_op_stat,
        "hot_column_regime2_advective": hot_adv,
        "operational": {"q_operational_W_m2": Q_OPERATIONAL, "v_travel_m_s": V_TRAVEL, "L_foot_m": L_FOOT,
                        "residence_time_s": t_res, "advect_rate_per_s": V_TRAVEL / L_FOOT,
                        "note": "a soil element stays under the 0.2286 m long footprint for L_foot / v_x; the "
                                "benchmark column is refreshed with ambient regolith at v_x / L_foot"},
        "regime2_min_controller_vapor_difference_kg": dmin,
        "requirement_mass_residual_kg": REQ_MASS_RESIDUAL_KG,
        "requirement_mass_residual_definition": "kg per drum footprint (0.08 m^2), hot non-advective columns; the "
                                                "advective column exchanges ~1e3 kg/m^2 with the ambient over 30 s and "
                                                "is held to the float64 round-off level instead (relative residual "
                                                "<= 1e-13 of the ice throughput)",
        "requirement_energy_residual_pct": REQ_ENERGY_RESIDUAL_PCT,
        "requirement_check": {
            "hot_mass_residual_kg_per_footprint_max": max(hot_gate2["mass_residual_kg_per_footprint"],
                                                          hot_melt["mass_residual_kg_per_footprint"]),
            "advective_mass_residual_relative": hot_adv["mass_residual_relative_to_throughput"],
            "energy_residual_pct_max": max(r["energy_residual_pct"] for r in (hot_gate2, hot_melt, cold_op_res,
                                                                               cold_op_adv, cold_op_stat, hot_adv)),
            "cold_operational_escape_kg_per_m2": max(cold_op_res["escaped_vapor_kg_per_m2"],
                                                     cold_op_adv["escaped_vapor_kg_per_m2"]),
        },
        "runtime_s": time.time() - t0,
    }
    with open(os.path.join(RES, "thermal_conservation_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    with open(os.path.join(RES, "thermal_constants.json"), "w") as f:
        json.dump({"generated_utc": audit["generated_utc"], **constants()}, f, indent=2)
    for name in ("hot_column_gate2", "hot_column_melt_guard", "cold_column_regime1",
                 "cold_column_regime1_operational_residence", "cold_column_regime1_operational_advective",
                 "cold_column_regime1_operational_stationary_5s", "hot_column_regime2_advective"):
        r = audit[name]
        print(f"{name}: mass residual {r['mass_residual_kg_per_m2']:.3e} kg/m^2 ({r['mass_residual_kg_per_footprint']:.3e} kg "
              f"per footprint), energy residual {r['energy_residual_pct']:.3e}%, escaped {r['escaped_vapor_kg_per_m2']:.3e} kg/m^2, "
              f"T_max {r['T_max_K']:.1f} K, P_v,max {r['P_v_max_Pa']:.1f} Pa, melt {r['melt_exceeded']} "
              f"(t = {r['time_to_melt_s']}), overburden {r['overburden_exceeded']}, below-110K {r['below_continuum_validity']}")
    print(f"smallest Regime-2 controller vapor difference: {dmin:.3e} kg" if dmin else "no Regime-2 JSON")


if __name__ == "__main__":
    main()
