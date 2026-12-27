#!/usr/bin/env python3
"""
Bounded-envelope experimental anchor (zero parameter fitting).

Part A  Proctor et al. (2021) GRC-3B blade forces vs the repo's exact FEE function
        (physics/terramechanics.compute_cutting_force_vectorized, unchanged), evaluated on a deterministic grid over the
        published GRC-3 parameter bounds (He et al. 2013 / ASCE 2018) at the measured rake angles, depth, widths and
        Earth gravity. Nothing is fitted: the grid spans the published bounds, and the measured mean +- 1 SD is
        compared with the min / max of the uncalibrated envelope.
Part B  Cryogenic ice-morphology validity boundary: GeoCryo-Dig's simulated cohesion range (the plant's own formula
        c_eff = c_dry BTS(T0, w0) / BTS_ref on the primary and Draw-2 scenario draws) recorded against the cited
        cryogenic strength regimes, with every non-comparable quantity flagged.

Every literature number below is the published value, copied verbatim with its citation.

Run:  python3 scripts/experimental_envelope_anchor.py   -> benchmarks/results/experimental_envelope_anchor.json
"""
import datetime
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, HERE)

import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

from geocryo_robot.physics.terramechanics import compute_cutting_force_vectorized, EARTH_G   # noqa: E402

OUT_JSON = os.path.join(ROOT, "benchmarks", "results", "experimental_envelope_anchor.json")
N_GRID = 9                                     # points per parameter dimension (deterministic, endpoints included)

# --- Part A: literature values, as published ------------------------------------------------------
PROCTOR = {
    "citation": "Proctor et al. (2021)", "ntrs": "20200003063", "doi": "10.1061/9780784483374.020",
    "soil": "GRC-3B", "depth_m": 0.100, "speed_m_s": 0.05, "bucket_width_m": [0.216, 0.254], "gravity_m_s2": 9.81,
    "measured": {"10": {"F_x_mean_N": 157.0, "F_x_sd_N": 37.2, "F_z_mean_N": -73.0, "F_z_sd_N": 56.0},
                 "20": {"F_x_mean_N": 198.0, "F_x_sd_N": 34.4, "F_z_mean_N": -60.0, "F_z_sd_N": 57.8},
                 "30": {"F_x_mean_N": 208.0, "F_x_sd_N": 33.4, "F_z_mean_N": -39.0, "F_z_sd_N": 58.4}},
}
GRC3 = {
    "citation": "He et al. (2013), J. Aerosp. Eng. 26(3):528-534; ASCE (2018)", "doi": "10.1061/(ASCE)AS.1943-5525.0000848",
    "bulk_density_kg_m3": [1520.0, 1940.0], "phi_deg": [37.8, 47.8], "phi_critical_state_deg": 38.5,
    "cohesion_full_triaxial_Pa": [0.0, 7200.0], "cohesion_dry_low_sub_envelope_Pa": [0.0, 1000.0],
    "cohesion_note": "low triaxial cohesion of dry GRC-3 is near-zero / uncertain: both the dry low-cohesion "
                     "sub-envelope c in [0, 1.0] kPa and the full published triaxial range c in [0, 7.2] kPa are evaluated",
    "delta_over_phi": [0.5, 0.75],
    "delta_note": "soil-blade interface friction delta in [0.5 phi, 0.75 phi]: unmeasured in Proctor (2021)",
}
RAKES = (10, 20, 30)
ENVELOPES = {"dry_low_cohesion_c_0_to_1p0kPa": GRC3["cohesion_dry_low_sub_envelope_Pa"],
             "full_triaxial_c_0_to_7p2kPa": GRC3["cohesion_full_triaxial_Pa"]}
CONVENTIONS = {
    "primary_alpha_equals_rake": {
        "alpha_deg": lambda rake: float(rake),
        "definition": "FEE blade angle alpha = the reported rake angle (alpha is the 'blade rake angle' of "
                      "compute_cutting_force_vectorized, measured from the horizontal as in Reece / McKyes)"},
    "secondary_alpha_equals_90_minus_rake": {
        "alpha_deg": lambda rake: 90.0 - float(rake),
        "definition": "sensitivity only: rake measured from the vertical, alpha = 90 deg - rake"},
}
SIGN_CONVENTION = ("force on the tool: F_x = P sin(alpha + delta) opposing the travel (positive), F_z = -P cos(alpha + delta) "
                   "(upward positive, so a negative F_z pulls the blade down into the soil for alpha + delta < 90 deg); the "
                   "measured F_z are compared on this up-positive axis. The FEE function returns +P cos(alpha + delta) as "
                   "its vertical magnitude; only the sign is applied here.")

# --- Part B: literature values, as published ------------------------------------------------------
RICARDO = {"citation": "Ricardo et al. (2026), Space and Planetary Resources 2(9)", "doi": "10.1007/s44461-026-00015-w",
           "simulant": "LHS-1", "temperature_K": {"mean": 93.0, "pm": 5.0}, "ice_wt_pct": 1.0,
           "max_cone_index_kPa": {"unsintered_granular_frost": {"mean": 58.45, "sd": 14.90},
                                  "pressure_sintered_0p35_J_g": {"mean": 430.35, "sd": 80.47},
                                  "ice_cemented_2p74_J_g": {"mean": 2077.64, "sd": 380.33}},
           "flag": "cone index is a penetration resistance, not the Mohr-Coulomb cohesion c: not directly comparable"}
GERTSCH = {"citation": "Gertsch et al. (2006/2008), AIP Conf. Proc. 813", "doi": "10.1063/1.2169290",
           "simulant": "JSC-1", "temperature_K": 77.0,
           "indentation_kN_per_mm": {"dry": [0.8, 1.2], "ice_10_to_11_wt_pct": [46.0, 47.0], "reload": 64.0},
           "ice_wt_pct_indentation": [10.0, 11.0],
           "saturated_UCS_MPa": [102.0, 104.0], "ice_wt_pct_saturated": 12.7,
           "flag": "indentation stiffness (kN/mm) has no counterpart in the plant; the saturated UCS is compared with the "
                   "Mohr-Coulomb UCS equivalent of the simulated cohesion"}
SCHULER = {"citation": "Schuler et al. (2022/2023)", "ntrs": "20210025846", "doi": "10.1061/9780784484470.037",
           "simulant": "BP-1", "testbed": "RASSOR drum testbed", "shear_vane_kPa": [27.0, 32.0],
           "penetrometer_kPa": [206.0, 226.0], "drum_forces_published_as_plots_only": True,
           "open_access_full_six_input_bed_dataset_exists": False,
           "flag": "shear-vane strength is a total shear strength at the vane depth and the penetrometer value a "
                   "penetration resistance, neither is c; drum forces are published as plots only, so no open-access "
                   "bed dataset with all six model inputs exists (Phase 5A specification)"}


def _stats(x):
    x = np.asarray(x, float)
    p25, p50, p75 = np.percentile(x, [25, 50, 75])
    return {"min": float(x.min()), "p25": float(p25), "median": float(p50), "p75": float(p75), "max": float(x.max())}


def fee_grid(alpha_deg, width, c_range):
    """FEE resultant on the deterministic grid (rho x phi x c x delta/phi), flattened in that order."""
    rho = torch.linspace(*GRC3["bulk_density_kg_m3"], N_GRID, dtype=torch.float64)
    c = torch.linspace(*c_range, N_GRID, dtype=torch.float64)
    R, C = torch.meshgrid(rho, c, indexing="ij")                     # [rho, c]
    d = torch.full_like(R, PROCTOR["depth_m"])
    Fx, Fz, bnd = [], [], []
    for phi in np.linspace(*GRC3["phi_deg"], N_GRID):
        for f in np.linspace(*GRC3["delta_over_phi"], N_GRID):
            delta = float(f * phi)
            P, fx, fz, beta = compute_cutting_force_vectorized(alpha_deg, delta, float(phi), C, R, d, blade_width=width,
                                                               surcharge=0.0, gravity=EARTH_G, device=torch.device("cpu"))
            Fx.append(fx.numpy()); Fz.append(-fz.numpy())             # up-positive force on the tool
            bdeg = torch.rad2deg(beta).numpy()
            bnd.append((np.isclose(bdeg, 5.0, atol=1e-6) | np.isclose(bdeg, 85.0, atol=1e-6)))
    # stack [phi, f, rho, c] -> reorder to [rho, phi, c, f] for a fixed flattening order
    to = lambda L: np.transpose(np.asarray(L).reshape(N_GRID, N_GRID, N_GRID, N_GRID), (2, 0, 3, 1)).reshape(-1)
    return to(Fx), to(Fz), to(bnd)


def _check(meas_mean, meas_sd, pred):
    lo, hi = float(np.min(pred)), float(np.max(pred))
    a, b = meas_mean - meas_sd, meas_mean + meas_sd
    return {"measured_mean_inside_envelope": bool(lo <= meas_mean <= hi),
            "measured_1sd_band_overlaps_envelope": bool(a <= hi and b >= lo),
            "measured_1sd_band_contained_in_envelope": bool(lo <= a and b <= hi),
            "envelope_fraction_inside_measured_1sd_band": float(np.mean((pred >= a) & (pred <= b))),
            "measured_mean_percentile_in_envelope": float(np.mean(pred <= meas_mean) * 100.0)}


def part_a():
    gs = float(EARTH_G)
    assert gs == PROCTOR["gravity_m_s2"]
    out = {"source": PROCTOR, "bounds": GRC3,
           "measured_trend": {"F_x_rising_with_rake": bool(PROCTOR["measured"]["10"]["F_x_mean_N"] < PROCTOR["measured"]["20"]["F_x_mean_N"]
                                                           < PROCTOR["measured"]["30"]["F_x_mean_N"]),
                              "abs_F_z_falling_with_rake": bool(abs(PROCTOR["measured"]["10"]["F_z_mean_N"]) > abs(PROCTOR["measured"]["20"]["F_z_mean_N"])
                                                                > abs(PROCTOR["measured"]["30"]["F_z_mean_N"]))},
           "grid": {"points_per_dimension": N_GRID, "dimensions": ["bulk_density", "phi", "cohesion", "delta_over_phi"],
                    "spacing": "linspace over each published bound, endpoints included",
                    "points_per_envelope_width_rake": N_GRID ** 4, "depth_m": PROCTOR["depth_m"],
                    "gravity_m_s2": gs, "surcharge_Pa": 0.0,
                    "fee_function": "geocryo_robot.physics.terramechanics.compute_cutting_force_vectorized (unchanged, "
                                    "n_beta = 64 failure planes on [5, 85] deg)",
                    "speed_note": "the FEE model is quasi-static: the 0.05 m/s test speed enters no term"},
           "sign_convention": SIGN_CONVENTION, "zero_fitting": True,
           "model_scope_note": "planar 2-D wedge (no side-wall, bucket-fill or rate terms), uncalibrated: the envelope "
                               "spans the published parameter bounds, nothing is fitted to the measured forces",
           "conventions": {}}
    for cname, conv in CONVENTIONS.items():
        cres = {"definition": conv["definition"], "envelopes": {}}
        for ename, c_range in ENVELOPES.items():
            eres = {"cohesion_range_Pa": c_range, "by_width": {}, "trend": {}, "summary": {}}
            preds = {}
            for w in PROCTOR["bucket_width_m"]:
                for rake in RAKES:
                    preds[(w, rake)] = fee_grid(conv["alpha_deg"](rake), w, c_range)
            for wkey, ws in (("0.216", [0.216]), ("0.254", [0.254]), ("union", PROCTOR["bucket_width_m"])):
                wr = {}
                for rake in RAKES:
                    fx = np.concatenate([preds[(w, rake)][0] for w in ws])
                    fz = np.concatenate([preds[(w, rake)][1] for w in ws])
                    bd = np.concatenate([preds[(w, rake)][2] for w in ws])
                    m = PROCTOR["measured"][str(rake)]
                    wr[str(rake)] = {"alpha_deg": conv["alpha_deg"](rake), "n_points": int(fx.size),
                                     "F_x_N": _stats(fx), "F_z_N": _stats(fz), "abs_F_z_N": _stats(np.abs(fz)),
                                     "F_x_check": _check(m["F_x_mean_N"], m["F_x_sd_N"], fx),
                                     "F_z_check": _check(m["F_z_mean_N"], m["F_z_sd_N"], fz),
                                     "beta_star_at_grid_boundary_frac": float(bd.mean())}
                eres["by_width"][wkey] = wr
            # trend per grid point (same soil, same delta/phi, same width) across the three rake angles
            fx_r = {r: np.concatenate([preds[(w, r)][0] for w in PROCTOR["bucket_width_m"]]) for r in RAKES}
            az_r = {r: np.abs(np.concatenate([preds[(w, r)][1] for w in PROCTOR["bucket_width_m"]])) for r in RAKES}
            up = (fx_r[10] < fx_r[20]) & (fx_r[20] < fx_r[30])
            dn = (az_r[10] > az_r[20]) & (az_r[20] > az_r[30])
            med_fx = [float(np.median(fx_r[r])) for r in RAKES]
            med_az = [float(np.median(az_r[r])) for r in RAKES]
            eres["trend"] = {"F_x_rising_frac_of_grid_points": float(up.mean()),
                             "abs_F_z_falling_frac_of_grid_points": float(dn.mean()),
                             "both_trends_frac_of_grid_points": float((up & dn).mean()),
                             "F_x_rising_holds_across_grid": bool(up.all()), "abs_F_z_falling_holds_across_grid": bool(dn.all()),
                             "median_F_x_N_by_rake": med_fx, "median_abs_F_z_N_by_rake": med_az,
                             "median_F_x_rising": bool(med_fx[0] < med_fx[1] < med_fx[2]),
                             "median_abs_F_z_falling": bool(med_az[0] > med_az[1] > med_az[2]),
                             "n_points_per_rake": int(up.size)}
            u = eres["by_width"]["union"]
            eres["summary"] = {k: int(sum(u[str(r)][f"F_{comp}_check"][k] for r in RAKES for comp in ("x", "z")))
                               for k in ("measured_mean_inside_envelope", "measured_1sd_band_overlaps_envelope",
                                         "measured_1sd_band_contained_in_envelope")}
            eres["summary"]["n_comparisons"] = 2 * len(RAKES)
            eres["summary"]["scope"] = "union of both bucket widths; 3 rake angles x (F_x, F_z)"
            cres["envelopes"][ename] = eres
        out["conventions"][cname] = cres
    return out


def part_b():
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    phi = math.radians(sm.phi_deg)
    ucs = lambda c: 2.0 * c * math.cos(phi) / (1.0 - math.sin(phi))
    sim = {}
    for reg in (1, 2):
        for draw, seeds in (("primary", ob.SCENARIO_SEEDS), ("draw2", ob.SCENARIO_SEEDS_DRAW2)):
            sc = ob.scenarios(reg, ob.N_SCEN, seed=seeds[reg])
            st = ob.scenario_tensors(sc, sm, ref, torch.device("cpu"), True)
            c_eff = (st["c_dry"] * sm.compute_bts(st["T0"], st["w0"]) / ref).double().numpy()
            c_cob = c_eff * st["cobble_mult"].double().numpy()
            sim[f"R{reg}_{draw}"] = {
                "scenario_seed": seeds[reg], "n_scenarios": len(sc),
                "c_eff_start_Pa": _stats(c_eff), "c_eff_at_cobble_Pa": _stats(c_cob),
                "ice_wt_pct": [float(st["w0"].min()) * 100.0, float(st["w0"].max()) * 100.0],
                "ambient_K": [float(st["T0"].min()), float(st["T0"].max())],
                "ucs_equivalent_start_kPa": [ucs(c_eff.min()) / 1e3, ucs(c_eff.max()) / 1e3],
                "ucs_equivalent_at_cobble_kPa": [ucs(c_cob.min()) / 1e3, ucs(c_cob.max()) / 1e3]}
    c_all = [v["c_eff_start_Pa"] for v in sim.values()]
    cob_all = [v["c_eff_at_cobble_Pa"] for v in sim.values()]
    c_lo, c_hi = min(s["min"] for s in c_all), max(s["max"] for s in c_all)
    c_cob_hi = max(s["max"] for s in cob_all)
    ice_lo = min(v["ice_wt_pct"][0] for v in sim.values()); ice_hi = max(v["ice_wt_pct"][1] for v in sim.values())
    T_r1 = [min(sim[k]["ambient_K"][0] for k in sim if k.startswith("R1")), max(sim[k]["ambient_K"][1] for k in sim if k.startswith("R1"))]
    T_r2 = [min(sim[k]["ambient_K"][0] for k in sim if k.startswith("R2")), max(sim[k]["ambient_K"][1] for k in sim if k.startswith("R2"))]
    ucs_hi_MPa = ucs(c_cob_hi) / 1e6
    t_lo, t_hi = RICARDO["temperature_K"]["mean"] - RICARDO["temperature_K"]["pm"], RICARDO["temperature_K"]["mean"] + RICARDO["temperature_K"]["pm"]
    overlap = lambda a, b: bool(a[0] <= b[1] and b[0] <= a[1])
    return {
        "geocryo_dig_simulated": {
            "definition": "start-of-episode effective cohesion c_eff = c_dry BTS(T0, w0) / BTS(77.2 K, 0.03) (the plant's "
                          "formula, env/excavation_interface.py) and its value at the cobble (x cobble_intensity), on the "
                          "primary and Draw-2 scenario draws; during an episode it follows BTS(T_surf, w_i) of the surface cell",
            "strength_model": "benchmarks/validate_empirical.CryogenicStrengthModel (bilinear BTS(T, w_i), phi = 38 deg)",
            "ucs_equivalent": "Mohr-Coulomb q_u = 2 c cos(phi) / (1 - sin(phi)), phi = 38 deg (inverse of the strength "
                              "model's c = q_u (1 - sin phi) / (2 cos phi))",
            "per_regime_draw": sim,
            "pooled": {"c_eff_start_Pa": [c_lo, c_hi], "c_eff_at_cobble_max_Pa": c_cob_hi,
                       "ucs_equivalent_max_at_cobble_MPa": ucs_hi_MPa, "ice_wt_pct": [ice_lo, ice_hi],
                       "ambient_K_R1": T_r1, "ambient_K_R2": T_r2}},
        "literature": {"ricardo_2026": RICARDO, "gertsch_2006_2008": GERTSCH, "schuler_2022_2023": SCHULER},
        "cross_comparison": {
            "ricardo_2026": {
                "comparable_quantity": False, "flag": RICARDO["flag"],
                "temperature_overlaps_R1": overlap(T_r1, [t_lo, t_hi]), "temperature_overlaps_R2": overlap(T_r2, [t_lo, t_hi]),
                "ice_1wt_pct_inside_simulated_ice_range": bool(ice_lo <= RICARDO["ice_wt_pct"] <= ice_hi),
                "simulated_c_eff_start_kPa": [c_lo / 1e3, c_hi / 1e3],
                "cone_index_ratio_sintered_over_unsintered": (RICARDO["max_cone_index_kPa"]["pressure_sintered_0p35_J_g"]["mean"]
                                                              / RICARDO["max_cone_index_kPa"]["unsintered_granular_frost"]["mean"]),
                "cone_index_ratio_ice_cemented_over_unsintered": (RICARDO["max_cone_index_kPa"]["ice_cemented_2p74_J_g"]["mean"]
                                                                  / RICARDO["max_cone_index_kPa"]["unsintered_granular_frost"]["mean"]),
                "note": "at the same 1 wt% ice the bed resistance changes by the cone-index ratios above with the sintering "
                        "energy (thermal / pressure history); the plant's BTS(T, w_i) law has no sintering-energy or "
                        "thermal-history state, so the sintered and ice-cemented morphologies lie outside its validity "
                        "domain"},
            "gertsch_2006_2008": {
                "comparable_quantity": "saturated UCS only (indentation stiffness has no counterpart)",
                "ice_10_to_11_wt_pct_inside_simulated_ice_range": bool(ice_lo <= GERTSCH["ice_wt_pct_indentation"][0]
                                                                       and GERTSCH["ice_wt_pct_indentation"][1] <= ice_hi),
                "ice_12p7_wt_pct_inside_simulated_ice_range": bool(ice_lo <= GERTSCH["ice_wt_pct_saturated"] <= ice_hi),
                "simulated_ucs_equivalent_max_MPa": ucs_hi_MPa,
                "saturated_ucs_over_simulated_max": GERTSCH["saturated_UCS_MPa"][0] / ucs_hi_MPa,
                "log10_saturated_ucs_over_simulated_max": math.log10(GERTSCH["saturated_UCS_MPa"][0] / ucs_hi_MPa),
                "indentation_stiffening_dry_to_ice": [GERTSCH["indentation_kN_per_mm"]["ice_10_to_11_wt_pct"][0]
                                                      / GERTSCH["indentation_kN_per_mm"]["dry"][1],
                                                      GERTSCH["indentation_kN_per_mm"]["ice_10_to_11_wt_pct"][1]
                                                      / GERTSCH["indentation_kN_per_mm"]["dry"][0]],
                "note": "the saturated UCS of ice-cemented JSC-1 at 77 K exceeds the largest simulated UCS equivalent (at a "
                        "cobble) by saturated_ucs_over_simulated_max: the pore-filling, ice-cemented morphology is outside "
                        "the plant's validity domain although its ice mass fraction lies inside the simulated range"},
            "schuler_2022_2023": {
                "comparable_quantity": False, "flag": SCHULER["flag"],
                "simulated_c_eff_start_kPa": [c_lo / 1e3, c_hi / 1e3],
                "simulated_range_overlaps_shear_vane_range_indicative_only": overlap([c_lo / 1e3, c_hi / 1e3], SCHULER["shear_vane_kPa"]),
                "note": "dry BP-1 testbed, no ice, no cryogenic temperature; drum forces plot-only -> no quantitative "
                        "drum-force validation dataset with all six model inputs is available"}},
        "validity_boundary": ("GeoCryo-Dig's strength law covers granular / frost-bearing regolith whose cohesion follows "
                              "BTS(T, w_i) at the simulated ice fractions; pressure-sintered and ice-cemented morphologies "
                              "(Ricardo 2026) and ice-saturated cemented regolith (Gertsch 2006/2008) lie outside it, and no "
                              "open-access drum-force dataset with all six model inputs exists (Schuler 2022/2023)"),
    }


def build():
    return {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "5A",
            "zero_parameter_fitting": True, "part_a_proctor_2021_blade_force_envelope": part_a(),
            "part_b_ice_morphology_validity_boundary": part_b()}


def main():
    torch.set_num_threads(1)
    out = build()
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    A = out["part_a_proctor_2021_blade_force_envelope"]
    for cname, c in A["conventions"].items():
        for ename, e in c["envelopes"].items():
            print(f"== {cname} | {ename}: summary {e['summary']}")
            for rake in RAKES:
                u = e["by_width"]["union"][str(rake)]
                m = PROCTOR["measured"][str(rake)]
                print(f"   rake {rake:2d} (alpha {u['alpha_deg']:.0f}): F_x [{u['F_x_N']['min']:.1f}, {u['F_x_N']['p25']:.1f}, "
                      f"{u['F_x_N']['median']:.1f}, {u['F_x_N']['p75']:.1f}, {u['F_x_N']['max']:.1f}] vs {m['F_x_mean_N']} +- {m['F_x_sd_N']} "
                      f"in={u['F_x_check']['measured_mean_inside_envelope']} | F_z [{u['F_z_N']['min']:.1f}, {u['F_z_N']['p25']:.1f}, "
                      f"{u['F_z_N']['median']:.1f}, {u['F_z_N']['p75']:.1f}, {u['F_z_N']['max']:.1f}] vs {m['F_z_mean_N']} +- {m['F_z_sd_N']} "
                      f"in={u['F_z_check']['measured_mean_inside_envelope']} | beta* at bound {u['beta_star_at_grid_boundary_frac']:.3f}")
            t = e["trend"]
            print(f"   trend: F_x rising {t['F_x_rising_frac_of_grid_points']:.3f}, |F_z| falling {t['abs_F_z_falling_frac_of_grid_points']:.3f}, "
                  f"medians F_x {[round(v, 1) for v in t['median_F_x_N_by_rake']]} |F_z| {[round(v, 1) for v in t['median_abs_F_z_N_by_rake']]}")
    B = out["part_b_ice_morphology_validity_boundary"]
    print("Part B pooled:", B["geocryo_dig_simulated"]["pooled"])
    print("Gertsch:", {k: v for k, v in B["cross_comparison"]["gertsch_2006_2008"].items() if k != "note"})
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
