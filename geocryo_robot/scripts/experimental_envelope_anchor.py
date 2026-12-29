#!/usr/bin/env python3
"""
Literature anchors, zero parameter fitting.

Part A  Proctor et al. (2021) GRC-3B excavation forces against the repo's exact FEE blade function
        (physics/terramechanics.compute_cutting_force_vectorized, unchanged) at the MEASURED GRC-3B strength
        (c = 0, phi = 46 deg), the single cutting-edge width (0.254 m) and the source's rake definition (angle from the
        soil surface to the bottom of the bucket = FEE alpha from the horizontal). Only what the source does not report is
        spanned: soil-tool friction delta and the bulk density of the prepared bed. Nothing is fitted.
        The published forces are the MAXIMUM forces of each test series and the +- values are
        root-mean-sum-square INSTRUMENT uncertainties; the 0.216 m body width is not a
        cutting width; phi, c are GRC-3B's own values instead of GRC-3's c in [0, 7.2] kPa, phi in [37.8, 47.8] deg; the
        rake angle is not converted to 90 deg - rake.
Part B  Cryogenic ice-morphology validity boundary: GeoCryo-Dig's simulated cohesion range (the plant's own formula
        c_eff = c_dry BTS(T0, w0) / BTS_ref on the primary and Draw-2 scenario draws) recorded against the cited
        cryogenic strength regimes, with every non-comparable quantity flagged.

Part A source values were read from the NTRS full text (20200003063).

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
N_GRID = 41                                    # points per spanned dimension (deterministic, endpoints included)

# --- Part A: Proctor et al. (2021), read from the NTRS full text ------------------------------------------------------
PROCTOR = {
    "citation": "Proctor et al. (2021)", "ntrs": "20200003063", "doi": "10.1061/9780784483374.020",
    "soil": "GRC-3B, lightly compacted", "depth_m": 0.100, "speed_m_s": 0.05, "gravity_m_s2": 9.81,
    "cutting_edge_width_m": 0.254, "bucket_body_width_m": 0.216, "leading_edge_bevel_deg": 30.0,
    "bucket_volume_m3": 15600e-6,
    "rake_definition": "angle from the soil surface to the bottom of the bucket (p. 3, Fig. 3); soil surface horizontal",
    "force_statistic": "maximum force of the test series at each rake (Table 1); not a mean",
    "uncertainty_definition": "root mean sum square instrument uncertainty of F_H, F_V (p. 4); not a standard deviation",
    "sign_convention": "F_V positive upward; the maximum vertical force is the maximum downward force",
    "n_digs": {"10": 2, "20": 4, "30": 5},
    "measured": {"10": {"F_x_max_N": 157.0, "F_x_unc_N": 37.2, "F_z_max_N": -73.0, "F_z_unc_N": 56.0},
                 "20": {"F_x_max_N": 198.0, "F_x_unc_N": 34.4, "F_z_max_N": -60.0, "F_z_unc_N": 57.8},
                 "30": {"F_x_max_N": 208.0, "F_x_unc_N": 33.4, "F_z_max_N": -39.0, "F_z_unc_N": 58.4}},
}
GRC3B = {
    "source": "Proctor et al. (2021) p. 4, citing Zeng (2018): direct shear, preliminary average",
    "cohesion_Pa": 0.0, "phi_deg": 46.0, "density_min_max_kg_m3": [1486.0, 1918.0],
    "delta_over_phi": [0.5, 0.75], "delta_note": "soil-tool friction: not measured by Proctor (2021)",
    "bulk_density_primary_kg_m3": [1520.0, 1940.0],
    "bulk_density_note": "primary range (the GRC-3 range of He et al. 2013); the bed density of the "
                         "tests is not reported. GRC-3B's own minimum / maximum densities are evaluated as a second range",
}
RAKES = (10, 20, 30)
DENSITY_RANGES = {"primary_1520_1940": GRC3B["bulk_density_primary_kg_m3"], "grc3b_min_max_1486_1918": GRC3B["density_min_max_kg_m3"]}
SIGN_CONVENTION = ("force on the tool: F_x = P sin(alpha + delta) opposing the travel (positive), F_z = -P cos(alpha + delta) "
                   "(upward positive, so a negative F_z pulls the blade down into the soil for alpha + delta < 90 deg), the "
                   "source's F_V axis. The FEE function returns +P cos(alpha + delta); only the sign is applied here.")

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


def fee_grid(alpha_deg, rho_range):
    """FEE force on the tool (F_x, F_z up-positive) and beta* on the (delta/phi, rho) grid [N_GRID, N_GRID]."""
    rho = torch.linspace(*rho_range, N_GRID, dtype=torch.float64)
    c, d = torch.full_like(rho, GRC3B["cohesion_Pa"]), torch.full_like(rho, PROCTOR["depth_m"])
    rows = [compute_cutting_force_vectorized(alpha_deg, float(f * GRC3B["phi_deg"]), GRC3B["phi_deg"], c, rho, d,
                                             blade_width=PROCTOR["cutting_edge_width_m"], surcharge=0.0, gravity=EARTH_G,
                                             device=torch.device("cpu")) for f in np.linspace(*GRC3B["delta_over_phi"], N_GRID)]
    return (np.array([r[1].numpy() for r in rows]), -np.array([r[2].numpy() for r in rows]),
            np.array([torch.rad2deg(r[3]).numpy() for r in rows]))


def _check(meas, unc, pred):
    lo, hi = float(np.min(pred)), float(np.max(pred))
    return {"published_max_inside_envelope": bool(lo <= meas <= hi),
            "uncertainty_band_overlaps_envelope": bool(meas - unc <= hi and meas + unc >= lo),
            "published_over_envelope_max": meas / hi if meas > 0 else None,
            "gap_to_envelope_N": float(max(lo - meas, meas - hi, 0.0)),
            "gap_in_uncertainties": float(max(lo - meas, meas - hi, 0.0) / unc)}


def part_a():
    assert float(EARTH_G) == PROCTOR["gravity_m_s2"]
    M = PROCTOR["measured"]
    out = {"source": PROCTOR, "grc3b": GRC3B, "sign_convention": SIGN_CONVENTION, "zero_fitting": True,
           "alpha_definition": "FEE blade angle alpha = the reported rake (both measured from the horizontal soil surface)",
           "grid": {"points_per_dimension": N_GRID, "dimensions": ["delta_over_phi", "bulk_density"], "surcharge_Pa": 0.0,
                    "fee_function": "geocryo_robot.physics.terramechanics.compute_cutting_force_vectorized (unchanged)",
                    "speed_note": "the FEE model is quasi-static: the 0.05 m/s test speed enters no term"}, "density_ranges": {}}
    for name, rr in DENSITY_RANGES.items():
        by = {}
        for rake in RAKES:
            fx, fz, b = fee_grid(float(rake), rr)
            m = M[str(rake)]
            by[str(rake)] = {"alpha_deg": float(rake), "n_points": int(fx.size), "F_x_N": _stats(fx), "F_z_N": _stats(fz),
                             "abs_Fz_over_Fx": _stats(np.abs(fz) / fx), "beta_star_deg": [float(b.min()), float(b.max())],
                             "F_x_check": _check(m["F_x_max_N"], m["F_x_unc_N"], fx),
                             "F_z_check": _check(m["F_z_max_N"], m["F_z_unc_N"], fz)}
        cnt = {k: int(sum(by[str(r)][f"F_{c}_check"][k] for r in RAKES for c in "xz"))
               for k in ("published_max_inside_envelope", "uncertainty_band_overlaps_envelope")}
        out["density_ranges"][name] = {"bulk_density_kg_m3": rr, "by_rake": by, "summary": dict(cnt, n_comparisons=6)}
    # soil-tool friction: per delta at the primary mid density; the published ratio with its first-order uncertainty
    mid = float(np.mean(GRC3B["bulk_density_primary_kg_m3"]))
    ratio = {}
    for rake in RAKES:
        m = M[str(rake)]
        q = abs(m["F_z_max_N"]) / m["F_x_max_N"]
        uq = math.hypot(m["F_z_unc_N"] / m["F_x_max_N"], q * m["F_x_unc_N"] / m["F_x_max_N"])
        rows = []
        for fr in (0.5, 0.625, 0.75):
            de = fr * GRC3B["phi_deg"]
            _, x, z, _ = compute_cutting_force_vectorized(
                float(rake), de, GRC3B["phi_deg"], torch.zeros(1, dtype=torch.float64), torch.tensor([mid], dtype=torch.float64),
                torch.tensor([PROCTOR["depth_m"]], dtype=torch.float64), blade_width=PROCTOR["cutting_edge_width_m"], gravity=EARTH_G)
            rows.append({"delta_over_phi": fr, "delta_deg": de, "F_x_N": float(x), "F_z_N": -float(z),
                         "abs_Fz_over_Fx": abs(float(z)) / float(x)})
        need = math.degrees(math.atan2(1.0, q)) - rake
        ratio[str(rake)] = {"published_ratio_of_maxima": q, "published_ratio_uncertainty_first_order": uq, "model": rows,
                            "delta_that_reproduces_the_published_ratio_deg": need,
                            "that_delta_over_phi": need / GRC3B["phi_deg"],
                            "that_delta_is_physical_le_phi": bool(need <= GRC3B["phi_deg"])}
    out["force_ratio_vs_delta"] = {"bulk_density_kg_m3": mid, "model_ratio": "|F_z|/F_x = cot(alpha + delta), independent of density",
                                   "by_rake": ratio, "note": "ratio of two separately reported maxima (not simultaneous); the "
                                   "delta that would reproduce it is a diagnostic, it is not adopted anywhere"}
    bev = {}
    for rake in RAKES:
        fx, fz, b = fee_grid(rake + PROCTOR["leading_edge_bevel_deg"], GRC3B["bulk_density_primary_kg_m3"])
        m = M[str(rake)]
        bev[str(rake)] = {"bevel_face_angle_deg": rake + PROCTOR["leading_edge_bevel_deg"], "F_x_N": _stats(fx), "F_z_N": _stats(fz),
                          "abs_Fz_over_Fx": _stats(np.abs(fz) / fx), "F_x_check": _check(m["F_x_max_N"], m["F_x_unc_N"], fx),
                          "F_z_check": _check(m["F_z_max_N"], m["F_z_unc_N"], fz)}
    out["bevel_bound"] = {"by_rake": bev, "counted_in_summary": False,
                          "note": "the upper front face of the cutting edge is a 30 deg single bevel (Fig. 2), i.e. inclined at "
                                  "rake + 30 deg. The FEE has one plane face; this bound applies the bevel angle over the full "
                                  "0.1 m depth although the bevel covers only the edge. It is a limit, not a prediction or fit"}
    rho = GRC3B["bulk_density_primary_kg_m3"]
    out["bucket_fill_weight"] = {
        "full_bucket_weight_N": [r * PROCTOR["bucket_volume_m3"] * PROCTOR["gravity_m_s2"] for r in rho],
        "note": "the load cell also carries the soil collected in the bucket (p. 9: F_V decreased as the bucket filled); the blade "
                "FEE has no fill weight, so the F_z comparison is confounded. The fill at the maximum force is not reported"}
    p = out["density_ranges"]["primary_1520_1940"]
    out["trend"] = {"published_F_x_rises_with_rake": bool(M["10"]["F_x_max_N"] < M["20"]["F_x_max_N"] < M["30"]["F_x_max_N"]),
                    "published_abs_F_z_falls_with_rake": bool(M["10"]["F_z_max_N"] < M["20"]["F_z_max_N"] < M["30"]["F_z_max_N"]),
                    "model_median_F_x_N": [p["by_rake"][str(r)]["F_x_N"]["median"] for r in RAKES],
                    "model_median_F_z_N": [p["by_rake"][str(r)]["F_z_N"]["median"] for r in RAKES]}
    x, z = out["trend"]["model_median_F_x_N"], out["trend"]["model_median_F_z_N"]
    out["trend"].update({"model_F_x_rises_with_rake": bool(x[0] < x[1] < x[2]), "model_abs_F_z_falls_with_rake": bool(z[0] < z[1] < z[2])})
    n = p["summary"]["published_max_inside_envelope"]
    under = all(p["by_rake"][str(r)]["F_x_N"]["max"] < M[str(r)]["F_x_max_N"] for r in RAKES)
    out["finding"] = (f"{n} of 6 published maxima lie inside the unfitted FEE envelope"
                      + (f"; F_x is underpredicted at every rake (published / envelope maximum "
                         f"{min(p['by_rake'][str(r)]['F_x_check']['published_over_envelope_max'] for r in RAKES):.2f}-"
                         f"{max(p['by_rake'][str(r)]['F_x_check']['published_over_envelope_max'] for r in RAKES):.2f})" if under else "")
                      + ". This is a quantitative discrepancy, not a validation: the plane 2-D wedge has no bevel, side plates, soil "
                        "accumulating in the bucket, surcharge or rate term, and it is compared with maxima")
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
    return {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "6A",
            "zero_parameter_fitting": True, "part_a_proctor_2021_blade_force_envelope": part_a(),
            "part_b_ice_morphology_validity_boundary": part_b()}


def main():
    torch.set_num_threads(1)
    out = build()
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    A = out["part_a_proctor_2021_blade_force_envelope"]
    for name, e in {**A["density_ranges"], "bevel bound": A["bevel_bound"]}.items():
        print("==", name, e.get("summary", ""))
        for r, x in e["by_rake"].items():
            m = PROCTOR["measured"][r]
            print(f"  rake {r}: F_x [{x['F_x_N']['min']:.1f}, {x['F_x_N']['max']:.1f}] vs {m['F_x_max_N']} +- {m['F_x_unc_N']} "
                  f"{x['F_x_check']} | F_z [{x['F_z_N']['min']:.1f}, {x['F_z_N']['max']:.1f}] vs {m['F_z_max_N']} +- {m['F_z_unc_N']} "
                  f"{x['F_z_check']}")
    for r, x in A["force_ratio_vs_delta"]["by_rake"].items():
        print("ratio", r, json.dumps(x))
    print(A["bucket_fill_weight"]["full_bucket_weight_N"], A["trend"], A["finding"])
    B = out["part_b_ice_morphology_validity_boundary"]
    print("Part B pooled:", B["geocryo_dig_simulated"]["pooled"])
    print("Gertsch:", {k: v for k, v in B["cross_comparison"]["gertsch_2006_2008"].items() if k != "note"})
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
