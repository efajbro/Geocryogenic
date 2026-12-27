"""
Canonical Gate 4 identifiability analysis on the benchmark plant.

Writes benchmarks/results/identifiability_fim.json with ONE eigen-decomposition per case (sorted descending
eigenvalues, matching eigenvector columns, rank, kappa, CRLBs), for
    excitation   pulse_0p15s (original 0.15 s pulse)  and  dwell_3s (3.0 s dwell, PRIMARY)
    sensors      installed = {drum torque, 2.0 s-lagged blade thermocouple} (canonical)
                 hypothetical_Fz = installed + a normal-force load cell the rover does not carry
    design       single_depth (30 mm, 12 rad/s)  and  multi_depth (4 depth/speed pairs)
"full_telemetry_60hz" holds the FIM of the whole 3 s dwell at 60 Hz (180 samples per channel
and depth) for tau_tc = 2.0 s and the tau_tc = 0 counterfactual, with white and with correlated bias / drift noise.
Model: benchmarks/identifiability_analysis.py (benchmark cohesion law c(T_s, w_i), planar-wedge FEE torque,
benchmark ThermalColumn heating, first-order thermocouple lag tau_tc = 2.0 s).

    python3 scripts/identifiability_fim.py
"""
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))

from geocryo_robot.benchmarks import identifiability_analysis as ia  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")


def build_fim_json():
    t0 = time.time()
    cases = ia.run_benchmark_plant_fim()
    canon = cases[ia.PRIMARY_PULSE]["installed"]
    tel = ia.run_telemetry_fim()
    old = canon["multi_depth"]["crlb_relative_pct"]
    new = tel["frozen_cohesion_multi_depth_one_sample"]["crlb_relative_pct"]
    tel["frozen_cohesion_multi_depth_one_sample"]["max_rel_diff_crlb_vs_canonical_multi_depth"] = ia._rel_diff(old, new)
    return {
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "generated_unix": time.time(),
        "option_b_phase": "4",
        "numerics": {"dtype": "torch.float64 (forward model, column, Jacobians, FIM)", "h": ia.FD_EPS,
                     "h_check": ia.FD_EPS / 2, "fd_scheme": "central, relative step", "beta_grid_size": ia.N_BETA_FIM,
                     "beta_grid_range_deg": [5.0, 85.0],
                     "max_rel_diff_h_vs_half_h": max(c["numerics"]["max_rel_diff_h_vs_half_h"]
                                                     for p in cases.values() for k, sset in p.items()
                                                     if k != "nominal_response_30mm_12rad_s" for c in sset.values()),
                     "dtype_audit": {p: cases[p]["nominal_response_30mm_12rad_s"] for p in cases},
                     "practical_identifiability_rule": f"crlb_relative_pct <= {ia.PRACTICAL_CRLB_PCT:g} %"},
        "model": {
            "plant": "benchmark",
            "cohesion_law": "c(T_s, w_i) = c_dry * sigma_BTS(T_s, w_i) / sigma_BTS(77.2 K, 0.03) (bilinear CryogenicStrengthModel)",
            "cutting": "planar-wedge FEE resultant, alpha 60 deg, delta 20 deg, lunar g; torque = P r_drum; "
                       "F_z = fz(d) P with the drum's FEE resultant direction (terramechanics.fee_resultant_factors, "
                       "down-cutting mirror pair); beta* on a 2001-angle grid",
            "thermal": "benchmark ThermalColumn (16-cell FV enthalpy column with sublimation) heated by "
                       "q = eta tau omega / 0.08 m^2; density scaled by rho / 1600, conductivity by k_eff_scale",
            "tau_tc_s": ia.TAU_TC_S,
            "thermocouple_lag": "first-order, exact discretisation, observed at the end of the heating pulse",
            "T_ambient_K": ia.T_AMBIENT_FIM_K,
            "pulses_s": ia.PULSES_S, "primary_pulse": ia.PRIMARY_PULSE,
            "designs": {"single_depth": ia.SINGLE_DESIGN, "multi_depth": ia.MULTI_DESIGN},
            "sensor_sets": {"installed": {"channels": ["torque_Nm", "thermocouple_K"], "sigma": ia.SIGMA_INSTALLED,
                                          "note": "identical to the installed NoisySensorModel since Phase 4 (A9): 2.0 s "
                                                  "lag and Gaussian thermocouple noise of 0.5 K"},
                            "hypothetical_Fz": {"channels": ["torque_Nm", "normal_force_N", "thermocouple_K"],
                                                "sigma_normal_force_N": ia.SIGMA_FZ_N,
                                                "note": "normal-force load cell NOT carried by the rover"}},
            "theta_nominal": ia.THETA_NOM_B, "psi_nominal": ia.PSI_NOM_B,
            "psi_prior_relative_std": ia.PSI_PRIOR_REL_STD_B,
            "parameter_order": ["cohesion_dry_Pa", "phi_deg", "ice_content"],
            "eigen_convention": "single numpy.linalg.eigh of the symmetrised I_eff, sorted descending; "
                                "eigenvectors_columns_c_phi_wi[:, k] belongs to eigenvalues_descending[k]",
        },
        "canonical": {"pulse": ia.PRIMARY_PULSE, "sensors": "installed",
                      "single_depth": canon["single_depth"], "multi_depth": canon["multi_depth"],
                      "practically_identifiable": {d: dict(zip(["cohesion_dry_Pa", "phi_deg", "ice_content"],
                                                               canon[d]["practically_identifiable"]))
                                                   for d in ("single_depth", "multi_depth")}},
        "cases": cases,
        "full_telemetry_60hz": {
            "definition": "all samples of the 3 s dwell at 60 Hz per depth (180 per channel), torque with the cohesion at the "
                          "instantaneous contact temperature as in the benchmark plant; dwells of a design are consecutive "
                          "in time for the correlated noise models",
            "sampling_Hz": ia.FS_TELEMETRY_HZ, "dwell_s": ia.DWELL_S, "tau_tc_cases_s": list(ia.TAU_TC_CASES),
            "noise_models": {
                "parameters": ia.NOISE_MODELS,
                "white": "R = sigma^2 I",
                "installed_drift": "exactly NoisySensorModel: white + torque bias random walk 0.01 N m per sample",
                "bias_drift": "ASSUMED conservative model: white + random walk on both channels + unknown constant offset per "
                              "channel with a prior of one white sigma"},
            **tel},
        "runtime_s": time.time() - t0,
    }


def main():
    out = build_fim_json()
    with open(os.path.join(RES, "identifiability_fim.json"), "w") as f:
        json.dump(out, f, indent=2)
    for p in ia.PULSES_S:
        nr = out["cases"][p]["nominal_response_30mm_12rad_s"]
        print(f"[{p}] nominal 30 mm/12 rad/s: torque {nr['torque_Nm']:.2f} N m, surface rise {nr['surface_rise_K']:.3f} K, "
              f"thermocouple rise {nr['thermocouple_rise_K']:.4f} K (lag attenuation {nr['lag_attenuation']:.4f}), "
              f"melt {nr['melt_exceeded']}")
        for s in ("installed", "hypothetical_Fz"):
            for d in ("single_depth", "multi_depth"):
                c = out["cases"][p][s][d]
                ev = ", ".join(f"{v:.4g}" for v in c["eigenvalues_descending"])
                crlb = ", ".join("unbounded" if v is None else f"{v:.4g}" for v in c["crlb"])
                print(f"  {s:15s} {d:12s} eig [{ev}]  rank {c['rank']}  kappa {c['condition_number']:.4g}  "
                      f"CRLB (c Pa, phi deg, w_i) [{crlb}]  rel% {c['crlb_relative_pct']}  practical "
                      f"{c['practically_identifiable']}  h-vs-h/2 {c['numerics']['max_rel_diff_h_vs_half_h']:.2e}")
    T = out["full_telemetry_60hz"]
    print("\nFull 60 Hz telemetry vs one sample per depth, tau_tc = 0 (counterfactual) vs 2.0 s (installed); float64, "
          f"{ia.N_BETA_FIM}-angle grid, max h-vs-h/2 change {T['max_rel_diff_h_vs_half_h']:.1e}")
    print(f"{'telemetry':22s}{'tau_tc':>7} {'design':13s}{'noise':16s}{'eigenvalues (descending)':36s}{'rank':>5}{'kappa':>11}"
          f"{'CRLB c %':>10}{'phi %':>10}{'w_i %':>10}")
    for tname, byt in T["cases"].items():
        for tau, byd in byt.items():
            for dname, byn in byd.items():
                for noise, c in byn.items():
                    ev = ", ".join(f"{v:.3g}" for v in c["eigenvalues_descending"])
                    rel = "".join(f"{'unbounded' if v is None else format(v, '.3g'):>10}" for v in c["crlb_relative_pct"])
                    print(f"{tname:22s}{tau[7:]:>7} {dname:13s}{noise:16s}{ev:36s}{c['rank']:5d}{c['condition_number']:11.3g}{rel}")
    print("validation: frozen-cohesion last-sample reduction vs the canonical multi-depth case, max relative CRLB difference "
          f"{T['frozen_cohesion_multi_depth_one_sample']['max_rel_diff_crlb_vs_canonical_multi_depth']:.2e}")
    print("numerics:", {k: v for k, v in out["numerics"].items() if k != "dtype_audit"})
    print(f"wrote {os.path.join(RES, 'identifiability_fim.json')} ({out['runtime_s']:.1f} s)")


if __name__ == "__main__":
    main()
