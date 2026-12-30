"""
Manuscript tables and key numbers, derived ONLY from benchmarks/results/*.json.

paper/main.tex and paper/supplementary.tex contain the rows produced here verbatim (each ROWS block in exactly one of
them); scripts/check_manuscript_consistency.py imports this module and fails if any generated row is missing from both
files or if any number of either file cannot be traced.

Usage: python3 scripts/optionb_manuscript_tables.py      (prints every table row and the key-number dictionary)
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "benchmarks", "results")

ORDER = ["fixed_conservative", "pid_baseline", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard",
         "mhe_qpcbf", "true_state_qpcbf", "full_state_rule", "mpc_n5"]
# neutral manuscript names (number + name), used in every table, figure and the text
NAMES = {"fixed_conservative": "1 Fixed conservative", "pid_baseline": "2 PID",
         "mhe_qpcbf_no_contact": "3a QP-CBF without contact", "continuous_mhe_p": "3b Continuous MHE-P",
         "mhe_p_cobble_guard": "3c MHE-P + cobble guard", "mhe_qpcbf": "4 MHE + QP-CBF",
         "true_state_qpcbf": "5 True-state QP-CBF", "full_state_rule": "6 Full-state rule", "mpc_n5": "7 MPC ($N_p=5$)"}
PAIRED_ROWS = [  # (regime, reference, other) shown in the paired-statistics table
    ("1", "mhe_qpcbf", "fixed_conservative"), ("1", "mhe_qpcbf", "mhe_qpcbf_no_contact"),
    ("1", "mhe_qpcbf", "mhe_p_cobble_guard"), ("1", "mhe_qpcbf", "mpc_n5"), ("1", "mhe_qpcbf", "true_state_qpcbf"),
    ("1", "mhe_qpcbf_no_contact", "mhe_p_cobble_guard"),
    ("2", "mhe_qpcbf", "fixed_conservative"), ("2", "mhe_qpcbf", "mhe_qpcbf_no_contact"),
    ("2", "mhe_qpcbf", "mhe_p_cobble_guard"), ("2", "mhe_qpcbf", "mpc_n5"), ("2", "mhe_qpcbf", "true_state_qpcbf"),
]


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def f(x, nd):
    s = f"{x:.{nd}f}"
    return "0" + s[2:] if s.startswith("-0") and float(s) == 0 else s


def t(x, nd):
    """table cell: f() with a typographic minus"""
    s = f(x, nd)
    return "$-$" + s[1:] if s.startswith("-") else s


def pfmt(p):
    """p-value: 3 significant digits in TeX scientific notation below 1e-3."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def mean_ep(c, key):
    return float(np.mean(np.asarray(c["per_episode"][key], dtype=float)))


# ---------------------------------------------------------------------------
def benchmark_rows(reg):
    """primary draw (5 noise seeds) with the second-draw success and regolith rate next to it"""
    C = load("optionb_benchmark.json")["regimes"][reg]["controllers"]
    D = load("optionb_benchmark_draw2.json")["regimes"][reg]["controllers"]
    rows = []
    for k in ORDER:
        c, d = C[k], D[k]
        r = c["regolith_rate_g_s"]
        rows.append(f"{NAMES[k]} & {f(c['success_rate_pct'], 1)} & {f(d['success_rate_pct'], 0)} & "
                    f"{f(c['p_fail_95_scenario_pct'], 2)} & {f(c['liftoff_free_pct'], 1)} & "
                    f"{f(c['stall_free_pct'], 1)} & {f(c['overtemp_free_pct'], 1)} & "
                    f"{f(r['mean_over_seeds'], 1)} ({f(r['sd_over_seeds'], 1)}) & {f(d['regolith_rate_g_s'], 1)} & "
                    f"{f(c['water_rate_g_s']['mean_over_seeds'], 1)} & {f(c['specific_energy_J_g']['mean_over_seeds'], 3)} & "
                    f"{f(c['P_elec_mean_W']['mean_over_seeds'], 0)} \\\\")
    return rows


def estimator_rows():
    """pooled grounded axle-load estimation RMSE (N) per controller: primary draw, then draw 2"""
    B, D = load("optionb_benchmark.json"), load("optionb_benchmark_draw2.json")
    rows = []
    for k in ORDER:
        rows.append(f"{NAMES[k]} & " + " & ".join(
            [f(B["regimes"][r]["controllers"][k]["N_hat_rmse_grounded_N_pooled"], 2) for r in ("1", "2")]
            + [f(D["regimes"][r]["controllers"][k]["N_hat_rmse_grounded_N"], 2) for r in ("1", "2")]) + " \\\\")
    return rows


def stability_rows():
    """controller ranking, primary draw against draw 2 (noise seed 7 in both)"""
    D = load("optionb_benchmark_draw2.json")["regimes"]
    rows = []
    for m, lab in (("success_rate_pct", "Strict success"), ("stall_steps", "Stall steps"),
                   ("regolith_rate_g_s", "Regolith rate"), ("water_rate_g_s", "Water rate"), ("T_s_max_K", "Peak temperature"),
                   ("specific_energy_J_g", "In-cut specific energy")):
        rows.append(f"{lab} & " + " & ".join(f"{f(D[r]['ranking_stability'][m][q], 3)}" for r in ("1", "2")
                                             for q in ("spearman_rho", "kendall_tau")) + " \\\\")
    return rows


def timing_rows():
    B = load("optionb_benchmark.json")
    rows = []
    for k in ORDER:
        cells = []
        for reg in ("1", "2"):
            t = B["regimes"][reg]["controllers"][k]["compute"]
            cells += [f(t["ms_per_batch_step_mean"], 3), f(t["ms_per_env_step_mean"], 4),
                      f(t["ms_per_single_robot_step_mean"], 3)]
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + " \\\\")
    return rows


def mcnemar_exact(b, c):
    """two-sided exact McNemar p-value (binomial, p = 1/2)"""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)


def liftoff_mcnemar(reg, ref, oth):
    """lift-off as an occurrence: scenarios (majority of five seeds) in which only the reference / only the other
    controller stays free of lift-off, with the unadjusted exact McNemar p-value (outside the Holm family)"""
    C = load("optionb_benchmark.json")["regimes"][reg]["controllers"]
    a, b = [(np.asarray(C[k]["per_episode"]["liftoff_steps"], dtype=float).reshape(5, 50) == 0).sum(0) >= 3 for k in (ref, oth)]
    n_b, n_c = int((a & ~b).sum()), int((b & ~a).sum())
    return n_b, n_c, mcnemar_exact(n_b, n_c)


def paired_rows():
    P = load("optionb_paired_stats.json")
    rows = []
    for reg, ref, oth in PAIRED_ROWS:
        d = P["regimes"][reg][ref][oth]
        m = d["success_mcnemar_exact_majority"]
        cells = [f"R{reg}", f"{NAMES[ref].split(' ')[0]} vs {NAMES[oth].split(' ')[0]}",
                 f"{m['ref_only_success_b']}/{m['other_only_success_c']}", pfmt(m["p_holm"])]
        lo_b, lo_c, lo_p = liftoff_mcnemar(reg, ref, oth)
        for met, nd in (("regolith_rate_g_s", 1), ("specific_energy_J_g", 3)):
            x = d[met]
            lo, hi = x["hodges_lehmann_95ci"]
            cells.append(f"{t(x['hodges_lehmann_estimate'], nd)} [{t(lo, nd)}, {t(hi, nd)}]"
                         + ("\\tn{n}" if x["practically_negligible"] else ""))
            cells.append(pfmt(x["p_holm"]))
            if met == "regolith_rate_g_s":
                cells += [f"{lo_b}/{lo_c}", pfmt(lo_p)]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def crosscheck_rows():
    J = load("multibody_crosscheck.json")
    rows = []
    for key, lab in (("A_regime1_cobble_emergency_retraction", "A: R1 \\#26, 3c"),
                     ("B_regime2_sustained_warm_rim_cut", "B: R2 \\#32, 4")):
        c = J["trajectories"][key]["multibody"]["free_6dof"]
        a = c["travel_distance_attribution"]
        rows.append(f"{lab} & {f(c['pitch_pearson_r'], 3)} & {f(c['pitch_rmse_deg'], 3)} & {f(c['wheel_slip']['rmse'], 3)} & "
                    f"{f(c['axle_load_rmse_N']['both'], 1)} & {c['multibody_only']['axle_airborne_steps']}/{c['batched_wheel_liftoff_steps']} & "
                    f"{t(a['batched_distance_m'], 2)} & {t(a['multibody_distance_m'], 2)} \\\\")
    return rows


def batch_rows():
    J = load("multibody_crosscheck.json")["batch_validation"]
    rows = []
    for r in J["rows"]:
        rows.append(f"R{r['regime']} \\#{r['scenario']}, 4 & {f(r['pitch_pearson_r'], 3)} & {f(r['pitch_rmse_deg'], 3)} & "
                    f"{f(r['slip_rmse'], 3)} & {f(r['axle_load_rmse_N'], 1)} & "
                    f"{r['airborne_steps_multibody']}/{r['liftoff_steps_batched']} & {t(r['distance_m_batched'], 2)} & "
                    f"{t(r['distance_m_multibody'], 2)} \\\\")
    return rows


DOWN, UP = "down_cutting_mirror_pair", "up_cutting_mirror_pair"


def direction_ranges():
    """per delta: range over depth and cohesion of -k_vertical/k_theta (positive = destabilising) for both senses"""
    J = load("optionb_resultant_angle_sensitivity.json")
    out = {}
    for d in J["deltas_deg"]:
        key = f"delta_{d:.0f}_deg"
        pts = [p for c in J["sensitivity"].values() for p in c[key]]
        out[key] = {s: [g([p[s]["destabilising_ratio_to_k_theta"] for p in pts]) for g in (min, max)] for s in (DOWN, UP)}
        out[key]["sign_mm"] = 1000 * J["down_cutting_vertical_sign_change_depth_m"][key]
    return out


def direction_rows():
    rows = []
    for key, r in direction_ranges().items():
        rows.append(f"\\ang{{{key.split('_')[1]}}} & {f(r['sign_mm'], 1)} & {t(r[DOWN][0], 2)} to {t(r[DOWN][1], 2)} & "
                    f"{t(r[UP][0], 2)} to {t(r[UP][1], 2)} \\\\")
    return rows


def openloop_rows():
    """open-loop runs; a diverging run stops at the end of the control step in which the pitch passes 20 deg. Without a
    stall limit the pitch of a run can grow without bound inside that last step: such an end-of-run pitch (above 90 deg)
    is not a physical attitude and is printed as '--' with footnote b."""
    J = load("optionb_resultant_angle_sensitivity.json")
    rows = []
    for o in J["open_loop_pitch_depth_loop"]:
        p = o["pitch_max_deg"]
        rows.append(f"{'Down' if o['sense'] == DOWN else 'Up'}-cutting, {f(o['cohesion_Pa'] / 1000, 2)} & "
                    f"{f(o['duration_s'], 2)} & {f(p, 2) if abs(p) <= 90.0 else '--' + chr(92) + 'tn{b}'} & "
                    f"{'diverges' if o['diverged'] else 'bounded'} \\\\")
    return rows


def conservation_rows():
    A = load("thermal_conservation_audit.json")
    rows = []
    for key, lab in (("hot_column_gate2", "Hot, stationary"), ("hot_column_regime2_advective", "Hot, advective (R2)"),
                     ("cold_column_regime1_operational_advective", "Cold, advective (R1)"),
                     ("cold_column_regime1_operational_stationary_5s", "Cold, stationary")):
        a = A[key]
        z = lambda x: "0" if x == 0 else f"${sci(x)}$"
        rows.append(f"{lab} & {f(a['T0_K'], 1)} & {f(a['q_surface_W_m2'] / 1000, 0)} & {f(a['duration_s'], 0)} & "
                    f"{z(a['mass_residual_kg_per_footprint'])} & {z(a['energy_residual_pct'])} & "
                    f"{f(a['T_surface_final_K'], 1)} & {z(a['escaped_vapor_kg_per_m2'])} \\\\")
    return rows


def fim_rows():
    F = load("identifiability_fim.json")["cases"]
    rows = []
    for p, plab in (("pulse_0p15s", "0.15~s pulse"), ("dwell_3s", "3~s dwell")):
        for k, klab in (("single_depth", "single depth"), ("multi_depth", "multi-depth")):
            c = F[p]["installed"][k]
            ev = c["eigenvalues_descending"]
            cr = c["crlb_relative_pct"]
            crs = " & ".join("unbounded" if v is None else f(v, 1) for v in cr)
            kap = f"{c['condition_number']:.3g}" if c["rank"] == 3 else "--"
            if c["rank"] == 3:
                m, e = f"{c['condition_number']:.2e}".split("e")
                kap = f"${m}\\times10^{{{int(e)}}}$"
            lam3 = f"${sci(ev[2])}$" if c["rank"] == 3 else "0\\tn{c}"
            rows.append(f"{plab}, {klab} & {c['rank']} & ${sci(ev[0])}$ & ${sci(ev[1])}$ & {lam3} & "
                        f"{kap} & {crs} \\\\")
    return rows


def sci(x):
    m, e = f"{x:.2e}".split("e")
    e = int(e)
    return m if e == 0 else f"{m}\\times10^{{{e}}}"


def shallow_rows(reg):
    """Controllers 3c, 4 and 7 at the nominal depth reference and at the shallow reference of controller 1,
    min(0.35 d_target, 15 mm); McNemar (majority of five seeds) against controller 1 for the shallow runs (control-law
    effect) and shallow against nominal (operating-point effect), Holm-adjusted within each family"""
    S = load("optionb_shallow_ref.json")
    G, D = S["regimes"][reg], S["draw2"]["regimes"][reg]
    cell = lambda c, d: (f"{f(c['success_rate_pct'], 1)} & {f(d['success_rate_pct'], 0)} & {f(c['liftoff_free_pct'], 1)} & "
                         f"{f(c['stall_free_pct'], 1)} & {f(c['overtemp_free_pct'], 1)} & "
                         f"{f(c['regolith_rate_g_s']['mean_over_seeds'], 1)} & {f(c['water_rate_g_s']['mean_over_seeds'], 1)}")
    rows = [f"{NAMES['fixed_conservative']} & shallow & {cell(G['fixed_conservative'], D['fixed_conservative'])} & -- & -- & -- & -- \\\\"]
    for k in S["controllers"]:
        rows.append(f"{NAMES[k]} & nominal & {cell(G['nominal'][k], D['nominal'][k])} & -- & -- & -- & -- \\\\")
        a = G["control_law_effect"]["comparisons"][k]["success_mcnemar_exact_majority"]
        b = G["operating_point_effect"]["comparisons"][k]["success_mcnemar_exact_majority"]
        rows.append(f"{NAMES[k]} & shallow & {cell(G['shallow'][k], D['shallow'][k])} & "
                    f"{a['ref_only_success_b']}/{a['other_only_success_c']} & {pfmt(a['p_holm'])} & "
                    f"{b['ref_only_success_b']}/{b['other_only_success_c']} & {pfmt(b['p_holm'])} \\\\")
    return rows


def audit_rows():
    """Per-episode axle-load observer error above the 10.5 N requirement (episodes of 250, largest episode
    RMSE), QP/MPC fallback share, MPC solver failures and episodes that violate the true 17.5 N axle-load barrier"""
    B = load("optionb_benchmark.json")
    rows = []
    for k in ORDER:
        cells = []
        for reg in ("1", "2"):
            c = B["regimes"][reg]["controllers"][k]
            o, v = c["observer_rmse_gt_requirement"], c["true_barrier_violation"]
            cells += [str(o["episodes_total"]), f(o["max_episode_rmse_N"], 2), f(100.0 * c["fallback"]["fallback_frac"], 2),
                      str(c["solver_failure_steps_total"]), str(v["episodes_total"])]
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + " \\\\")
    return rows


def fim60_rows():
    """One sample per depth (the end-of-dwell sample used in Table fim) against the full 60 Hz telemetry
    of the 3 s dwell, with the counterfactual tau_tc = 0 and the installed 2.0 s lag, for three sensor-noise models"""
    F = load("identifiability_fim.json")["full_telemetry_60hz"]["cases"]
    noise = {"white": "white", "installed_drift": "installed drift", "bias_drift": "bias + drift"}
    rows = []
    sel = [("one_sample_per_depth", "single_depth", "white"), ("full_60hz", "single_depth", "white"),
           ("one_sample_per_depth", "multi_depth", "white")] + [("full_60hz", "multi_depth", n) for n in noise]
    for tel, des, nz in sel:
        for tau in ("tau_tc_0s", "tau_tc_2s"):
            c = F[tel][tau][des][nz]
            crs = " & ".join("unbounded" if v is None else f(v, 1) for v in c["crlb_relative_pct"])
            kap = "--"
            if c["rank"] == 3:
                m, e = f"{c['condition_number']:.2e}".split("e")
                kap = f"${m}\\times10^{{{int(e)}}}$"
            rows.append(f"{'One sample' if tel.startswith('one') else 'Full 60~Hz'}, {des.split('_')[0]} & {noise[nz]} & "
                        f"{tau[7]} & {c['rank']} & {kap} & {crs} \\\\")
    return rows


def fcreplay_rows():
    """Controller 1 replayed in MuJoCo (yaw-locked) on the batch scenarios, means over the five runs per
    regime (r: mean, with the minimum in the text)"""
    J = load("multibody_crosscheck.json")["fixed_conservative_replay"]
    rows = []
    for reg in ("1", "2"):
        R = [r for r in J["rows"] if str(r["regime"]) == reg]
        m = lambda q: float(np.mean([r[q] for r in R]))
        rows.append(f"R{reg}, 1 ({len(R)} runs) & {f(J['per_regime'][reg]['pitch_pearson_r_mean'], 3)} & "
                    f"{f(J['per_regime'][reg]['pitch_rmse_deg_mean'], 3)} & {f(m('slip_rmse'), 3)} & "
                    f"{f(J['per_regime'][reg]['axle_load_rmse_N_mean'], 2)} & "
                    f"{J['per_regime'][reg]['airborne_steps_multibody_total']}/{J['per_regime'][reg]['liftoff_steps_batched_total']} & "
                    f"{t(m('distance_m_batched'), 2)} & {t(m('distance_m_multibody'), 2)} \\\\")
    return rows


def scale_rows(reg):
    """success, lift-off-free share and regolith rate of all nine controllers at the three cohesion multipliers"""
    pts = load("optionb_scale_transfer_sensitivity.json")["regimes"][reg]["points"]
    rows = []
    for k in ORDER:
        cells = [f(pts[m][k]["summary"][q], nd) for q, nd in (("success_rate_pct", 0), ("liftoff_free_pct", 0),
                                                              ("regolith_rate_g_s", 0)) for m in ("0.3", "1.0", "3.0")]
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + " \\\\")
    return rows


def rank_rows():
    """controller-ranking correlation between multipliers with bootstrap CI, and tie-tolerant (> 2 %) flips"""
    S = load("optionb_scale_transfer_sensitivity.json")
    rows = []
    for reg in ("1", "2"):
        A = S["regimes"][reg]["analysis"]
        for m, lab in (("success_rate_pct", "success"), ("regolith_rate_g_s", "regolith rate"),
                       ("water_rate_g_s", "water rate")):
            rho = A["spearman_controller_ranking"][m]
            cells = [f"R{reg}, {lab}"]
            for pair in ("x0.3_vs_x1.0", "x1.0_vs_x3.0", "x0.3_vs_x3.0"):
                lo, hi = rho[pair]["bootstrap"]["ci95"]
                cells.append(f"{t(rho[pair]['value'], 3)} [{t(lo, 2)}, {t(hi, 2)}]")
            cells.append(str(A["rank_flips_tie_tolerant"][m]["n_flips"]))
            rows.append(" & ".join(cells) + " \\\\")
    return rows


def thermal_rows():
    """every constant of thermal_constants.json"""
    T = load("thermal_constants.json")
    k, col, adv = T["metzger_coefficients"], T["column"], T["advective_column"]
    e = lambda x: f"\\num{{{x:.6g}}}"
    return [f"Sticking coefficient $\\alpha_s$; pore diameter $d_p$ & {f(T['alpha_s'], 1)}; \\SI{{{T['d_p_m'] * 1e6:.0f}}}{{\\micro m}} ($r_p = \\SI{{{T['r_p_m'] * 1e6:.0f}}}{{\\micro m}}$) \\\\",
            f"Porosity $\\nu$; tortuosity $\\tau_p$ & {f(T['porosity'], 2)}; {f(T['tortuosity'], 1)} \\\\",
            f"Latent heat $L_s$; ice density & \\SI{{{T['L_s_J_per_kg'] / 1e6:.2f}e6}}{{J/kg}}; \\SI{{{T['rho_ice_kg_m3']:.0f}}}{{kg/m^3}} \\\\",
            f"Specific heat, regolith; ice & \\SI{{{T['cp_regolith_J_kgK']:.0f}}}{{J/(kg.K)}}; \\SI{{{T['cp_ice_J_kgK']:.0f}}}{{J/(kg.K)}} \\\\",
            f"Density $\\rho_s$, $\\rho_d$; scale $H$ & \\SI{{{T['rho_surface_kg_m3']:.0f}}}{{kg/m^3}}, \\SI{{{T['rho_deep_kg_m3']:.0f}}}{{kg/m^3}}; \\SI{{{f(T['density_scale_H_m'], 2)}}}{{m}} \\\\",
            f"Conductivity $k_s$, $k_d$ & \\SI{{{T['k_surface_W_mK'] * 1e4:.1f}e-4}}{{W/(m.K)}}, \\SI{{{T['k_deep_W_mK'] * 1e3:.1f}e-3}}{{W/(m.K)}} \\\\",
            f"Radiative coefficient; ice-bridge factor & \\SI{{1e-11}}{{W/(m.K^4)}}; {f(T['ice_bridge_conductivity_factor'], 1)} \\\\",
            f"Metzger $k_1$, $k_2$, $k_3$ & {e(k['k1'])}, {e(k['k2'])}, {e(k['k3'])} \\\\",
            f"Metzger $k_4$, $k_5$, $k_6$ & {e(k['k4'])}, {e(k['k5'])}, {e(k['k6'])} \\\\",
            f"Metzger $k_7$, $k_8$, $k_9$ & {e(k['k7'])}, {e(k['k8'])}, {e(k['k9'])} \\\\",
            f"Pore-gas pressure floor $P_0$ & \\SI{{{T['P0_Pa']:.3f}}}{{Pa}} \\\\",
            f"Vapor-pressure law: lower limit & \\SI{{{T['murphy_koop_T_min_K']:.0f}}}{{K}} \\\\",
            f"Melt guard; triple-point pressure & \\SI{{{T['T_melt_K']:.2f}}}{{K}}; \\SI{{{T['P_triple_Pa']:.1f}}}{{Pa}} \\\\",
            f"Molar mass; gas constant & \\SI{{{T['M_H2O_kg_per_mol']:.6f}}}{{kg/mol}}; \\SI{{{T['R_J_per_mol_K']:.3f}}}{{J/(mol.K)}} \\\\",
            f"Column & {col['n_z']} cells, \\SI{{{f(col['total_depth_m'], 1)}}}{{m}}, stretch {f(col['stretch_factor'], 1)}, {col['n_subcycles']} sub-cycles \\\\",
            f"Heat fractions $\\eta_{{\\mathrm{{cut}}}}$, $\\eta_{{\\mathrm{{slide}}}}$; footprint & {f(T['eta_cut'], 2)}, {f(T['eta_slide'], 2)}; \\SI{{{f(T['contact_area_m2'], 2)}}}{{m^2}} \\\\",
            f"Footprint length $L_{{\\mathrm{{foot}}}}$; min.\\ speed for credit & \\SI{{{adv['L_foot_m']:.4f}}}{{m}}; \\SI{{{f(T['excavation_credit_omega_min_rad_s'], 1)}}}{{rad/s}} \\\\"]


def terra_rows():
    """every Bekker / Janosi-Hanamoto parameter of rover_terramechanics_params.json"""
    J = load("rover_terramechanics_params.json")
    w, b, s, st = J["wheel"], J["bekker"], J["wheel_soil_shear"], J["static_reference"]
    return [f"Wheels: $r$, $b$ & {w['count']} $\\times$ \\SI{{{f(w['radius_m'], 2)}}}{{m}}, \\SI{{{f(w['width_m'], 2)}}}{{m}} \\\\",
            f"Wheelbase $L_w$; half track & \\SI{{{f(w['wheelbase_m'], 2)}}}{{m}}; \\SI{{{f(w['track_half_width_m'], 2)}}}{{m}} \\\\",
            f"$k_c$; $k_\\phi$ & \\SI{{{b['k_c_N_m_np1']:.0f}}}{{N/m^2}}; \\SI{{{b['k_phi_N_m_np2']:.0f}}}{{N/m^3}} \\\\",
            f"Exponent $n$; $k_c + bk_\\phi$ & {b['n']:.0f}; \\SI{{{b['K_bekker_k_c_plus_b_k_phi_N_m2']:.0f}}}{{N/m^2}} \\\\",
            f"Wheel--soil $c_w$; $\\phi_w$; $K$ & \\SI{{{s['c_wheel_Pa']:.0f}}}{{Pa}}; \\ang{{{s['phi_wheel_deg']:.0f}}}; \\SI{{{s['K_shear_m'] * 1000:.0f}}}{{mm}} \\\\",
            f"Static sinkage; axle stiffness $k_f = k_r$ & \\SI{{{st['z_f'] * 1000:.2f}}}{{mm}}; \\SI{{{st['k_f']:.0f}}}{{N/m}} \\\\",
            f"Pitch damping ratio $\\zeta$ & {f(J['contact_damping']['pitch_damping_ratio'], 1)} \\\\",
            f"Cutting: $\\alpha$; $\\delta$; nominal $\\phi$ & \\ang{{{J['cutting_soil_model']['alpha_deg']:.0f}}}; \\ang{{{J['cutting_soil_model']['delta_deg']:.0f}}}; \\ang{{{J['cutting_soil_model']['phi_deg']:.0f}}} \\\\"]


def exponent(depths, forces):
    """endpoint power-law exponent F ~ d^n between the shallowest and deepest depth"""
    return math.log(forces[-1] / forces[0]) / math.log(depths[-1] / depths[0])


def calibration_numbers():
    lf, cal = load("longfox_crosscheck.json"), load("calibration_report.json")
    d = lf["depths_m"]
    ms = cal["manuscript_summary"]
    two = cal["holdout_prediction"]["all_depths_descriptive"]["predicted_N"]
    return {"n_measured": exponent(d, lf["measured_mean_N"]), "n_lf_betastar": exponent(d, lf["predicted_N"]),
            "n_lf_fixed": exponent(d, lf["fixed_beta"]["predicted_N"]), "n_two_point": exponent(d, two),
            "beta_star_mean": ms["beta_star_deg_mean"], "R2": ms["fit_set"]["R2"], "RMSE": ms["fit_set"]["RMSE_N"],
            "maxmean": [ms["measured_max_over_mean_force_ratio"][k] for k in ("30mm", "50mm", "70mm")]}


def calibration_rows():
    lf, cal = load("longfox_crosscheck.json"), load("calibration_report.json")
    ms = cal["manuscript_summary"]
    two = cal["holdout_prediction"]["all_depths_descriptive"]
    rows = []
    tags = ("fit", "held out", "fit")
    for i, (dm, k) in enumerate(zip(lf["depths_m"], ("30mm", "50mm", "70mm"))):
        rows.append(f"{dm * 1000:.0f}~mm & {f(lf['measured_mean_N'][i], 2)} & {f(ms['measured_max_over_mean_force_ratio'][k], 2)} & "
                    f"{f(lf['fixed_beta']['predicted_N'][i], 2)} ({t(lf['fixed_beta']['relative_error_pct'][i], 1)}) & "
                    f"{f(lf['predicted_N'][i], 2)} ({t(lf['relative_error_pct'][i], 1)}) & "
                    f"{f(two['predicted_N'][i], 2)} ({t(two['relative_error_pct'][i], 1)}, {tags[i]}) & "
                    f"{f(ms['beta_star_deg'][k], 2)} \\\\")
    c = calibration_numbers()
    rows.append(f"$n$ in $F\\propto d^{{n}}$ & {f(c['n_measured'], 2)} & -- & {f(c['n_lf_fixed'], 2)} & "
                f"{f(c['n_lf_betastar'], 2)} & {f(c['n_two_point'], 2)} & -- \\\\")
    return rows


def bound_rows():
    """closed-form cobble-survival bound, Eq. (cobble), by cobble factor k"""
    cf = load("optionb_cobble_bound_check.json")["closed_form"]
    rows = []
    for k, r in cf["by_cobble_factor"].items():
        rows.append(f"{f(float(k), 2)} & {f(r['tau0_max_Nm'], 1)} & {f(r['cobble_torque_Nm'], 1)} & "
                    f"{f(r['required_pre_cobble_axle_load_N'], 1)} & {f(100.0 * r['reserve_fraction_of_W_per_axle_pair'], 1)} \\\\")
    return rows


def thermal_r2_rows():
    """Regime 2 thermal and vapor outcomes (Regime 1 vapor masses lie below the Murphy-Koop validity floor and are
    not reported)"""
    B = load("optionb_benchmark.json")
    C = B["regimes"]["2"]["controllers"]
    rows = []
    for k in ORDER:
        c = C[k]
        rows.append(f"{NAMES[k]} & {f(c['T_s_max_K']['mean_over_seeds'], 1)} & {f(c['T_s_max_K']['max_over_all_episodes'], 1)} & "
                    f"{f(c['escaped_water_mg']['mean_over_seeds'], 3)} & {f(c['escaped_water_mg']['median_over_scenarios'], 3)} & "
                    f"{f(c['P_v_max_Pa']['max_over_all_episodes'], 2)} & {c['overtemp_limit_episodes_total']} & "
                    f"{c['overburden_episodes_total']} & {c['melt_episodes']['total_of_250']} \\\\")
    return rows


# ---------------------------------------------------------------------------
# controller 4-RG (optionb_reference_governor.json), its MuJoCo replay (multibody_crosscheck_rg.json) and the
# bounded-envelope experimental anchor (experimental_envelope_anchor.json)
RGK = "mhe_qpcbf_rg"
RG_COMP = ["fixed_conservative", "mhe_qpcbf", "mhe_qpcbf_shallow"]
RG_NAMES = {"fixed_conservative": NAMES["fixed_conservative"], "mhe_qpcbf": NAMES["mhe_qpcbf"],
            "mhe_qpcbf_shallow": "4-shallow", RGK: "4-RG"}
_yn = lambda b: "yes" if b else "no"


def _rg_block(J, reg, draw2=False):
    """(4-RG summary, comparator summaries, paired comparisons, McNemar key) of one regime and draw"""
    G = J["draw2"]["regimes"][reg] if draw2 else J["regimes"][reg]
    return G[RGK], G["comparator_headlines"], G["paired_vs_comparators"], \
        ("success_mcnemar_exact" if draw2 else "success_mcnemar_exact_majority")


def pfmt3(p):
    """p-value: 3 decimals at or above 0.1, else 3 significant digits (TeX scientific notation below 1e-3)"""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 0.1:
        return f"{p:.3f}"
    if p >= 1e-3:
        return f"{p:.3g}"
    return pfmt(p)


def _hl(x, nd):
    lo, hi = x["hodges_lehmann_95ci"]
    return f"{t(x['hodges_lehmann_estimate'], nd)} [{t(lo, nd)}, {t(hi, nd)}]"


def scenario_pfail95(success):
    """one-sided 95 % Clopper-Pearson upper bound (%) on the scenario failure probability; a scenario fails if any of its
    noise seeds fails (rows: seeds, columns: scenarios)"""
    from scipy.stats import beta
    fail = int((np.asarray(success, dtype=float).reshape(-1, 50) < 0.5).any(0).sum())
    return 100.0 if fail == 50 else 100.0 * float(beta.ppf(0.95, fail + 1, 50 - fail))


def rg_side(reg):
    """p_fail95, regolith rate and in-cut specific energy (mean over episodes) of 4-RG and its comparators, primary draw"""
    J = load("optionb_reference_governor.json")
    B = load("optionb_benchmark.json")["regimes"][reg]["controllers"]
    S = load("optionb_shallow_ref.json")["regimes"][reg]["shallow"]["mhe_qpcbf"]
    out = {}
    for k, c in (("fixed_conservative", B["fixed_conservative"]), ("mhe_qpcbf", B["mhe_qpcbf"]), ("mhe_qpcbf_shallow", S)):
        out[k] = (c["p_fail_95_scenario_pct"], c["regolith_rate_g_s"]["mean_over_seeds"], c["specific_energy_J_g"]["mean_over_seeds"])
    pe = J["regimes"][reg][RGK]["per_episode"]
    flat = lambda q: np.asarray(pe[q], dtype=float).reshape(-1)
    out[RGK] = (scenario_pfail95(pe["success"]), float(flat("regolith_rate_g_s").mean()), float(flat("specific_energy_J_g").mean()))
    return out


def rg_rows(reg):
    """4-RG against controller 1, controller 4 and 4-shallow: primary draw (5 noise seeds) with the draw-2 success and
    water rate; McNemar (majority of five seeds) and Hodges-Lehmann water-rate difference, 4-RG minus comparator,
    Holm-adjusted within the 27-test family of the regime"""
    J = load("optionb_reference_governor.json")
    rg, comp, pv, mk = _rg_block(J, reg)
    rg2, comp2, _, _ = _rg_block(J, reg, draw2=True)
    side = rg_side(reg)
    rows = []
    for k in RG_COMP + [RGK]:
        c, d = (rg, rg2) if k == RGK else (comp[k], comp2[k])
        cells = [RG_NAMES[k], f(c["success_rate_pct"], 1), f(d["success_rate_pct"], 0), f(side[k][0], 2), f(c["liftoff_free_pct"], 1),
                 f(c["stall_free_pct"], 1), f(c["overtemp_free_T_safe_pct"], 1),
                 f(c["throughput_g_s_mean"], 1), f(d["throughput_g_s_mean"], 1), f(side[k][1], 1), f(side[k][2], 3)]
        if k == RGK:
            cells += ["--"] * 4
        else:
            m, w = pv[k][mk], pv[k]["water_rate_g_s"]
            cells += [f"{m['ref_only_success_b']}/{m['other_only_success_c']}", pfmt3(m["p_holm"]), _hl(w, 1), pfmt3(w["p_holm"])]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def rg_d2_rows():
    """draw 2 (noise seed 7): 4-RG minus each comparator, exact McNemar on scenario success and Hodges-Lehmann
    differences of water rate, lift-off steps and stall steps, Holm-adjusted within the regime's 27-test family"""
    J = load("optionb_reference_governor.json")
    rows = []
    for reg in ("1", "2"):
        _, _, pv, mk = _rg_block(J, reg, draw2=True)
        for k in RG_COMP:
            m = pv[k][mk]
            cells = [f"R{reg}", RG_NAMES[k], f"{m['ref_only_success_b']}/{m['other_only_success_c']}", pfmt3(m["p_holm"])]
            for q in ("water_rate_g_s", "stall_steps"):
                cells += [_hl(pv[k][q], 1), pfmt3(pv[k][q]["p_holm"])]
            rows.append(" & ".join(cells) + " \\\\")
    return rows


def rg_primary_rows():
    """primary draw: 4-RG minus each comparator for lift-off steps, stall steps and peak temperature (HL, Holm)"""
    J = load("optionb_reference_governor.json")
    rows = []
    for reg in ("1", "2"):
        _, _, pv, _ = _rg_block(J, reg)
        for k in RG_COMP:
            cells = [f"R{reg}", RG_NAMES[k]]
            for q in ("stall_steps", "T_s_max_K", "specific_energy_J_g"):
                nd = 3 if q == "specific_energy_J_g" else 1
                cells += [_hl(pv[k][q], nd) + ("\\tn{n}" if pv[k][q]["practically_negligible"] else ""), pfmt3(pv[k][q]["p_holm"])]
            rows.append(" & ".join(cells) + " \\\\")
    return rows


def rg_audit_rows():
    """observer, fallback and barrier audit of 4-RG and its comparators on both draws"""
    J = load("optionb_reference_governor.json")
    rows = []
    for reg in ("1", "2"):
        for d2 in (False, True):
            rg, comp, _, _ = _rg_block(J, reg, draw2=d2)
            for k in RG_COMP + [RGK]:
                a = (rg if k == RGK else comp[k])["a12_audit"]
                rows.append(f"R{reg} & {'D2' if d2 else 'Primary'} & {RG_NAMES[k]} & {a['episodes_observer_rmse_gt_10p5N']} & "
                            f"{f(a['max_episode_observer_rmse_N'], 2)} & {f(a['fallback_pct'], 3)} & "
                            f"{a['fallback_max_consecutive_steps']} & {a['solver_failure_steps']} & {a['qp_infeasible_steps']} & "
                            f"{a['true_17p5N_violation_episodes']} & {a['true_17p5N_violation_steps']} \\\\")
    return rows


def rg_depth_rows():
    """online depth reference of 4-RG: softer (cohesion <= scenario median) and harder half of the scenarios (post hoc)"""
    J = load("optionb_reference_governor.json")
    rows = []
    for reg in ("1", "2"):
        for d2 in (False, True):
            a = _rg_block(J, reg, draw2=d2)[0]["depth_adaptation"]
            for grp, lab in (("easy", "softer half"), ("hard", "harder half"), ("all", "all")):
                g = a[grp]
                rows.append(f"R{reg} & {'D2' if d2 else 'Primary'} & {lab} & {g['n_episodes']} & {f(g['d_ref_mean_mm'], 2)} & "
                            f"{f(g['d_ref_p10_mm'], 2)} & {f(g['d_ref_median_mm'], 2)} & {f(g['d_ref_p90_mm'], 2)} & "
                            f"{f(g['d_ref_mean_over_d_target'], 3)} & {f(g['time_at_floor_pct'], 1)} \\\\")
    return rows


def rg_activity_rows():
    """governor modes, margin and back-off triggers (shares of the back-off steps on which each margin binds)"""
    J = load("optionb_reference_governor.json")
    rows = []
    for reg in ("1", "2"):
        for d2 in (False, True):
            r = _rg_block(J, reg, draw2=d2)[0]
            g, a = r["governor_activity"], r["depth_adaptation"]
            rows.append(f"R{reg} & {'D2' if d2 else 'Primary'} & {f(100 * g['gov_backoff_frac'], 1)} & {f(100 * g['gov_recover_frac'], 1)} & "
                        f"{f(100 * g['gov_hold_frac'], 1)} & {f(g['gov_m_mean'], 3)} & {f(g['gov_m_min'], 3)} & "
                        f"{f(100 * g['gov_backoff_trigger_T_frac'], 1)} & {f(100 * g['gov_backoff_trigger_tau_frac'], 1)} & "
                        f"{f(100 * g['gov_backoff_trigger_omega_frac'], 1)} & {f(100 * g['gov_backoff_trigger_contact_frac'], 1)} & "
                        f"{f(100 * g['gov_backoff_trigger_clamp_only_frac'], 1)} & {f(g['boom_depth_mean_mm'], 2)} & "
                        f"{t(a['spearman_episode_mean_d_ref_vs_cohesion'], 3)} & {a['episodes_with_constant_d_ref']} \\\\")
    return rows


def _mb_cells(lab, s):
    return (f"{lab} & {s['n_replayed']} & {f(s['pitch_pearson_r_mean'], 3)} & {f(s['pitch_pearson_r_min'], 3)} & "
            f"{f(s['pitch_rmse_deg_mean'], 3)} & {f(s['axle_load_rmse_N_mean'], 2)} & "
            f"{s['airborne_episodes_multibody']} & {s['liftoff_episodes_batched']} \\\\")


def mbsum_rows():
    """MuJoCo summary on the five batch scenarios per regime (noise seed 7): controllers 1 and 4 (multibody_crosscheck.json,
    re-summarised read-only) and 4-RG; for Regime 1 also every 4-RG replay including its batched lift-off scenarios"""
    M = load("multibody_crosscheck_rg.json")
    ref, P = M["reference_replays_same_batch_scenarios"], M["per_regime"]
    P2 = load("multibody_crosscheck_rg2.json")["per_regime"]
    rows = []
    for reg in ("1", "2"):
        rows.append(_mb_cells(f"R{reg}, {NAMES['fixed_conservative']}", ref["fixed_conservative"][reg]))
        rows.append(_mb_cells(f"R{reg}, {NAMES['mhe_qpcbf']}", ref["mhe_qpcbf"][reg]))
        rows.append(_mb_cells(f"R{reg}, 4-RG", P[reg]["batch_scenarios"]))
        if P[reg]["all_replayed"]["n_replayed"] > P[reg]["batch_scenarios"]["n_replayed"]:
            rows.append(_mb_cells(f"R{reg}, 4-RG incl.\\ lift-off scenarios", P[reg]["all_replayed"]))
        rows.append(_mb_cells(f"R{reg}, 4-RG2" + (" incl.\\ lift-off scenario" if P2[reg]["all_replayed"]["n_replayed"] > 5 else ""), P2[reg]["all_replayed"]))
    return rows


def mbrg_rows(name="multibody_crosscheck_rg.json"):
    """every 4-RG (or 4-RG2) MuJoCo replay (yaw-locked, noise seed 7)"""
    M = load(name)
    rows = []
    for r in M["rows"]:
        rows.append(f"R{r['regime']} \\#{r['scenario']} ({'batch' if r['selected_as'] == 'batch' else 'lift-off'}) & "
                    f"{f(r['pitch_pearson_r'], 3)} & {f(r['pitch_rmse_deg'], 3)} & {f(r['slip_rmse'], 3)} & "
                    f"{f(r['axle_load_rmse_N'], 2)} & {r['airborne_steps_multibody']}/{r['liftoff_steps_batched']} & "
                    f"{t(r['distance_m_batched'], 2)} & {t(r['distance_m_multibody'], 2)} & {f(r['d_ref_mean_mm'], 1)} & "
                    f"{f(r['batched_min_axle_load_N'], 1)} \\\\")
    return rows


def _anchor():
    return load("experimental_envelope_anchor.json")["part_a_proctor_2021_blade_force_envelope"]


ANCHOR_RANGES = {"primary_1520_1940": "1520--1940", "grc3b_min_max_1486_1918": "1486--1918"}


def anchor_rows():
    """main text: published maxima with their instrument uncertainty against the range of the unfitted model, and the
    ratio |F_z|/F_x with the blade friction angle that would reproduce the published ratio"""
    A = _anchor()
    E, R = A["density_ranges"]["primary_1520_1940"]["by_rake"], A["force_ratio_vs_delta"]["by_rake"]
    rows = []
    for rake in ("10", "20", "30"):
        x, m, r = E[rake], A["source"]["measured"][rake], R[rake]
        q = x["abs_Fz_over_Fx"]
        rows.append(f"\\ang{{{rake}}} & {f(x['F_x_N']['min'], 0)}--{f(x['F_x_N']['max'], 0)} & {f(m['F_x_max_N'], 0)} $\\pm$ {f(m['F_x_unc_N'], 1)} & "
                    f"{t(x['F_z_N']['min'], 0)} to {t(x['F_z_N']['max'], 0)} & {t(m['F_z_max_N'], 0)} $\\pm$ {f(m['F_z_unc_N'], 1)} & "
                    f"{f(q['min'], 2)}--{f(q['max'], 2)} & {f(r['published_ratio_of_maxima'], 3)} & "
                    f"{f(r['delta_that_reproduces_the_published_ratio_deg'], 1)} ({f(r['that_delta_over_phi'], 2)}) \\\\")
    return rows


def anchor_full_rows():
    """supplementary: distribution of the unfitted model over the grid for both density ranges, and the bevel bound"""
    A = _anchor()
    rows = []
    blocks = [(lab, A["density_ranges"][k]["by_rake"]) for k, lab in ANCHOR_RANGES.items()] + [("bevel bound", A["bevel_bound"]["by_rake"])]
    for lab, E in blocks:
        for rake in ("10", "20", "30"):
            x = E[rake]
            for comp, key, sym in (("F_x_N", "F_x_check", "$F_x$"), ("F_z_N", "F_z_check", "$F_z$")):
                rows.append(f"{lab} & \\ang{{{rake}}} & {sym} & " + " & ".join(t(x[comp][q], 1) for q in ("min", "p25", "median", "p75", "max"))
                            + f" & {_yn(x[key]['published_max_inside_envelope'])} & {_yn(x[key]['uncertainty_band_overlaps_envelope'])} \\\\")
    return rows


def anchor_b_rows():
    """Part B: start-of-episode effective cohesion of the benchmark draws (kPa) and its UCS equivalent"""
    P = load("experimental_envelope_anchor.json")["part_b_ice_morphology_validity_boundary"]["geocryo_dig_simulated"]["per_regime_draw"]
    rows = []
    for key, lab in (("R1_primary", "R1, primary"), ("R1_draw2", "R1, D2"), ("R2_primary", "R2, primary"), ("R2_draw2", "R2, D2")):
        r = P[key]
        c, cb = r["c_eff_start_Pa"], r["c_eff_at_cobble_Pa"]
        rows.append(f"{lab} & {r['scenario_seed']} & {f(c['min'] / 1000, 2)} & {f(c['median'] / 1000, 2)} & {f(c['max'] / 1000, 2)} & "
                    f"{f(cb['max'] / 1000, 2)} & {f(r['ice_wt_pct'][0], 2)}--{f(r['ice_wt_pct'][1], 2)} & "
                    f"{f(r['ambient_K'][0], 1)}--{f(r['ambient_K'][1], 1)} & "
                    f"{f(r['ucs_equivalent_start_kPa'][0], 1)}--{f(r['ucs_equivalent_start_kPa'][1], 1)} & "
                    f"{f(r['ucs_equivalent_at_cobble_kPa'][1], 1)} \\\\")
    return rows


# ---------------------------------------------------------------------------
# constant-depth phase map, stress sweeps, governor and friction sensitivity, contact reserve, energy balance
# (phase_map.json); specific energy there is total electrical energy over captured regolith, pooled over episodes
PM_DEPTHS = (6, 8, 10, 12, 15, 20)
PM_POINTS = [f"{c}@{d}mm" for c in ("fixed_conservative", "mhe_qpcbf") for d in PM_DEPTHS] + \
            ["fixed_conservative", "mhe_qpcbf", "mhe_qpcbf_shallow", "mhe_qpcbf_rg"]


def pm_name(k):
    if "@" in k:
        c, d = k.split("@")
        return f"{'1' if c == 'fixed_conservative' else '4'} at {d[:-2]}~mm"
    return {"fixed_conservative": "1 (schedule)", "mhe_qpcbf": "4 (target depth)", "mhe_qpcbf_shallow": "4-shallow", "mhe_qpcbf_rg": "4-RG"}[k]


def _pm():
    return load("phase_map.json")


def phase_full_rows(reg):
    """supplementary: every operating point with bootstrap intervals and 4-RG minus the point, primary draw"""
    J = _pm()["pareto_frontier"][reg]["draw1"]
    ci = lambda v, nd: f"[{t(v[0], nd)}, {t(v[1], nd)}]"
    rows = []
    for k in PM_POINTS:
        a = J["points"][k]
        cells = [pm_name(k), f"{f(a['strict_success_pct'], 1)} {ci(a['strict_success_ci95_pct'], 1)}", f(a["liftoff_free_pct"], 1),
                 f(a["stall_free_pct"], 1), f(a["overtemp_free_pct"], 1), f"{f(a['water_rate_g_s'], 1)} {ci(a['water_rate_ci95_g_s'], 1)}",
                 f(a["regolith_rate_g_s"], 0)]
        if k == "mhe_qpcbf_rg":
            cells += ["--"] * 4
        else:
            d = J["4RG_minus_other"][k]
            m = d["mcnemar"]["majority_over_seeds"]
            cells += [f"{t(d['success_difference_pct'], 1)} {ci(d['success_difference_ci95_pct'], 1)}",
                      f"{m['ref_only_success_b']}/{m['other_only_success_c']}",
                      f"{t(d['water_difference_g_s'], 1)} {ci(d['water_difference_ci95_g_s'], 1)}",
                      "4-RG" if d["dominates"] else ("point" if d["dominated"] else "neither")]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def stress_rows(reg):
    """success / water rate of every constant depth, 4-shallow and 4-RG at nominal, x0.3 and x3 cohesion and x4.5 cobble (seed 7)"""
    J = _pm()["constant_depth_under_stress"][reg]
    rows = []
    for k in PM_POINTS:
        if k not in J["conditions"]["nominal"]["points"]:
            continue
        cells = [pm_name(k)]
        for c in ("nominal", "cohesion_x0.3", "cohesion_x3.0", "cobble_x4.5"):
            p = J["conditions"][c]["points"][k]
            cells.append(f"{f(p['strict_success_pct'], 0)} / {f(p['water_rate_g_s'], 1)}")
        w, m = J["worst_case_success_pct"].get(k), J["mean_safe_water_rate_g_s_over_conditions"].get(k)
        rows.append(" & ".join(cells + ["--" if w is None else f(w, 0), "--" if m is None else f(m, 1)]) + " \\\\")
    return rows


SW_CTRL = ("fixed_conservative", "mhe_qpcbf", "mhe_qpcbf_shallow", "mhe_qpcbf_rg")


def _sweep_rows(key, vals):
    J = _pm()[key]
    return [" & ".join([f"R{r}", pm_name(k)] + [f"{f(J[r]['table'][v]['controllers'][k]['strict_success_pct'], 1)} / "
                                                f"{f(J[r]['table'][v]['controllers'][k]['water_rate_g_s'], 0)}" for v in vals]) + " \\\\"
            for r in ("1", "2") for k in SW_CTRL]


def governor_rows():
    """development draw (seed 9001): successes of 50 and water rate on the scenario's own cobble and at a x4.5 cobble"""
    G = _pm()["governor_grid"]
    use = G["selected_in_use"]
    rows = []
    for x in G["table"]:
        tag = "\\tn{s}" if (x["m_low"], x["m_high"], x["d_min"]) == (use["m_low"], use["m_high"], 0.008) else ""
        cells = [f"{x['m_low']:g}", f"{x['m_high']:g}", f"{f(1000 * x['d_min'], 0)}{tag}"]
        for q in ("R1_cobble_own", "R2_cobble_own"):
            cells += [str(x[q]["successes_of_50"]), f(x[q]["water_rate_g_s"], 1)]
        cells.append(str(x["R1_cobble_own"]["successes_of_50"] + x["R2_cobble_own"]["successes_of_50"]))
        for q in ("R1_cobble_4.5", "R2_cobble_4.5"):
            cells += [str(x[q]["successes_of_50"]), f(x[q]["water_rate_g_s"], 1)]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def reserve_rows():
    """controller 4 with the 17.5 N margin and with the closed-form 72 N reserve, both regimes and draws"""
    C = _pm()["contact_reserve"]
    rows = []
    for r in ("1", "2"):
        for d, dl in (("draw1", "Primary"), ("draw2", "D2")):
            x = C[f"R{r}_{d}"]
            m = x["reserve_minus_nominal"]["mcnemar"]["majority_over_seeds"]
            for k, n in (("nominal", C["nominal_N_axle_min_N"]), ("reserve", C["N_axle_min_N"])):
                p = x[k]
                rows.append(f"R{r} & {dl} & {f(n, 1)} & {f(p['strict_success_pct'], 1)} & {f(p['liftoff_free_pct'], 1)} & {f(p['stall_free_pct'], 1)} & "
                            f"{f(p['water_rate_g_s'], 1)} & {f(p['specific_energy_J_g'], 3)} & "
                            + (f"{m['ref_only_success_b']}/{m['other_only_success_c']} & {pfmt3(m['p_value'])}" if k == "reserve" else "-- & --") + " \\\\")
    return rows


def delta_rows():
    """blade friction angle: strict success / lift-off-free share / water rate at 19, 20 (nominal) and 28.5 deg"""
    D = _pm()["delta_sensitivity"]
    return [" & ".join([f"R{r}", pm_name(k)] + [f"{f(D[r][k][d]['strict_success_pct'], 1)} & {f(D[r][k][d]['liftoff_free_pct'], 1)} & "
                                                f"{f(D[r][k][d]['water_rate_g_s'], 1)}" for d in ("19", "20", "28.5")]) + " \\\\"
            for r in ("1", "2") for k in SW_CTRL]


def energy_rows():
    """rover-level energy balance; the aggregate rows also give the largest clipped negative soil power that the earlier,
    irreversible form of the forward drum force needed on the same episodes"""
    E, X = _pm()["eq9_energy_balance"], p7()["eq3_fix"]
    rows = []
    for r in ("1", "2"):
        for d, dl in (("draw1", "primary"), ("draw2", "D2")):
            for k in SW_CTRL:
                x = E[f"R{r}_{d}_{k}"]
                rows.append(f"R{r}, {dl} & {pm_name(k)} & {x['n_episodes']} & {f(x['heat_over_supply_max'], 4)} & "
                            f"{f(x['net_soil_work_over_supply_max'], 5)} & {f(100 * x['clipped_over_supply_max'], 4)} & -- \\\\")
        for lab, a, b in (("benchmark", "canonical_after", "canonical_before"), ("sweeps", "sweeps_after", "sweeps_before")):
            x, y = X[a][f"R{r}"], X[b][f"R{r}"]
            rows.append(f"R{r}, {lab} & all & {x['n_episodes']} & {f(x['heat_over_supply_max'], 4)} & {f(x['net_soil_work_over_supply_max'], 5)} & "
                        f"{f(x['clipped_over_supply_max_pct'], 4)} & {f(y['clipped_over_supply_max_pct'], 2)} \\\\")
    return rows


CHATTER_NAMES = {k: NAMES[k] for k in ("mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf")}


def velocity_reversals():
    """period-2 velocity reversals (|dv| > 1 mm/s, signs + - + or - + -) of the stored traces, with the emergency-fallback
    on/off pairs removed exactly as in the chatter gate of the test suite"""
    out = []
    for r, G in load("optionb_fig5_trace.json")["regimes"].items():
        for k, x in G["controllers"].items():
            dv = np.diff(np.asarray(x["v_act_m_s"], dtype=float))
            big, sg = np.abs(dv) > 1e-3, np.sign(dv)
            alt = (sg[:-2] * sg[1:-1] < 0) & (sg[1:-1] * sg[2:] < 0) & big[:-2] & big[1:-1] & big[2:]
            tg = np.diff(np.asarray(x["fallback"], dtype=int)) != 0
            for i in np.nonzero(alt & ~(tg[1:-1] & tg[2:]))[0]:
                i = int(i)
                win = range(i, i + 4)
                cob = [j for j, v in enumerate(x["cobble_hit"]) if v]
                stalls = [j for j, v in enumerate(x["stalled"]) if v and cob[0] - 1 <= j <= cob[-1] + 1]
                stop = [j for j in win if x["omega_drum1"][j] < 0.5]
                out.append({"regime": r, "controller": k, "first_step": i, "cobble_first": cob[0], "cobble_last": cob[-1],
                            "stall_first": min(stalls) if stalls else None, "stall_last": max(stalls) if stalls else None,
                            "on_cobble": all(x["cobble_hit"][j] for j in win), "front_stopped_steps": stop,
                            "stalled_in_window": [j for j in win if x["stalled"][j]],
                            "dv_mm_s": [1000.0 * float(v) for v in dv[i:i + 3]]})
    return out


REV_CLASS = {"constant_command": "constant", "follows_command": "follows", "cobble_restart": "cobble"}


def reversal_rows():
    """every reversal with its class from velocity_reversals.json; identical runs of 3a and 4 are printed separately"""
    C = {(e["controller"], e["first_step"]): e["class"] for e in load("velocity_reversals.json")["events"]}
    X = load("optionb_fig5_trace.json")["regimes"]
    rows = []
    for e in velocity_reversals():
        w = X[e["regime"]]["controllers"][e["controller"]]["omega_cmd"][e["first_step"]:e["first_step"] + 4]
        rows.append(f"{NAMES[e['controller']]} & {e['cobble_first']}--{e['cobble_last']} & {e['stall_first']}--{e['stall_last']} & "
                    f"{e['first_step']}--{e['first_step'] + 3} & {', '.join(t(v, 1) for v in e['dv_mm_s'])} & "
                    f"{', '.join(f(abs(v), 2) for v in w)} & {REV_CLASS[C[(e['controller'], e['first_step'])]]} \\\\")
    return rows


def refinement_rows():
    """2 ms against 0.5 ms rover sub-steps, single-scenario runs of Regime 2 scenario 32"""
    R = load("velocity_reversals.json")["refinement"]["controllers"]
    lst = lambda v: ", ".join(map(str, v)) or "none"
    return [f"{NAMES[k]} & {lst(r['events_2ms'])} & {lst(r['events_0p5ms'])} & {f(r['largest_step_2ms_mm_s'], 1)} & {f(r['largest_step_0p5ms_mm_s'], 1)} & "
            f"{f(r['rms_diff_mm_s'], 2)} & {f(r['max_abs_diff_mm_s'], 1)} & {f(r['travel_diff_pct'], 2)} \\\\" for k, r in R.items()]


# ---------------------------------------------------------------------------
# start-shallow governor 4-RG2, third scenario draw, extended Regime 1 depths and the dual Regime 2 audit
# (shallow_start_governor.json, multibody_crosscheck_rg2.json)
P7_DEPTHS = (6, 8, 10, 12, 15, 20, 25, 30, 35)
P7_CONST = [f"{c}@{d}mm" for c in ("1", "4") for d in P7_DEPTHS]
P7_OTHER = ["1", "4", "3c-shallow", "4-shallow", "4-RG", "4-RG2"]


def p7():
    return load("shallow_start_governor.json")


def p7_name(k):
    if "@" in k:
        c, d = k.split("@")
        return f"{c} at {d[:-2]}~mm"
    return {"1": "1 (schedule)", "4": "4 (target depth)", "3c": "3c (target depth)"}.get(k, k)


def phase_rows():
    """main text: success on the three draws and primary water rate of every operating point"""
    D = p7()["draws"]
    rows = []
    for k in [q for q in P7_CONST if q.startswith("4@")] + P7_OTHER:      # controller 1 at constant depths: supplement
        cells = [p7_name(k)]
        for r in ("1", "2"):
            a, b, c = [D[r][d]["table"][k] for d in ("draw1", "draw2", "draw3")]
            cells += [f(a["strict_success_pct"], 1), f(b["strict_success_pct"], 0), f(c["strict_success_pct"], 1), f(a["water_rate_g_s"], 1)]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def rg2_verdict_rows(reg):
    """draw 3: every constant depth with 4-RG2 minus the point; Holm family of 32 tests per regime and draw"""
    D = p7()["draws"][reg]["draw3"]
    T3, V = D["table"], D["verdict"]
    ci = lambda v, nd: f"[{t(v[0], nd)}, {t(v[1], nd)}]"
    rows = []
    for k, d in V["paired"].items():
        a, m = T3[k], d["mcnemar"]
        rows.append(f"{p7_name(k)} & {f(a['strict_success_pct'], 1)} & {f(a['water_rate_g_s'], 1)} & {f(a['specific_energy_J_g'], 3)} & "
                    f"{t(d['success_difference_pct'], 1)} {ci(d['success_difference_ci95_pct'], 1)} & {m['ref_only_success_b']}/{m['other_only_success_c']} & "
                    f"{pfmt3(d['mcnemar_p_holm'])} & {t(d['water_difference_g_s'], 1)} {ci(d['water_difference_ci95_g_s'], 1)} & "
                    f"{pfmt3(d['wilcoxon_water_p_holm'])} & {'4-RG2' if d['dominates'] else ('point' if d['dominated'] else 'neither')} \\\\")
    for k in ("4-RG", "4-RG2"):
        a = T3[k]
        rows.append(f"{k} & {f(a['strict_success_pct'], 1)} & {f(a['water_rate_g_s'], 1)} & {f(a['specific_energy_J_g'], 3)} & " + " & ".join(["--"] * 6) + " \\\\")
    return rows


def rg2_gap_rows():
    """success above the constant-depth frontier (with time-sharing of two depths) at the water rate of 4-RG2"""
    D = p7()
    rows = []
    for r in ("1", "2"):
        for d, dl in (("draw1", "primary"), ("draw2", "draw 2"), ("draw3", "draw 3")):
            a, g = D["draws"][r][d]["table"]["4-RG2"], D["draws"][r][d]["verdict"]["frontier_gap"]
            rows.append(f"R{r}, {dl} & {f(a['strict_success_pct'], 1)} & {f(a['water_rate_g_s'], 1)} & " + " & ".join(
                f"{t(g[c]['gap_pct'], 2)} [{t(g[c]['ci95_pct'][0], 2)}, {t(g[c]['ci95_pct'][1], 2)}]" for c in ("1", "4", "both")) + " \\\\")
    a, g = D["r1_boundary"]["enlarged"]["table"]["4-RG2"], D["r1_boundary"]["enlarged_verdict"]["frontier_gap"]
    rows.append(f"R1, primary, 3$\\times$ hopper & {f(a['strict_success_pct'], 1)} & {f(a['water_rate_g_s'], 1)} & " + " & ".join(
        f"{t(g[c]['gap_pct'], 2)} [{t(g[c]['ci95_pct'][0], 2)}, {t(g[c]['ci95_pct'][1], 2)}]" for c in ("1", "4", "both")) + " \\\\")
    return rows


def rg2_stress_rows():
    """success / water rate under the cobble and cohesion sweeps, primary scenarios, five noise seeds"""
    S = p7()["stress"]
    keys = ["1", "3c", "3c-shallow", "4", "4-shallow"] + [f"4@{d}mm" for d in (6, 8, 10, 12, 15, 20)] + ["4-RG", "4-RG2"]
    cols = [("cobble", v) for v in ("1.0", "2.0", "2.5", "3.5", "4.5")] + [("cohesion", v) for v in ("0.3", "3.0")]
    return [f"R{r} & {p7_name(k)} & " + " & ".join(f"{f(S[r][a][v][k]['strict_success_pct'], 1)} / {f(S[r][a][v][k]['water_rate_g_s'], 1)}" for a, v in cols)
            + " \\\\" for r in ("1", "2") for k in keys]


def boundary_rows():
    """Regime 1 constant depths 6-35 mm: success on the three draws, and success and water with the nominal and 3x hopper"""
    J = p7()
    D, N, L = J["draws"]["1"], J["r1_boundary"]["nominal"]["table"], J["r1_boundary"]["enlarged"]["table"]
    rows = []
    for d in P7_DEPTHS:
        cells = [f"{d}~mm"]
        for c in ("1", "4"):
            k = f"{c}@{d}mm"
            cells += [f(N[k]["strict_success_pct"], 1), f(D["draw2"]["table"][k]["strict_success_pct"], 0), f(D["draw3"]["table"][k]["strict_success_pct"], 1),
                      f(N[k]["water_rate_g_s"], 1), f(L[k]["strict_success_pct"], 1), f(L[k]["water_rate_g_s"], 1)]
        rows.append(" & ".join(cells) + " \\\\")
    for k in ("4", "4-RG", "4-RG2"):
        rows.append(f"{p7_name(k)} & " + " & ".join(["--"] * 6) + f" & {f(N[k]['strict_success_pct'], 1)} & {f(D['draw2']['table'][k]['strict_success_pct'], 0)} & "
                    f"{f(D['draw3']['table'][k]['strict_success_pct'], 1)} & {f(N[k]['water_rate_g_s'], 1)} & {f(L[k]['strict_success_pct'], 1)} & {f(L[k]['water_rate_g_s'], 1)} \\\\")
    return rows


def dual_rows():
    """Regime 2, primary draw: strict success, success with the 220 K limit, mechanical-only success, vapor and water mass"""
    D = p7()["r2_dual_thermal"]
    keys = ["1"] + [f"1@{d}mm" for d in (6, 8, 10, 12, 15, 20)] + ["4", "4-shallow"] + [f"4@{d}mm" for d in (6, 8, 10, 12, 15, 20)] + ["4-RG", "4-RG2"]
    rows = []
    for k in keys:
        a = D["draw1"][k]
        rows.append(f"{p7_name(k)} & {f(a['strict_success_pct'], 1)} & {f(a['success_below_220K_pct'], 1)} & {f(a['mechanical_success_pct'], 1)} & "
                    f"{f(D['draw2'][k]['mechanical_success_pct'], 0)} & {f(D['draw3'][k]['mechanical_success_pct'], 1)} & {f(a['T_s_max_K_max'], 1)} & "
                    f"{f(a['vapor_loss_mg_per_episode'], 3)} & {f(a['net_water_g_per_episode'], 0)} & {f(a['specific_energy_J_g'], 3)} \\\\")
    return rows


def rg2_grid_rows():
    """development grid of 4-RG2 (seed 9001): successes of 50, water rate and mean depth reference"""
    G = p7()["governor"]
    s = G["selected"]
    rows = []
    for x in G["development_table"]:
        tag = "\\tn{s}" if all(x[k] == s[k] for k in s) else ""
        rows.append(f"{f(1000 * x['d_min'], 0)}{tag} & {f(x['k_res'], 1)} & {f(1000 * x['r_up'], 0)} & " + " & ".join(
            f"{x[r]['successes_of_50']} & {f(x[r]['water_rate_g_s_mean'], 1)} & {f(x[r]['d_ref_mean_mm'], 1)}" for r in ("R1", "R2"))
            + f" & {x['R1']['successes_of_50'] + x['R2']['successes_of_50']} \\\\")
    return rows


RG_TABLES = {"rg_R1": lambda: rg_rows("1"), "rg_R2": lambda: rg_rows("2"), "rg_d2": rg_d2_rows,
                 "rg_primary": rg_primary_rows, "rg_audit": rg_audit_rows, "rg_depth": rg_depth_rows,
                 "rg_activity": rg_activity_rows, "mbsum": mbsum_rows, "mbrg": mbrg_rows, "anchor": anchor_rows,
                 "anchor_full": anchor_full_rows, "anchor_b": anchor_b_rows,
                 "phase": phase_rows, "phase_R1": lambda: phase_full_rows("1"), "phase_R2": lambda: phase_full_rows("2"),
                 "stress_R1": lambda: stress_rows("1"), "stress_R2": lambda: stress_rows("2"),
                 "cobble_sweep": lambda: _sweep_rows("cobble_sweep", ("1.0", "1.5", "2.0", "2.5", "3.5", "4.5")),
                 "governor": governor_rows, "reserve": reserve_rows, "delta": delta_rows, "energy": energy_rows,
                 "reversals": reversal_rows, "refinement": refinement_rows,
                 "rg2_verdict_R1": lambda: rg2_verdict_rows("1"), "rg2_verdict_R2": lambda: rg2_verdict_rows("2"), "rg2_gap": rg2_gap_rows,
                 "rg2_stress": rg2_stress_rows, "boundary": boundary_rows, "dual": dual_rows, "rg2_grid": rg2_grid_rows,
                 "mbrg2": lambda: mbrg_rows("multibody_crosscheck_rg2.json")}

ALL_TABLES = {"bound": bound_rows, "thermal_r2": thermal_r2_rows, "calibration": calibration_rows,
              "benchmark_R1": lambda: benchmark_rows("1"), "benchmark_R2": lambda: benchmark_rows("2"),
              "estimator": estimator_rows, "stability": stability_rows, "timing": timing_rows, "paired": paired_rows,
              "crosscheck": crosscheck_rows, "batch": batch_rows, "direction": direction_rows, "openloop": openloop_rows,
              "conservation": conservation_rows, "fim": fim_rows, "scale_R1": lambda: scale_rows("1"),
              "scale_R2": lambda: scale_rows("2"), "rank": rank_rows, "thermal": thermal_rows,
              "terra": terra_rows, "shallow_R1": lambda: shallow_rows("1"), "shallow_R2": lambda: shallow_rows("2"),
              "audit": audit_rows, "fim60": fim60_rows, "fcreplay": fcreplay_rows, **RG_TABLES}

# the manuscript is paper/main.tex plus paper/supplementary.tex; every ROWS block lives in exactly one of them
TEX_FILES = [os.path.join(ROOT, "paper", "main.tex"), os.path.join(ROOT, "paper", "supplementary.tex")]


def fill(tex_paths=None):
    """replace the body of every '%% BEGIN ROWS name' ... '%% END ROWS name' block with the current rows; each block of
    ALL_TABLES must occur exactly once across tex_paths (default: main.tex and supplementary.tex)"""
    import re
    tex_paths = tex_paths or TEX_FILES
    texs = {p: open(p, encoding="utf-8").read() for p in tex_paths}
    for name, fn in ALL_TABLES.items():
        pat = re.compile(r"(%% BEGIN ROWS " + re.escape(name) + r"\n)(.*?)(%% END ROWS " + re.escape(name) + r"\n)", re.S)
        hits = [p for p, s in texs.items() if len(pat.findall(s)) > 0]
        if len(hits) != 1 or len(pat.findall(texs[hits[0]])) != 1:
            raise SystemExit(f"ROWS block '{name}' must occur exactly once in {tex_paths} (found in {hits})")
        body = "".join(r + "\n" for r in fn())
        texs[hits[0]] = pat.sub(lambda m: m.group(1) + body + m.group(3), texs[hits[0]], count=1)
    for p, s in texs.items():
        with open(p, "wb") as fh:
            fh.write(s.encode("utf-8"))
    print(f"filled {len(ALL_TABLES)} row blocks in {', '.join(os.path.basename(p) for p in tex_paths)}")


if __name__ == "__main__":
    import sys
    if "--fill" in sys.argv:
        fill(sys.argv[sys.argv.index("--fill") + 1:] or None)
        raise SystemExit(0)
    for name, fn in ALL_TABLES.items():
        print(f"%% ---- {name}")
        for r in fn():
            print(r)
