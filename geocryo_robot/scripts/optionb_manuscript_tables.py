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
                    f"{f(c['p_fail_95_scenario_pct'], 2)} & {f(c['liftoff_free_pct'], 1)} & {f(mean_ep(c, 'liftoff_steps'), 2)} & "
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
    for m, lab in (("success_rate_pct", "Strict success"), ("liftoff_steps", "Lift-off steps"), ("stall_steps", "Stall steps"),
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


def paired_rows():
    P = load("optionb_paired_stats.json")
    rows = []
    for reg, ref, oth in PAIRED_ROWS:
        d = P["regimes"][reg][ref][oth]
        m = d["success_mcnemar_exact_majority"]
        cells = [f"R{reg}", f"{NAMES[ref].split(' ')[0]} vs {NAMES[oth].split(' ')[0]}",
                 f"{m['ref_only_success_b']}/{m['other_only_success_c']}", pfmt(m["p_holm"])]
        for met, nd in (("regolith_rate_g_s", 1), ("liftoff_steps", 1), ("specific_energy_J_g", 3)):
            x = d[met]
            lo, hi = x["hodges_lehmann_95ci"]
            cells.append(f"{t(x['hodges_lehmann_estimate'], nd)} [{t(lo, nd)}, {t(hi, nd)}]"
                         + ("\\tn{n}" if x["practically_negligible"] else ""))
            cells.append(pfmt(x["p_holm"]))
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
        cells = [f(pts[m][k]["summary"][q], nd) for q, nd in (("success_rate_pct", 0), ("liftoff_free_pct", 0), ("liftoff_steps", 1),
                                                              ("regolith_rate_g_s", 0)) for m in ("0.3", "1.0", "3.0")]
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + " \\\\")
    return rows


def rank_rows():
    """controller-ranking correlation between multipliers with bootstrap CI, and tie-tolerant (> 2 %) flips"""
    S = load("optionb_scale_transfer_sensitivity.json")
    rows = []
    for reg in ("1", "2"):
        A = S["regimes"][reg]["analysis"]
        for m, lab in (("success_rate_pct", "success"), ("liftoff_steps", "lift-off steps"), ("regolith_rate_g_s", "regolith rate"),
                       ("water_rate_g_s", "water rate")):
            rho = A["spearman_controller_ranking"][m]
            cells = [f"R{reg}, {lab}"]
            for pair in ("x0.3_vs_x1.0", "x1.0_vs_x3.0", "x0.3_vs_x3.0"):
                lo, hi = rho[pair]["bootstrap"]["ci95"]
                cells.append(f"{t(rho[pair]['value'], 3)} [{t(lo, 2)}, {t(hi, 2)}]")
            cells.append(str(A["rank_flips_tie_tolerant"][m]["n_flips"]))
            rows.append(" & ".join(cells) + " \\\\")
    return rows


def cobble_rows():
    cb = load("optionb_cobble_bound_check.json")
    rows = []
    for key in ("17.5", "72.0"):
        r = cb["runs"][key]
        rows.append(f"{f(r['N_axle_min_N'], 1)} & {f(r['success_rate_pct'], 1)} & {f(r['liftoff_free_pct'], 1)} & "
                    f"{f(r['mean_liftoff_steps'], 2)} & {f(r['stall_free_pct'], 1)} & {f(r['overtemp_free_pct'], 1)} & "
                    f"{f(r['throughput_g_s'], 1)} & {f(r['P_elec_mean_W'], 0)} \\\\")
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


def rg_rows(reg):
    """4-RG against controller 1, controller 4 and 4-shallow: primary draw (5 noise seeds) with the draw-2 success and
    water rate; McNemar (majority of five seeds) and Hodges-Lehmann water-rate difference, 4-RG minus comparator,
    Holm-adjusted within the 27-test family of the regime"""
    J = load("optionb_reference_governor.json")
    rg, comp, pv, mk = _rg_block(J, reg)
    rg2, comp2, _, _ = _rg_block(J, reg, draw2=True)
    rows = []
    for k in RG_COMP + [RGK]:
        c, d = (rg, rg2) if k == RGK else (comp[k], comp2[k])
        cells = [RG_NAMES[k], f(c["success_rate_pct"], 1), f(d["success_rate_pct"], 0), f(c["liftoff_free_pct"], 1),
                 f(c["stall_free_pct"], 1), f(c["overtemp_free_T_safe_pct"], 1), f(c["overtemp_free_T_limit_pct"], 1),
                 f(c["throughput_g_s_mean"], 1), f(c["throughput_g_s_median_over_scenarios"], 1), f(d["throughput_g_s_mean"], 1)]
        if k == RGK:
            cells += ["--"] * 4
        else:
            m, w = pv[k][mk], pv[k]["water_rate_g_s"]
            cells += [f"{m['ref_only_success_b']}/{m['other_only_success_c']}", pfmt3(m["p_holm"]), _hl(w, 1), pfmt3(w["p_holm"])]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def rg_dev_rows():
    """development tuning of the two thresholds (scenario and noise seed 9001, 50 scenarios per regime)"""
    T_ = load("optionb_reference_governor.json")["development_tuning"]
    sel = (T_["selected"]["m_low"], T_["selected"]["m_high"])
    rows = []
    for r in T_["table"]:
        a, b = r["R1"], r["R2"]
        rows.append(f"{f(r['m_low'], 1)} & {f(r['m_high'], 1)} & {a['successes_of_50']} & {a['liftoff_episodes']} & "
                    f"{f(a['water_rate_g_s_mean'], 1)} & {f(a['d_ref_mean_mm'], 1)} & {b['successes_of_50']} & "
                    f"{b['stall_episodes']} & {b['liftoff_episodes']} & {f(b['water_rate_g_s_mean'], 1)} & "
                    f"{f(b['d_ref_mean_mm'], 1)} & {a['successes_of_50'] + b['successes_of_50']}"
                    + ("\\tn{s}" if (r["m_low"], r["m_high"]) == sel else "") + " \\\\")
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
            for q in ("water_rate_g_s", "liftoff_steps", "stall_steps"):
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
            for q in ("liftoff_steps", "stall_steps", "T_s_max_K", "specific_energy_J_g"):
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
            f"{s['airborne_episodes_multibody']}/{s['airborne_steps_multibody_total']} & "
            f"{s['liftoff_episodes_batched']}/{s['liftoff_steps_batched_total']} \\\\")


def mbsum_rows():
    """MuJoCo summary on the five batch scenarios per regime (noise seed 7): controllers 1 and 4 (multibody_crosscheck.json,
    re-summarised read-only) and 4-RG; for Regime 1 also every 4-RG replay including its batched lift-off scenarios"""
    M = load("multibody_crosscheck_rg.json")
    ref, P = M["reference_replays_same_batch_scenarios"], M["per_regime"]
    rows = []
    for reg in ("1", "2"):
        rows.append(_mb_cells(f"R{reg}, {NAMES['fixed_conservative']}", ref["fixed_conservative"][reg]))
        rows.append(_mb_cells(f"R{reg}, {NAMES['mhe_qpcbf']}", ref["mhe_qpcbf"][reg]))
        rows.append(_mb_cells(f"R{reg}, 4-RG", P[reg]["batch_scenarios"]))
        if P[reg]["all_replayed"]["n_replayed"] > P[reg]["batch_scenarios"]["n_replayed"]:
            rows.append(_mb_cells(f"R{reg}, 4-RG incl.\\ lift-off scenarios", P[reg]["all_replayed"]))
    return rows


def mbrg_rows():
    """every 4-RG MuJoCo replay (yaw-locked, noise seed 7)"""
    M = load("multibody_crosscheck_rg.json")
    rows = []
    for r in M["rows"]:
        rows.append(f"R{r['regime']} \\#{r['scenario']} ({'batch' if r['selected_as'] == 'batch' else 'lift-off'}) & "
                    f"{f(r['pitch_pearson_r'], 3)} & {f(r['pitch_rmse_deg'], 3)} & {f(r['slip_rmse'], 3)} & "
                    f"{f(r['axle_load_rmse_N'], 2)} & {r['airborne_steps_multibody']}/{r['liftoff_steps_batched']} & "
                    f"{t(r['distance_m_batched'], 2)} & {t(r['distance_m_multibody'], 2)} & {f(r['d_ref_mean_mm'], 1)} & "
                    f"{f(r['batched_min_axle_load_N'], 1)} \\\\")
    return rows


ANCHOR_CONV = {"primary_alpha_equals_rake": "$\\alpha$ = rake", "secondary_alpha_equals_90_minus_rake": "$\\alpha$ = 90\\textdegree{} $-$ rake"}
ANCHOR_ENV = {"full_triaxial_c_0_to_7p2kPa": "full", "dry_low_cohesion_c_0_to_1p0kPa": "dry"}


def _anchor():
    return load("experimental_envelope_anchor.json")["part_a_proctor_2021_blade_force_envelope"]


def anchor_rows():
    """main text: primary convention (FEE alpha = rake), full GRC-3 envelope, union of both bucket widths"""
    A = _anchor()
    E = A["conventions"]["primary_alpha_equals_rake"]["envelopes"]["full_triaxial_c_0_to_7p2kPa"]["by_width"]["union"]
    rows = []
    for rake in ("10", "20", "30"):
        x, m = E[rake], A["source"]["measured"][rake]
        rows.append(f"\\ang{{{rake}}} & {f(x['F_x_N']['median'], 1)} [{f(x['F_x_N']['min'], 1)}, {f(x['F_x_N']['max'], 1)}] & "
                    f"{f(m['F_x_mean_N'], 0)} $\\pm$ {f(m['F_x_sd_N'], 1)} & {_yn(x['F_x_check']['measured_mean_inside_envelope'])} & "
                    f"{t(x['F_z_N']['median'], 1)} [{t(x['F_z_N']['min'], 1)}, {t(x['F_z_N']['max'], 1)}] & "
                    f"{t(m['F_z_mean_N'], 0)} $\\pm$ {f(m['F_z_sd_N'], 1)} & {_yn(x['F_z_check']['measured_mean_inside_envelope'])} \\\\")
    return rows


def _anchor_comp_rows(comp):
    A = _anchor()
    key = {"F_x_N": "F_x", "F_z_N": "F_z"}[comp]
    rows = []
    for cname, clab in ANCHOR_CONV.items():
        for ename, elab in ANCHOR_ENV.items():
            for w in ("0.216", "0.254", "union"):
                for rake in ("10", "20", "30"):
                    x = A["conventions"][cname]["envelopes"][ename]["by_width"][w][rake]
                    s, ck = x[comp], x[f"{key}_check"]
                    rows.append(f"{clab} & {elab} & {w} & \\ang{{{rake}}} & " + " & ".join(t(s[q], 1) for q in ("min", "p25", "median", "p75", "max"))
                                + f" & {f(ck['measured_mean_percentile_in_envelope'], 1)} & {_yn(ck['measured_mean_inside_envelope'])} & "
                                f"{_yn(ck['measured_1sd_band_overlaps_envelope'])} & {_yn(ck['measured_1sd_band_contained_in_envelope'])} \\\\")
    return rows


def anchor_sum_rows():
    """per convention and cohesion envelope: summary over the 6 comparisons and the rake trend over the grid"""
    A = _anchor()
    rows = []
    for cname, clab in ANCHOR_CONV.items():
        for ename, elab in ANCHOR_ENV.items():
            e = A["conventions"][cname]["envelopes"][ename]
            s, tr = e["summary"], e["trend"]
            bmax = max(e["by_width"][w][r]["beta_star_at_grid_boundary_frac"] for w in e["by_width"] for r in e["by_width"][w])
            rows.append(f"{clab} & {elab} & {s['measured_mean_inside_envelope']}/{s['n_comparisons']} & "
                        f"{s['measured_1sd_band_overlaps_envelope']}/{s['n_comparisons']} & "
                        f"{s['measured_1sd_band_contained_in_envelope']}/{s['n_comparisons']} & "
                        f"{f(100 * tr['F_x_rising_frac_of_grid_points'], 1)} & {f(100 * tr['abs_F_z_falling_frac_of_grid_points'], 1)} & "
                        + ", ".join(f(v, 1) for v in tr["median_F_x_N_by_rake"]) + " & "
                        + ", ".join(f(v, 1) for v in tr["median_abs_F_z_N_by_rake"]) + f" & {f(100 * bmax, 1)} \\\\")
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


PHASE5_TABLES = {"rg_R1": lambda: rg_rows("1"), "rg_R2": lambda: rg_rows("2"), "rg_dev": rg_dev_rows, "rg_d2": rg_d2_rows,
                 "rg_primary": rg_primary_rows, "rg_audit": rg_audit_rows, "rg_depth": rg_depth_rows,
                 "rg_activity": rg_activity_rows, "mbsum": mbsum_rows, "mbrg": mbrg_rows, "anchor": anchor_rows,
                 "anchor_fx": lambda: _anchor_comp_rows("F_x_N"), "anchor_fz": lambda: _anchor_comp_rows("F_z_N"),
                 "anchor_sum": anchor_sum_rows, "anchor_b": anchor_b_rows}

ALL_TABLES = {"bound": bound_rows, "thermal_r2": thermal_r2_rows, "calibration": calibration_rows,
              "benchmark_R1": lambda: benchmark_rows("1"), "benchmark_R2": lambda: benchmark_rows("2"),
              "estimator": estimator_rows, "stability": stability_rows, "timing": timing_rows, "paired": paired_rows,
              "crosscheck": crosscheck_rows, "batch": batch_rows, "direction": direction_rows, "openloop": openloop_rows,
              "conservation": conservation_rows, "fim": fim_rows, "scale_R1": lambda: scale_rows("1"),
              "scale_R2": lambda: scale_rows("2"), "rank": rank_rows, "cobble": cobble_rows, "thermal": thermal_rows,
              "terra": terra_rows, "shallow_R1": lambda: shallow_rows("1"), "shallow_R2": lambda: shallow_rows("2"),
              "audit": audit_rows, "fim60": fim60_rows, "fcreplay": fcreplay_rows, **PHASE5_TABLES}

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
