#!/usr/bin/env python3
"""
Manuscript consistency checker: paper/main.tex and paper/supplementary.tex against the result files.

Four groups of checks, each printed as PASS/FAIL, then "SUMMARY: passed/total checks passed (pct%)":

  A. Forbidden strings (legacy learned-policy manuscript, superseded numbers and claims), in both documents.
  B. Generated table rows: every row produced by scripts/optionb_manuscript_tables.py from the JSONs appears verbatim
     in main.tex or supplementary.tex (so every table cell is JSON-derived). The cross-document references of
     main.tex, \\Sref{label}{n}, must name a label of supplementary.tex and its number n in the supplementary order.
  C. Key claims: the numbers stated in the abstract and the text, recomputed from the JSONs (or from the code
     constants they describe) and formatted as printed, must occur in main.tex or supplementary.tex (the abstract,
     the repository URL and archive DOI, and the column balance in main.tex).
  D. Number trace: EVERY numeric token of the two document bodies (outside comments, labels, references, file names and
     layout lengths) must be traceable to (i) a scalar of a result JSON at the printed precision (also x100 for
     fractions printed in %), (ii) a derived quantity computed here from those JSONs, (iii) a code constant read
     from the imported modules, or (iv) an entry of the documented LITERATURE_AND_DESIGN list (literature values
     with their citation, scenario-design ranges, software versions). Integers 0-12 are structural (counts, list
     indices, equation literals) and accepted. Prints "NUMBER TRACE: traced/total numeric tokens traced".
     Each untraced token is a failed check.

Usage: python3 scripts/check_manuscript_consistency.py [--verbose]
"""
import itertools
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(ROOT))

import numpy as np  # noqa: E402

import optionb_manuscript_tables as T  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")
TEX_PATH = os.path.join(ROOT, "paper", "main.tex")
SUPP_PATH = os.path.join(ROOT, "paper", "supplementary.tex")
VERBOSE = "--verbose" in sys.argv

FORBIDDEN = [  # superseded claims
             "factor of 26", "inverts the throughput", "identifies ice content", "stays below the 110 K validity floor",
             "only true-state controllers reach 100%", "no controller succeeds", "cuts warm-rim lift-off",
             "before it stalls a drum", "recurrent_ppo", "1.51M",
             # further superseded content
             "invert", "stays below the \\SI{110}{K}", "controller sophistication---govern", "mlp_ppo", "cbf_rppo",
             "1,507,328", "16.1 N", "34.66%", "in-loop trained", "PPO", "BPTT", "RPPO", "\\num{1507328}", "158.9",
             "training_curves", "policy checkpoint", "three seeds", "information ceiling", "McNemar $p=1.0$",
             "comparison_66", "\\SI{66}{N}", "\\SI{79}{kg/h}", "\\SI{132}{kg/h}"]

# (iv) literature values, scenario-design ranges and versions printed in main.tex, with their source
LITERATURE_AND_DESIGN = {
    633: "RASSOR 2.0 excavation power, Ikeya et al. 2025",
    112.5: "RASSOR minimum rate (kg/h)", 95: "confidence level (%)", 50: "confidence level (%) / scenarios",
    108: "rover mass (kg), Table 1 / MJCF", 60: "chassis mass (kg); 60 Hz; depth limit 60 mm", 0.2: "wheel radius (m); zeta",
    0.15: "wheel width (m); 0.15 s pulse", 0.7: "wheelbase (m)", 0.55: "boom length (m)", 0.225: "drum radius (m)",
    0.35: "drum width (m); fixed-schedule depth fraction", 1.026: "drum x position (m), multibody_crosscheck.json",
    2.05: "drum separation (m), optionb_benchmark.json preview", 150: "stall torque (N m)", 1.62: "lunar g",
    1100: "Hayne surface density", 1800: "Hayne deep density / scenario density bound", 0.06: "Hayne H (m)",
    700: "Hayne profile amplitude", 7.4e-4: "k_s", 3.4e-3: "k_d", 64: "failure-plane grid", 85: "grid bound (deg)",
    2001: "calibration grid", 16: "thermal cells", 0.5: "column depth (m); sigma_T (K); residual window (s)",
    80: "cos 80 deg drum force angle; 80 N m wheel servo limit", 45: "reference depth (mm); hotel load (W)",
    20: "% of W; 20 N m guard; 20 Hz; blade friction (deg)", 9.81: "terrestrial g", 50.8: "Surveyor III scoop width (mm)",
    30: "depth (mm); 30 s; MHE window", 70: "depth (mm); rake (deg)", 33: "Long-Fox beta (deg)", 35: "Long-Fox beta; phi range",
    37: "Long-Fox beta (deg)", 600: "2-pt cohesion (Pa); steps", 55: "phi bound (deg); depth (mm)",
    3.17: "MuJoCo version 3.17.0", 100: "servo gain; %; N m PID set point", 2.0: "thermocouple lag (s)",
    2000: "nominal cohesion (Pa)", 38: "nominal phi (deg)", 0.05: "nominal ice; boom plunge limit; Regime-2 dt",
    25: "nuisance prior (%)", 0.08: "thermal footprint (m^2)", 14: "omega_nom (rad/s)", 0.25: "observer window (s)",
    0.1: "servo time constant; 0.1 m/s; 0.1 rad/s", 0.10: "retraction limit (m/s)", 24: "omega max",
    8: "fixed-schedule drum speed", 15: "MHE-P thermal band (K); fixed depth cap (mm)", 0.3: "guard hold (s); cohesion x0.3; 0.3 m/s",
    120: "tau_safe", 2026: "Regime-1 scenario seed", 2027: "Regime-2 scenario seed", 77.2: "Regime-1 ambient min (K)",
    115: "Regime-1 ambient max", 1200: "Regime-1 cohesion min (Pa)", 2400: "Regime-1 cohesion max (Pa)", 300: "steps",
    155: "T_safe R1", 175: "Regime-2 ambient min", 205: "Regime-2 ambient max", 18: "kPa / % ice upper bound",
    210: "T_safe R2", 42: "phi range max", 1500: "density min", 1.10: "cobble x max (m)", 2.5: "cobble factor min",
    3.5: "cobble factor max", 17: "noise seed", 29: "noise seed", 43: "noise seed", 71: "noise seed", 273.15: "melt",
    0.75: "drive efficiency", 0.70: "boom efficiency", 220: "T_limit R2", 165: "T_limit R1", 13.685: "Metzger P0",
    36: "Metzger Eq. 36", 4000: "hot-column flux (W/m^2)", 200: "hot-column T0 / Tier-1 limit (K)", 1e-11: "mass requirement",
    77: "temperature (K)", 130: "temperature (K)", 2.95: "cobble factor of scenario 26", 26: "scenario 26",
    32: "scenario 32",
    3.10: "Python 3.10.12", 22.04: "Ubuntu 22.04", 2.5: "PyTorch 2.5.1 / cobble factor min",
    1.5: "Bekker exponent z^1.5", 250: "episodes per regime and controller (50 x 5)", 9001: "held-out tuning seed",
    9002: "held-out tuning seed", 0.02: "odometry noise (m/s)", 40: "Regime-1 stall guard / batch scenario index",
    66: "RASSOR 2.0 mass (kg), Mueller et al. 2016; Long-Fox Fig. 2 prediction at 50 mm (N)", 107: "lunar weight of 66 kg (N)",
    182: "Long-Fox Fig. 2 prediction at 70 mm (N)", 29.47: "Long-Fox Table 1 delta", 29.11: "Long-Fox Table 1 delta", 28.77: "Long-Fox Table 1 delta",
    0.67: "delta/phi", 1.87: "peak over mean while cutting at 30 mm, read from the digitized trace", 1.8: "lunar K (cm), Lunar Sourcebook",
    27: "BP-1 shear vane (kPa), Schuler et al. 2023", 21.6: "Proctor bucket body width (cm)", 25.4: "Proctor cutting-edge width (cm)", 0.254: "same (m)",
    46.0: "GRC-3B friction angle", 1520: "GRC-3 bulk density min", 1940: "GRC-3 bulk density max", 1486: "GRC-3B density min", 1918: "GRC-3B density max",
    37.8: "GRC-3 phi, He et al. 2013", 42.0: "same", 47.8: "same", 1627: "GRC-3 density, He et al. 2013", 1734: "same", 1839: "same", 2.7: "Hayne chi",
    350: "Hayne radiative reference temperature (K)", 104: "saturated JSC-1 UCS (MPa), Gertsch et al. 2008", 19: "delta = 0.5 phi", 28.5: "delta = 0.75 phi",
    72: "closed-form contact reserve (N)", 175.0: "Regime-2 ambient min",
    1.1e-10: "printed upper bound of the R1 vapor mass (mg), checked against the JSON in C2",
}

checks = []


def check(cond, msg):
    checks.append((bool(cond), msg))
    if VERBOSE or not cond:
        print(("PASS  " if cond else "FAIL  ") + msg)


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def f(x, nd):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------------------------
tex_main = open(TEX_PATH, encoding="utf-8").read()
tex_supp = open(SUPP_PATH, encoding="utf-8").read()
tex = tex_main + "\n" + tex_supp                  # A, B and C read both documents


def _body(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = t[t.index("\\begin{document}"):]
    # TikZ coordinates and styles are layout, not data
    return re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", t, flags=re.S)


body_main, body_supp = _body(tex_main), _body(tex_supp)
body = body_main + "\n" + body_supp

# cross-document references: \Sref{S:...}{n} in main.tex against the label order of supplementary.tex
_cnt, SNUM = {"sec": 0, "tab": 0, "eq": 0, "fig": 0}, {}
for _m in re.finditer(r"\\section\{|\\begin\{table\*?\}|\\begin\{equation\}|\\begin\{figure|\\label\{(S:(sec|tab|eq|fig):[^}]*)\}", body_supp):
    _t = _m.group(0)
    if _t.startswith("\\section"):
        _cnt["sec"] += 1
    elif _t.startswith("\\begin{table"):
        _cnt["tab"] += 1
    elif _t.startswith("\\begin{equation"):
        _cnt["eq"] += 1
    elif _t.startswith("\\begin{figure"):
        _cnt["fig"] += 1
    else:
        check(_m.group(1) not in SNUM, f"[B] supplementary label defined once: {_m.group(1)}")
        SNUM[_m.group(1)] = _cnt[_m.group(2)]
_srefs = re.findall(r"\\Sref\{([^}]*)\}\{(\d+)\}", body_main)
check(len(_srefs) >= 20, f"[B] main.tex cites the supplementary through \\Sref ({len(_srefs)} references)")
for _lab, _n in sorted(set(_srefs)):
    check(SNUM.get(_lab) == int(_n), f"[B] \\Sref{{{_lab}}}{{{_n}}}: supplementary number {SNUM.get(_lab)}")
check(not re.search(r"\\(?:ref|eqref)\{S:", body_main), "[B] main.tex refers to the supplementary only through \\Sref")
check(not re.search(r"\\(?:ref|eqref)\{(?!S:)", body_supp), "[B] supplementary.tex refers to no label of main.tex")
check("\\pending" not in tex_main and "\\pending" not in tex_supp and "\\balance" not in body_supp,
      "[B] no pending marker in either document; supplementary.tex: no \\balance")

# A. forbidden strings
for s in FORBIDDEN:
    if re.match(r"[A-Z]+\Z", s):          # acronyms: whole word, case-sensitive ("opposing" contains "ppo")
        check(not re.search(r"\b" + s + r"\b", tex), f"[A] forbidden acronym absent: {s!r}")
    else:
        check(s.lower() not in tex.lower(), f"[A] forbidden string absent: {s!r}")

# B. generated rows
for name, fn in T.ALL_TABLES.items():
    for row in fn():
        check(row in tex, f"[B] {name}: row present: {row[:70]}")

# C. key claims
B = load("optionb_benchmark.json")
D2 = load("optionb_benchmark_draw2.json")
P = load("optionb_paired_stats.json")
CB = load("optionb_cobble_bound_check.json")
FIM = load("identifiability_fim.json")
MB = load("multibody_crosscheck.json")
S = load("optionb_scale_transfer_sensitivity.json")
DIR = load("optionb_resultant_angle_sensitivity.json")
TRC = load("optionb_fig5_trace.json")["regimes"]["1"]["controllers"]
TC = load("thermal_constants.json")
TA = load("thermal_conservation_audit.json")
CAL = load("calibration_report.json")
R1, R2 = B["regimes"]["1"]["controllers"], B["regimes"]["2"]["controllers"]
Q1, Q2 = D2["regimes"]["1"]["controllers"], D2["regimes"]["2"]["controllers"]
FIX, AD = "fixed_conservative", [k for k in T.ORDER if k != "fixed_conservative"]
ABL, CBF, GRD = "mhe_qpcbf_no_contact", "mhe_qpcbf", "mhe_p_cobble_guard"
lift = lambda c: T.mean_ep(c, "liftoff_steps")
mos = lambda c, k: c[k]["mean_over_seeds"]
suc = lambda C, ks: [C[k]["success_rate_pct"] for k in ks]
rng = lambda v, nd=0: f"{f(min(v), nd)}--{f(max(v), nd)}"
g = lambda x: f"{x:.1f}".rstrip("0").rstrip(".")
cf = CB["closed_form"]
a0, af1, af2 = cf["a0_N"], cf["a_f1_N_per_Nm"], cf["a_f2_N_per_Nm"]
k3 = cf["by_cobble_factor"]["3.0"]
lo, hi = CB["runs"]["17.5"], CB["runs"]["72.0"]
fim_md = FIM["cases"]["dwell_3s"]["installed"]["multi_depth"]
fim_pm = FIM["cases"]["pulse_0p15s"]["installed"]["multi_depth"]
resp = {k: FIM["cases"][k]["nominal_response_30mm_12rad_s"] for k in ("pulse_0p15s", "dwell_3s")}
calnum = T.calibration_numbers()
Bmb = MB["trajectories"]["B_regime2_sustained_warm_rim_cut"]["multibody"]["free_6dof"]
Amb = MB["trajectories"]["A_regime1_cobble_emergency_retraction"]["multibody"]["free_6dof"]
bat = {(str(r["regime"]), r["scenario"]): r for r in MB["batch_validation"]["rows"]}
bm = MB["batched_model"]
pr = P["regimes"]
tm = lambda k, r="1": B["regimes"][r]["controllers"][k]["compute"]
red = 100.0 * (1.0 - lift(R2[CBF]) / lift(R2[ABL]))
reg = lambda C, k: mos(C[k], "regolith_rate_g_s")
CAP = {"1": 30000.0 / 5.0, "2": 30000.0 / 30.0}
con = [ABL, "continuous_mhe_p", GRD, CBF, "true_state_qpcbf", "mpc_n5"]
pv_constrained = max(R2[k]["P_v_max_Pa"]["max_over_all_episodes"] for k in con)
pv_all = max(R2[k]["P_v_max_Pa"]["max_over_all_episodes"] for k in T.ORDER)
over = {k: R2[k]["overtemp_episodes"]["total_of_250"] for k in T.ORDER}
dirs = [(d, s, q) for c in DIR["sensitivity"].values() for d, rows in c.items() for q in rows
        for s in ("down_cutting_mirror_pair", "up_cutting_mirror_pair")]
ratio = {s: [q[s]["destabilising_ratio_to_k_theta"] for _, x, q in dirs if x == s]
         for s in ("down_cutting_mirror_pair", "up_cutting_mirror_pair")}
dpos = [(d, q["depth_m"], q["down_cutting_mirror_pair"]["destabilising_ratio_to_k_theta"]) for d, s, q in dirs
        if s.startswith("down") and q["down_cutting_mirror_pair"]["destabilising_ratio_to_k_theta"] > 0]
ol = DIR["open_loop_pitch_depth_loop"]
ol_up = [x for x in ol if x["sense"].startswith("up")]
ol_dn = [x for x in ol if x["sense"].startswith("down")]
arr = lambda k, n: np.asarray(TRC[k][n], dtype=float)
hit = int(np.argmax(arr(CBF, "cobble_hit") > 0))                       # first cobble step, controllers 3a and 4
pts = {r: S["regimes"][r]["points"] for r in ("1", "2")}
scs = lambda r, m, k: pts[r][m][k]["summary"]
sval = lambda r, m, k, q: (lambda v: v["mean_over_seeds"] if isinstance(v, dict) else v)(scs(r, m, k)[q])
sp = lambda r, q: S["regimes"][r]["analysis"]["spearman_controller_ranking"][q]["x0.3_vs_x3.0"]
fl = lambda r, q: S["regimes"][r]["analysis"]["rank_flips_tie_tolerant"][q]["n_flips"]
metric_cmp = [m for r in pr.values() for ref in r.values() for o in ref.values() for m in o.values()
              if isinstance(m, dict) and "significant_holm_and_practical" in m]
n_sig = sum(bool(m["significant_holm_and_practical"]) for m in metric_cmp)
n_negl = sum(bool(m["practically_negligible"]) and m["wilcoxon_p_seed_averaged"] is not None
             and m["wilcoxon_p_seed_averaged"] < 0.05 for m in metric_cmp)
ci = lambda m, nd: f"[{T.t(m['hodges_lehmann_95ci'][0], nd).replace('$-$', '-')}, {T.t(m['hodges_lehmann_95ci'][1], nd).replace('$-$', '-')}]"
ab2, ab1 = pr["2"][CBF][ABL], pr["1"][CBF][ABL]
v41 = {r: pr[r][CBF][FIX] for r in ("1", "2")}
mc = "success_mcnemar_exact_majority"
pn = lambda p: T.pfmt(p).strip("$")
energy_cols = [v["energy_residual_pct"] for v in TA.values() if isinstance(v, dict) and "energy_residual_pct" in v]
hot, cold_adv = TA["hot_column_gate2"], TA["cold_column_regime1_operational_advective"]
warm_adv, cold_st = TA["hot_column_regime2_advective"], TA["cold_column_regime1_operational_stationary_5s"]
se = {r: [mos(B["regimes"][r]["controllers"][k], "specific_energy_J_g") for k in T.ORDER] for r in ("1", "2")}
rm = {d: max((C[k]["N_hat_rmse_grounded_N_pooled" if d == 1 else "N_hat_rmse_grounded_N"], k, r)
             for r, C in (("1", c1), ("2", c2)) for k in T.ORDER) for d, c1, c2 in ((1, R1, R2), (2, Q1, Q2))}
grounded = [r for r in bat.values() if max(r["airborne_steps_multibody"], r["liftoff_steps_batched"]) <= 1]
bkey = lambda r, s, k: bat[(r, s)][k]

# ---- shallow reference, telemetry FIM, controller-1 MuJoCo replay, observer audit and plant verification ----
from geocryo_robot.env import excavation_interface as _xi  # noqa: E402
SH = load("optionb_shallow_ref.json")
PV = load("phase4_plant_verification.json")
F60 = FIM["full_telemetry_60hz"]["cases"]
TR2 = load("optionb_fig5_trace.json")["regimes"]["2"]["controllers"]
FC = MB["fixed_conservative_replay"]
lab = lambda k: T.NAMES[k].split()[0]
_pe = R2[FIX]["per_episode"]
_ot = np.asarray(_pe["overtemp_steps"]).reshape(5, 50) > 0          # seed-major (5 seeds x 50 scenarios)
_tl = np.asarray(_pe["T_s_max_K"]).reshape(5, 50) > _xi.REGIMES[2]["T_limit"]
ot_scen, tl_scen = int(_ot.any(0).sum()), int(_tl.any(0).sum())
tlim_fix = R2[FIX]["overtemp_limit_episodes_total"]
SHK = SH["controllers"]
shg = lambda r: SH["regimes"][r]
shd = lambda r: SH["draw2"]["regimes"][r]
sh_s = {r: [shg(r)["shallow"][k]["success_rate_pct"] for k in SHK] for r in ("1", "2")}
sh_d2 = {r: [shd(r)["shallow"][k]["success_rate_pct"] for k in SHK] for r in ("1", "2")}
law = {r: [shg(r)["control_law_effect"]["comparisons"][k][mc] for k in SHK] for r in ("1", "2")}
point = {r: [shg(r)["operating_point_effect"]["comparisons"][k][mc] for k in SHK] for r in ("1", "2")}
shreg = lambda r, k: mos(shg(r)["shallow"][k], "regolith_rate_g_s")
fim60_inst = F60["full_60hz"]["tau_tc_2s"]["multi_depth"]["installed_drift"]["crlb_relative_pct"]
fim60_w = {t: F60["full_60hz"][t]["multi_depth"]["white"]["crlb_relative_pct"] for t in ("tau_tc_0s", "tau_tc_2s")}
est, sub, cons, mpcv = PV["estimator"]["summary"], PV["substep"], PV["conservation"]["summary"], PV["mpc"]
e1 = lambda x: f"{x:.1e}".replace("e-0", "e-")
rows_mb = MB["batch_validation"]["rows"] + FC["rows"]
gap = max(abs(r["distance_m_batched"] - r["distance_m_multibody"]) for r in rows_mb)
lo_runs = [bat[("1", 10)], bat[("1", 26)]]
obs = {(r, k): B["regimes"][r]["controllers"][k]["observer_rmse_gt_requirement"] for r in ("1", "2") for k in T.ORDER}
obs_max = max(obs.items(), key=lambda kv: kv[1]["episodes_total"])
obs_rmse_max = max(v["max_episode_rmse_N"] for v in obs.values())
QPC = [ABL, CBF, "true_state_qpcbf", "mpc_n5"]                       # controllers with an emergency fallback
fb = {r: [100.0 * B["regimes"][r]["controllers"][k]["fallback"]["fallback_frac"] for k in QPC] for r in ("1", "2")}
CON5 = ["continuous_mhe_p", GRD, CBF, "true_state_qpcbf", "mpc_n5"]  # controllers with the contact constraint
viol = {r: [B["regimes"][r]["controllers"][k]["true_barrier_violation"]["episodes_total"] for k in CON5] for r in ("1", "2")}
surge = {r: {k: B["regimes"][r]["controllers"][k]["cobble_surge"] for k in T.ORDER} for r in ("1", "2")}
surge_contact = {r: max((s["vmax_over_vcmd_cobble_contact_episodes"]["max"], k) for k, s in surge[r].items()
                        if s["vmax_over_vcmd_cobble_contact_episodes"]) for r in ("1", "2")}
surge_away = max(s["vmax_over_vcmd_away_from_cobble"]["max"] for r in ("1", "2") for s in surge[r].values())
surge_n = sum(s["episodes_away_from_cobble_over_1p25"] for r in ("1", "2") for s in surge[r].values())
on_pid = R2["pid_baseline"]["liftoff_onsets"]


def _om(k):                    # Regime-2 trace: drum-1 speed on the cutting steps (boom deeper than 5 mm)
    om, d = np.asarray(TR2[k]["omega_drum1"], float), np.asarray(TR2[k]["depth_m"], float)
    o = om[d > 0.005]
    return float(o.mean()), float(np.mean(o <= 0.5))


om_stats = [_om(k) for k in QPC]
SAFE6 = [ABL, "continuous_mhe_p", GRD, CBF, "true_state_qpcbf", "mpc_n5"]
hfs = P["holm_family_summary"]["regimes"]
# ---- end of block ----

# ---- controller 4-RG, its MuJoCo replay and the experimental envelope anchor ----
RG = load("optionb_reference_governor.json")
MBR = load("multibody_crosscheck_rg.json")
ANC = load("experimental_envelope_anchor.json")
RGK, SHL = T.RGK, "mhe_qpcbf_shallow"
rgp = lambda r: RG["regimes"][r][RGK]                                  # 4-RG, primary draw
rgd = lambda r: RG["draw2"]["regimes"][r][RGK]                         # 4-RG, draw 2
rgc = lambda r, k: RG["regimes"][r]["comparator_headlines"][k]         # comparators, primary draw
rgv = lambda r, k: RG["regimes"][r]["paired_vs_comparators"][k]        # 4-RG minus comparator, primary draw
rgv2 = lambda r, k: RG["draw2"]["regimes"][r]["paired_vs_comparators"][k]   # 4-RG minus comparator, draw 2
p3 = lambda p: T.pfmt3(p).strip("$")
bc = lambda r, k: f"{rgv(r, k)[mc]['ref_only_success_b']}/{rgv(r, k)[mc]['other_only_success_c']}"
RGP = RG["parameters"]["selected"]
ga = lambda r: rgp(r)["governor_activity"]
mbp = lambda r, q: MBR["per_regime"][r][q]
mb4 = MBR["reference_replays_same_batch_scenarios"]["mhe_qpcbf"]
mbrow = {(str(x["regime"]), x["scenario"]): x for x in MBR["rows"]}
APA = ANC["part_a_proctor_2021_blade_force_envelope"]
APB = ANC["part_b_ice_morphology_validity_boundary"]
ameas = APA["source"]["measured"]
apool = APB["geocryo_dig_simulated"]["pooled"]
aric, ager = APB["cross_comparison"]["ricardo_2026"], APB["cross_comparison"]["gertsch_2006_2008"]
alit = APB["literature"]
# ---- end of block ----

# ---- energy balance, constant-depth phase map, stress and sensitivity runs (phase_map.json) ----
PM = load("phase_map.json")
EB, EW = PM["eq9_energy_balance"], PM["eq9_before_after"]
EA = {r: EB[f"R{r}_phase_map_all_blocks"] for r in ("1", "2")}
pp = lambda r, k, d=1: PM["pareto_frontier"][r][f"draw{d}"]["points"][k]
hull = lambda r, d=1: PM["pareto_frontier"][r][f"draw{d}"]["refined"]["hull_gap_specified_depths"]
stress = lambda r, cond, k: PM["constant_depth_under_stress"][r]["conditions"][cond]["points"][k]["strict_success_pct"]
msafe = lambda r: PM["constant_depth_under_stress"][r]["mean_safe_water_rate_g_s_over_conditions"]
cob = lambda r, m, k: PM["cobble_sweep"][r]["table"][m]["controllers"][k]["strict_success_pct"]
coh = lambda r, m, k: PM["cohesion_sweep"][r]["table"][m]["controllers"][k]["strict_success_pct"]
gov = {(x["m_low"], x["m_high"], round(1000 * x["d_min"])): x for x in PM["governor_grid"]["table"]}
G78, G89, G95, GD6, GD12 = [gov[k] for k in ((0.7, 0.8, 8), (0.8, 0.9, 8), (0.9, 0.95, 8), (0.7, 0.8, 6), (0.7, 0.8, 12))]
gn = lambda x, q: x[q]["successes_of_50"]
res = {(r, d): PM["contact_reserve"][f"R{r}_draw{d}"] for r in ("1", "2") for d in (1, 2)}
rs = lambda r, d, w, q="strict_success_pct": res[(r, d)][w][q]
rmc = lambda r, d: res[(r, d)]["reserve_minus_nominal"]["mcnemar"]["majority_over_seeds"]
dl = lambda r, k, d, q="strict_success_pct": PM["delta_sensitivity"][r][k][d][q]
ntot = sum(EA[r]["n_episodes"] for r in ("1", "2"))
REV = T.velocity_reversals()
UCS1 = max(v["ucs_equivalent_start_kPa"][1] for k, v in APB["geocryo_dig_simulated"]["per_regime_draw"].items() if k == "R1_primary")
UNC = round(1000.0 * APB["literature"]["gertsch_2006_2008"]["saturated_UCS_MPa"][0] / UCS1, -2)
ENV = {n: APA["density_ranges"][n] for n in T.ANCHOR_RANGES}
E1 = ENV["primary_1520_1940"]["by_rake"]
FR = APA["force_ratio_vs_delta"]["by_rake"]
RK = ("10", "20", "30")
fim_1s = F60["one_sample_per_depth"]["tau_tc_2s"]["multi_depth"]["white"]["crlb_relative_pct"]
fim_diff = 100.0 * max(abs(a / b - 1.0) for a, b in zip(fim_1s, fim_md["crlb_relative_pct"]))
fim_frozen = 100.0 * FIM["full_telemetry_60hz"]["frozen_cohesion_multi_depth_one_sample"]["max_rel_diff_crlb_vs_canonical_multi_depth"]
_e205 = math.exp(9.550426 - 5723.265 / 205.0 + 3.53068 * math.log(205.0) - 0.00728332 * 205.0)       # Murphy-Koop, Pa
SUBL = _e205 * math.sqrt(0.0180153 / (2 * math.pi * 8.314462618 * 205.0)) / 917.0 * 1000.0 * 3600.0   # Hertz-Knudsen, mm/h
BTS = CAL["bts_fit"]["data_points"]
LF = load("longfox_crosscheck.json")["inputs"]
LFSUM = [70.0 + LF[d]["delta_deg"] + b + LF[d]["phi_deg"] for d, b in (("0.03", 33.0), ("0.05", 35.0), ("0.07", 37.0))]
HAY = [k * 2.7 / 350.0 ** 3 for k in (7.4e-4, 3.4e-3)]
_seen = {}
for _r, _x in pr.items():
    for _a, _y in _x.items():
        for _b, _z in _y.items():
            for _q, _m in _z.items():
                if isinstance(_m, dict) and "significant_holm_and_practical" in _m:
                    _seen.setdefault((_r, frozenset((_a, _b)), _q), []).append(_m)
n_dist = len(_seen)
n_sig_d = sum(any(m["significant_holm_and_practical"] for m in v) for v in _seen.values())
n_negl_d = sum(bool(v[0]["practically_negligible"]) and v[0]["wilcoxon_p_seed_averaged"] is not None
               and v[0]["wilcoxon_p_seed_averaged"] < 0.05 for v in _seen.values())
loep = lambda C, k: C[k]["liftoff_episodes"]["total_of_250"]
sideR = {r: T.rg_side(r) for r in ("1", "2")}
SH1 = [k for k in SHK if shg("2")["shallow"][k]["liftoff_free_pct"] < 100.0]
n_sh_lo = round(sum(2.5 * (100.0 - shg("2")["shallow"][k]["liftoff_free_pct"]) for k in SHK))
pc = lambda v: T.t(v, 1)
# ---- 4-RG2, third draw, Regime 1 depths to 35 mm, dual Regime 2 audit, velocity reversals ----
P7 = T.p7()
VR, SSD, MB2 = load("velocity_reversals.json"), load("strong_soil_precobble_depth.json"), load("multibody_crosscheck_rg2.json")["per_regime"]
tb = lambda r, d, k: P7["draws"][r][f"draw{d}"]["table"][k]
S7 = lambda r, d, k: g(tb(r, d, k)["strict_success_pct"])
W7 = lambda r, d, k, nd=1: f(tb(r, d, k)["water_rate_g_s"], nd)
vd = lambda r, d: P7["draws"][r][f"draw{d}"]["verdict"]
fg7 = lambda r, d: vd(r, d)["frontier_gap"]["both"]
FCI = lambda G: f"[{f(G['ci95_pct'][0], 2)}, {f(abs(G['ci95_pct'][1]) if G['ci95_pct'][1] == 0 else G['ci95_pct'][1], 2)}]"
pr3 = lambda r, k: vd(r, 3)["paired"][k]
sx = lambda r, a, v, k: g(P7["stress"][r][a][v][k]["strict_success_pct"])
wx = lambda r, a, v, k, nd=1: f(P7["stress"][r][a][v][k]["water_rate_g_s"], nd)
BD, BE = P7["r1_boundary"]["nominal"]["table"], P7["r1_boundary"]["enlarged"]["table"]
DT = P7["r2_dual_thermal"]["draw1"]
X3 = P7["eq3_fix"]
GP2 = P7["governor"]["selected"]
dv_ = lambda t, k: f(VR["stopped_drum_max_step_mm_s"][{"before": "without_reversal", "after": "with_reversal"}[t]][k], 1)
VC, VF = VR["counts"], VR["refinement"]
SS = SSD["scenarios"]
ss_out = [x[GRD] for x in SS.values() if x[GRD]["stall_steps"] == 0]
ss_in = [x[GRD] for x in SS.values() if x[GRD]["stall_steps"] > 0]
DUALK = [k for k in DT if k != "4-RG" and not k.startswith("3c") and k not in ("1@25mm", "1@30mm", "1@35mm", "4@25mm", "4@30mm", "4@35mm")]
pc2 = lambda v: "$-$" + f(-v, 2) if v < 0 else f(v, 2)
FCS = lambda G: f"[{pc2(G['ci95_pct'][0])}, {f(abs(G['ci95_pct'][1]), 2)}]"
cdom = lambda r: [m for m in ("1.0", "1.5", "2.0", "2.5", "3.5", "4.5") if PM["cobble_sweep"][r]["table"][m]["4RG_minus_other"][FIX]["dominates"]]
rr = lambda xs, k, nd: f"{f(min(x[k] for x in xs), nd)}--{f(max(x[k] for x in xs), nd)}"
# ---- end of the phase-map block ----


DERIVED = {
    "N_f slope ratio a_f1/a_f2": -af1 / af2,
    "equal-torque front lift-off torque a0/(-(a_f1+a_f2))": a0 / (-(af1 + af2)),
    "reserve fraction k=3 (%)": 100 * k3["reserve_fraction_of_W_per_axle_pair"],
    "fixed stall share (%)": 100.0 - R2[FIX]["stall_free_pct"], "fixed lift-off share (%)": 100.0 - R2[FIX]["liftoff_free_pct"],
    "fixed over-temperature share (%)": 100.0 - R2[FIX]["overtemp_free_pct"],
    "fixed regolith share of the hopper cap, R1 (%)": 100.0 * reg(R1, FIX) / CAP["1"],
    "hopper caps (g/s) R1": CAP["1"], "R2": CAP["2"],
    "uncobbled strength ratio": UNC, "sublimation at 205 K (mm/h)": SUBL, "phase-map runs": ntot,
    "Hayne coefficient at k_s": HAY[0], "Hayne coefficient at k_d": HAY[1],
    "distinct comparisons": n_dist, "distinct significant": n_sig_d, "distinct negligible": n_negl_d,
    "72 N run: power increase (%)": 100.0 * (hi["P_elec_mean_W"] / lo["P_elec_mean_W"] - 1.0),
    "3c peak above T_safe (K)": R2[GRD]["T_s_max_K"]["max_over_all_episodes"] - 210.0,
    "paired metric comparisons": len(metric_cmp), "significant": n_sig, "negligible with raw p < 0.05": n_negl,
    "exponent gap": calnum["n_measured"] - calnum["n_lf_betastar"], "exponent measured": calnum["n_measured"],
    "exponent LF beta*": calnum["n_lf_betastar"], "exponent LF fixed": calnum["n_lf_fixed"], "exponent 2-pt": calnum["n_two_point"],
    "Regime-1 control period (ms)": 1000 / 60, "flip comparisons (36 pairs x 3)": 36 * 3,
    "lag attenuation pulse (%)": 100 * resp["pulse_0p15s"]["lag_attenuation"],
    "lag attenuation dwell (%)": 100 * resp["dwell_3s"]["lag_attenuation"],
    "observer requirement (N)": 0.3 * B["ground_contact_constraint"]["N_margin_N"],
    "Liu cohesion (MPa)": CAL["temperature_sensitivity"]["c_at_77K_Pa"] / 1e6,
    "active tests": 102, "collected tests": 113,          # checked against the collected suite by tests/test_cobble_bound_and_manuscript.py
    "Regime-2 commanded stroke (m)": _xi.REGIMES[2]["n_steps"] * _xi.REGIMES[2]["travel_per_step"],
    "Regime-2 commanded speed (m/s)": _xi.REGIMES[2]["travel_per_step"] / _xi.REGIMES[2]["dt"],
    "sub-steps per Regime-1 step": math.ceil(_xi.REGIMES[1]["dt"] / 0.002 - 1e-9),
    "sub-steps per Regime-2 step": math.ceil(_xi.REGIMES[2]["dt"] / 0.002 - 1e-9),
    "fixed R2 regolith share of the hopper cap (%)": 100.0 * reg(R2, FIX) / CAP["2"],
    "hot-column mass residual per m^2": hot["mass_residual_kg_per_footprint"] / 0.08,
    "largest MuJoCo travel gap (m)": gap,
    "mean pitch r of the two R1 lift-off runs": float(np.mean([r["pitch_pearson_r"] for r in lo_runs])),
    "trace omega mean min": min(m for m, _ in om_stats), "trace omega mean max": max(m for m, _ in om_stats),
    "trace omega <= 0.5 share min (%)": 100 * min(q for _, q in om_stats),
    "trace omega <= 0.5 share max (%)": 100 * max(q for _, q in om_stats),
    "surge threshold (v_x max / v_cmd)": 1.25,
    "PID R2 mean lift-off steps": lift(R2["pid_baseline"]),
    "controller-1 OT scenarios": ot_scen, "controller-1 T_lim scenarios": tl_scen,
    "lift-off steps 3a": arr(ABL, "wheel_liftoff").sum(), "4": arr(CBF, "wheel_liftoff").sum(),
    "pre-impact axle load (N)": arr(CBF, "N_front_N")[hit - 1], "pre-impact torque (N m)": arr(CBF, "tau_motor_drum1_Nm")[hit - 1],
    "payload at impact (kg)": arr(CBF, "payload_drum1_kg")[hit] + arr(CBF, "payload_drum2_kg")[hit],
    "fixed peak torque (N m)": arr(FIX, "tau_motor_drum1_Nm").max(), "fixed min axle load (N)": arr(FIX, "min_axle_load_N").min(),
}
# effective cohesion and GRC-3 cohesion bounds are printed in kPa (the JSONs store Pa)
for _k, _r in APB["geocryo_dig_simulated"]["per_regime_draw"].items():
    for _q in ("min", "median", "max"):
        DERIVED[f"{_k} c_eff start {_q} (kPa)"] = _r["c_eff_start_Pa"][_q] / 1000.0
    DERIVED[f"{_k} c_eff at cobble max (kPa)"] = _r["c_eff_at_cobble_Pa"]["max"] / 1000.0
DERIVED["pooled c_eff start min (kPa)"], DERIVED["pooled c_eff start max (kPa)"] = [v / 1000.0 for v in apool["c_eff_start_Pa"]]
DERIVED["pooled c_eff at cobble max (kPa)"] = apool["c_eff_at_cobble_max_Pa"] / 1000.0
DERIVED["4-RG d_min (mm)"], DERIVED["4-RG r_up (mm/s)"] = 1000.0 * RGP["R1"]["d_min"], 1000.0 * RGP["R1"]["r_up"]
for i, r in enumerate(itertools.chain(T.scale_rows("1"), T.scale_rows("2"))):      # sweep table: lift-off shares etc.
    for j, tok in enumerate(re.findall(r"(?<=& )\d+(?:\.\d+)?", r)):
        DERIVED[f"scale row {i} cell {j}"] = float(tok)
for d, s, q in dirs:
    DERIVED[f"psi_m {d} {q['depth_m']}"] = q["psi_m_deg"]
for s, v in ratio.items():
    DERIVED[f"{s} min"], DERIVED[f"{s} max"] = min(v), max(v)
for d in {x[0] for x in dirs}:
    for s in ratio:
        v = [q[s]["destabilising_ratio_to_k_theta"] for a, b, q in dirs if a == d and b == s]
        DERIVED[f"{s} {d} min"], DERIVED[f"{s} {d} max"] = min(v), max(v)
for i, x in enumerate(ol):                       # open-loop table: cohesion printed in kPa
    DERIVED[f"open-loop run {i} cohesion (kPa)"] = x["cohesion_Pa"] / 1000.0
for d, v in DIR["down_cutting_vertical_sign_change_depth_m"].items():
    DERIVED[f"sign-change depth {d} (mm)"] = 1000 * v

KEY = [
    # abstract
    ("abstract adaptive", f"At the target depth the eight adaptive controllers reach {g(min(suc(R1, AD) + suc(Q1, AD)))}--{g(max(suc(R1, AD) + suc(Q1, AD)))}\\% strict success in R1 and {g(min(suc(R2, AD) + suc(Q2, AD)))}--{g(max(suc(R2, AD) + suc(Q2, AD)))}\\% in R2; a shallow open-loop schedule reaches {g(suc(R1, [FIX])[0])}\\% and {g(suc(R2, [FIX])[0])}\\%, and three controllers given its depth are not distinguishable from it in success."),
    ("abstract 4-RG2 R2", f"The start-shallow governor 4-RG2 reaches {S7('2', 1, '4-RG2')}\\% in R2 on three scenario draws, at {W7('2', 1, '4-RG2', 0)}--\\SI{{{W7('2', 3, '4-RG2', 0)}}}{{g/s}} of water; on the third, unseen draw it lies {f(fg7('2', 3)['gap_pct'], 2)} points above the frontier of constant depths (95\\% CI {FCI(fg7('2', 3))})."),
    ("abstract 4-RG2 R1", f"In R1 it does not: on the primary draw a constant \\SI{{20}}{{mm}} cut gives {S7('1', 1, '1@20mm')}\\% at \\SI{{{W7('1', 1, '1@20mm', 0)}}}{{g/s}}, 4-RG2 {S7('1', 1, '4-RG2')}\\% at {W7('1', 1, '4-RG2', 0)}."),
    ("abstract stress", f"At three times the cohesion 4-RG2 keeps {sx('1', 'cohesion', '3.0', '4-RG2')}\\% (R1) and {sx('2', 'cohesion', '3.0', '4-RG2')}\\% (R2), the schedule {sx('1', 'cohesion', '3.0', '1')} and {sx('2', 'cohesion', '3.0', '1')}\\%; with $\\times$4.5 cobbles, beyond its reserve, it falls to {sx('1', 'cobble', '4.5', '4-RG2')} and {sx('2', 'cobble', '4.5', '4-RG2')}\\%, and constant 6--\\SI{{8}}{{mm}} cuts under controller 4 are safer."),
    ("abstract FIM", f"Even full telemetry bounds cohesion and ice content only to {f(fim60_inst[0], 0)}\\% and {f(fim60_inst[2], 0)}\\% of nominal."),
    # calibration range, warm regime, energy balance
    ("tier 1", f"{len(BTS)} BTS points between {f(min(b['T_K'] for b in BTS), 0)} and \\SI{{{f(max(b['T_K'] for b in BTS), 0)}}}{{K}} and {g(min(b['ice_wt_pct'] for b in BTS))}--{g(max(b['ice_wt_pct'] for b in BTS))}\\% ice, which the four coefficients of the model fit with no residual degree of freedom"),
    ("sublimation 205 K", f"At its upper temperature of \\SI{{205}}{{K}} ice sublimates into vacuum at \\SI{{{f(SUBL, 1)}}}{{mm/h}}"),
    ("energy main", f"over the {ntot} sweep runs of Section~\\ref{{sec:phase}} and the {sum(X3['canonical_after'][r]['n_episodes'] for r in ('R1', 'R2'))} benchmark episodes the deposited heat is at most {f(X3['sweeps_after']['R1']['heat_over_supply_max'], 4)} (Regime~1) and {f(X3['sweeps_after']['R2']['heat_over_supply_max'], 4)} (Regime~2) of the work supplied by drums and wheels, the net work on the soil at most {f(X3['sweeps_after']['R2']['net_soil_work_over_supply_max'], 5)}, and the clamp at zero removes {f(max(X3[a][r]['clipped_over_supply_max_pct'] for a in ('canonical_after', 'sweeps_after') for r in ('R1', 'R2')), 4)}\\% of the supply"),
    ("energy supplement", f"The heat reaches at most {f(X3['sweeps_after']['R1']['heat_over_supply_max'], 4)} of the supply in Regime~1 and {f(X3['sweeps_after']['R2']['heat_over_supply_max'], 4)} in Regime~2, and the net work on the soil {f(X3['sweeps_after']['R1']['net_soil_work_over_supply_max'], 5)} and {f(X3['sweeps_after']['R2']['net_soil_work_over_supply_max'], 5)}"),
    ("energy clamp", f"removed up to {f(X3['sweeps_before']['R1']['clipped_over_supply_max_pct'], 2)}\\% and {f(X3['sweeps_before']['R2']['clipped_over_supply_max_pct'], 2)}\\% of the supply in the sweeps and {f(X3['canonical_before']['R1']['clipped_over_supply_max_pct'], 2)}\\% and {f(X3['canonical_before']['R2']['clipped_over_supply_max_pct'], 2)}\\% in the benchmark"),
    ("energy effect", f"The reversal changes the strict outcome of {sum(v['episodes_success_changed'] for v in X3['canonical_before_after'].values())} of the {sum(X3['canonical_after'][r]['n_episodes'] for r in ('R1', 'R2'))} benchmark episodes."),
    ("surge change", f"from {dv_('before', CBF)} to \\SI{{{dv_('after', CBF)}}}{{mm/s}} for controllers 3a and 4 and from {dv_('before', GRD)} to \\SI{{{dv_('after', GRD)}}}{{mm/s}} for 3c, and raises it from {dv_('before', 'continuous_mhe_p')} to \\SI{{{dv_('after', 'continuous_mhe_p')}}}{{mm/s}} for 3b"),
    ("reversals main", f"the Regime~2 traces contain {VC['total']} step-to-step velocity reversals (scenario 32) and the Regime~1 traces none"),
    ("reversals classes", f"In {VC['follows_command']} of them the commanded drum speed reverses on the same steps and the travel speed follows it by less than \\SI{{{f(math.ceil(VR['follows_command_max_abs_dv_mm_s']), 0)}}}{{mm/s}} per step; {VC['cobble_restart']} occur at the cobble, where the front drum stops and restarts under 3a, 3b and 4, the guard of 3c retracts it and the filter of 5 stops it for one step; the {VC['constant_command']} of the fixed schedule occur at a constant command, while its front drum slows and recovers on the cobble or on leaving it"),
    ("reversals refinement", f"changes the distance traveled by at most {f(VF['max_travel_diff_pct'], 2)}\\%"),
    ("reversals refinement supplement", f"The distance traveled changes by at most {f(VF['max_travel_diff_pct'], 2)}\\% and the RMS difference of the velocity is at most \\SI{{{f(VF['max_rms_diff_mm_s'], 1)}}}{{mm/s}}"),
    ("worst mass residual", f"The largest water residual of any audited column, \\SI{{{warm_adv['mass_residual_kg_per_footprint']:.2e}}}{{kg}} per footprint in the hot advective Regime~2 column, is \\num{{{warm_adv['mass_residual_relative_to_throughput']:.1e}}} of its throughput"),
    # terrestrial comparison
    ("peaks main", f"Measured peaks exceed the means by {f(calnum['maxmean'][1], 2)} and {f(calnum['maxmean'][2], 2)}$\\times$ at 50 and \\SI{{70}}{{mm}}"),
    ("max/mean range", f"{rng(calnum['maxmean'], 2)}$\\times$"),
    ("Long-Fox inputs", f"With $\\delta = 0.67\\phi$ our inputs are $\\delta = \\ang{{{f(LF['0.03']['delta_deg'], 2)}}}$, \\ang{{{f(LF['0.05']['delta_deg'], 2)}}} and \\ang{{{f(LF['0.07']['delta_deg'], 2)}}}, against 29.47, 29.11 and \\ang{{28.77}} printed in their Table~1, and with their failure angles the sum $\\rho+\\delta+\\beta+\\phi$ is {f(min(LFSUM), 0)}--\\ang{{{f(max(LFSUM), 0)}}}."),
    ("anchor result", f"None of the six published maxima lies inside the model range, and {('zero', 'one', 'two', 'three', 'four', 'five', 'six')[ENV['primary_1520_1940']['summary']['uncertainty_band_overlaps_envelope']]} of the six uncertainty bands overlap it. The largest modeled horizontal force falls short of the published one by factors of {f(E1['10']['F_x_check']['published_over_envelope_max'], 2)}, {f(E1['20']['F_x_check']['published_over_envelope_max'], 2)} and {f(E1['30']['F_x_check']['published_over_envelope_max'], 2)}."),
    ("anchor ratio", f"The direction of the force differs as well: at \\ang{{10}} the model gives $|F_z|/F_x$ of {f(E1['10']['abs_Fz_over_Fx']['min'], 2)}--{f(E1['10']['abs_Fz_over_Fx']['max'], 2)} against a published {f(FR['10']['published_ratio_of_maxima'], 3)}, and the published ratios would need $\\delta = \\ang{{{f(min(FR[k]['delta_that_reproduces_the_published_ratio_deg'] for k in RK), 0)}}}$--\\ang{{{f(max(FR[k]['delta_that_reproduces_the_published_ratio_deg'] for k in RK), 0)}}}, more than $\\phi$ itself."),
    ("anchor supplement", "None of the six published maxima lies inside the model range, for either density range, and four of the six uncertainty bands overlap it."),
    ("anchor trend", f"The published horizontal force rises with the rake; the model median does not ({f(E1['10']['F_x_N']['median'], 1)}, {f(E1['20']['F_x_N']['median'], 1)} and \\SI{{{f(E1['30']['F_x_N']['median'], 1)}}}{{N}}). The magnitude of the vertical force falls with the rake in both"),
    ("anchor delta", f"The ratios of the published maxima, {f(FR['10']['published_ratio_of_maxima'], 3)}, {f(FR['20']['published_ratio_of_maxima'], 3)} and {f(FR['30']['published_ratio_of_maxima'], 3)}, would need $\\delta = \\ang{{{f(FR['10']['delta_that_reproduces_the_published_ratio_deg'], 1)}}}$, \\ang{{{f(FR['20']['delta_that_reproduces_the_published_ratio_deg'], 1)}}} and \\ang{{{f(FR['30']['delta_that_reproduces_the_published_ratio_deg'], 1)}}}, i.e.\\ {f(FR['30']['that_delta_over_phi'], 2)} to {f(FR['10']['that_delta_over_phi'], 2)} times $\\phi$."),
    ("delta main", f"The closed-loop results depend on $\\delta$, too: from the nominal \\ang{{20}} to \\ang{{28.5}}, strict success in Regime~1 falls from {f(dl('1', RGK, '20'), 1)} to {f(dl('1', RGK, '28.5'), 1)}\\% for 4-RG and from {f(dl('1', CBF, '20'), 0)} to {f(dl('1', CBF, '28.5'), 0)}\\% for controller~4; in Regime~2 the lift-off-free share of controller~4 falls from {f(dl('2', CBF, '20', 'liftoff_free_pct'), 1)} to {f(dl('2', CBF, '28.5', 'liftoff_free_pct'), 1)}\\%, while 4-RG stays at {f(dl('2', RGK, '28.5'), 0)}\\% (Table~\\Sref{{S:tab:delta}}{{{SNUM.get('S:tab:delta', 0)}}})."),
    ("delta supplement", f"At \\ang{{28.5}} the shallow cuts keep {f(dl('1', FIX, '28.5'), 0)}\\% in Regime~1 and 4-RG drops to {f(dl('1', RGK, '28.5'), 1)}\\%; in Regime~2 4-RG keeps {f(dl('2', RGK, '28.5'), 1)}\\% and the fixed schedule drops to {f(dl('2', FIX, '28.5'), 0)}\\%."),
    ("uncobbled strength", f"{UNC:.0f}$\\times$"),
    # MuJoCo
    ("MuJoCo weak runs", f"the runs of controller~4 without lift-off have $r$ of {rng([r['pitch_pearson_r'] for r in grounded], 2)}, the lowest values being {f(bat[('2', 5)]['pitch_pearson_r'], 3)} and {f(bat[('2', 45)]['pitch_pearson_r'], 3)} in Regime~2 scenarios 5 and 45, where the pitch hardly moves (RMSE at most \\SI{{{f(max(bat[('2', s)]['pitch_rmse_deg'] for s in (5, 45)), 3)}}}{{\\degree}})"),
    ("MuJoCo 4-RG batch", f"4-RG loses contact in none of its ten batch replays, with a mean $r$ of {f(mbp('1', 'batch_scenarios')['pitch_pearson_r_mean'], 3)} and {f(mbp('2', 'batch_scenarios')['pitch_pearson_r_mean'], 3)} and a mean axle-load RMSE of \\SI{{{f(mbp('1', 'batch_scenarios')['axle_load_rmse_N_mean'], 2)}}}{{N}} and \\SI{{{f(mbp('2', 'batch_scenarios')['axle_load_rmse_N_mean'], 2)}}}{{N}} in Regimes~1 and~2"),
    ("MuJoCo 4-RG R2", "in Regime~2 that batch has no lift-off."),
    # estimation
    ("estimator", f"{f(est['affine_3s_rmse_K_range'][0], 2)}--\\SI{{{f(est['affine_3s_rmse_K_range'][1], 2)}}}{{K}} on the development scenarios, against {f(est['lag_inversion_N30_rmse_K_range'][0], 1)}--\\SI{{{f(est['lag_inversion_N30_rmse_K_range'][1], 1)}}}{{K}}"),
    ("observer tuning", "tuned only on development seeds 9001 and 9002"),
    ("FIM rows", f"the two rows agree within {f(fim_diff, 1)}\\%"),
    ("FIM rows supplement", f"With the cohesion frozen the 60~Hz code reproduces the main-text row within {f(fim_frozen, 2)}\\%."),
    ("FIM 60 Hz white", f"idealized white-noise sensor brings the friction angle to {f(fim60_w['tau_tc_2s'][1], 1)}\\%"),
    ("FIM 60 Hz white main", f"With idealized white noise the friction bound is {f(fim60_w['tau_tc_2s'][1], 1)}\\%"),
    ("Hayne coefficient", f"gives a coefficient $K_c\\,\\chi/(\\SI{{350}}{{K}})^3$ of \\SI{{{HAY[0]:.1e}}}{{W/(m.K^4)}} for $k_s$ to \\SI{{{HAY[1]:.1e}}}{{W/(m.K^4)}} for $k_d$"),
    # benchmark
    ("fixed OT", f"{ot_scen} of its 50 scenarios exceed $T_{{\\mathrm{{safe}}}}$ and {tl_scen} exceed the \\SI{{220}}{{K}} limit"),
    ("surge main", f"the travel speed peaks at {f(surge_contact['2'][0], 2)} times the command in Regime~2, under the fixed schedule, and at {f(surge_contact['1'][0], 2)} times in Regime~1"),
    ("shallow R2", f"In Regime~2 they reach {f(min(sh_s['2']), 0)}--{f(max(sh_s['2']), 0)}\\% on the primary draw ({' and '.join(g(v) for v in sorted(set(sh_d2['2'])))}\\% on draw~2) against the fixed schedule's {g(shg('2')['fixed_conservative']['success_rate_pct'])}\\% ({g(shd('2')['fixed_conservative']['success_rate_pct'])}\\%)"),
    ("shallow failures", "their remaining failures are stalls. They also capture"),
    ("shallow pairs", f"they succeed in {min(m['other_only_success_c'] for m in law['2'])} or {max(m['other_only_success_c'] for m in law['2'])} in which it fails ($p_{{\\mathrm{{Holm}}}} \\ge {f(min(m['p_holm'] for m in law['2']), 3)}$)"),
    ("PID LO episodes", f"({R2['pid_baseline']['liftoff_episodes']['total_of_250']} of 250 episodes)"),
    ("comparisons distinct", f"A pair whose two controllers are both references appears twice, so the {len(metric_cmp)} metric comparisons are {n_dist} distinct ones."),
    ("paired counts", f"Of the {n_dist} distinct paired metric comparisons, {n_sig_d} are significant after correction and exceed the practical floor; {n_negl_d} have a raw $p<0.05$ but are practically negligible"),
    ("barrier R2", f"In Regime~2 it changes the number of episodes with lift-off from {loep(R2, ABL)} to {loep(R2, CBF)} of 250 and leaves strict success at {f(R2[CBF]['success_rate_pct'], 1)}\\%."),
    ("barrier R1", f"In Regime~1 the episodes with lift-off fall from {loep(R1, ABL)} to {loep(R1, CBF)} and strict success rises from {f(R1[ABL]['success_rate_pct'], 0)}\\% to {f(R1[CBF]['success_rate_pct'], 0)}\\%, which is not significant ($p_{{\\mathrm{{Holm}}}} = {pn(ab1[mc]['p_holm'])}$)."),
    # reference governor
    ("4-RG R2 paired", f"In the paired test it wins {bc('2', FIX)} against the fixed schedule ($p_{{\\mathrm{{Holm}}}} = {p3(rgv('2', FIX)[mc]['p_holm'])}$), "
                       f"{bc('2', CBF)} against controller~4 (${p3(rgv('2', CBF)[mc]['p_holm'])}$) and {bc('2', SHL)} against 4-shallow (${p3(rgv('2', SHL)[mc]['p_holm'])}$)"),
    ("4-RG R2 water", f"\\SI{{{f(rgp('2')['throughput_g_s_mean'], 1)}}}{{g/s}} against {f(rgc('2', FIX)['throughput_g_s_mean'], 1)} for the fixed "
                      f"schedule and \\SI{{{f(rgc('2', SHL)['throughput_g_s_mean'], 1)}}}{{g/s}} for 4-shallow (paired differences of "
                      f"${f(rgv('2', FIX)['water_rate_g_s']['hodges_lehmann_estimate'], 1)}$ and "
                      f"${f(rgv('2', SHL)['water_rate_g_s']['hodges_lehmann_estimate'], 1)}$~\\si{{g/s}}), at {f(sideR['2'][RGK][2], 3)} against {f(sideR['2'][FIX][2], 3)} and \\SI{{{f(sideR['2'][SHL][2], 3)}}}{{J/g}}"),
    ("phase R1", f"In Regime~1 4-RG2 is not above the frontier: the difference is {pc2(fg7('1', 1)['gap_pct'])} {FCS(fg7('1', 1))} points on the primary draw, {pc2(fg7('1', 2)['gap_pct'])} {FCS(fg7('1', 2))} on draw~2 and {pc2(fg7('1', 3)['gap_pct'])} {FCS(fg7('1', 3))} on draw~3. A constant \\SI{{20}}{{mm}} cut does better on the primary draw, with {S7('1', 1, '1@20mm')}\\% at \\SI{{{W7('1', 1, '1@20mm')}}}{{g/s}} against {S7('1', 1, '4-RG2')}\\% at \\SI{{{W7('1', 1, '4-RG2')}}}{{g/s}}; on draws~2 and~3 the same cut has {S7('1', 2, '1@20mm')}--{S7('1', 2, '4@20mm')}\\% and 4-RG2 {S7('1', 2, '4-RG2')}\\%"),
    ("phase R2", f"In Regime~2 4-RG2 succeeds in {S7('2', 1, '4-RG2')}\\% of the episodes on all three draws, at {W7('2', 1, '4-RG2')}, {W7('2', 2, '4-RG2')} and \\SI{{{W7('2', 3, '4-RG2')}}}{{g/s}}. On the unseen draw~3 this is {f(fg7('2', 3)['gap_pct'], 2)} percentage points above the frontier of the constant depths at equal water rate, mixtures of two depths included (95\\% CI {FCI(fg7('2', 3))}); on the primary draw and draw~2 it is {f(fg7('2', 1)['gap_pct'], 2)} {FCI(fg7('2', 1))} and {f(fg7('2', 2)['gap_pct'], 2)} {FCI(fg7('2', 2))}"),
    ("phase R2 pairs", f"Controller~4 at a constant \\SI{{10}}{{mm}}, the deepest cut with {S7('2', 3, '4@10mm')}\\% on draw~3, collects \\SI{{{f(pr3('2', '4@10mm')['water_difference_g_s'], 1)}}}{{g/s}} less ($p_{{\\mathrm{{Holm}}}} = {f(pr3('2', '4@10mm')['wilcoxon_water_p_holm'], 4)}$); at \\SI{{15}}{{mm}} it collects \\SI{{{f(-pr3('2', '4@15mm')['water_difference_g_s'], 1)}}}{{g/s}} more but succeeds {f(pr3('2', '4@15mm')['success_difference_pct'], 1)} points less often ($p_{{\\mathrm{{Holm}}}} = {f(pr3('2', '4@15mm')['mcnemar_p_holm'], 4)}$). Against \\SI{{12}}{{mm}} neither difference is significant on its own ({f(pr3('2', '4@12mm')['success_difference_pct'], 1)} points and \\SI{{{f(pr3('2', '4@12mm')['water_difference_g_s'], 1)}}}{{g/s}} in favor of 4-RG2)"),
    ("phase R2 4-RG", f"4-RG is as safe ({S7('2', 1, '4-RG')}, {S7('2', 2, '4-RG')} and {S7('2', 3, '4-RG')}\\%) at less water ({W7('2', 1, '4-RG')}--\\SI{{{W7('2', 3, '4-RG')}}}{{g/s}}), and its margin over the frontier, {f(hull('2')['gap_pct'], 1)} [{f(hull('2')['ci95_pct'][0], 1)}, {f(hull('2')['ci95_pct'][1], 1)}] points on the primary draw, has an interval that includes zero"),
    ("phase boundary", f"Constant depths up to \\SI{{15}}{{mm}} succeed in every Regime~1 episode of all three draws. The first loss appears at \\SI{{25}}{{mm}} on the primary draw ({S7('1', 1, '1@25mm')}\\% under controller~1, {S7('1', 1, '4@25mm')}\\% under controller~4) and at \\SI{{20}}{{mm}} on draws~2 and~3, and at \\SI{{35}}{{mm}} {S7('1', 1, '1@35mm')} and {S7('1', 1, '4@35mm')}\\% are left"),
    ("phase hopper", f"with hoppers of three times the capacity the water rate keeps rising, to \\SI{{{f(BE['4@35mm']['water_rate_g_s'], 0)}}}{{g/s}} at \\SI{{35}}{{mm}} under controller~4, at {g(BE['4@35mm']['strict_success_pct'])}\\% success; 4-RG2 then has {g(BE['4-RG2']['strict_success_pct'])}\\% at \\SI{{{f(BE['4-RG2']['water_rate_g_s'], 0)}}}{{g/s}}, again not above the frontier"),
    ("hull 4-RG", f"Against the frontier of the constant depths of controllers 1 and 4, including mixtures of two depths, the strict success of 4-RG at equal water rate differs by {pc(hull('1')['gap_pct'])} [{pc(hull('1')['ci95_pct'][0])}, {pc(hull('1')['ci95_pct'][1])}] percentage points in Regime~1 ({pc(hull('1', 2)['gap_pct'])} [{pc(hull('1', 2)['ci95_pct'][0])}, {pc(abs(hull('1', 2)['ci95_pct'][1]))}] on draw~2) and by {pc(hull('2')['gap_pct'])} [{pc(hull('2')['ci95_pct'][0])}, {pc(hull('2')['ci95_pct'][1])}] in Regime~2 ({pc(hull('2', 2)['gap_pct'])} [{pc(hull('2', 2)['ci95_pct'][0])}, {pc(hull('2', 2)['ci95_pct'][1])}])."),
    ("cobble sweep", f"Up to a factor of 3.5, the largest one sampled, 4-RG2 keeps at least {sx('1', 'cobble', '3.5', '4-RG2')}\\% in Regime~1 and {sx('2', 'cobble', '3.5', '4-RG2')}\\% in Regime~2 (fixed schedule: {sx('1', 'cobble', '3.5', '1')} and {sx('2', 'cobble', '3.5', '1')}\\%). At 4.5 the cobble exceeds its reserve of {f(GP2['k_res'], 1)} and it collapses to {sx('1', 'cobble', '4.5', '4-RG2')} and {sx('2', 'cobble', '4.5', '4-RG2')}\\%. 4-RG has {sx('1', 'cobble', '4.5', '4-RG')} and {sx('2', 'cobble', '4.5', '4-RG')}\\% there; controller~4 at constant depths of up to \\SI{{12}}{{mm}} stays at {sx('1', 'cobble', '4.5', '4@12mm')}\\% in Regime~1 and keeps {sx('2', 'cobble', '4.5', '4@6mm')} and {sx('2', 'cobble', '4.5', '4@8mm')}\\% at 6 and \\SI{{8}}{{mm}} in Regime~2"),
    ("cobble crossings", f"4-RG dominates the fixed schedule in Regime~1 at factors of {g(float(cdom('1')[0]))} to {g(float(cdom('1')[-1]))} and in Regime~2 only at {', '.join(g(float(m)) for m in cdom('2'))}."),
    ("cohesion x3", f"At $\\times$3 cohesion 4-RG2 keeps {sx('1', 'cohesion', '3.0', '4-RG2')}\\% in Regime~1 and {sx('2', 'cohesion', '3.0', '4-RG2')}\\% in Regime~2, 4-RG {sx('1', 'cohesion', '3.0', '4-RG')} and {sx('2', 'cohesion', '3.0', '4-RG')}\\%, the fixed schedule {sx('1', 'cohesion', '3.0', '1')} and {sx('2', 'cohesion', '3.0', '1')}\\%, and controller~4 at a constant \\SI{{6}}{{mm}} {sx('1', 'cohesion', '3.0', '4@6mm')} and {sx('2', 'cohesion', '3.0', '4@6mm')}\\%. The price in Regime~2 is water: \\SI{{{wx('2', 'cohesion', '3.0', '4-RG2')}}}{{g/s}} against \\SI{{{wx('2', 'cohesion', '3.0', '4-RG')}}}{{g/s}} for 4-RG"),
    ("cohesion law", f"3c succeeds in {sx('2', 'cohesion', '3.0', '3c')}\\% of the episodes at the target depth and in {sx('2', 'cohesion', '3.0', '3c-shallow')}\\% at the shallow reference, and controller~4 in {sx('2', 'cohesion', '3.0', '4')}\\% at both"),
    ("cohesion mechanism", f"In {len(ss_out)} of {len(SS)} replayed scenarios its cobble guard, triggered by the strong soil itself, holds the drum at {rr(ss_out, 'depth_before_mm', 1)}~\\si{{mm}} when it reaches the cobble, and no stall follows; in the {len(ss_in)} softest it cuts at {rr(ss_in, 'depth_before_mm', 0)}~\\si{{mm}} and stalls. Controller~4 cuts at {rr([x[CBF] for x in SS.values()], 'torque_before_Nm', 0)}~\\si{{N.m}} in all {len(SS)}, close to its \\SI{{120}}{{N.m}} limit, and stalls in each"),
    ("dual thermal vapor", f"between {f(min(DT[f'1@{z}mm']['vapor_loss_mg_per_episode'] for z in (6, 8, 10, 12, 15, 20)), 3)} and \\SI{{{f(max(DT[f'1@{z}mm']['vapor_loss_mg_per_episode'] for z in (6, 8, 10, 12, 15, 20)), 3)}}}{{mg}} of vapor per episode, against {f(min(DT[k]['net_water_g_per_episode'] for k in DUALK), 0)}--\\SI{{{f(max(DT[k]['net_water_g_per_episode'] for k in DUALK), 0)}}}{{g}} of water collected"),
    ("dual thermal verdict", f"Without any temperature criterion the fixed schedule is safe in every episode only at 6 and \\SI{{8}}{{mm}}, where it collects {f(DT['1@6mm']['net_water_g_per_episode'], 0)} and \\SI{{{f(DT['1@8mm']['net_water_g_per_episode'], 0)}}}{{g}}; 4-RG2, also at {g(DT['4-RG2']['mechanical_success_pct'])}\\%, collects \\SI{{{f(DT['4-RG2']['net_water_g_per_episode'], 0)}}}{{g}}"),
    ("4-RG2 replay", f"4-RG2 has a mean $r$ of {f(MB2['1']['all_replayed']['pitch_pearson_r_mean'], 3)} and {f(MB2['2']['all_replayed']['pitch_pearson_r_mean'], 3)} (smallest {f(MB2['1']['all_replayed']['pitch_pearson_r_min'], 3)} and {f(MB2['2']['all_replayed']['pitch_pearson_r_min'], 3)}) and axle-load errors of {f(MB2['1']['all_replayed']['axle_load_rmse_N_mean'], 2)} and \\SI{{{f(MB2['2']['all_replayed']['axle_load_rmse_N_mean'], 2)}}}{{N}}; it is airborne in {('no', 'one')[MB2['1']['all_replayed']['airborne_episodes_multibody']]} replay, for {MB2['1']['all_replayed']['airborne_steps_multibody_total']} steps, the one with batched lift-off"),
    ("4-RG2 parameters", f"The selected values, $d_{{\\min}} = \\SI{{{f(1000 * GP2['d_min'], 0)}}}{{mm}}$, $k_{{\\mathrm{{res}}}} = {f(GP2['k_res'], 1)}$ and $r_{{\\mathrm{{up}}}} = \\SI{{{f(1000 * GP2['r_up'], 0)}}}{{mm/s}}$, succeed in all {2 * 50} development episodes, as do all {sum(x['R1']['successes_of_50'] + x['R2']['successes_of_50'] == 100 for x in P7['governor']['development_table'])} grid points with $k_{{\\mathrm{{res}}}} = {f(GP2['k_res'], 1)}$, and all three lie at the edge of the {len(P7['governor']['development_table'])}-point grid"),
    ("stress mean", f"Averaged over the four conditions of Tables~\\ref{{S:tab:stressR1}} and~\\ref{{S:tab:stressR2}}, the water rate of the successful episodes is \\SI{{{f(msafe('2')[RGK], 1)}}}{{g/s}} for 4-RG in Regime~2, against {f(max(v for k, v in msafe('2').items() if k != RGK), 1)} for the best constant depth, and {f(msafe('1')[RGK], 1)} against \\SI{{{f(max(v for k, v in msafe('1').items() if k != RGK), 1)}}}{{g/s}} in Regime~1"),
    ("governor", f"The thresholds in use are not the safest. On the development draw the pair (0.8, 0.9) succeeds in {gn(G89, 'R1_cobble_own')} of 50 scenarios in both regimes, against {gn(G78, 'R1_cobble_own')} and {gn(G78, 'R2_cobble_own')} for (0.7, 0.8), but captures {f(G89['R1_cobble_own']['water_rate_g_s'], 1)} instead of \\SI{{{f(G78['R1_cobble_own']['water_rate_g_s'], 1)}}}{{g/s}} in Regime~1; with $\\times$4.5 cobbles it succeeds there in {gn(G89, 'R1_cobble_4.5')} scenarios instead of {gn(G78, 'R1_cobble_4.5')}, and (0.9, 0.95) in {gn(G95, 'R1_cobble_4.5')}. In Regime~2 a \\SI{{6}}{{mm}} floor raises the successes at $\\times$4.5 cobbles from {gn(G78, 'R2_cobble_4.5')} to {gn(GD6, 'R2_cobble_4.5')} at \\SI{{{f(GD6['R2_cobble_4.5']['water_rate_g_s'], 1)}}}{{g/s}} instead of \\SI{{{f(G78['R2_cobble_4.5']['water_rate_g_s'], 1)}}}{{g/s}}, and a \\SI{{12}}{{mm}} floor loses {gn(G78, 'R2_cobble_own') - gn(GD12, 'R2_cobble_own')} scenarios with the sampled cobbles"),
    # 72 N contact reserve
    ("72 N Regime 1", f"from {f(rs('1', 1, 'nominal'), 1)} to {f(rs('1', 1, 'reserve'), 1)}\\% on the primary draw (McNemar {rmc('1', 1)['ref_only_success_b']}/{rmc('1', 1)['other_only_success_c']}, $p = {p3(rmc('1', 1)['p_value'])}$) and from {f(rs('1', 2, 'nominal'), 0)} to {f(rs('1', 2, 'reserve'), 0)}\\% on draw~2, not significantly ({rmc('1', 2)['ref_only_success_b']}/{rmc('1', 2)['other_only_success_c']}, $p = {f(rmc('1', 2)['p_value'], 3)}$), for {f(100 * (1 - rs('1', 1, 'reserve', 'water_rate_g_s') / rs('1', 1, 'nominal', 'water_rate_g_s')), 0)}\\% less water"),
    ("72 N lift-off", f"the lift-off-free share rises from {f(rs('2', 1, 'nominal', 'liftoff_free_pct'), 1)} to {f(rs('2', 1, 'reserve', 'liftoff_free_pct'), 0)}\\% on the primary draw and from {f(rs('2', 2, 'nominal', 'liftoff_free_pct'), 0)} to {f(rs('2', 2, 'reserve', 'liftoff_free_pct'), 0)}\\% on draw~2"),
    ("72 N success", f"({f(rs('2', 1, 'nominal'), 1)} to {f(rs('2', 1, 'reserve'), 1)}\\% and {f(rs('2', 2, 'nominal'), 0)} to {f(rs('2', 2, 'reserve'), 0)}\\%)"),
    ("scale 4-RG", f"4-RG2, run at the same multipliers, keeps {sx('1', 'cohesion', '3.0', '4-RG2')} and {sx('2', 'cohesion', '3.0', '4-RG2')}\\% at $\\times$3 (Section~\\ref{{sec:phase}})."),
    ("4-RG violations", f"{rgp('1')['a12_audit']['true_17p5N_violation_episodes']} of 250 Regime~1 episodes, against {rgc('1', CBF)['a12_audit']['true_17p5N_violation_episodes']} for controller~4 and none for controller~1 and 4-shallow"),
    ("4-RG conservation", f"to \\num{{{e1(RG['conservation']['summary']['terrain_mass_relative_residual_max'])}}} in relative terms and the production columns to \\SI{{{e1(RG['conservation']['summary']['column_mass_residual_kg_m2_max'])}}}{{kg/m^2}} in water and \\SI{{{e1(RG['conservation']['summary']['column_energy_residual_pct_max'])}}}{{\\percent}} in energy"),
    ("R2 safe peak", f"\\SI{{{f(max(R2[k]['T_s_max_K']['max_over_all_episodes'] for k in SAFE6), 1)}}}{{K}}"),
    # 1. primary ranking
    ("text ranking", f"{g(suc(R1, [FIX])[0])}\\% and {g(suc(Q1, [FIX])[0])}\\% in Regime~1, {g(suc(R2, [FIX])[0])}\\% and {g(suc(Q2, [FIX])[0])}\\% in Regime~2"),
    ("fixed R2 peak T", f"peak of \\SI{{{f(R2[FIX]['T_s_max_K']['max_over_all_episodes'], 1)}}}{{K}}"),
    ("adaptive R1", f"they reach {rng(suc(R1, AD))}\\% on the primary draw and {rng(suc(Q1, AD))}\\% on draw~2; in Regime~2, {g(min(suc(R2, AD)))}--{g(max(suc(R2, AD)))}\\% and {rng(suc(Q2, AD))}\\%"),
    ("true-state R1", f"({f(R1['true_state_qpcbf']['success_rate_pct'], 0)}\\% and {f(R1['full_state_rule']['success_rate_pct'], 0)}\\% in Regime~1)"),
    ("fixed R1 rates", f"\\SI{{{f(reg(R1, FIX), 1)}}}{{g/s}} of regolith (\\SI{{{f(mos(R1[FIX], 'water_rate_g_s'), 1)}}}{{g/s}} of water), {f(100 * reg(R1, FIX) / CAP['1'], 1)}\\% of the hopper cap"),
    ("adaptive R1 rates", f"({f(min(reg(R1, k) for k in AD), 1)}--\\SI{{{f(max(reg(R1, k) for k in AD), 1)}}}{{g/s}})"),
    ("fixed R2 rates", f"\\SI{{{f(reg(R2, FIX), 1)}}}{{g/s}} (\\SI{{{f(mos(R2[FIX], 'water_rate_g_s'), 1)}}}{{g/s}} of water) is {f(100 * reg(R2, FIX) / CAP['2'], 1)}\\% of the cap, below every adaptive controller except the PID (\\SI{{{f(reg(R2, 'pid_baseline'), 1)}}}{{g/s}})"),
    ("R1 peak T", f"no episode exceeds \\SI{{{f(max(R1[k]['T_s_max_K']['max_over_all_episodes'] for k in T.ORDER), 1)}}}{{K}}"),
    ("R2 stall-free", f"Only {g(max(R2[k]['stall_free_pct'] for k in AD))}\\% of the episodes of every adaptive controller are stall-free"),
    ("draw stability", f"is {f(D2['regimes']['1']['ranking_stability']['success_rate_pct']['spearman_rho'], 3)} in Regime~1 and {f(D2['regimes']['2']['ranking_stability']['success_rate_pct']['spearman_rho'], 3)} in Regime~2"),
    # 1b. shallow reference
    ("shallow R1", f"In Regime~1 all three reach {g(sh_s['1'][0])}\\% on both draws, as the fixed schedule does, and capture {f(min(shreg('1', k) for k in SHK), 1)}--\\SI{{{f(max(shreg('1', k) for k in SHK), 1)}}}{{g/s}} against its \\SI{{{f(mos(shg('1')['fixed_conservative'], 'regolith_rate_g_s'), 1)}}}{{g/s}}"),
    ("shallow law", f"the fixed schedule succeeds in {max(m['ref_only_success_b'] for m in law['2'])} scenarios in which they fail and they succeed in"),
    ("shallow point", f"({point['2'][0]['ref_only_success_b']}/{point['2'][0]['other_only_success_c']} scenarios, $p_{{\\mathrm{{Holm}}}} \\le {pn(max(m['p_holm'] for m in point['2']))}$"),
    ("shallow R2 rates", f"{f(min(shreg('2', k) for k in SHK), 1)}--\\SI{{{f(max(shreg('2', k) for k in SHK), 1)}}}{{g/s}} against \\SI{{{f(mos(shg('2')['fixed_conservative'], 'regolith_rate_g_s'), 1)}}}{{g/s}}"),
    # 2. contact barrier
    ("N_f equation", f"N_f \\approx {f(a0, 1)} - {f(-af1, 2)}\\,\\tau_1 + {f(af2, 2)}\\,\\tau_2"),
    ("slope ratio", f"{f(-af1 / af2, 1)} times faster"),
    ("equal-torque lift-off", f"both axles reach zero at \\SI{{{f(a0 / (-(af1 + af2)), 1)}}}{{N.m}}"),
    ("cobble bound", f"$\\tau_0 < \\SI{{{f(k3['tau0_max_Nm'], 1)}}}{{N.m}}$, i.e.\\ a pre-impact load of at least \\SI{{{f(k3['required_pre_cobble_axle_load_N'], 1)}}}{{N}} per axle, {f(100 * k3['reserve_fraction_of_W_per_axle_pair'], 1)}\\% of the static load"),
    # 3. cutting direction
    ("up-cutting ratio", f"of {f(min(ratio['up_cutting_mirror_pair']), 2)} to {f(max(ratio['up_cutting_mirror_pair']), 2)} times $k_\\theta$"),
    ("down-cutting exception", f"({f(min(x[2] for x in dpos), 2)} to {f(max(x[2] for x in dpos), 2)} $k_\\theta$)"),
    ("up-cutting divergence", f"nose-dives past \\ang{{20}} in {f(min(x['duration_s'] for x in ol_up), 2)} to \\SI{{{f(max(x['duration_s'] for x in ol_up), 2)}}}{{s}}"),
    ("down-cutting bounded", f"stays within \\ang{{{f(max(max(abs(x['pitch_max_deg']), abs(x['pitch_min_deg'])) for x in ol_dn), 2)}}} of pitch for the full \\SI{{{f(ol_dn[0]['duration_s'], 0)}}}{{s}}"),
    # 4. multibody
    ("batch r range", f"$r$ lies between {f(min(r['pitch_pearson_r'] for r in bat.values()), 2)} and {f(max(r['pitch_pearson_r'] for r in bat.values()), 2)}"),
    ("grounded runs", f"correlation is {rng([r['pitch_pearson_r'] for r in grounded], 2)}, the pitch RMSE at most \\SI{{{f(max(r['pitch_rmse_deg'] for r in grounded), 3)}}}{{\\degree}} and the axle-load RMSE {f(min(r['axle_load_rmse_N'] for r in grounded), 1)}--\\SI{{{f(max(r['axle_load_rmse_N'] for r in grounded), 1)}}}{{N}}"),
    ("trajectory B", f"trajectory~B, with $r = {f(bat[('2', 32)]['pitch_pearson_r'], 3)}$"),
    ("trajectory A", f"($r = {f(Amb['pitch_pearson_r'], 3)}$, RMSE \\SI{{{f(Amb['pitch_rmse_deg'], 3)}}}{{\\degree}}, axle RMSE \\SI{{{f(Amb['axle_load_rmse_N']['both'], 1)}}}{{N}})"),
    ("lift-off runs", f"scenarios 10 and 26 reach $r\\approx{f(np.mean([r['pitch_pearson_r'] for r in lo_runs]), 2)}$ with axle errors of {f(min(r['axle_load_rmse_N'] for r in lo_runs), 0)}--\\SI{{{f(max(r['axle_load_rmse_N'] for r in lo_runs), 0)}}}{{N}}; MuJoCo reports {lo_runs[0]['airborne_steps_multibody']} and {lo_runs[1]['airborne_steps_multibody']} airborne steps where the planar model has {lo_runs[0]['liftoff_steps_batched']} and {lo_runs[1]['liftoff_steps_batched']} lift-off steps"),
    ("no backward sliding", f"No replay ends behind its start, and the net travel of the two engines differs by at most \\SI{{{f(gap, 2)}}}{{m}}"),
    ("fixed-schedule replays", f"mean pitch correlation of {f(FC['per_regime']['1']['pitch_pearson_r_mean'], 3)} and {f(FC['per_regime']['2']['pitch_pearson_r_mean'], 3)} (minimum {f(FC['per_regime']['1']['pitch_pearson_r_min'], 3)} and {f(FC['per_regime']['2']['pitch_pearson_r_min'], 3)}), a mean pitch RMSE of \\SI{{{f(FC['per_regime']['1']['pitch_rmse_deg_mean'], 3)}}}{{\\degree}} and \\SI{{{f(FC['per_regime']['2']['pitch_rmse_deg_mean'], 3)}}}{{\\degree}} and an axle-load RMSE of \\SI{{{f(FC['per_regime']['1']['axle_load_rmse_N_mean'], 2)}}}{{N}} and \\SI{{{f(FC['per_regime']['2']['axle_load_rmse_N_mean'], 2)}}}{{N}}"),
    ("fixed-schedule lift-off", f"in none of {FC['per_regime']['1']['n_scenarios_simulated']} Regime~1 scenarios and in {FC['per_regime']['2']['n_liftoff_scenarios_batched']} of {FC['per_regime']['2']['n_scenarios_simulated']} in Regime~2"),
    ("k_theta", f"\\SI{{{f(bm['k_theta_Nm_rad'], 0)}}}{{N.m/rad}}; \\SI{{{f(bm['c_theta_Nms_rad'], 1)}}}{{N.m.s/rad}}"),
    ("A_ref f_n", f"\\SI{{{f(bm['A_ref_kgm2'], 2)}}}{{kg.m^2}}; \\SI{{{f(bm['pitch_natural_frequency_Hz'], 2)}}}{{Hz}}"),
    ("drum x", f"$\\pm\\SI{{{f(bm['drum_x_ref_m'][0], 3)}}}{{m}}$"), ("MuJoCo version", f"MuJoCo {MB['engine']['version']}"),
    ("W", f"\\SI{{{f(B['ground_contact_constraint']['W_lunar_N'], 2)}}}{{N}}"),
    ("static axle load", f"\\SI{{{f(B['static_axle_loads_N']['front'], 2)}}}{{N}}"),
    # 5. modelling and evaluation disclosures
    ("rear-drum metric", "evaluated on the hotter of the two drum faces, $\\max(T_{s,1}, T_{s,2})$"),
    ("rear-drum coupling", "still use the front drum's $T_s$ and $\\wi$"),
    ("observer diagnosis", "structural failure modes were diagnosed on primary-draw episodes"),
    ("observer blind", "The second draw was used neither for tuning nor for diagnosis and is the blind confirmation"),
    ("observer RMSE", f"is \\SI{{{f(rm[1][0], 2)}}}{{N}} on the primary draw (controller~{lab(rm[1][1])}, Regime~{rm[1][2]}) and \\SI{{{f(rm[2][0], 2)}}}{{N}} on the second draw (controller~{lab(rm[2][1])}, Regime~{rm[2][2]})"),
    ("observer per episode", f"in up to {obs_max[1]['episodes_total']} of 250 episodes (controller~{lab(obs_max[0][1])}, Regime~{obs_max[0][0]}), with a largest episode RMSE of \\SI{{{f(obs_rmse_max, 2)}}}{{N}}"),
    ("FIM CRLB", f"{f(fim_md['crlb_relative_pct'][0], 1)}\\% for cohesion, {f(fim_md['crlb_relative_pct'][1], 1)}\\% for friction and {f(fim_md['crlb_relative_pct'][2], 1)}\\% for ice content"),
    ("FIM best", f"ice content at {f(fim_md['crlb_relative_pct'][2], 0)}\\% ($\\sigma_{{\\wi}} = {f(fim_md['crlb'][2], 3)}$ on a nominal 0.05)"),
    ("FIM pulse", f"between {f(min(fim_pm['crlb_relative_pct']), 0)}\\% and {f(max(fim_pm['crlb_relative_pct']), 0)}\\%"),
    ("FIM convergence", f"more than \\num{{{float('%.1e' % FIM['numerics']['max_rel_diff_h_vs_half_h']):.1e}}}".replace("e-07", "e-7")),
    ("FIM grid", f"{FIM['numerics']['beta_grid_size']}-angle failure-plane grid"),
    ("FIM 60 Hz installed", f"under the installed sensor model the bounds at the installed lag are {f(fim60_inst[0], 1)}\\% for cohesion, {f(fim60_inst[1], 1)}\\% for friction and {f(fim60_inst[2], 1)}\\% for ice content"),
    ("FIM 60 Hz lag removal", f"Removing the lag moves the white-noise bounds from {f(fim60_w['tau_tc_2s'][0], 1)}\\% to {f(fim60_w['tau_tc_0s'][0], 1)}\\% for cohesion, from {f(fim60_w['tau_tc_2s'][1], 1)}\\% to {f(fim60_w['tau_tc_0s'][1], 1)}\\% for friction and from {f(fim60_w['tau_tc_2s'][2], 1)}\\% to {f(fim60_w['tau_tc_0s'][2], 1)}\\% for ice content"),
    ("FIM 60 Hz lag removal installed", f"({f(F60['full_60hz']['tau_tc_0s']['multi_depth']['installed_drift']['crlb_relative_pct'][1], 1)}\\% with the installed drift)"),
    ("tau_tc", f"\\tau_{{\\mathrm{{tc}}}} = \\SI{{{f(FIM['model']['tau_tc_s'], 1)}}}{{s}}"),
    ("pulse attenuation", f"to {f(100 * resp['pulse_0p15s']['lag_attenuation'], 1)}\\% (a \\SI{{{f(resp['pulse_0p15s']['surface_rise_K'], 3)}}}{{K}} surface rise reads \\SI{{{f(resp['pulse_0p15s']['thermocouple_rise_K'], 4)}}}{{K}})"),
    ("dwell attenuation", f"passes {f(100 * resp['dwell_3s']['lag_attenuation'], 1)}\\% (\\SI{{{f(resp['dwell_3s']['surface_rise_K'], 2)}}}{{K}} reads \\SI{{{f(resp['dwell_3s']['thermocouple_rise_K'], 2)}}}{{K}})"),
    ("null vector", "[{:.2f}, -{:.2f}, {:.2f}]".format(*[abs(r[2]) for r in FIM["cases"]["dwell_3s"]["installed"]["single_depth"]["eigenvectors_columns_c_phi_wi"]])),
    ("mass residual", f"water to \\SI{{{hot['mass_residual_kg_per_footprint']:.1e}}}{{kg}} per drum footprint"),
    ("hot per area", f"(\\SI{{{e1(hot['mass_residual_kg_per_footprint'] / 0.08)}}}{{kg/m^2}}; tolerance \\SI{{1e-13}}{{kg}} per footprint)"),
    ("energy residual", f"energy to \\SI{{{hot['energy_residual_pct']:.1e}}}{{\\percent}}; the largest energy residual of any audited column is \\SI{{{max(energy_cols):.1e}}}{{\\percent}} (tolerance {TA['requirement_energy_residual_pct']}\\%)".replace("e-08", "e-8")),
    ("advective residual", f"\\SI{{{warm_adv['mass_residual_kg_per_footprint']:.1e}}}{{kg}} is judged against the throughput instead (\\num{{{warm_adv['mass_residual_relative_to_throughput']:.1e}}} in relative terms)"),
    ("cold column", f"settles at \\SI{{{f(cold_adv['T_surface_final_K'], 1)}}}{{K}} with exactly zero vapor escape"),
    ("cold stationary", f"to \\SI{{{f(cold_st['T_surface_final_K'], 1)}}}{{K}} in \\SI{{5}}{{s}}"),
    ("plant terrain", f"\\num{{{e1(cons['terrain_mass_relative_residual_range'][0])}}} to \\num{{{e1(cons['terrain_mass_relative_residual_range'][1])}}}"),
    ("plant column", f"\\SI{{{e1(cons['column_mass_residual_kg_m2_max'])}}}{{kg/m^2}} in water and \\SI{{{e1(cons['column_energy_residual_pct_max'])}}}{{\\percent}} in energy"),
    ("substep equivalence", f"(largest \\texttt{{float64}} difference {f(max(sub['equivalence_max_abs_diff_one_substep'].values()), 1)} at both control steps)"),
    ("substep convergence", f"by \\SI{{{e1(sub['pitch_error_vs_0p25ms_rad']['2ms'])}}}{{rad}} at \\SI{{2}}{{ms}} and \\SI{{{e1(sub['pitch_error_vs_0p25ms_rad']['1ms'])}}}{{rad}} at \\SI{{1}}{{ms}}"),
    ("MPC thermal limit", f"from {f(100 * mpcv['previous_bound_T_next_le_T_safe']['fallback_frac'], 1)}\\% to {f(100 * mpcv['rate_limit_gamma_T_0p5']['fallback_frac'], 2)}\\% of the steps and its peak surface temperature from \\SI{{{f(mpcv['previous_bound_T_next_le_T_safe']['T_s_max_K'], 1)}}}{{K}} to \\SI{{{f(mpcv['rate_limit_gamma_T_0p5']['T_s_max_K'], 1)}}}{{K}}"),
    ("P0", f"\\SI{{{f(TC['P0_Pa'], 3)}}}{{Pa}}"), ("MK floor", f"\\SI{{{f(TC['murphy_koop_T_min_K'], 0)}}}{{K}}"),
    ("pv constrained", f"\\SI{{{f(pv_constrained, 2)}}}{{Pa}}"), ("pv all", f"\\SI{{{f(pv_all, 1)}}}{{Pa}}"),
    # cohesion scale
    ("scale thesis", "All controller rankings in this paper are therefore conditional on the cohesion scale"),
    ("multipliers", "multiplied by 0.3, 1 and 3" if S["regimes"]["1"]["multipliers"] == [0.3, 1.0, 3.0] else "MULT-MISMATCH"),
    ("scale x0.3", f"{rng([sval('1', '0.3', k, 'success_rate_pct') for k in AD])}\\% success in Regime~1 and {rng([sval('2', '0.3', k, 'success_rate_pct') for k in AD])}\\% in Regime~2"),
    ("scale x0.3 rates", f"\\SI{{{f(sval('1', '0.3', GRD, 'regolith_rate_g_s'), 0)}}}{{g/s}} against \\SI{{{f(sval('1', '0.3', FIX, 'regolith_rate_g_s'), 0)}}}{{g/s}}"),
    ("scale x1", f"The fixed schedule leads clearly ({sval('1', '1.0', FIX, 'success_rate_pct'):.0f}\\% and {sval('2', '1.0', FIX, 'success_rate_pct'):.0f}\\%)"),
    ("scale x3 fixed", f"The fixed schedule falls to {sval('1', '3.0', FIX, 'success_rate_pct'):.0f}\\% in Regime~1"),
    ("scale x3", f"where every other controller has at most {f(max(sval('1', '3.0', k, 'success_rate_pct') for k in AD), 0)}\\%, and to {f(sval('2', '3.0', FIX, 'success_rate_pct'), 0)}\\% in Regime~2, where 3c is best with {f(sval('2', '3.0', GRD, 'success_rate_pct'), 0)}\\%"),
    ("scale x3 rates", f"{f(min(sval('1', '3.0', k, 'regolith_rate_g_s') for k in T.ORDER), 0)}--\\SI{{{f(max(sval('1', '3.0', k, 'regolith_rate_g_s') for k in T.ORDER), 0)}}}{{g/s}} and {f(min(sval('2', '3.0', k, 'regolith_rate_g_s') for k in T.ORDER), 0)}--\\SI{{{f(max(sval('2', '3.0', k, 'regolith_rate_g_s') for k in T.ORDER), 0)}}}{{g/s}}"),
    ("scale rho success", f"$\\rho = {f(sp('1', 'success_rate_pct')['value'], 3)}$, with a wide interval of $[{f(sp('1', 'success_rate_pct')['bootstrap']['ci95'][0], 2)}, {f(sp('1', 'success_rate_pct')['bootstrap']['ci95'][1], 2)}]$; that of Regime~2 only to {T.t(sp('2', 'success_rate_pct')['value'], 3)}"),
    ("scale rho regolith", f"$\\rho$ is {T.t(sp('1', 'regolith_rate_g_s')['value'], 3)} and {T.t(sp('2', 'regolith_rate_g_s')['value'], 3)}"),
    ("scale flips", f"success has {fl('1', 'success_rate_pct')} and {fl('2', 'success_rate_pct')} flips and regolith rate {fl('1', 'regolith_rate_g_s')} and {fl('2', 'regolith_rate_g_s')}"),
    # paired statistics, energy, compute
    ("paired 4 vs 1", f"in {v41['1'][mc]['other_only_success_c']} Regime~1 scenarios and in {v41['2'][mc]['other_only_success_c']} Regime~2 scenarios, never the reverse ($p_{{\\mathrm{{Holm}}}} = {pn(v41['1'][mc]['p_holm'])}$ and ${pn(v41['2'][mc]['p_holm'])}$)"),
    ("paired regolith", f"captures \\SI{{{f(v41['1']['regolith_rate_g_s']['hodges_lehmann_estimate'], 1)}}}{{g/s}} more regolith"),
    ("paired regolith R2", f"in Regime~2, \\SI{{{f(v41['2']['regolith_rate_g_s']['hodges_lehmann_estimate'], 1)}}}{{g/s}} more ($p_{{\\mathrm{{Holm}}}} = {pn(v41['2']['regolith_rate_g_s']['p_holm'])}$)"),
    ("paired 3c vs 4", f"(0/{pr['1'][CBF][GRD][mc]['other_only_success_c']}, $p_{{\\mathrm{{Holm}}}} = {pn(pr['1'][CBF][GRD][mc]['p_holm'])}$)"),
    ("holm family", f"family of {hfs['1']['family_sizes'][CBF]} tests"),
    ("holm distinct", f"{hfs['1']['tests_total']} tests per regime, {hfs['1']['distinct_tests']} of them distinct, over {hfs['1']['distinct_controller_pairs']} distinct controller pairs"),
    ("specific energy", f"controller~4 is \\SI{{{f(mos(R1[CBF], 'specific_energy_J_g'), 3)}}}{{J/g}} in Regime~1 and \\SI{{{f(mos(R2[CBF], 'specific_energy_J_g'), 3)}}}{{J/g}} in Regime~2; across controllers it spans {f(min(se['1']), 3)}--\\SI{{{f(max(se['1']), 3)}}}{{J/g}} and {f(min(se['2']), 3)}--\\SI{{{f(max(se['2']), 3)}}}{{J/g}}"),
    ("thermal R2 safe", f"never exceed $T_{{\\mathrm{{safe}}}}$ in Regime~2 (largest peak \\SI{{{f(max(R2[k]['T_s_max_K']['max_over_all_episodes'] for k in SAFE6), 1)}}}{{K}})"),
    ("thermal limit episodes", f"exceed $T_{{\\mathrm{{safe}}}}$ in {over['pid_baseline']} and {over['full_state_rule']} episodes; the PID passes the \\SI{{220}}{{K}} limit in {R2['pid_baseline']['overtemp_limit_episodes_total']} and melts ice in {R2['pid_baseline']['melt_episodes']['total_of_250']}, while the full-state rule stays below it (\\SI{{{f(R2['full_state_rule']['T_s_max_K']['max_over_all_episodes'], 1)}}}{{K}})"),
    ("compute single", f"QP-CBF costs \\SI{{{f(tm(CBF)['ms_per_single_robot_step_mean'], 3)}}}{{ms}} per Regime~1 step, mostly tensor-library overhead at batch size one, the MPC \\SI{{{f(tm('mpc_n5')['ms_per_single_robot_step_mean'], 3)}}}{{ms}}, and 3c \\SI{{{f(tm(GRD)['ms_per_single_robot_step_mean'], 3)}}}{{ms}}"),
    ("compute batch", f"(\\SI{{{f(tm(CBF)['ms_per_batch_step_mean'], 3)}}}{{ms}} against \\SI{{{f(tm('mpc_n5')['ms_per_batch_step_mean'], 3)}}}{{ms}})"),
    # observer, fallback and barrier audit; stated limitations
    ("audit fallback", f"{f(min(fb['1']), 2)}--{f(max(fb['1']), 2)}\\% of the steps in Regime~1 and {f(min(fb['2']), 2)}--{f(max(fb['2']), 2)}\\% in Regime~2"),
    ("audit violations", f"in {min(viol['1'])}--{max(viol['1'])} of 250 Regime~1 episodes and {min(viol['2'])}--{max(viol['2'])} Regime~2 episodes"),
    ("surge", f"reaches {f(surge_contact['2'][0], 2)} in Regime~2, under the fixed schedule, and {f(surge_contact['1'][0], 2)} in Regime~1"),
    ("surge away", f"at most {f(surge_away, 2)}, and no episode exceeds 1.25"),
    ("PID onsets", f"begins at standstill in {f(100 * on_pid['at_standstill_frac'], 0)}\\% of its {on_pid['total']} onsets"),
    ("omega threshold", f"a mean drum speed of {f(min(m for m, _ in om_stats), 2)} to \\SI{{{f(max(m for m, _ in om_stats), 2)}}}{{rad/s}} while cutting, with {f(100 * min(q for _, q in om_stats), 0)} to {f(100 * max(q for _, q in om_stats), 0)}\\% of their cutting steps at or below \\SI{{0.5}}{{rad/s}}"),
    # cobble trace
    ("trace impact", f"about \\SI{{{f(arr(CBF, 'N_front_N')[hit - 1], 0)}}}{{N}} before the impact, with \\SI{{{f(DERIVED['payload at impact (kg)'], 1)}}}{{kg}} of payload on board. At the cobble the front drum jumps from {f(arr(CBF, 'tau_motor_drum1_Nm')[hit - 1], 0)} to \\SI{{{f(arr(CBF, 'tau_motor_drum1_Nm')[hit], 0)}}}{{N.m}} and stalls"),
    ("trace fixed", f"peaks at \\SI{{{f(arr(FIX, 'tau_motor_drum1_Nm').max(), 1)}}}{{N.m}}, and keeps at least \\SI{{{f(arr(FIX, 'min_axle_load_N').min(), 1)}}}{{N}} on each axle"),
    # calibration
    ("beta*", f"$\\beta^\\star = \\ang{{{f(calnum['beta_star_mean'], 1)}}}$"),
    ("R2 fit", f"$R^2$ of {f(calnum['R2'], 2)} with RMSE \\SI{{{f(calnum['RMSE'], 2)}}}{{N}}"),
    ("exponents", f"($d^{{{f(calnum['n_lf_betastar'], 2)}}}$ against $d^{{{f(calnum['n_measured'], 2)}}}$)"),
    ("held-out", f"$+{f(CAL['manuscript_summary']['holdout_50mm']['relative_error_pct'], 1)}\\%$"),
    ("Liu cohesion", f"\\SI{{{f(CAL['temperature_sensitivity']['c_at_77K_Pa'] / 1e6, 2)}}}{{MPa}}"),
    ("Liu drop", f"{f(CAL['cohesion_drop_pct'], 2)}\\%"),
    ("data availability repository", "are available at \\url{https://github.com/efajbro/Geocryogenic}"),
    ("data availability archive", "archived at \\url{https://doi.org/10.5281/zenodo.25685534}"), ("balance", "\\balance"),
    # reference governor 4-RG (optionb_reference_governor.json)
    ("4-RG fixed parameters", f"$d_{{\\min}} = \\SI{{{f(1000 * RGP['R1']['d_min'], 0)}}}{{mm}}$, $r_{{\\mathrm{{down}}}} = \\SI{{{f(RGP['R1']['r_down'], 2)}}}{{m/s}}$ "
                              f"(the boom's retraction limit), $r_{{\\mathrm{{up}}}} = \\SI{{{f(1000 * RGP['R1']['r_up'], 0)}}}{{mm/s}}$ and "
                              f"$t_{{\\mathrm{{dwell}}}} = \\SI{{{f(RGP['R1']['t_dwell'], 1)}}}{{s}}$"),
    ("4-RG thresholds", f"The thresholds $m_{{\\mathrm{{low}}}} = {g(RGP['R1']['m_low'])}$ and $m_{{\\mathrm{{high}}}} = {g(RGP['R1']['m_high'])}$ were "
                        f"selected by a pre-declared rule on a development draw (scenario and noise seed {RG['development_tuning']['dev_seed']}, "
                        f"50 scenarios per regime)"),
    ("4-RG grid edge", f"{g(RGP['R1']['m_low'])} is the upper edge of the searched grid"),
    ("4-RG R2 success", f"4-RG reaches {f(rgp('2')['success_rate_pct'], 1)}\\% strict success on the primary draw and "
                        f"{f(rgd('2')['success_rate_pct'], 0)}\\% on draw~2; one of its {250 + 50} episodes stalls and lifts off, and none exceeds $T_{{\\mathrm{{safe}}}}$"),
    ("4-RG R2 back-off", f"The reference spends {f(rgp('2')['depth_adaptation']['all']['time_at_floor_pct'], 1)}\\% of the time at its "
                         f"\\SI{{{f(1000 * RGP['R2']['d_min'], 0)}}}{{mm}} floor, with a mean boom depth of \\SI{{{f(ga('2')['boom_depth_mean_mm'], 1)}}}{{mm}}, "
                         f"and the thermal margin is the binding one on {f(100 * ga('2')['gov_backoff_trigger_T_frac'], 1)}\\% of the back-off "
                         f"steps (the torque margin on {f(100 * ga('2')['gov_backoff_trigger_tau_frac'], 1)}\\%"),
    ("4-RG R1", f"4-RG reaches {f(rgp('1')['success_rate_pct'], 1)}\\% ({f(rgd('1')['success_rate_pct'], 0)}\\% on draw~2), and lift-off is its only "
                f"failure mode. Its success is lower than that of the fixed schedule in {rgv('1', FIX)[mc]['other_only_success_c'] + rgv2('1', FIX)['success_mcnemar_exact']['other_only_success_c']} "
                f"of 100 scenarios across both draws and never higher ({bc('1', FIX)}, $p_{{\\mathrm{{Holm}}}} = {p3(rgv('1', FIX)[mc]['p_holm'])}$ on the primary draw), but it captures "
                f"\\SI{{{f(rgv('1', FIX)['water_rate_g_s']['hodges_lehmann_estimate'], 1)}}}{{g/s}} more water "
                f"($[{f(rgv('1', FIX)['water_rate_g_s']['hodges_lehmann_95ci'][0], 1)}, {f(rgv('1', FIX)['water_rate_g_s']['hodges_lehmann_95ci'][1], 1)}]$, "
                f"$p_{{\\mathrm{{Holm}}}} = {p3(rgv('1', FIX)['water_rate_g_s']['p_holm'])}$), and it succeeds in "
                f"{rgv('1', CBF)[mc]['ref_only_success_b']} scenarios in which controller~4 fails"),
    ("4-RG audit", f"The true \\SI{{17.5}}{{N}} margin is still violated in {rgp('1')['a12_audit']['true_17p5N_violation_episodes']} of 250 "
                   f"Regime~1 episodes, against {rgc('1', CBF)['a12_audit']['true_17p5N_violation_episodes']} for controller~4 and none for the fixed schedule"),
    ("4-RG forensics", f"Trace forensics pass all {RG['trace_forensics']['n_gated']} gated checks"),
    # MuJoCo replay of 4-RG (multibody_crosscheck_rg.json)
    # zero-fit envelope and ice-morphology validity boundary (experimental_envelope_anchor.json)
    ("anchor c_eff", f"spans {f(apool['c_eff_start_Pa'][0] / 1000, 2)}--\\SI{{{f(apool['c_eff_start_Pa'][1] / 1000, 1)}}}{{kPa}} over both regimes and "
                     f"draws and reaches \\SI{{{f(apool['c_eff_at_cobble_max_Pa'] / 1000, 1)}}}{{kPa}} at a cobble, a Mohr--Coulomb compressive strength "
                     f"equivalent of at most \\SI{{{f(apool['ucs_equivalent_max_at_cobble_MPa'], 3)}}}{{MPa}}"),
    ("anchor Ricardo", f"At the same {g(alit['ricardo_2026']['ice_wt_pct'])}~wt\\% ice the cone index of LHS-1 rises "
                       f"{f(aric['cone_index_ratio_sintered_over_unsintered'], 1)}$\\times$ with pressure sintering and "
                       f"{f(aric['cone_index_ratio_ice_cemented_over_unsintered'], 1)}$\\times$ with ice cementation"),
    ("anchor Gertsch", f"Ice-saturated JSC-1 at {f(alit['gertsch_2006_2008']['ice_wt_pct_saturated'], 1)}~wt\\% ice, inside the simulated ice range, "
                       f"reaches an unconfined compressive strength of {g(alit['gertsch_2006_2008']['saturated_UCS_MPa'][0])}--"
                       f"\\SI{{{g(alit['gertsch_2006_2008']['saturated_UCS_MPa'][1])}}}{{MPa}} \\cite{{gertsch2008}}, "
                       f"{f(ager['saturated_ucs_over_simulated_max'], 0)}$\\times$ the largest simulated equivalent"),
]
if "--print-keys" in sys.argv:
    for _d, _s in KEY:
        print(f"KEY {_d}: {_s}")

MAIN_ONLY = ("abstract", "data availability", "balance", "72 N lift-off", "72 N success", "phase ", "governor", "reversals main", "cohesion")   # must be in main.tex itself
for desc, s in KEY:
    if any(w in desc for w in MAIN_ONLY):
        check(s in tex_main, f"[C] {desc} (main.tex): '{s[:150]}'")
    else:
        check(s in tex, f"[C] {desc}: '{s[:150]}'")

# C2. JSON-side facts behind the prose
check(R1[FIX]["success_rate_pct"] == 100.0 and Q1[FIX]["success_rate_pct"] == 100.0, "[C2] fixed schedule 100 % in R1 on both draws")
for nm, C in (("R1", R1), ("R2", R2), ("R1 draw 2", Q1), ("R2 draw 2", Q2)):
    check(C[FIX]["success_rate_pct"] > max(suc(C, AD)), f"[C2] fixed schedule strictly safest, {nm}")
check(all(R1[k]["success_rate_pct"] == R1[k]["liftoff_free_pct"] for k in T.ORDER if k != "pid_baseline")
      and (round(R1["pid_baseline"]["success_rate_pct"]), round(R1["pid_baseline"]["liftoff_free_pct"])) == (14, 18), "[C2] R1 success == lift-off-free for all but the PID, 14 against 18 % (stated)")
check(all(R1[k]["overtemp_free_pct"] == 100.0 for k in T.ORDER), "[C2] R1 no over-temperature")
check(len({round(R2[k]["stall_free_pct"], 6) for k in AD}) == 1, "[C2] R2 adaptive: the same stall-free share for every controller (stated)")
check(all(R2[k]["stall_free_pct"] < R2[k]["liftoff_free_pct"] for k in AD), "[C2] R2 adaptive: stall is the more frequent failure")
check(sum(reg(R2, k) < reg(R2, FIX) for k in AD) == 1 and reg(R2, "pid_baseline") < reg(R2, FIX), "[C2] fixed R2 rate below every adaptive controller except the PID")
check(round(R2[FIX]["liftoff_free_pct"], 6) == 94.0 and round(R2[FIX]["stall_free_pct"], 6) == 66.0 and round(R2[FIX]["overtemp_free_pct"], 6) == 78.0,
      "[C2] fixed schedule R2: 34 % stall, 6 % lift off, 22 % exceed T_safe (stated)")
check(int(_ot.all(0).sum()) == ot_scen, "[C2] fixed R2 over-temperature: the same scenarios for every noise seed")
check(R2[CBF]["success_rate_pct"] == R2[ABL]["success_rate_pct"] and min(R2[CBF]["liftoff_free_pct"], R2[ABL]["liftoff_free_pct"]) > 90.0,
      "[C2] barrier: R2 success unchanged, lift-off rare with and without it")
check(ab2["stall_steps"]["practically_negligible"] and ab1["stall_steps"]["p_holm"] < 0.05, "[C2] barrier stall effect: R2 negligible, R1 significant (stated)")
check(all(ab1[q]["p_holm"] >= 0.05 for q in ("liftoff_steps",)) and ab1[mc]["p_holm"] >= 0.05, "[C2] R1 barrier effects not significant (stated)")
check(CB["comparison_closed_form_bound_vs_17p5"]["cobble_impact_liftoff_eliminated"] is True
      and all(rs("2", d, "reserve", "liftoff_free_pct") == 100.0 and rmc("2", d)["p_value"] >= 0.05 for d in (1, 2))
      and rmc("1", 1)["p_value"] < 0.05 <= rmc("1", 2)["p_value"] and max(rs("1", d, "reserve") for d in (1, 2)) < 50.0,
      "[C2] 72 N: R2 lift-off eliminated, R2 success not significantly different; R1 significant on the primary draw only, more than half still fail (stated)")
check(DIR["benchmark_rotation_sense"] == "down_cutting_mirror_pair" and all(x["diverged"] for x in ol_up)
      and not any(x["diverged"] for x in ol_dn), "[C2] benchmark is down-cutting; every up-cutting run diverges")
check(all(d == "delta_15_deg" and z == 0.01 for d, z, _ in dpos) and all(v > 1 for v in ratio["up_cutting_mirror_pair"]),
      "[C2] down-cutting destabilising only at 15 deg, 10 mm")
check(len(bat) == 10 and len(grounded) == 8 and all(r["airborne_steps_multibody"] == 0 and r["liftoff_steps_batched"] == 0 for r in grounded)
      and all(r["liftoff_steps_batched"] > 0 for r in lo_runs) and all(r["distance_m_multibody"] > 0 for r in rows_mb),
      "[C2] MuJoCo: ten runs, eight without lift-off in either engine, no run ends behind its start")
check(FC["per_regime"]["1"]["n_liftoff_scenarios_batched"] == 0 and FC["per_regime"]["2"]["liftoff_scenarios_batched"] == {"28": 4, "30": 2, "39": 2}
      and set(FC["per_regime"]["2"]["liftoff_scenarios_replayed"]) == {28, 30, 39} and all(FC["per_regime"][r]["airborne_steps_multibody_total"] == 0
      and FC["per_regime"][r]["n_scenarios_simulated"] == 50 for r in ("1", "2")) and FC["per_regime"]["1"]["n"] + FC["per_regime"]["2"]["n"] == 13,
      "[C2] controller 1: batched lift-off in 3 R2 scenarios (2-4 steps), all replayed, 13 replays, none airborne in MuJoCo (stated)")
check(min(v for c in FIM["cases"].values() for v in c["installed"]["multi_depth"]["crlb_relative_pct"]) > 30.0, "[C2] every one-sample CRLB exceeds 30 % (stated: beyond the guide line)")
check(min(fim60_inst) > 30.0 and fim60_inst.index(min(fim60_inst)) == 1
      and min(F60["full_60hz"]["tau_tc_2s"]["multi_depth"]["bias_drift"]["crlb_relative_pct"]) > 30.0,
      "[C2] 60 Hz telemetry at the installed lag: no CRLB within 30 % under the installed and conservative noise; best is phi")
check(fim60_w["tau_tc_2s"][1] < 30.0 and F60["full_60hz"]["tau_tc_0s"]["multi_depth"]["installed_drift"]["crlb_relative_pct"][1] < 30.0
      and all(F60["one_sample_per_depth"][t]["single_depth"]["white"]["rank"] == 2 for t in ("tau_tc_0s", "tau_tc_2s")),
      "[C2] 60 Hz: phi within 30 % only for white noise or without lag (stated); one sample per depth rank 2 at a single depth")
check(max(rm[1][0], rm[2][0]) < 10.5, "[C2] pooled observer RMSE below 10.5 N on both draws")
check(all(B["regimes"][r]["controllers"][k]["solver_failure_steps_total"] == 0 for r in ("1", "2") for k in T.ORDER)
      and [B["regimes"][r]["controllers"][FIX]["true_barrier_violation"]["episodes_total"] for r in ("1", "2")] == [0, 40],
      "[C2] no solver failure; controller 1 violates the true 17.5 N margin in no R1 and 40 R2 episodes (stated)")
check(surge_contact["2"][1] == FIX and surge_n == 0, "[C2] surge: largest under the fixed schedule (R2); none away from a cobble above 1.25")
check(all(v == 0.0 for v in sub["equivalence_max_abs_diff_one_substep"].values())
      and mpcv["rate_limit_gamma_T_0p5"]["solver_failure_steps"] == 0 == mpcv["previous_bound_T_next_le_T_safe"]["solver_failure_steps"]
      and mpcv["rate_limit_gamma_T_0p5"]["fallback_frac"] < 0.01, "[C2] sub-step model exact with one sub-step; MPC limit without solver failure")
check(set(sh_s["1"]) == {100.0} and set(sh_d2["1"]) == {100.0} and all(shg(r)["shallow"][k]["overtemp_free_pct"] == 100.0 for r in ("1", "2") for k in SHK)
      and SH1 == [] and n_sh_lo == 0 and all(m["ref_only_success_b"] == 0 for m in law["2"]) and min(m["p_holm"] for m in law["2"]) >= 0.05
      and max(m["p_holm"] for m in point["2"]) < 0.05 and len(set(sh_d2["2"])) == 1,
      "[C2] shallow reference: R1 100 %, no lift-off, no over-temperature, law effect n.s., operating point significant")
check(pr["1"][CBF][GRD][mc]["p_holm"] >= 0.05 and pr["1"][CBF][GRD][mc]["ref_only_success_b"] == 0, "[C2] 3c vs 4 R1 not significant (stated)")
check(all(C["true_state_qpcbf"][k] == 0.0 for C, k in ((R1, "N_hat_rmse_grounded_N_pooled"), (R2, "N_hat_rmse_grounded_N_pooled"),
      (Q1, "N_hat_rmse_grounded_N"), (Q2, "N_hat_rmse_grounded_N"))), "[C2] oracle axle-load error 0.0 N")
check(hit > 0 and arr(CBF, "v_act_m_s")[hit + 1] == 0.0 and arr(CBF, "omega_cmd")[hit + 2] == 0.0, "[C2] trace: stop within two steps, then omega_cmd = 0")
_r, _f = arr(CBF, "N_rear_N"), arr(CBF, "N_front_N")
check(int(np.argmax(_r[hit:] <= 0)) < int(np.argmax(_f[hit:] <= 0)), "[C2] trace: the rear axle unloads first")
_e = [sum(float(np.mean((arr(CBF, f"N_hat_{a}_N")[hit + j:200] - arr(CBF, f"N_{a}_N")[hit:200 - j]) ** 2)) for a in ("front", "rear")) for j in range(5)]
check(int(np.argmin(_e)) == 1, "[C2] trace: observer lag of one step")
check(max(abs(mos(R2[k], "specific_energy_J_g")) for k in (FIX,)) and v41["2"]["specific_energy_J_g"]["p_holm"] > 0.05, "[C2] R2 energy 1 vs 4 not significant")
check(pr["1"][CBF]["true_state_qpcbf"][mc]["p_holm"] > 0.05 and pr["2"][CBF]["true_state_qpcbf"][mc]["p_holm"] > 0.05, "[C2] success 4 vs 5 not significant")
check(pv_constrained < TC["P0_Pa"], "[C2] pore-gas inactive for controllers 3a-5 and 7")
check(all(over[k] == 0 for k in SAFE6) and R2["full_state_rule"]["overtemp_limit_episodes_total"] == 0, "[C2] 3a-5 and 7 never over T_safe; rule 6 below 220 K")
check(all(R1[k]["escaped_water_mg_exact_max"] < 1.1e-10 for k in T.ORDER), "[C2] R1 vapor below 1.1e-10 mg")
check(sval("1", "0.3", GRD, "success_rate_pct") == sval("1", "0.3", FIX, "success_rate_pct") == 100.0, "[C2] x0.3 R1: 3c matches the fixed schedule")
check(all(B["regimes"][r]["controllers"][k]["compute"]["ms_per_single_robot_step_mean"] < lim for k in T.ORDER
          for r, lim in (("1", 1000 / 60), ("2", 50.0))), "[C2] mean controller time within the control period")
check(all(P["regimes"][r][a][b][mc]["holm_family_size"] == 72 for r in pr for a in pr[r] for b in pr[r][a])
      and hfs["1"] == hfs["2"], "[C2] Holm family size 72, same distinct counts in both regimes")
check(B["learned_policies_used"] is False, "[C2] no learned policy in the benchmark")

# C2: facts behind the 4-RG, MuJoCo-RG and envelope prose
_sel = RG["development_tuning"]["selected"]
check(RGP["R1"] | {"T_safe": 0} == RGP["R2"] | {"T_safe": 0} and (RGP["R1"]["m_low"], RGP["R1"]["m_high"]) == (_sel["m_low"], _sel["m_high"])
      and RGP["R1"]["r_down"] == -_xi.D_DOT_MIN and abs(RGP["R1"]["r_up"] - 0.1 * _xi.D_DOT_MAX) < 1e-12,
      "[C2] 4-RG: same six parameters in both regimes, thresholds = development selection, r_down = |D_DOT_MIN|, r_up = 0.1 D_DOT_MAX")
check(_sel["m_low"] == max(m for m, _ in RG["development_tuning"]["grid"]), "[C2] 4-RG: selected m_low is the upper edge of the grid (stated)")
check(RG["development_tuning"]["dev_seed"] not in (7, 17, 29, 43, 71, 2026, 2027, 3026, 3027), "[C2] 4-RG: development seed disjoint from the benchmark seeds")
for _r in ("1", "2"):
    for _nm, _c in (("primary", rgp(_r)), ("draw 2", rgd(_r))):
        # one R2 primary episode (of 250) stalls and lifts off
        check(round(100.0 - _c["stall_free_pct"], 6) == (0.4 if (_r, _nm) == ("2", "primary") else 0.0) and _c["overtemp_free_T_safe_pct"] == 100.0
              and _c["overtemp_free_T_limit_pct"] == 100.0 and _c["success_rate_pct"] == _c["liftoff_free_pct"] and _c["a12_audit"]["solver_failure_steps"] == 0
              and _c["a12_audit"]["episodes_observer_rmse_gt_10p5N"] == 0,
              f"[C2] 4-RG R{_r} {_nm}: no over-temperature, no solver failure, stall only in one R2 primary episode (stated)")
check(all(rgv("2", k)[mc]["other_only_success_c"] == 0 and rgv("2", k)[mc]["p_holm"] < 0.05 for k in (FIX, CBF, SHL)),
      "[C2] 4-RG R2: significantly safer than 1, 4 and 4-shallow, never the reverse (stated)")
check(rgp("2")["success_rate_pct"] > max(suc(R2, T.ORDER) + [shg("2")["shallow"][k]["success_rate_pct"] for k in SHK]),
      "[C2] 4-RG R2: highest strict success of every controller tested (stated)")
check(rgp("2")["throughput_g_s_mean"] < min([rgc("2", k)["throughput_g_s_mean"] for k in (FIX, SHL)]
                                            + [mos(shg("2")["shallow"][k], "water_rate_g_s") for k in SHK]),
      "[C2] 4-RG R2: least water of the safe controllers (fixed schedule and the shallow-reference runs) (stated)")
check(ga("2")["gov_backoff_trigger_T_frac"] > ga("2")["gov_backoff_trigger_tau_frac"] > max(ga("2")["gov_backoff_trigger_omega_frac"],
      ga("2")["gov_backoff_trigger_contact_frac"]), "[C2] 4-RG R2: the thermal margin binds most often, then the torque margin")
check(rgv("1", FIX)[mc]["p_holm"] >= 0.05 and rgv("1", FIX)["water_rate_g_s"]["p_holm"] < 0.05
      and rgv("1", FIX)["water_rate_g_s"]["hodges_lehmann_95ci"][0] > 0 and rgv("1", CBF)[mc]["other_only_success_c"] == 0,
      "[C2] 4-RG R1: success not significantly different from 1, water significantly higher; never fails where 4 succeeds")
check(rgv("1", FIX)[mc]["ref_only_success_b"] == rgv2("1", FIX)["success_mcnemar_exact"]["ref_only_success_b"] == 0, "[C2] 4-RG R1: never succeeds where 1 fails (stated)")
check(rgc("1", FIX)["a12_audit"]["true_17p5N_violation_episodes"] == 0, "[C2] 4-RG audit: controller 1 never violates the true margin (stated)")
check(RG["trace_forensics"]["all_pass"] is True and RG["trace_forensics"]["n_pass"] == RG["trace_forensics"]["n_gated"]
      and RG["trace_forensics"]["n_fail"] == 0, "[C2] 4-RG trace forensics: every gated check passes")
check(max(RG["conservation"]["summary"]["terrain_mass_relative_residual_max"], RG["conservation"]["summary"]["column_energy_residual_pct_max"]) < 1e-6
      and RG["conservation"]["summary"]["column_mass_residual_kg_m2_max"] < 1e-11, "[C2] 4-RG: terrain, water and energy balances close")
check(all(mbp(r, "batch_scenarios")["n_replayed"] == 5 and mbp(r, "batch_scenarios")["airborne_steps_multibody_total"] == 0
          and mbp(r, "batch_scenarios")["n_nan_rows"] == 0 for r in ("1", "2"))
      and {10, 26} <= set(mbp("1", "batch_scenarios")["scenarios"]) and mb4["1"]["airborne_steps_multibody_total"] > 0
      and all(mbrow[("1", s)]["airborne_steps_multibody"] == 0 for s in (10, 26)),
      "[C2] MuJoCo 4-RG: ten batch replays, none airborne, including R1 #10 and #26 where controller 4 was airborne")
check(mbp("2", "all_replayed")["liftoff_episodes_batched"] == 0 
      and MBR["engine"]["version"] == MB["engine"]["version"], "[C2] MuJoCo 4-RG: no batched R2 lift-off; same engine version")
check(ANC["zero_parameter_fitting"] is True and APA["zero_fitting"] is True, "[C2] anchor: no parameter fitted (stated)")
check(all(e["summary"]["published_max_inside_envelope"] == 0 and e["summary"]["uncertainty_band_overlaps_envelope"] == 4
          and e["summary"]["n_comparisons"] == 6 for e in ENV.values()), "[C2] anchor: 0 of 6 maxima inside, 4 of 6 bands overlap, both density ranges (stated)")
check([E1[k]["abs_Fz_over_Fx"]["min"] > FR[k]["published_ratio_of_maxima"] for k in RK] == [True] * 3
      and all(FR[k]["that_delta_over_phi"] > 1.0 for k in RK), "[C2] anchor: force ratio over-predicted at every rake; reproducing it needs delta > phi")
check(sum(APA["bevel_bound"]["by_rake"][k][f"{q}_check"]["published_max_inside_envelope"] for k in RK for q in ("F_x", "F_z")) == 1
      and APA["bevel_bound"]["by_rake"]["30"]["F_x_check"]["published_max_inside_envelope"], "[C2] anchor: the bevel bound brings only F_x at 30 deg inside")
check(ameas["10"]["F_x_max_N"] < ameas["20"]["F_x_max_N"] < ameas["30"]["F_x_max_N"] and E1["30"]["F_x_N"]["median"] < E1["10"]["F_x_N"]["median"]
      and E1["10"]["F_z_N"]["median"] < E1["20"]["F_z_N"]["median"] < E1["30"]["F_z_N"]["median"], "[C2] anchor: rake trends (stated)")
# phase map, stress and sensitivity runs
dom = lambda r, k, d=1: PM["pareto_frontier"][r][f"draw{d}"]["4RG_minus_other"][k]
check(all(dom("1", f"{k}@20mm", d)["dominated"] for k in (FIX, CBF) for d in (1, 2)), "[C2] phase map: 20 mm dominates 4-RG in R1 on both draws")
check(all(dom("2", f"{k}@{z}mm", d)["dominates"] == (z <= 8) for k in (FIX, CBF) for z in (6, 8, 10, 12, 15) for d in (1, 2)),
      "[C2] phase map: 4-RG dominates 6 and 8 mm in R2, no deeper cut up to 15 mm, both draws (stated)")
check(not any(dom("2", f"{k}@{z}mm")["dominated"] for k in (FIX, CBF) for z in (6, 8, 10, 12, 15, 20)), "[C2] phase map: no constant depth dominates 4-RG in R2")
check(all(hull("2", d)["ci95_pct"][0] <= 0.0 for d in (1, 2)) and hull("1")["ci95_pct"][1] < 0.0, "[C2] hull gap: R2 intervals include zero, R1 below zero")
check(all(cob("1", m, k) == 100.0 for m in ("1.0", "1.5", "2.0", "2.5", "3.5") for k in (FIX, SHL)), "[C2] cobble sweep: shallow cuts 100 % in R1 up to 3.5")
check(cdom("1") == ["1.0", "1.5", "2.0"] and cdom("2") == ["4.5"], "[C2] cobble sweep: factors at which 4-RG dominates the fixed schedule")
check(abs(coh("1", "3.0", FIX) - coh("1", "3.0", SHL)) < 5.0 and coh("2", "3.0", FIX) == coh("2", "3.0", SHL) == 0.0 and all(min(coh(r, "0.3", k) for r in ("1", "2")) >= 99.6 for k in (FIX, SHL, RGK)),
      "[C2] cohesion sweep: fixed and 4-shallow within 5 points at x3; at least 99.6 % at x0.3 (stated)")
check(all(stress(r, x, f"{k}@{z}mm") >= stress(r, x, RGK) for r, x in (("1", "cohesion_x3.0"), ("2", "cohesion_x3.0"), ("1", "cobble_x4.5"), ("2", "cobble_x4.5"))
          for k in (CBF,) for z in (6, 8)), "[C2] stress runs: controller 4 at 6 and 8 mm at least as safe as 4-RG in every stress condition (stated)")
_w = lambda r, x, k: PM["constant_depth_under_stress"][r]["conditions"][x]["points"][k]["water_rate_g_s"]
check(all(_w(r, x, f"{k}@{z}mm") < _w(r, x, RGK) for r in ("1", "2") for x in ("cohesion_x3.0", "cobble_x4.5") for k in (FIX, CBF) for z in (6, 8)),
      "[C2] stress runs: 6 and 8 mm capture less water than 4-RG (stated)")
check(all(PM["constant_depth_under_stress"]["2"]["conditions"]["cohesion_x0.3"]["4RG_minus_other"][f"{k}@15mm"]["dominated"] for k in (FIX, CBF)),
      "[C2] stress runs: 15 mm dominates 4-RG in R2 at x0.3 cohesion") if "4RG_minus_other" in PM["constant_depth_under_stress"]["2"]["conditions"]["cohesion_x0.3"] else None
check(sval("2", "3.0", GRD, "success_rate_pct") > coh("2", "3.0", RGK), "[C2] cohesion x3, R2: 3c succeeds more often than 4-RG (stated)")
check(gn(G89, "R1_cobble_own") == gn(G89, "R2_cobble_own") == 50, "[C2] governor grid: (0.8, 0.9) 50 of 50 in both regimes (stated)")
check(EB["heat_over_supply_max"] < 1.0 and max(EA[r]["net_soil_work_over_supply_max"] for r in ("1", "2")) < 1.0, "[C2] energy balance: heat and net soil work below the supply")
check(len(REV) == VC["total"] == 27 and VC["regime_2"] == 27 and (VC["follows_command"], VC["cobble_restart"], VC["constant_command"]) == (16, 6, 5)
      and {(e["controller"], e["first_step"]) for e in REV} == {(e["controller"], e["first_step"]) for e in VR["events"]}
      and {e["controller"] for e in VR["events"] if e["class"] == "constant_command"} == {FIX}, "[C2] 27 velocity reversals, all in R2, split 16 / 6 / 5 (stated)")
check("chatter-free" not in tex and "free of chatter" not in tex, "[C2] no claim that the traces are free of chatter")
# 4-RG2
check(all(fg7("2", d)["ci95_pct"][0] > 0.0 for d in (1, 2, 3)) and all(fg7("1", d)["ci95_pct"][0] <= 0.0 for d in (1, 2, 3)), "[C2] 4-RG2 above the constant-depth frontier in R2 on three draws, in R1 on none (stated)")
check([k for k in P7["stress"]["1"]["cohesion"]["3.0"] if min(P7["stress"][r]["cohesion"]["3.0"][k]["strict_success_pct"] for r in ("1", "2")) > 95.0] == ["4-RG2"],
      "[C2] cohesion x3: 4-RG2 is the only configuration above 95 % in both regimes (stated)")
check(all(tb("1", d, f"{c}@{z}mm")["strict_success_pct"] == 100.0 for d in (1, 2, 3) for c in "14" for z in (6, 8, 10, 12, 15)) and all(tb("1", 1, f"{c}@20mm")["strict_success_pct"] == 100.0
      and tb("1", d, f"{c}@20mm")["strict_success_pct"] < 100.0 for c in "14" for d in (2, 3)), "[C2] R1 boundary: 15 mm on every draw, first loss at 20 or 25 mm (stated)")
check(all((x["R1"]["successes_of_50"] + x["R2"]["successes_of_50"] == 100) == (x["k_res"] == 4.0) for x in P7["governor"]["development_table"]), "[C2] 4-RG2 grid: exactly the points with k_res 4.0 succeed in all 100 (stated)")
check([z for z in (6, 8, 10, 12, 15, 20) if DT[f"1@{z}mm"]["mechanical_success_pct"] == 100.0] == [6, 8], "[C2] mechanical success of the schedule is 100 % only at 6 and 8 mm (stated)")
check(ager["ice_12p7_wt_pct_inside_simulated_ice_range"] is True and aric["comparable_quantity"] is False
      and APB["cross_comparison"]["schuler_2022_2023"]["comparable_quantity"] is False
      and alit["schuler_2022_2023"]["drum_forces_published_as_plots_only"] is True,
      "[C2] anchor: saturated JSC-1 ice fraction inside the simulated range; cone index and shear vane not comparable with c; Schuler plots only")
check(abs(apool["ucs_equivalent_max_at_cobble_MPa"] - ager["simulated_ucs_equivalent_max_MPa"]) < 1e-12
      and abs(alit["gertsch_2006_2008"]["saturated_UCS_MPa"][0] / apool["ucs_equivalent_max_at_cobble_MPa"] - ager["saturated_ucs_over_simulated_max"]) < 1e-9,
      "[C2] anchor: the 403x ratio is the lower saturated UCS over the largest simulated equivalent")

# ---------------------------------------------------------------------------------------------------------------
# D. number trace
try:
    from geocryo_robot.env import excavation_interface as xi
    CODE = {"TAU_SAFE": xi.TAU_SAFE, "K_UNC": xi.K_UNC, "GAMMA_TAU": xi.GAMMA_TAU, "GAMMA_T": xi.GAMMA_T,
            "D_DOT_MIN": xi.D_DOT_MIN, "D_DOT_MAX": xi.D_DOT_MAX, "BOOM_TAU": xi.BOOM_TAU, "D_MAX_mm": xi.D_MAX * 1000,
            "OMEGA_MAX": xi.OMEGA_MAX, "CONTACT_AREA": xi.CONTACT_AREA, "ETA": xi.FRICTION_HEAT_FRACTION}
    for r, d in xi.REGIMES.items():
        for k, v in d.items():
            if isinstance(v, (int, float)):
                CODE[f"REGIMES[{r}].{k}"] = v
    check(xi.TAU_SAFE == 120.0 and xi.GAMMA_TAU == 10.0 and xi.GAMMA_T == 0.5 and xi.K_UNC == 2.0
          and xi.D_DOT_MIN == -0.10 and xi.D_DOT_MAX == 0.05 and xi.OMEGA_MAX == 24.0, "[C] printed design constants == code")
except Exception as e:  # pragma: no cover
    CODE = {}
    check(False, f"[C] import excavation_interface: {e}")

pool = []


def harvest(o, depth=0):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("per_episode", "traces", "points", "per_seed_runs", "I_eff", "curves", "w_grid", "flips"):
                continue
            harvest(v, depth + 1)
    elif isinstance(o, list):
        if len(o) <= 20:
            for v in o:
                harvest(v, depth + 1)
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and math.isfinite(o):
        pool.append(float(o))


for name in ("optionb_benchmark.json", "optionb_benchmark_draw2.json", "optionb_paired_stats.json",
             "optionb_cobble_bound_check.json", "optionb_resultant_angle_sensitivity.json", "rover_terramechanics_params.json",
             "optionb_scale_transfer_sensitivity.json", "identifiability_fim.json", "multibody_crosscheck.json",
             "thermal_constants.json", "thermal_conservation_audit.json", "calibration_report.json",
             "longfox_crosscheck.json", "optionb_shallow_ref.json", "phase4_plant_verification.json",
             "trace_forensics.json",
             # controller 4-RG, its MuJoCo replay and the bounded-envelope experimental anchor
             "optionb_reference_governor.json", "multibody_crosscheck_rg.json", "experimental_envelope_anchor.json",
             "phase_map.json",
             # 4-RG2, third draw, boundary, dual audit, velocity reversals and the strong-soil replays
             "shallow_start_governor.json", "multibody_crosscheck_rg2.json", "velocity_reversals.json", "strong_soil_precobble_depth.json"):
    harvest(load(name))
for r in ("1", "2"):                   # cohesion sweep: per-controller summaries (the raw points are skipped above)
    for m in S["regimes"][r]["points"].values():
        for c in m.values():
            harvest(c["summary"])
for r in ("1", "2"):                   # phase-map tables print operating points, skipped above by their key
    for d in ("draw1", "draw2"):
        harvest(list(PM["pareto_frontier"][r][d]["points"].values()))
    for x in PM["constant_depth_under_stress"][r]["conditions"].values():
        harvest(list(x["points"].values()))
harvest(REV)
for x in P7["governor"]["development_table"] + VR["events"]:      # lists longer than 20 are skipped above
    harvest(x)
harvest([[x["steps"]] if "steps" in x else x for x in REV])
for r in ("1", "2"):
    harvest([list(v) for v in sideR[r].values()])
pool += [float(v) for v in DERIVED.values()] + [float(v) for v in CODE.values()]
pool += [float(k) for k in LITERATURE_AND_DESIGN]
pool_set = set(pool)


def traced(tok):
    """tok: printed numeric token (no sign). True if some source value prints the same at that precision."""
    if "e" in tok.lower():
        mant, v = tok.lower().split("e")[0], float(tok)
        nd = len(mant.split(".")[1]) if "." in mant else 0
        return any(x != 0 and float(f"{abs(x):.{nd}e}") == v for x in pool)
    dec = len(tok.split(".")[1]) if "." in tok else 0
    v = float(tok)
    if dec == 0 and v <= 12:
        return True                     # structural integer
    for x in pool:
        for y in (abs(x), abs(x) * 100.0):
            if f"{y:.{dec}f}" == tok:
                return True
    return False


sci = re.findall(r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}", body)
scan = re.sub(r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}", " ", body)
for pat in (r"\\Sref\{[^}]*\}\{\d+\}",               # cross-document reference numbers, verified in B
            r"\\(?:label|ref|eqref|cite|citep|citet|nolinkurl|url|texttt|includegraphics|bibliographystyle|bibliography|"
            r"begin|end|setlength|cmidrule|multicolumn|newcommand|renewcommand|setcounter|tn|pending)(?:\[[^\]]*\])?\{[^}]*\}",
            r"\\(?:cmidrule)\([a-z]+\)\{[^}]*\}", r"\d*\.?\d+\s*\\(?:textheight|textwidth|columnwidth)", r"\d+(?:\.\d+)?pt",
            r"\\\w+", r"\[(?:Eq|PENDING)[^\]]*\]", r"u2207004"):
    scan = re.sub(pat, " ", scan)
# scientific notation printed as m\times10^{e}
tokens = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:e-?\d+)?(?![\w])", scan)
tokens += [f"{m}e{e}" for m, e in sci]
n_ok = 0
untraced = []
for tok in tokens:
    ok = traced(tok)
    n_ok += ok
    if not ok:
        untraced.append(tok)
for tok in sorted(set(untraced), key=lambda s: float(s)):
    check(False, f"[D] untraced numeric token {tok} (x{untraced.count(tok)})")
print(f"NUMBER TRACE: {n_ok}/{len(tokens)} numeric tokens traced")
check(len(tokens) > 600 and n_ok == len(tokens), f"[D] all {len(tokens)} numeric tokens traced")

passed = sum(c for c, _ in checks)
total = len(checks)
print(f"SUMMARY: {passed}/{total} checks passed ({100.0 * passed / total:.1f}%)")
sys.exit(0 if passed == total else 1)
