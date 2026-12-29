"""
Model audit gates: drum motor and heat, axle-load observer, MuJoCo agreement, FIM numerics and thermal audit, units
and statistics.

  1  no zero-heat dragging, no 150 N m hold at omega_cmd = 0, excavation credited only while the drum rotates
  2  deployable axle-load estimator RMSE (< 5 N or < 0.3 N_margin), true-state oracle on the TRUE axle loads,
     drum payload active in Eq. (3)
  3  MuJoCo Trajectory A pitch correlation positive, axle-load RMSE logged, 10-scenario batch without NaNs
  4  float64 FIM with h vs h/2 convergence and 2001-angle beta grid; operational-flux cold thermal audit; hot mass
     residual <= 1e-13 kg; energy residual within its declared requirement
  5  units / specific energy / RASSOR reconciliation, second scenario draw, Holm + practical floors, tie-tolerant
     10x sweep with bootstrap CIs, cohesion-scaling cobble bound

Freshness gates use scripts/artifact_hashes.py: a result passes when it and its sources match the verified SHA-256
digests in benchmarks/results/artifact_hashes.json (e.g. a fresh clone), and otherwise only if it is newer than every
source (the original modification-time rule).
"""
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from geocryo_robot.physics import rover_dynamics as rd  # noqa: E402
from geocryo_robot.physics.terramechanics import MOTOR_STALL_TORQUE, FEE_ROTATION_SENSE  # noqa: E402
from artifact_hashes import assert_fresh  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")
KEYS = ["fixed_conservative", "pid_baseline", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard",
        "mhe_qpcbf", "true_state_qpcbf", "full_state_rule", "mpc_n5"]
DEPLOYABLE_CONTACT = ["continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf", "mpc_n5"]
N_MARGIN_N = 35.0
SRC = {k: os.path.join(ROOT, v) for k, v in {
    "rover": "physics/rover_dynamics.py", "terra": "physics/terramechanics.py", "env": "env/excavation_interface.py",
    "thermo": "thermo/cryo_thermodynamics.py", "shield": "brain/safety_shield.py",
    "bench": "scripts/run_optionb_benchmark.py", "mujoco": "scripts/multibody_crosscheck.py",
    "audit": "scripts/thermal_conservation_audit.py", "fim": "scripts/identifiability_fim.py",
    "fim_lib": "benchmarks/identifiability_analysis.py", "scale": "scripts/scale_transfer_sensitivity.py",
    "cobble": "scripts/verify_cobble_survival_bound.py", "exports": "scripts/terramechanics_exports.py"}.items()}
PLANT = [SRC[k] for k in ("rover", "terra", "env", "thermo", "shield", "bench")]


def _load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def _fresh(name, sources):
    assert_fresh(os.path.join(RES, name), sources)


def _bad_floats(o, path="$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _bad_floats(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _bad_floats(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        yield path


# --------------------------------------------------------------------------------------------------------------
def test_no_zero_heat_dragging_and_zero_omega_stall():
    B = 2
    # (a) omega_cmd = 0 while the rover moves through a 30 mm cut: zero active motor torque, no stall, passive drag
    rv = rd.RoverDynamics(B, dtype=torch.float64)
    rv.v_x[:] = 0.30
    P = torch.full((B, 2), 300.0, dtype=torch.float64)
    face = torch.full((B, 2), 0.03, dtype=torch.float64)
    o = rv.step_from_wedge(P, torch.zeros(B, dtype=torch.float64), torch.full((B,), 0.03, dtype=torch.float64), 0.30,
                           1.0 / 60.0, face_depth=face)
    print(f"\n[3A-T1] omega_cmd = 0: tau_motor {o['tau_drum'].tolist()}, stalled {o['stalled'].tolist()}, dragged "
          f"{o['dragged'].tolist()}, F_x body {o['F_body'][..., 0].tolist()}, P_drum_elec {o['P_drum_elec'].tolist()}")
    assert torch.all(o["tau_drum"] == 0.0), "omega_cmd = 0 must give zero active motor torque (no 150 N m hold)"
    assert not bool(o["stalled"].any()) and bool(o["dragged"].all()) and torch.all(o["omega_act"] == 0.0)
    assert torch.all(o["F_body"][..., 0] < 0.0), "a dragged drum must resist the travel on both drums"
    assert torch.all(o["P_drum_elec"] == 0.0)
    # (b) commanded rotation into a load above the stall torque: stall at exactly the stall torque, then dragged
    rv2 = rd.RoverDynamics(B, dtype=torch.float64)
    rv2.v_x[:] = 0.30
    P2 = torch.full((B, 2), 2.0 * MOTOR_STALL_TORQUE / rd.DRUM_RADIUS, dtype=torch.float64)
    o2 = rv2.step_from_wedge(P2, torch.full((B,), 7.0, dtype=torch.float64), torch.full((B,), 0.03, dtype=torch.float64),
                             0.30, 1.0 / 60.0, face_depth=face)
    assert bool(o2["stalled"].all()) and torch.all(o2["tau_drum"] == MOTOR_STALL_TORQUE) and bool(o2["dragged"].all())
    # (c) sliding-friction heat and excavation credit in the closed-loop benchmark (fig5 traces, every controller)
    tc = _load("thermal_constants.json")
    assert tc["eta_cut"] > 0.0 and tc["eta_slide"] > 0.0
    # Signed work balance; the old |F_x,j| v_x counted the front drum's propulsive work as heat
    assert "eta max(tau_j omega_j - F_x,j v_x, 0)" in tc["frictional_heating_formula"]
    tr = _load("optionb_fig5_trace.json")
    n_drag_rows, n_heated, n_credit_violation = 0, 0, 0
    for reg, R in tr["regimes"].items():
        for key, t in R["controllers"].items():
            om1, om2 = np.asarray(t["omega_drum1"]), np.asarray(t["omega_drum2"])
            dr1, dr2 = np.asarray(t["dragged_drum1"], bool), np.asarray(t["dragged_drum2"], bool)
            qs = np.asarray(t["q_slide_W"])
            v = np.asarray(t["v_act_m_s"])
            m = np.asarray(t["m_step_g"])
            # q_slide is the SIGNED translational part summed over the drums: while one drum is dragged for
            # part of a step and the other still turns, the turning drum's propulsion can make the sum negative. The
            # trace test therefore covers the steps in which both drums stand still for the whole step. Per-drum heating of a dragged
            # drum: test_energy_and_phase_map.py::test_eq9_signed_work_and_step_energy_balance.
            moving_drag = dr1 & dr2 & (om1 == 0.0) & (om2 == 0.0) & (v > 1e-3)
            n_drag_rows += int(moving_drag.sum())
            n_heated += int((qs[moving_drag] > 0.0).sum())
            n_credit_violation += int(((om1 <= rd.OMEGA_MIN_EXC) & (om2 <= rd.OMEGA_MIN_EXC) & (m > 0.0)).sum())
    print(f"[3A-T1] traced steps with a drum dragged while moving: {n_drag_rows}, of which heated (q_slide > 0): "
          f"{n_heated}; steps crediting excavation with both drums <= 0.5 rad/s: {n_credit_violation}")
    assert n_drag_rows > 0 and n_heated == n_drag_rows, "dragging a drum through the cut must heat the face"
    assert n_credit_violation == 0
    b = _load("optionb_benchmark.json")
    for reg in ("1", "2"):
        for k in KEYS:
            c = b["regimes"][reg]["controllers"][k]
            # Q_slide is signed (propulsion by the front drum counts negative); the deposited heat is the sum
            assert c["Q_cut_J"]["mean_over_seeds"] + c["Q_slide_J"]["mean_over_seeds"] > 0.0, f"R{reg} {k}: no heat deposited"
    _fresh("optionb_fig5_trace.json", PLANT)
    _fresh("thermal_constants.json", [SRC["audit"], SRC["env"]])


def test_axle_load_estimator_and_true_oracle():
    tr = _load("optionb_fig5_trace.json")
    b = _load("optionb_benchmark.json")
    rows = []
    for reg in ("1", "2"):
        es = tr["regimes"][reg]["estimator_summary"]
        assert set(KEYS) <= set(es), f"R{reg}: estimator summary missing controllers"
        for k in KEYS:
            e = es[k]
            assert "N_hat_rmse_grounded_N" in e and "true_contact_violation_steps" in e
            rows.append((reg, k, e["N_hat_rmse_grounded_N"], e["N_obs_rmse_grounded_N"], e["true_contact_violation_steps"]))
    for r in rows:
        print(f"[3A-T2] R{r[0]} {r[1]:22s} N_hat RMSE {r[2]:7.3f} N (observer {r[3]:6.3f} N), true contact "
              f"violation steps {r[4]}")
    for reg, k, nh, nobs, _ in rows:
        if k == "true_state_qpcbf":
            assert nh == 0.0, "the true-state oracle must use the TRUE axle loads (0.0 N error)"
        if k in DEPLOYABLE_CONTACT:
            assert nh < 5.0 or nh < 0.3 * N_MARGIN_N, f"R{reg} {k}: N_hat RMSE {nh:.2f} N"
        assert nobs < 5.0 or nobs < 0.3 * N_MARGIN_N, f"R{reg} {k}: observer RMSE {nobs:.2f} N"
    est = b["ground_contact_constraint"]["estimator"]
    assert est["N_margin_over_rmse"] >= 1.0 / 0.3 - 1e-9
    # Route 1: the gate is met with a realistic visual-odometry speed sensor and the unchanged 35 N margin
    vo = est["sensor_suite"]["visual_odometry_speed"]
    assert vo["sigma_v_m_s"] == 0.02 and "sensor_noise_seed" in vo["seed"]
    assert b["ground_contact_constraint"]["N_margin_N"] == N_MARGIN_N == 35.0
    # payload enters Eq. (3): vertical balance, pitching moment
    rv = rd.RoverDynamics(1, dtype=torch.float64)
    th = torch.zeros(1, dtype=torch.float64)
    z = torch.zeros(1, dtype=torch.float64)
    f0, r0 = rv.wheel_loads_demand(th, th, z, payload=torch.zeros(1, 2, dtype=torch.float64))
    f1, r1 = rv.wheel_loads_demand(th, th, z, payload=torch.tensor([[15.0, 15.0]], dtype=torch.float64))
    dN = float(f1 + r1 - f0 - r0)
    beta = rv.beta_from_depth(torch.tensor([0.03], dtype=torch.float64))
    t0 = float(rv.static_trim(torch.zeros(1, 2, dtype=torch.float64), beta, payload=torch.zeros(1, 2, dtype=torch.float64)))
    t1 = float(rv.static_trim(torch.zeros(1, 2, dtype=torch.float64), beta,
                              payload=torch.tensor([[15.0, 0.0]], dtype=torch.float64)))
    print(f"[3A-T2] payload 2 x 15 kg adds {dN:.3f} N to the axle loads (g sum m = {2 * 15 * rd.LUNAR_G:.3f} N); "
          f"15 kg front-only payload trims the chassis by {math.degrees(t1 - t0):+.4f} deg")
    assert abs(dN - 2 * 15.0 * rd.LUNAR_G) < 1e-6
    assert t1 - t0 > 1e-4, "a front payload must pitch the chassis nose down"
    for reg in ("1", "2"):
        hop = b["regimes"][reg]["controllers"]["mhe_qpcbf"]["hopper"]
        assert hop["cap_kg_per_drum"] == rd.PAYLOAD_CAP_KG == 15.0
    _fresh("optionb_benchmark.json", PLANT)


def test_mujoco_positive_pitch_correlation_and_batch_check():
    mj = _load("multibody_crosscheck.json")
    assert not list(_bad_floats(mj["batch_validation"]))
    A = mj["trajectories"]["A_regime1_cobble_emergency_retraction"]["multibody"]
    for v in ("yaw_locked", "free_6dof"):
        c = A[v]
        print(f"\n[3A-T3] Trajectory A {v}: pitch RMSE {c['pitch_rmse_deg']:.3f} deg, r = {c['pitch_pearson_r']:.3f}, "
              f"slip RMSE {c['wheel_slip']['rmse']:.4f}, axle-load RMSE {c['axle_load_rmse_N']['both']:.2f} N, "
              f"airborne {c['multibody_only']['axle_airborne_steps']}, distance "
              f"{c['multibody_only']['distance_m']['batched']:.3f} / {c['multibody_only']['distance_m']['multibody']:.3f} m")
        assert c["pitch_pearson_r"] > 0.0, "Trajectory A pitch must be positively correlated with MuJoCo"
        assert math.isfinite(c["axle_load_rmse_N"]["front"]) and math.isfinite(c["axle_load_rmse_N"]["rear"])
    bv = mj["batch_validation"]
    assert bv["n_scenarios"] == 10 and bv["n_nan_rows"] == 0
    assert sum(r["regime"] == 1 for r in bv["rows"]) == 5 and sum(r["regime"] == 2 for r in bv["rows"]) == 5
    for r in bv["rows"]:
        print(f"[3A-T3] batch R{r['regime']} #{r['scenario']:2d}: pitch RMSE {r['pitch_rmse_deg']:.3f} deg r "
              f"{r['pitch_pearson_r']:.3f}, slip RMSE {r['slip_rmse']:.4f}, N RMSE {r['axle_load_rmse_N']:.2f} N, "
              f"airborne {r['airborne_steps_multibody']}, distance {r['distance_m_batched']:.3f} / "
              f"{r['distance_m_multibody']:.3f} m")
        for f in ("pitch_rmse_deg", "pitch_pearson_r", "slip_rmse", "axle_load_rmse_N", "distance_m_batched",
                  "distance_m_multibody"):
            assert r[f] is not None and math.isfinite(r[f])
    _fresh("multibody_crosscheck.json", PLANT + [SRC["mujoco"]])


def test_float64_fim_convergence_and_operational_thermal_audit():
    f = _load("identifiability_fim.json")
    n = f["numerics"]
    print(f"\n[3A-T4] FIM numerics: dtype {n['dtype']}, h {n['h']}, h/2 {n['h_check']}, beta grid {n['beta_grid_size']}, "
          f"max rel diff h vs h/2 {n['max_rel_diff_h_vs_half_h']:.3e}")
    assert "float64" in n["dtype"] and n["beta_grid_size"] == 2001 and n["h_check"] == n["h"] / 2
    assert n["max_rel_diff_h_vs_half_h"] < 1e-3
    for p, au in n["dtype_audit"].items():
        assert au["dtype_P"] == au["dtype_column_T"] == au["dtype_y"] == "torch.float64" and au["n_beta"] == 2001
    for pname, P in f["cases"].items():
        for sname, S in P.items():
            if sname == "nominal_response_30mm_12rad_s":
                continue
            for dname, c in S.items():
                assert len(c["practically_identifiable"]) == 3 and c["numerics"]["dtype"] == "torch.float64"
                for flag, rel in zip(c["practically_identifiable"], c["crlb_relative_pct"]):
                    assert flag == (rel is not None and rel <= 30.0)
    print(f"[3A-T4] canonical practical identifiability: {f['canonical']['practically_identifiable']}")
    a = _load("thermal_conservation_audit.json")
    cold = [a[k] for k in ("cold_column_regime1_operational_residence", "cold_column_regime1_operational_advective")]
    for c in cold:
        print(f"[3A-T4] cold R1 operational: q {c['q_surface_W_m2']:.3g} W/m^2 over {c['duration_s']:.3f} s (advect "
              f"{c['advect_rate_per_s']}), T_max {c['T_max_K']:.2f} K, escaped {c['escaped_vapor_kg_per_m2']:.3e} kg/m^2, "
              f"energy residual {c['energy_residual_pct']:.3e} %")
        assert c["q_surface_W_m2"] >= 1e4
    assert abs(cold[0]["duration_s"] - a["operational"]["residence_time_s"]) <= 1.0 / 60.0
    rc = a["requirement_check"]
    print(f"[3A-T4] hot mass residual {rc['hot_mass_residual_kg_per_footprint_max']:.3e} kg (req "
          f"{a['requirement_mass_residual_kg']:.0e}), energy residual max {rc['energy_residual_pct_max']:.3e} % (req "
          f"{a['requirement_energy_residual_pct']} %)")
    assert a["requirement_mass_residual_kg"] == 1e-13 and a["requirement_energy_residual_pct"] == 0.05
    assert rc["hot_mass_residual_kg_per_footprint_max"] <= a["requirement_mass_residual_kg"]
    assert rc["energy_residual_pct_max"] <= a["requirement_energy_residual_pct"]
    for k in ("hot_column_gate2", "hot_column_melt_guard", "cold_column_regime1_operational_residence",
              "cold_column_regime1_operational_advective", "cold_column_regime1_operational_stationary_5s",
              "hot_column_regime2_advective"):
        assert a[k]["energy_residual_pct"] <= a["requirement_energy_residual_pct"], k
    _fresh("identifiability_fim.json", [SRC["fim"], SRC["fim_lib"], SRC["terra"], SRC["thermo"]])
    _fresh("thermal_conservation_audit.json", [SRC["audit"], SRC["thermo"], SRC["env"]])


def test_units_draw2_holm_and_tie_tolerant_sweep():
    b = _load("optionb_benchmark.json")
    assert {"regolith_rate_g_s", "water_rate_g_s", "specific_energy_J_g"} <= set(b["unit_definitions"])
    rr = b["rassor_reconciliation"]
    assert abs(rr["rassor_reference"]["specific_energy_J_g"] - 633.0 / (112.5 / 3.6)) < 1e-9
    print()
    for reg in ("1", "2"):
        for k in KEYS:
            c = b["regimes"][reg]["controllers"][k]
            eb = c["energy_breakdown"]
            pe = c["per_episode"]
            for f in ("P_drum_elec_mean_W", "P_wheel_elec_mean_W", "P_avionics_mean_W", "specific_energy_J_g",
                      "regolith_rate_g_s", "water_rate_g_s"):
                assert f in eb and eb[f] is not None
            rate = np.asarray(pe["regolith_rate_g_s"], float)
            water = np.asarray(pe["water_rate_g_s"], float)
            e = np.asarray(pe["specific_energy_J_g"], float)
            P = np.asarray(pe["P_elec_mean_W"], float)
            T_ep = b["regimes"][reg]["episode_duration_s"]
            cap = 2.0 * rd.PAYLOAD_CAP_KG * 1000.0 / T_ep
            assert np.all(rate <= cap * (1 + 1e-6)), f"R{reg} {k}: regolith rate above the 2 x 15 kg hopper cap"
            assert np.all(water <= rate + 1e-9)
            ok = rate > 0
            assert np.allclose(e[ok], P[ok] / rate[ok], rtol=1e-3), f"R{reg} {k}: specific energy != E_elec / m"
            assert abs(eb["P_drum_elec_mean_W"] + eb["P_wheel_elec_mean_W"] + eb["P_boom_elec_mean_W"]
                       + eb["P_avionics_mean_W"] - eb["P_elec_mean_W"]) < 1e-3 * max(eb["P_elec_mean_W"], 1.0)
            print(f"[3A-T5] R{reg} {k:22s} regolith {eb['regolith_rate_g_s']:8.1f} g/s, water {eb['water_rate_g_s']:7.2f} "
                  f"g/s, e_spec {eb['specific_energy_J_g']:.3f} J/g (RASSOR cycle 20.26 J/g), P_el {eb['P_elec_mean_W']:.0f} W")
    ps = _load("optionb_paired_stats.json")
    assert "Holm" in ps["multiplicity_correction"]
    assert ps["practical_significance"]["absolute_floors"]["escaped_water_mg"] == 0.01
    assert ps["practical_significance"]["relative_floors"]["throughput_g_s"] == 0.01
    n_cmp = 0
    for reg, R in ps["regimes"].items():
        for ref, comps in R.items():
            for o, mets in comps.items():
                for m, e in mets.items():
                    if m == "success_mcnemar_exact_majority":
                        assert e["p_holm"] >= e["p_value"] - 1e-15
                    elif isinstance(e, dict) and "wilcoxon_p_seed_averaged" in e:
                        assert e["p_holm"] >= e["wilcoxon_p_seed_averaged"] - 1e-15 and e["p_holm"] <= 1.0
                        assert "practically_negligible" in e and "significant_holm_and_practical" in e
                        assert "hodges_lehmann_ref_minus_other" in e or any("hodges" in kk for kk in e)
                        n_cmp += 1
    assert n_cmp > 0
    d2 = _load("optionb_benchmark_draw2.json")
    assert d2["scenario_seeds"] == {"1": 3026, "2": 3027} and d2["noise_seed"] == 7 and d2["n_scenarios"] == 50
    for reg in ("1", "2"):
        assert set(d2["regimes"][reg]["controllers"]) == set(KEYS) and not d2["regimes"][reg]["missing_controllers"]
        for m, st in d2["regimes"][reg]["ranking_stability"].items():
            assert "spearman_rho" in st
        print(f"[3A-T5] draw 2 R{reg}: success " + ", ".join(
            f"{k} {d2['regimes'][reg]['controllers'][k]['success_rate_pct']:.0f}%" for k in KEYS))
    sc = _load("optionb_scale_transfer_sensitivity.json")
    for reg in ("1", "2"):
        R = sc["regimes"][reg]
        assert R["multipliers"] == [0.3, 1.0, 3.0] and abs(R["strength_span_factor"] - 10.0) < 1e-9
        for m, pts in R["points"].items():
            for k in KEYS:
                s = pts[k]["summary"]
                for f in ("success_rate_pct", "liftoff_steps", "regolith_rate_g_s", "water_rate_g_s"):
                    assert f in s and math.isfinite(s[f])
        an = R["analysis"]
        assert an["tie_tolerance_relative"] == 0.02
        for metric in ("success_rate_pct", "regolith_rate_g_s", "water_rate_g_s", "liftoff_steps"):
            assert metric in an["rank_flips_tie_tolerant"] and metric in an["spearman_pooled_per_scenario"]
            for tag, v in an["spearman_controller_ranking"][metric].items():
                assert "bootstrap" in v and "bootstrap" in an["kendall_controller_ranking"][metric][tag]
            tt = an["rank_flips_tie_tolerant"][metric]
            assert all(f_[next(kk for kk in f_ if kk.startswith("rel_gap_x0.3") or kk.startswith("rel_gap_x1.0"))] > 0.02
                       for f_ in tt["flips"])
        print(f"[3A-T5] sweep R{reg}: tie-tolerant flips " + ", ".join(
            f"{m} {an['rank_flips_tie_tolerant'][m]['n_flips']}" for m in an["rank_flips_tie_tolerant"]))
    cb = _load("optionb_cobble_bound_check.json")
    cf = cb["closed_form"]
    assert cf["cobble_scaling"] == "tau_cobble = k tau_c + tau_g (cohesion scaling)"
    crit = cf["by_cobble_factor"]["3.0"]["critical"]
    print(f"[3A-T5] cobble bound (k = 3, cohesion scaling): tau0 < {crit['tau0_max_Nm']:.2f} N m on the {crit['axle']} "
          f"axle (cobble under drum {crit['cobble_drum']}), required pre-cobble axle load "
          f"{crit['required_pre_cobble_axle_load_N']:.1f} N; legacy k tau0 form {cf['legacy_k_tau0']['3.0']['tau0_max_Nm']:.2f} N m")
    assert len(cb["runs"]) == 2 and cb["bounds_N"][1] == round(crit["required_pre_cobble_axle_load_N"], 1)
    for name, srcs in (("optionb_paired_stats.json", PLANT), ("optionb_benchmark_draw2.json", PLANT),
                       ("optionb_scale_transfer_sensitivity.json", PLANT + [SRC["scale"]]),
                       ("optionb_cobble_bound_check.json", PLANT + [SRC["cobble"]]),
                       ("optionb_resultant_angle_sensitivity.json", [SRC["exports"], SRC["terra"], SRC["rover"]]),
                       ("rover_terramechanics_params.json", [SRC["exports"], SRC["rover"]])):
        _fresh(name, srcs)
    sens = _load("optionb_resultant_angle_sensitivity.json")
    assert sens["benchmark_rotation_sense"] == FEE_ROTATION_SENSE and sens["deltas_deg"] == [15.0, 20.0, 25.0]
    tp = _load("rover_terramechanics_params.json")
    for kk in ("k_c_N_m_np1", "k_phi_N_m_np2", "n"):
        assert kk in tp["bekker"]
    for kk in ("c_wheel_Pa", "phi_wheel_deg", "K_shear_m"):
        assert kk in tp["wheel_soil_shear"]
    assert tp["wheel"]["radius_m"] == rd.WHEEL_RADIUS and tp["wheel"]["width_m"] == rd.WHEEL_WIDTH
    assert "z^2" in tp["compaction_resistance"]["formula"]
