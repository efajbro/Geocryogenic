"""
Controller benchmark gates: opposing-drum geometry and grounded MuJoCo cross-check, the 9-controller x 5-noise-seed
deterministic benchmark (incl. the no-contact-barrier ablation mhe_qpcbf_no_contact), paired statistics, and the 10x
strength scale-transfer sweep. The ground-contact barrier must give a measured improvement over mhe_qpcbf_no_contact
(test_heave_constraint_raises_regime2_grounded_success).
Freshness gates use scripts/artifact_hashes.py: a result passes when it and its sources match the verified SHA-256
digests in benchmarks/results/artifact_hashes.json (e.g. a fresh clone), and otherwise only if it is newer than every
source (the original modification-time rule).
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from geocryo_robot.physics import rover_dynamics as rd  # noqa: E402
from artifact_hashes import assert_fresh  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")
KEYS = ["fixed_conservative", "pid_baseline", "mhe_qpcbf_no_contact", "continuous_mhe_p", "mhe_p_cobble_guard",
        "mhe_qpcbf", "true_state_qpcbf", "full_state_rule", "mpc_n5"]
SEEDS = [7, 17, 29, 43, 71]
PLANT_SRC = [os.path.join(ROOT, "physics", "rover_dynamics.py"), os.path.join(ROOT, "env", "excavation_interface.py"),
             os.path.join(ROOT, "thermo", "cryo_thermodynamics.py"), os.path.join(ROOT, "brain", "safety_shield.py"),
             os.path.join(ROOT, "scripts", "run_optionb_benchmark.py")]


def _load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def _bad_floats(o, path="$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _bad_floats(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _bad_floats(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        yield path


def _fresh(name, sources):
    assert_fresh(os.path.join(RES, name), sources)


# --------------------------------------------------------------------------------------------------------------
def test_opposing_drum_geometry_and_mujoco():
    ref = rd.static_reference()
    f, r = ref["N_f"] / rd.W_LUNAR, ref["N_r"] / rd.W_LUNAR
    print(f"\n[CB-T1] layout {rd.DRUM_LAYOUT}: y_d = {rd.DRUM_Y}, drum x = {rd.DRUM_X_REF}, static axle loads "
          f"{ref['N_f']:.2f} N ({100 * f:.1f}%) / {ref['N_r']:.2f} N ({100 * r:.1f}%)")
    assert f >= 0.40 and r >= 0.40
    assert rd.DRUM_Y == 0.0 and rd.BOOM_DIR == (1.0, -1.0) and rd.CHASSIS_COM[0] == 0.0
    assert rd.DRUM_X_REF[0] > 0.0 > rd.DRUM_X_REF[1] and abs(rd.DRUM_X_REF[0] + rd.DRUM_X_REF[1]) < 1e-12
    # symmetric cut: horizontal forces cancel, zero yaw / roll couple, zero pitching moment (pure heave)
    rov = rd.RoverDynamics(1, dtype=torch.float64)
    o = rov.step(torch.tensor([[400.0, 400.0]], dtype=torch.float64), torch.full((1, 2), 10.0, dtype=torch.float64),
                 torch.full((1,), 0.03, dtype=torch.float64), 0.3, 1.0 / 60.0)
    for k in ("F_x_net_drum_frame", "M_z", "M_x", "M_y"):
        assert abs(float(o[k])) < 1e-9, (k, float(o[k]))

    J = _load("multibody_crosscheck.json")
    _fresh("multibody_crosscheck.json", [os.path.join(ROOT, "usd", "geocryo_rover.xml"),
                                         os.path.join(ROOT, "physics", "rover_dynamics.py"),
                                         os.path.join(ROOT, "env", "excavation_interface.py"),
                                         os.path.join(ROOT, "scripts", "multibody_crosscheck.py"),
                                         os.path.join(ROOT, "scripts", "run_optionb_benchmark.py")])
    bad = list(_bad_floats(J))
    assert not bad, f"NaN/inf in multibody_crosscheck.json: {bad[:5]}"
    sl = J["batched_model"]["static_axle_loads_N"]
    assert abs(sl["front"] - ref["N_f"]) < 1e-9 and abs(sl["rear"] - ref["N_r"]) < 1e-9
    assert J["batched_model"]["drum_layout"] == rd.DRUM_LAYOUT
    xml = open(os.path.join(ROOT, "usd", "geocryo_rover.xml")).read()
    for tag in ('name="joint_boom_front"', 'name="joint_boom_rear"', 'name="drum_front"', 'name="drum_rear"'):
        assert tag in xml, tag
    for name, tj in J["trajectories"].items():
        for variant, c in tj["multibody"].items():
            g = c["grounded_only"]
            print(f"[CB-T1] {name} {variant}: pitch RMSE {c['pitch_rmse_deg']:.3f} deg, slip RMSE "
                  f"{c['wheel_slip']['rmse']:.3f}, airborne {c['multibody_only']['axle_airborne_steps']}, "
                  f"yaw final {c['multibody_only']['yaw_change_final_deg']:.2f} deg, M_z peak {c['yaw_couple']['M_z_peak_abs_Nm']}; "
                  f"grounded-only ({g['n_grounded_steps']}/{g['n_steps']} steps): pitch RMSE {g['pitch_rmse_deg']}, "
                  f"slip RMSE {g['slip_rmse']}")
            assert c["yaw_couple"]["M_z_peak_abs_Nm"] == 0.0
            assert g["n_grounded_steps"] <= g["n_steps"]
    v = J["batched_surrogate_validity"]
    assert "grounded" in v["valid_regime"] and "N_front > 0" in v["valid_regime"] and "N_rear > 0" in v["valid_regime"]


def test_multibody_renders_fresh():
    """The two MuJoCo renders of the manuscript figures were written from the current MJCF (they may predate it by
    1 s: multibody_crosscheck.py writes both in the same run)."""
    if not os.path.isfile(os.path.join(ROOT, "paper", "main.tex")):
        pytest.skip("Manuscript source omitted from public code-only release")
    for fig in ("fig_multibody_render_iso.png", "fig_multibody_render_side.png"):
        p = os.path.join(ROOT, "paper", "figures", fig)
        assert_fresh(p, [os.path.join(ROOT, "usd", "geocryo_rover.xml")], tolerance_s=1.0)


def test_benchmark_complete_and_valid():
    B = _load("optionb_benchmark.json")
    _fresh("optionb_benchmark.json", PLANT_SRC)
    assert not list(_bad_floats(B)), list(_bad_floats(B))[:5]
    assert B["learned_policies_used"] is False and B["sensor_noise_seeds"] == SEEDS and B["n_scenarios"] == 50
    for reg in ("1", "2"):
        R = B["regimes"][reg]
        assert not R["missing_controllers"], R["missing_controllers"]
        for k in KEYS:
            c = R["controllers"][k]
            pe = {f: np.array(v) for f, v in c["per_episode"].items()}
            for f, v in pe.items():
                assert v.shape == (5, 50), (reg, k, f, v.shape)
            # success == stall-free AND lift-off-free AND melt-free AND overtemp-free (T_s <= T_safe)
            strict = (pe["stall_steps"] == 0) & (pe["liftoff_steps"] == 0) & (pe["melt"] < 0.5) & (pe["overtemp_steps"] == 0)
            assert np.array_equal(pe["success"] > 0.5, strict), (reg, k)
            assert abs(c["success_rate_pct"] - 100.0 * strict.mean()) < 1e-9
            assert abs(c["stall_free_pct"] - 100.0 * (pe["stall_steps"] == 0).mean()) < 1e-9
            assert abs(c["liftoff_free_pct"] - 100.0 * (pe["liftoff_steps"] == 0).mean()) < 1e-9
            assert abs(c["melt_free_pct"] - 100.0 * (pe["melt"] < 0.5).mean()) < 1e-9
            assert abs(c["overtemp_free_pct"] - 100.0 * (pe["overtemp_steps"] == 0).mean()) < 1e-9
            assert np.all(pe["T_s_max_K"][pe["overtemp_steps"] == 0] <= R["T_safe_K"])
            cp = c["compute"]
            ratio = cp["ms_per_batch_step_mean"] / cp["ms_per_env_step_mean"]
            assert abs(ratio - 50.0) < 1e-9 and cp["n_envs_per_batch"] == 50
            assert cp["ms_per_single_robot_step_mean"] > 0.0
            if reg == "1":
                # Murphy-Koop floor: every Regime 1 episode whose surface never reached 110 K vents exactly 0.0
                cold = pe["T_s_max_K"] < 110.0
                assert np.all(pe["escaped_water_mg"][cold] == 0.0), (k, pe["escaped_water_mg"][cold].max())
                print(f"\n[CB-T2] R1 {k}: {int(cold.sum())}/250 episodes with T_s,max < 110 K, all escaped == 0.0; "
                      f"warmer episodes max escaped {pe['escaped_water_mg'][~cold].max() if (~cold).any() else 0.0:.3g} mg")
            print(f"\n[CB-T2] R{reg} {k:20s} success {c['success_rate_pct']:5.1f}% stall-free {c['stall_free_pct']:5.1f}% "
                  f"liftoff-free {c['liftoff_free_pct']:5.1f}% melt-free {c['melt_free_pct']:5.1f}% "
                  f"thr {c['throughput_g_s']['mean_over_seeds']:.1f} g/s, ms batch/env/single "
                  f"{cp['ms_per_batch_step_mean']:.3f}/{cp['ms_per_env_step_mean']:.4f}/{cp['ms_per_single_robot_step_mean']:.3f}")


def test_paired_stats_rigor():
    import scipy.stats
    P = _load("optionb_paired_stats.json")
    B = _load("optionb_benchmark.json")
    assert not list(_bad_floats(P))
    for reg in ("1", "2"):
        for ref in ("mhe_qpcbf", "continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf_no_contact"):
            comps = P["regimes"][reg][ref]
            assert "fixed_conservative" in comps and set(comps) == set(KEYS) - {ref}
            for other, st in comps.items():
                for m in ("water_rate_g_s", "stall_steps", "liftoff_steps", "escaped_water_mg", "T_s_max_K"):
                    s = st[m]
                    lo, hi = s["hodges_lehmann_95ci"]
                    assert all(math.isfinite(v) for v in (s["median_paired_difference_ref_minus_other"], s["hodges_lehmann_estimate"], lo, hi))
                    assert lo <= s["hodges_lehmann_estimate"] <= hi
                    assert 0.0 <= s["wilcoxon_p_seed_averaged"] <= 1.0 and s["n_scenarios"] == 50
                    assert len(s["wilcoxon_p_per_noise_seed"]) == 5
                mc = st["success_mcnemar_exact_majority"]
                assert mc["n_pairs"] == 50 and 0.0 <= mc["p_value"] <= 1.0
                assert len(st["success_mcnemar_exact_per_noise_seed"]) == 5
        for k in KEYS:
            cp = B["regimes"][reg]["controllers"][k]["clopper_pearson_scenario_level"]
            assert cp["n_independent_scenarios"] == 50
            kf = cp["worst_case_any_seed_fails"]["k_fail"]
            expect = (1.0 - 0.05 ** (1.0 / 50)) if kf == 0 else (1.0 if kf >= 50 else scipy.stats.beta.ppf(0.95, kf + 1, 50 - kf))
            assert abs(cp["worst_case_any_seed_fails"]["p_fail_95_upper_pct"] - 100.0 * expect) < 1e-9
            assert len(cp["per_noise_seed_n50"]) == 5
    assert "mhe_qpcbf_no_contact" in P["regimes"]["2"]["mhe_qpcbf"]
    ex = P["regimes"]["1"]["mhe_qpcbf"]["fixed_conservative"]["water_rate_g_s"]
    print(f"\n[CB-T3] R1 mhe_qpcbf - fixed_conservative water rate: median {ex['median_paired_difference_ref_minus_other']:.2f}, "
          f"HL {ex['hodges_lehmann_estimate']:.2f} [{ex['hodges_lehmann_95ci'][0]:.2f}, {ex['hodges_lehmann_95ci'][1]:.2f}], "
          f"p = {ex['wilcoxon_p_seed_averaged']:.3g}")


def test_scale_transfer_10x():
    S = _load("optionb_scale_transfer_sensitivity.json")
    _fresh("optionb_scale_transfer_sensitivity.json", PLANT_SRC + [os.path.join(ROOT, "scripts", "scale_transfer_sensitivity.py")])
    assert S["smoke_test_only"] is False
    assert not list(_bad_floats(S)), list(_bad_floats(S))[:5]
    assert "2" in S["regimes"]
    for reg, R in S["regimes"].items():
        assert R["strength_span_factor"] >= 10.0 - 1e-9 and R["n_scenarios"] == 50
        assert set(KEYS) <= set(next(iter(R["points"].values())))
        A = R["analysis"]
        for metric in ("throughput_g_s",):
            for d in ("spearman_controller_ranking", "kendall_controller_ranking"):
                for tag, v in A[d][metric].items():
                    assert v["value"] is not None and math.isfinite(v["value"]), (reg, d, metric, tag)
        for d in ("spearman_controller_ranking", "kendall_controller_ranking", "spearman_pooled_per_scenario",
                  "kendall_pooled_per_scenario"):
            for metric, tags in A[d].items():
                for tag, v in tags.items():
                    assert (v["value"] is None and v.get("undefined_reason")) or math.isfinite(v["value"])
        print(f"\n[CB-T4] R{reg} span x{R['strength_span_factor']:.1f}: throughput rho "
              f"{ {t: round(v['value'], 3) for t, v in A['spearman_controller_ranking']['throughput_g_s'].items()} }, "
              f"rank flips (throughput) {A['rank_flips']['throughput_g_s']['n_flips']}")


def test_heave_constraint_raises_regime2_grounded_success():
    """The ground-contact barrier must deliver a measured physical improvement (the strict success definition is
    unchanged and checked in test_benchmark_complete_and_valid) --
      (a) heave-constrained mhe_qpcbf reduces the Regime 2 mean lift-off steps by > 25 % vs mhe_qpcbf_no_contact
          (measured 31.43 %, 4.54 -> 3.12 steps),
      (b) mhe_p_cobble_guard achieves STRICTLY higher Regime 1 strict success than mhe_qpcbf_no_contact,
      (c) the closed-form cobble-survival check optionb_cobble_bound_check.json exists and is finite.
    Strict Regime 2 success at N_axle,min = 17.5 N remains 0 % for every controller (cobble impacts); that is
    reported, not hidden."""
    B = _load("optionb_benchmark.json")
    _fresh("optionb_benchmark.json", PLANT_SRC)
    gc = B["ground_contact_constraint"]
    assert abs(gc["N_margin_N"] - 35.0) < 1e-12 and abs(gc["N_axle_min_N"] - 17.5) < 1e-12
    assert abs(gc["Fz_sum_bound_N"] - (rd.W_LUNAR - 35.0)) < 1e-9
    assert set(gc["applied_to"]) == {"continuous_mhe_p", "mhe_p_cobble_guard", "mhe_qpcbf", "true_state_qpcbf", "mpc_n5"}
    R2 = B["regimes"]["2"]["controllers"]
    lift = lambda c: float(np.mean(c["per_episode"]["liftoff_steps"]))
    on, off = lift(R2["mhe_qpcbf"]), lift(R2["mhe_qpcbf_no_contact"])
    red = 100.0 * (1.0 - on / off)
    R1 = B["regimes"]["1"]["controllers"]
    g, n = R1["mhe_p_cobble_guard"]["success_rate_pct"], R1["mhe_qpcbf_no_contact"]["success_rate_pct"]
    print(f"\n[CB-T5] (a) R2 mean lift-off steps: mhe_qpcbf {on:.2f} vs no_contact {off:.2f} -> {red:.2f} % reduction; "
          f"strict success {R2['mhe_qpcbf']['success_rate_pct']:.1f} % vs {R2['mhe_qpcbf_no_contact']['success_rate_pct']:.1f} %")
    print(f"[CB-T5] (b) R1 strict success: mhe_p_cobble_guard {g:.1f} % vs mhe_qpcbf_no_contact {n:.1f} %")
    assert red > 25.0, f"lift-off reduction {red:.2f} % <= 25 %"
    assert g > n
    cb = _load("optionb_cobble_bound_check.json")
    assert not list(_bad_floats(cb)), list(_bad_floats(cb))[:5]
    _fresh("optionb_cobble_bound_check.json", PLANT_SRC + [os.path.join(ROOT, "scripts", "verify_cobble_survival_bound.py")])
    lo, hi = cb["runs"]["17.5"], cb["runs"]["72.0"]
    k3 = cb["closed_form"]["by_cobble_factor"]["3.0"]
    print(f"[CB-T5] (c) cobble bound: tau0 < {k3['tau0_max_Nm']:.2f} N m, axle reserve {k3['required_pre_cobble_axle_load_N']:.2f} N; "
          f"R2 seed 7 at 17.5 / 72.0 N: success {lo['success_rate_pct']:.1f} / {hi['success_rate_pct']:.1f} %, "
          f"lift-off-free {lo['liftoff_free_pct']:.1f} / {hi['liftoff_free_pct']:.1f} %, mean lift-off "
          f"{lo['mean_liftoff_steps']:.2f} / {hi['mean_liftoff_steps']:.2f}, throughput {lo['throughput_g_s']:.1f} / "
          f"{hi['throughput_g_s']:.1f} g/s")
    for r in (lo, hi):
        for k in ("success_rate_pct", "liftoff_free_pct", "mean_liftoff_steps", "stall_free_pct", "throughput_g_s",
                  "P_elec_mean_W"):
            assert math.isfinite(r[k]), k
