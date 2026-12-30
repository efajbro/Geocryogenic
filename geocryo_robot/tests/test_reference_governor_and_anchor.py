"""
Gates for controller 4-RG (mhe_qpcbf_rg, scalar reference governor around controller 4), its MuJoCo replay and the
bounded-envelope experimental anchor.

  1  strict causality of 4-RG: the governor's inputs are exactly ALLOWED_SIGNALS (signature + the call site in
     evaluate_rg), its module names no privileged quantity, every privileged entry of the sensed dict can be NaN-poisoned
     without changing one command or plant state, and d_ref(t) does not depend on the future (truncation invariance)
  2  with the governor off, evaluate_rg reproduces controller 4 (run_optionb_benchmark.evaluate) bit for bit
  3  development tuning: seed 9001 is disjoint from every evaluation seed and SELECTED is the pre-declared rule's argmax
  4  optionb_reference_governor.json: schema, non-NaN, zero solver failures, Holm families, comparator headlines equal
     to the canonical benchmark JSONs, merge reproducible from the stored chunks, d_ref adapts online
  5  trace forensics (0 FAIL) and conservation (< 1e-7) on 4-RG, recorded and re-run live
  6  determinism: the R1 primary seed-7 chunk and its MuJoCo replay of R1 #26 are reproduced exactly
  7  multibody_crosscheck_rg.json: schema, non-NaN, summaries recomputed from the rows, traced batch == chunk
  8  experimental_envelope_anchor.json: literature values verbatim, schema, non-NaN, rebuilt identically
"""
import ast
import inspect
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

from artifact_hashes import assert_fresh, _PLANT  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")
RG_JSON = os.path.join(RES, "optionb_reference_governor.json")
MB_JSON = os.path.join(RES, "multibody_crosscheck_rg.json")
AN_JSON = os.path.join(RES, "experimental_envelope_anchor.json")
_abs = lambda rel: os.path.join(ROOT, *rel.split("/"))
RG_SOURCES = [_abs(p) for p in _PLANT + ["brain/reference_governor.py", "scripts/run_optionb_reference_governor.py"]]


@pytest.fixture(scope="module")
def rg():
    torch.set_num_threads(1)
    import run_optionb_reference_governor as m
    return m


@pytest.fixture(scope="module")
def ob(rg):
    return rg.ob


@pytest.fixture(scope="module")
def strength(ob):
    return ob.strength()


def _load(p):
    with open(p) as f:
        return json.load(f)


def _bad_numbers(o, path="$"):
    """Paths of NaN / inf floats (None is allowed only where the producer writes it explicitly)."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _bad_numbers(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _bad_numbers(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        yield path


def _roundtrip(o):
    return json.loads(json.dumps(o))


# --------------------------------------------------------------------------------------------------------------------
#  1  causality
# --------------------------------------------------------------------------------------------------------------------

def test_rg_causality_static(rg):
    from geocryo_robot.brain import reference_governor as gm, reference_governor_rg2 as gm2
    forbidden = {"c_dyn", "c_dyn1", "c_dyn2", "c_dry", "x_vec", "T_surf", "T_hot", "ice_surf", "cobble_hit", "cobble_hit2",
                 "cobble_x", "drum_x", "N_true", "escaped_g", "scenario", "scen", "phi", "w_i", "rho"}
    for mod, cls in ((gm, gm.ScalarReferenceGovernor), (gm2, gm2.StartShallowGovernor)):
        params = [p for p in inspect.signature(cls.update).parameters if p != "self"]
        assert sorted(params) == sorted(mod.ALLOWED_SIGNALS)
        # the governor modules name no privileged quantity in code (docstrings / comments stripped by the AST)
        tree = ast.parse(open(inspect.getsourcefile(mod)).read())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
                {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not (names & forbidden), names & forbidden
    # the two call sites in evaluate_rg (4-RG2, 4-RG) pass exactly the allowed signals of their governor,
    # built from controller-side names only
    src = inspect.getsource(rg.evaluate_rg)
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "update" and isinstance(n.func.value, ast.Name) and n.func.value.id == "gov"]
    assert len(calls) == 2 and not any(c.args for c in calls)
    base = {"tau_m", "plant", "depth", "c_hat", "meas", "omega", "omega_cmd_prev", "T_hat", "h_c", "clamp_prev", "d_target"}
    by_signals = {tuple(sorted(k.arg for k in c.keywords)): c for c in calls}
    for mod, extra in ((gm, set()), (gm2, {"sigma_tau", "pitch_rate"})):
        call = by_signals[tuple(sorted(mod.ALLOWED_SIGNALS))]
        used = set()
        for v in (k.value for k in call.keywords):
            used |= {n.id for n in ast.walk(v) if isinstance(n, ast.Name)}
            used |= {n.value for n in ast.walk(v) if isinstance(n, ast.Constant)}
        assert used <= base | extra, used
        print(f"\n[RG-1] governor inputs {mod.ALLOWED_SIGNALS}; call-site names {sorted(map(str, used))}")


def test_rg_nominal_initialisation_and_update_law(rg):
    """d_ref(0) = d_target exactly (no cap, no lookup); backoff / hysteretic recovery follow the documented law."""
    from geocryo_robot.brain.reference_governor import ScalarReferenceGovernor, ReferenceGovernorParams
    p = rg.selected_params(2)
    dt, B = 0.05, 3
    d_t = torch.tensor([0.035, 0.045, 0.055])
    z, one = torch.zeros(B), torch.ones(B)
    calm_in = dict(tau_m=z, tau_pred=z, omega_meas=torch.full((B, 2), 14.0), omega_cmd_prev=torch.full((B,), 14.0),
                   T_hat=torch.full((B,), 150.0), h_c=torch.full((B,), 100.0),
                   clamp_prev=torch.zeros(B, dtype=torch.bool), d_target=d_t)
    g = ScalarReferenceGovernor(B, dt, ReferenceGovernorParams(**p))
    d0, tel = g.update(**calm_in)
    assert torch.equal(d0, d_t) and torch.all(tel["mode"] == 0)
    # a clamp (QP-CBF intervened) backs off at r_down; a stall-level torque does too, down to the d_min floor
    hot = dict(calm_in, tau_m=torch.tensor([0.0, 140.0, 0.0]), clamp_prev=torch.tensor([True, False, False]))
    d1, tel = g.update(**hot)
    assert torch.allclose(d1[:2], d_t[:2] - p["r_down"] * dt) and d1[2] == d_t[2]
    assert tel["mode"].tolist() == [1, 1, 0] and int(tel["binding"][1]) == 0
    for _ in range(20):
        d1, _ = g.update(**hot)
    assert torch.allclose(d1[:2], torch.full((2,), p["d_min"]))
    # recovery only after t_dwell of calm, then at r_up, capped at d_target
    calm, n_dwell = torch.zeros(1), 0                       # the dwell timer accumulates dt in float32
    while not bool(calm >= p["t_dwell"] - 1e-9):
        calm, n_dwell = calm + dt, n_dwell + 1
    assert abs(n_dwell * dt - p["t_dwell"]) <= dt
    for k in range(n_dwell - 1):
        d2, tel = g.update(**calm_in)
        assert torch.allclose(d2[:2], torch.full((2,), p["d_min"])), k
    d3, tel = g.update(**calm_in)
    assert torch.allclose(d3[:2], torch.full((2,), p["d_min"] + p["r_up"] * dt)) and tel["mode"][0] == 2


@pytest.mark.parametrize("reg,idx,n", [(1, [10, 26, 30, 6], 120), (2, [5, 32, 40, 12], 100)])
def test_rg_causality_dynamic(rg, strength, reg, idx, n):
    sm, ref = strength
    sc = [rg.ob.scenarios(reg)[i] for i in idx]
    p = rg.selected_params(reg)
    a = rg.evaluate_rg(sc, reg, 7, sm, ref, p, n_steps=n, keep_dref=True)
    b = rg.evaluate_rg(sc, reg, 7, sm, ref, p, n_steps=n, keep_dref=True, poison_privileged=True)
    ctrl = ("d_ref_series_mm", "regolith_rate_g_s", "water_rate_g_s", "stall_steps", "liftoff_steps", "T_s_max_K",
            "distance_m", "min_axle_load_N", "interventions", "qp_or_mpc_infeasible_steps", "gov_backoff_frac", "gov_m_min",
            "energy_J", "Q_cut_J")
    diff = [k for k in ctrl if not np.array_equal(a[k], b[k])]
    assert not diff, f"privileged inputs reach the controller through {diff}"
    assert np.ptp(a["d_ref_series_mm"]) > 0.0                          # the governor acted in this test
    # no lookahead: the first half of d_ref(t) is identical when the episode is cut at half length
    h = rg.evaluate_rg(sc, reg, 7, sm, ref, p, n_steps=n // 2, keep_dref=True)
    assert np.array_equal(h["d_ref_series_mm"], a["d_ref_series_mm"][:, : n // 2])
    print(f"\n[RG-1] R{reg} poisoned privileged inputs: {len(ctrl)} controller/plant outputs identical; truncation "
          f"invariant; d_ref range {a['d_ref_series_mm'].min():.2f}-{a['d_ref_series_mm'].max():.2f} mm")


# --------------------------------------------------------------------------------------------------------------------
#  2  governor off == controller 4
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reg,idx,n", [(1, [26, 10, 3], 100), (2, [32, 7, 44], 80)])
def test_rg_off_reproduces_controller4(rg, ob, strength, reg, idx, n):
    sm, ref = strength
    sc = [ob.scenarios(reg)[i] for i in idx]
    a = ob.evaluate(sc, "mhe_qpcbf", reg, 7, sm, ref, trace_env=0, n_steps=n)
    b = rg.evaluate_rg(sc, reg, 7, sm, ref, None, trace_env=0, n_steps=n)
    arrays = [k for k, v in a.items() if isinstance(v, np.ndarray) and k != "compute_batch_ms"]
    assert len(arrays) >= 60
    assert [k for k in arrays if not np.array_equal(a[k], b[k], equal_nan=True)] == []
    ta, tb = a["trace"], b["trace"]
    assert set(ta) == set(tb)
    assert [k for k in ta if k != "controller" and ta[k] != tb[k]] == []


# --------------------------------------------------------------------------------------------------------------------
#  3  development tuning
# --------------------------------------------------------------------------------------------------------------------

def test_rg_dev_selection(rg, ob):
    eval_seeds = set(ob.NOISE_SEEDS) | set(ob.SCENARIO_SEEDS.values()) | set(ob.SCENARIO_SEEDS_DRAW2.values())
    assert rg.DEV_SEED not in eval_seeds
    rows, err = rg.dev_table()
    assert rows is not None, err
    assert len(rows) == len(rg.DEV_GRID) == 8
    for m_low, m_high in rg.DEV_GRID:
        for reg in (1, 2):
            c = _load(rg.dev_path(reg, m_low, m_high))
            assert c["dev_seed"] == rg.DEV_SEED and len(c["per_episode"]["success"]) == 50
            assert c["governor_params"] == rg.governor_params(reg, m_low, m_high)
    sel = rg.select_from_table(rows)
    assert (sel["m_low"], sel["m_high"]) == (rg.SELECTED["m_low"], rg.SELECTED["m_high"])
    J = _load(RG_JSON)
    assert J["development_tuning"]["table"] == _roundtrip(rows)
    assert J["development_tuning"]["selected"]["m_low"] == rg.SELECTED["m_low"]
    p = rg.selected_params(1)
    assert set(p) - {"T_safe"} == {"d_min", "m_low", "m_high", "r_down", "r_up", "t_dwell"}     # 6 parameters
    assert p["r_down"] == -ob.D_DOT_MIN and 0.006 <= p["d_min"] <= 0.010 and 1.0 <= p["t_dwell"] <= 2.0
    assert rg.selected_params(1)["T_safe"] == ob.REGIMES[1]["T_safe"] and rg.selected_params(2)["T_safe"] == 210.0
    print(f"\n[P5A-3] dev seed {rg.DEV_SEED}; selected {rg.SELECTED} (score {sel['score']})")


# --------------------------------------------------------------------------------------------------------------------
#  4  optionb_reference_governor.json
# --------------------------------------------------------------------------------------------------------------------

def test_rg_json_schema_and_audit(rg, ob):
    assert_fresh(RG_JSON, RG_SOURCES)
    J = _load(RG_JSON)
    assert list(_bad_numbers(J)) == []
    assert J["controller"]["key"] == rg.KEY and J["controller"]["framework"]["doi"] == "10.1016/j.automatica.2016.08.013"
    canon = {1: _load(os.path.join(RES, "optionb_benchmark.json")), 2: _load(os.path.join(RES, "optionb_benchmark_draw2.json"))}
    shallow = _load(os.path.join(RES, "optionb_shallow_ref.json"))
    for draw, blk, n_ep in ((1, J["regimes"], 250), (2, J["draw2"]["regimes"], 50)):
        for reg in ("1", "2"):
            R = blk[reg]
            H = R[rg.KEY]
            assert H["n_episodes"] == n_ep
            for k in ("success_rate_pct", "liftoff_free_pct", "overtemp_free_T_safe_pct", "T_s_max_below_210K_pct",
                      "T_s_max_below_220K_pct", "throughput_g_s_mean", "throughput_g_s_median_over_scenarios"):
                assert isinstance(H[k], float)
            aud = H["a12_audit"]
            assert aud["solver_failure_steps"] == 0
            assert set(aud) >= {"episodes_observer_rmse_gt_10p5N", "max_episode_observer_rmse_N", "fallback_pct",
                                "true_17p5N_violation_episodes"}
            for g in ("easy", "hard"):
                d = H["depth_adaptation"][g]
                assert d["d_ref_p10_mm"] <= d["d_ref_median_mm"] <= d["d_ref_p90_mm"]
                assert 8.0 - 1e-6 <= d["d_ref_p10_mm"] and d["d_ref_p90_mm"] <= 55.0 + 1e-6
            # online adaptation: d_ref moves in (almost) every episode
            assert H["depth_adaptation"]["episodes_with_constant_d_ref"] < 0.05 * n_ep
            assert R["holm_family_size"] == 27
            for o in rg.COMPARATORS:
                c = R["paired_vs_comparators"][o]
                for m in ob.PAIRED_METRICS:
                    assert 0.0 <= c[m]["p_holm"] <= 1.0 and c[m]["holm_family_size"] == 27
                mc = c.get("success_mcnemar_exact_majority", c.get("success_mcnemar_exact"))
                assert 0.0 <= mc["p_holm"] <= 1.0
            # comparator headlines equal the canonical benchmark JSONs
            cc = canon[draw]["regimes"][reg]["controllers"]
            for o in ("fixed_conservative", "mhe_qpcbf"):
                assert R["comparator_headlines"][o]["success_rate_pct"] == pytest.approx(cc[o]["success_rate_pct"], abs=1e-9)
            sref = (shallow["regimes"] if draw == 1 else shallow["draw2"]["regimes"])[reg]["shallow"]["mhe_qpcbf"]
            assert R["comparator_headlines"]["mhe_qpcbf_shallow"]["success_rate_pct"] == pytest.approx(sref["success_rate_pct"], abs=1e-9)
            # merge reproducible from the stored chunks
            part, dref, params = rg.load_rg_part(int(reg), draw)
            assert _roundtrip(rg.headline(part)) == {k: v for k, v in H.items() if k in rg.headline(part)}
            assert params == rg.selected_params(int(reg))
    print(f"\n[P5A-4] 4-RG success: primary R1 {J['regimes']['1'][rg.KEY]['success_rate_pct']:.1f} R2 "
          f"{J['regimes']['2'][rg.KEY]['success_rate_pct']:.1f}; draw 2 R1 {J['draw2']['regimes']['1'][rg.KEY]['success_rate_pct']:.1f} "
          f"R2 {J['draw2']['regimes']['2'][rg.KEY]['success_rate_pct']:.1f} %")


# --------------------------------------------------------------------------------------------------------------------
#  5  forensics + conservation
# --------------------------------------------------------------------------------------------------------------------

def test_rg_forensics_and_conservation_recorded():
    J = _load(RG_JSON)
    F, C = J["trace_forensics"], J["conservation"]
    assert F["n_fail"] == 0 and F["all_pass"] is True and F["n_gated"] >= 20 and F["solver_failure_steps"] == 0
    assert {r["batch"] for r in F["rows"]} == {"single_scenario", "full_batch"}
    s = C["summary"]
    assert s["terrain_mass_relative_residual_max"] < 1e-7
    assert s["column_mass_residual_kg_m2_max"] < 1e-7 and s["column_energy_residual_pct_max"] < 1e-7


def test_rg_forensics_and_conservation_live(rg, strength, monkeypatch):
    import trace_forensics as tf
    import geocryo_robot.env.excavation_interface as xi
    sm, ref = strength
    rows = []
    for reg in (1,):            # Regime 2 (600 steps) is covered by the recorded check above (10-minute suite budget)
        i = tf.SCENARIO[reg]
        r = rg.evaluate_rg([rg.ob.scenarios(reg)[i]], reg, tf.SEED, sm, ref, rg.selected_params(reg), trace_env=0,
                           return_plant=True)
        rows.append(tf.analyse(r["trace"], reg, rg.KEY, "governor"))
        p = r["plant"]
        dh = p.h0_terrain_sum - p.terrain.h_terrain.double().sum().item()
        m_terrain = dh * p.terrain.res * p.terrain.res * float(p.rho[0])
        m_cred = float(p.payload.double().sum() + p.spilled_g.double().sum() / 1000.0)
        _, e_pct = p.col.compute_energy_residual()
        assert abs(m_terrain - m_cred) / m_cred < 1e-7
        assert float(p.col.compute_mass_balance_residual().abs().max()) < 1e-7
        assert float(torch.as_tensor(e_pct).abs().max()) < 1e-7
        assert float((p.Q_cut_J - xi.ETA_CUT * p.E_mech).abs().max()) < 1e-6 * max(float(p.Q_cut_J.max()), 1.0)
        assert int(r["solver_failure_steps"].sum()) == 0
    monkeypatch.setattr(tf, "A1_KEYS", tuple(tf.A1_KEYS) + (rg.KEY,))
    checks = tf.scorecard(rows)
    fails = [c for c in checks if c["pass"] is False]
    assert not fails, fails
    assert sum(c["pass"] is True for c in checks) >= 4


# --------------------------------------------------------------------------------------------------------------------
#  6  determinism (chunk + MuJoCo replay)
# --------------------------------------------------------------------------------------------------------------------

def test_rg_determinism_chunk_and_mujoco(rg, ob, strength):
    sm, ref = strength
    chunk = _load(rg.chunk_path(1, 7, 1))
    sc = ob.scenarios(1)
    r = rg.evaluate_rg(sc, 1, 7, sm, ref, rg.selected_params(1), trace_env=[26], keep_dref=True)
    bad = [k for k, v in chunk["per_episode"].items()
           if not np.array_equal(np.asarray(v, float), np.asarray(r[k], float), equal_nan=True)]
    assert bad == []
    assert np.array_equal(np.round(r["d_ref_series_mm"], 3), np.asarray(chunk["d_ref_series_mm"]))
    tr = r["traces"][26]
    assert [k for k in chunk["trace"] if _roundtrip(tr[k]) != chunk["trace"][k]] == []
    os.environ.setdefault("MUJOCO_GL", "egl")
    import multibody_crosscheck as mbc
    row = mbc._replay_row(tr, 1, 26, rg.KEY)
    rec = next(x for x in _load(MB_JSON)["rows"] if x["regime"] == 1 and x["scenario"] == 26)
    for k in ("pitch_rmse_deg", "pitch_pearson_r", "axle_load_rmse_N", "airborne_steps_multibody", "liftoff_steps_batched",
              "distance_m_multibody"):
        assert row[k] == pytest.approx(rec[k], rel=1e-9, abs=1e-12), k


# --------------------------------------------------------------------------------------------------------------------
#  7  multibody_crosscheck_rg.json
# --------------------------------------------------------------------------------------------------------------------

def test_multibody_rg_json():
    assert_fresh(MB_JSON, RG_SOURCES + [_abs("scripts/multibody_crosscheck.py"), _abs("scripts/multibody_crosscheck_rg.py"),
                                        _abs("usd/geocryo_rover.xml")])
    J = _load(MB_JSON)
    assert list(_bad_numbers(J)) == [] and J["n_nan_rows"] == 0
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    import multibody_crosscheck_rg as mrg
    import multibody_crosscheck as mbc
    for reg in ("1", "2"):
        P = J["per_regime"][reg]
        assert all(P["traced_batch_equals_primary_seed7_chunk"].values())
        rows = [r for r in J["rows"] if str(r["regime"]) == reg]
        assert {r["scenario"] for r in rows} >= set(mbc.BATCH_SPECS[int(reg)])
        assert set(P["liftoff_scenarios_replayed"]) <= {r["scenario"] for r in rows}
        assert _roundtrip(mrg._summary(rows)) == P["all_replayed"]
        b = {k: v for k, v in P["batch_scenarios"].items() if k != "scenarios"}
        assert _roundtrip(mrg._summary(mrg._subset(rows, mbc.BATCH_SPECS[int(reg)]))) == b
        for r in rows:
            assert -1.0 <= r["pitch_pearson_r"] <= 1.0 and r["pitch_rmse_deg"] >= 0.0 and r["axle_load_rmse_N"] >= 0.0
    assert set(J["regime1_controller4_airborne_scenarios"]) == {"R1_10", "R1_26"}
    assert all(v is not None for v in J["regime1_controller4_airborne_scenarios"].values())
    ref = J["reference_replays_same_batch_scenarios"]
    assert ref["mhe_qpcbf"]["1"]["scenarios"] == mbc.BATCH_SPECS[1]


# --------------------------------------------------------------------------------------------------------------------
#  8  experimental_envelope_anchor.json
# --------------------------------------------------------------------------------------------------------------------

def test_anchor_json_literature_schema_determinism():
    import experimental_envelope_anchor as ea
    assert_fresh(AN_JSON, [_abs("scripts/experimental_envelope_anchor.py"), _abs("physics/terramechanics.py"),
                           _abs("benchmarks/validate_empirical.py"), _abs("env/excavation_interface.py")])
    J = _load(AN_JSON)
    assert list(_bad_numbers(J)) == [] and J["zero_parameter_fitting"] is True
    A, B = J["part_a_proctor_2021_blade_force_envelope"], J["part_b_ice_morphology_validity_boundary"]
    # maxima +- instrument uncertainty, one cutting-edge width, measured GRC-3B strength, rake = FEE alpha
    s = A["source"]
    assert (s["ntrs"], s["doi"], s["depth_m"], s["speed_m_s"], s["cutting_edge_width_m"], s["bucket_body_width_m"], s["gravity_m_s2"]) == \
        ("20200003063", "10.1061/9780784483374.020", 0.100, 0.05, 0.254, 0.216, 9.81)
    assert s["measured"] == {"10": {"F_x_max_N": 157.0, "F_x_unc_N": 37.2, "F_z_max_N": -73.0, "F_z_unc_N": 56.0},
                             "20": {"F_x_max_N": 198.0, "F_x_unc_N": 34.4, "F_z_max_N": -60.0, "F_z_unc_N": 57.8},
                             "30": {"F_x_max_N": 208.0, "F_x_unc_N": 33.4, "F_z_max_N": -39.0, "F_z_unc_N": 58.4}}
    assert "not a mean" in s["force_statistic"] and "not a standard deviation" in s["uncertainty_definition"]
    g = A["grc3b"]
    assert (g["cohesion_Pa"], g["phi_deg"], g["density_min_max_kg_m3"], g["bulk_density_primary_kg_m3"], g["delta_over_phi"]) == \
        (0.0, 46.0, [1486.0, 1918.0], [1520.0, 1940.0], [0.5, 0.75])
    assert not any(w in json.dumps(A) for w in ("_sd_N", "1sd", "90_minus_rake"))
    L = B["literature"]
    assert L["ricardo_2026"]["doi"] == "10.1007/s44461-026-00015-w"
    assert L["ricardo_2026"]["max_cone_index_kPa"] == {"unsintered_granular_frost": {"mean": 58.45, "sd": 14.90},
                                                       "pressure_sintered_0p35_J_g": {"mean": 430.35, "sd": 80.47},
                                                       "ice_cemented_2p74_J_g": {"mean": 2077.64, "sd": 380.33}}
    assert (L["ricardo_2026"]["temperature_K"], L["ricardo_2026"]["ice_wt_pct"]) == ({"mean": 93.0, "pm": 5.0}, 1.0)
    assert L["gertsch_2006_2008"]["doi"] == "10.1063/1.2169290"
    assert L["gertsch_2006_2008"]["indentation_kN_per_mm"] == {"dry": [0.8, 1.2], "ice_10_to_11_wt_pct": [46.0, 47.0], "reload": 64.0}
    assert (L["gertsch_2006_2008"]["saturated_UCS_MPa"], L["gertsch_2006_2008"]["ice_wt_pct_saturated"]) == ([102.0, 104.0], 12.7)
    assert (L["schuler_2022_2023"]["ntrs"], L["schuler_2022_2023"]["doi"]) == ("20210025846", "10.1061/9780784484470.037")
    assert (L["schuler_2022_2023"]["shear_vane_kPa"], L["schuler_2022_2023"]["penetrometer_kPa"]) == ([27.0, 32.0], [206.0, 226.0])
    assert B["cross_comparison"]["ricardo_2026"]["comparable_quantity"] is False
    # schema of the envelope results; the counts are recomputed from the recorded ranges
    for e in A["density_ranges"].values():
        inside = 0
        for rake in ("10", "20", "30"):
            x, m = e["by_rake"][rake], s["measured"][rake]
            assert x["alpha_deg"] == float(rake) and x["n_points"] == ea.N_GRID ** 2
            for comp in ("F_x", "F_z"):
                st = x[comp + "_N"]
                assert st["min"] <= st["p25"] <= st["median"] <= st["p75"] <= st["max"]
                hit = st["min"] <= m[comp + "_max_N"] <= st["max"]
                assert x[comp + "_check"]["published_max_inside_envelope"] is hit
                inside += hit
        assert e["summary"]["published_max_inside_envelope"] == inside and e["summary"]["n_comparisons"] == 6
    assert A["bevel_bound"]["counted_in_summary"] is False
    # deterministic: rebuilt identically from the unchanged FEE function and plant formulas
    assert _roundtrip(ea.part_a()) == A
    assert _roundtrip(ea.part_b()) == B
    print(f"\n[anchor] {A['finding']}")
