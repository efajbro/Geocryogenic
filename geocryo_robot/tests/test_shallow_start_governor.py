"""
Gates: Eq. (3) with the stalled-drum reversal, rover energy closure without the soil-work clamp, causality of
controller 4-RG2, independence of scenario draw 3, and the internal consistency of shallow_start_governor.json.
Physics tests recompute; the JSON tests check derived statements against the per-configuration numbers in the file.
"""
import inspect
import json
import math
import os
import re
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.dirname(ROOT), os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
from geocryo_robot.brain import reference_governor_rg2 as g2             # noqa: E402
from geocryo_robot.physics import rover_dynamics as rd                    # noqa: E402

OUT = os.path.join(ROOT, "benchmarks", "results", "shallow_start_governor.json")


@pytest.fixture(scope="module")
def p7():
    import run_shallow_start_governor
    return run_shallow_start_governor


@pytest.fixture(scope="module")
def J():
    return json.load(open(OUT))


# --------------------------------------------------------------------------------------------------------------------
#  Eq. (3)
# --------------------------------------------------------------------------------------------------------------------

def _fx(omega, v, **kw):
    rv = rd.RoverDynamics(1, dtype=torch.float64, **kw)
    P = torch.full((1, 2), 400.0, dtype=torch.float64)
    d = torch.full((1, 2), 0.03, dtype=torch.float64)
    F = rv.drum_forces_body(P, depth=d, omega=torch.full((1, 2), float(omega), dtype=torch.float64),
                            v_x=torch.full((1,), float(v), dtype=torch.float64))
    F = F[0] if isinstance(F, tuple) else F
    return F[0, :, 0], F[0, :, 2]


def test_eq3_slow_front_drum_resists_the_advance():
    v = 0.30
    fast, fz_fast = _fx(14.0, v)
    stalled, fz_stalled = _fx(0.0, v)
    assert float(fast[0]) > 0.0 > float(stalled[0])               # front drum: propels when cutting, resists when stalled
    assert float(fast[1]) < 0.0 and float(stalled[1]) == pytest.approx(float(fast[1]), rel=1e-12)     # rear drum unchanged
    assert torch.equal(fz_fast, fz_stalled)                       # vertical force unchanged
    # smooth and monotone through the reversal, which sits at R_d omega = v_x g_x with g_x < 1
    w = np.linspace(0.0, 14.0, 1401)
    f = np.array([float(_fx(x, v)[0][0]) for x in w])
    assert np.all(np.diff(f) >= -1e-9)
    gx = float(fast[0]) / 400.0
    k = int(np.argmax(f > 0.0))
    assert w[k] * rd.DRUM_RADIUS == pytest.approx(v * gx, abs=1.5 * rd.DRUM_RADIUS * (w[1] - w[0]) + 1e-3)
    # Lipschitz bound of the tanh: no jump between neighbouring drum speeds
    assert np.abs(np.diff(f)).max() <= 400.0 * gx * rd.DRUM_RADIUS * (w[1] - w[0]) / rd.V_REG_CUT * (1 + 1e-6)
    # a cutting drum is far from the ramp: same force as the model without it
    legacy, _ = _fx(14.0, v, params=rd.RoverDynamicsParams(v_reg_cut=None))
    assert float(fast[0]) == pytest.approx(float(legacy[0]), rel=1e-6)
    assert float(_fx(0.0, v, params=rd.RoverDynamicsParams(v_reg_cut=None))[0][0]) > 0.0              # the old sign


@pytest.mark.parametrize("reg,n", [(1, 200), (2, 200)])
def test_no_negative_soil_work_and_energy_closure(p7, reg, n):
    """The two worst sweep conditions of each regime (cohesion x3 and cobble x4.5, deep constant references)."""
    blocks = [p7.block(p7.CTRL1, reg, 7, depth_mm=15, cohesion=3.0), p7.block(p7.CTRL1, reg, 7, depth_mm=20, cobble=4.5)]
    for r in p7.run_blocks(blocks, n_steps=n):
        sup = r["drum_mech_energy_J"] + r["E_wheel_mech_J"]
        res = (sup - (r["E_soil_J"] - r["E_soil_clip_J"]) - r["E_wheel_slip_J"] - r["E_rolling_J"] - r["E_kinetic_J"]
               + r["E_v_floor_J"]) / sup
        assert (r["E_soil_clip_J"] / sup).max() <= 1e-6
        assert (r["Q_soil_J"] / sup).max() <= 1.0
        assert np.abs(res).max() < 5e-6


# --------------------------------------------------------------------------------------------------------------------
#  4-RG2
# --------------------------------------------------------------------------------------------------------------------

def _gov(p7, B=1, reg=2, dt=0.05, **kw):
    import run_optionb_benchmark as ob
    mc = ob.xi.controller_model_constants("cpu")
    q = {k: v for k, v in p7.rg2_params(reg).items() if k != "law"}
    return g2.StartShallowGovernor(B, dt, g2.StartShallowParams(k_c=mc["k_c"], k_g_rho=mc["k_g"] * mc["rho_nominal"], **dict(q, **kw)))


def _sig(B=1, **kw):
    s = {"tau_m": 20.0, "c_hat": 5000.0, "sigma_tau": 1.0, "pitch_rate": 0.0, "T_hat": 180.0, "h_c": 60.0, "omega_cmd_prev": 14.0,
         "d_target": 0.045}
    s.update(kw)
    o = {k: torch.full((B,), float(v)) for k, v in s.items() if k not in ("hard_clamp_prev", "omega_meas")}
    o["omega_meas"] = torch.full((B, 2), 14.0)
    o["hard_clamp_prev"] = torch.full((B,), bool(s.get("hard_clamp_prev", False)))
    return o


def test_rg2_interface_is_the_sensor_whitelist():
    args = [a for a in inspect.signature(g2.StartShallowGovernor.update).parameters if a != "self"]
    assert tuple(sorted(args)) == tuple(sorted(g2.ALLOWED_SIGNALS))
    src = re.sub(r'""".*?"""', "", inspect.getsource(g2), flags=re.S)
    for bad in ("T_s_true", "cobble_x", "cohesion_true", "scenario", "import numpy", "future"):
        assert bad not in src


def test_rg2_past_outputs_do_not_depend_on_future_inputs(p7):
    rng = np.random.default_rng(0)
    seq = [dict(tau_m=rng.uniform(5, 90), c_hat=rng.uniform(2e3, 2e4), sigma_tau=rng.uniform(0, 8), pitch_rate=rng.normal(0, 0.05),
                T_hat=180 + 0.05 * k + rng.normal(0, 0.3), h_c=rng.uniform(10, 80)) for k in range(200)]
    alt = seq[:120] + [dict(tau_m=140.0, c_hat=3e4, sigma_tau=30.0, pitch_rate=1.0, T_hat=209.0, h_c=0.0)] * 80
    run = lambda q: [float(g.update(**_sig(**s))[0][0]) for g in [_gov(p7)] for s in q]
    a, b = run(seq), run(alt)
    assert a[:120] == b[:120] and a[120:] != b[120:]


def test_rg2_starts_shallow_deepens_and_backs_off(p7):
    g = _gov(p7)
    d = [float(g.update(**_sig())[0][0]) for _ in range(200)]
    assert d[0] == pytest.approx(p7.SELECTED2["d_min"], abs=1e-6) and d[-1] > 2 * d[0]
    assert max(np.diff(d)) <= p7.SELECTED2["r_up"] * 0.05 + 1e-7
    _, guard, _ = g.update(**_sig(tau_m=60.0))                      # torque step of 40 N m: cobble guard of controller 3c
    assert bool(guard[0])
    held = [bool(g.update(**_sig(tau_m=60.0))[1][0]) for _ in range(8)]
    assert held[:5] == [True] * 5 and not held[-1]                  # 0.30 s in total
    assert float(g.d_ref[0]) < d[-1]


def test_rg2_is_not_pinned_by_a_warm_ambient(p7):
    """T_hat = 203 K: 4-RG's margin (210 - 203) / 15 = 0.47 holds the floor; 4-RG2 deepens while nothing heats up and stops
    when the approach rate consumes the headroom."""
    steady = _gov(p7)
    d = [float(steady.update(**_sig(T_hat=203.0))[0][0]) for _ in range(100)]
    assert d[-1] > d[0] + 0.005
    heating = _gov(p7)
    h = [float(heating.update(**_sig(T_hat=203.0 + 2.0 * 0.05 * k))[0][0]) for k in range(60)]
    assert max(h[25:]) < d[59] and h[-1] == pytest.approx(p7.SELECTED2["d_min"], abs=1e-6)


# --------------------------------------------------------------------------------------------------------------------
#  Protocol and results
# --------------------------------------------------------------------------------------------------------------------

def test_draw3_is_independent(p7):
    import run_optionb_benchmark as ob
    for reg in (1, 2):
        seeds = {ob.SCENARIO_SEEDS[reg], ob.SCENARIO_SEEDS_DRAW2[reg], p7.DEV}
        assert p7.DRAW3[reg] not in seeds
        new = ob.scenarios(reg, 50, seed=p7.DRAW3[reg])
        for s in seeds:
            old = ob.scenarios(reg, 50, seed=s)
            for k in ("ambient_temp", "ice_content", "cobble_x", "cut_depth_target"):
                assert not {x[k] for x in new} & {x[k] for x in old}, (reg, s, k)
    for name, (items, _) in p7.all_batches().items():
        if name.startswith("dev_"):
            assert all(b["scen_seed"] == p7.DEV and b["noise_seed"] == p7.DEV for _, b in items)


def test_rg2_selection_reproduces_from_the_development_table(p7, J):
    G = J["governor"]
    assert len(G["development_table"]) == len(p7.GRID) == 24
    assert p7.select(G["development_table"]) == G["selected"] == p7.SELECTED2


def _finite(o):
    if isinstance(o, dict):
        return all(_finite(v) for v in o.values())
    if isinstance(o, list):
        return all(_finite(v) for v in o)
    return not isinstance(o, float) or math.isfinite(o)


def test_results_json(p7, J):
    assert _finite(J)
    for k in ("canonical_after", "sweeps_after", "shallow_start_blocks_after"):
        for v in J["eq3_fix"][k].values():
            assert v["clipped_over_supply_max_pct"] <= 1e-3 and v["heat_over_supply_max"] <= 1.0
            assert v["net_soil_work_over_supply_max"] <= 1.0
    for reg in ("1", "2"):
        for draw, n in (("draw1", 250), ("draw2", 50), ("draw3", 250)):
            D = J["draws"][reg][draw]
            T, V = D["table"], D["verdict"]
            assert set(p7_names()) <= set(T) and all(v["n_episodes"] == n for v in T.values())
            R = T["4-RG2"]
            const = [f"{c}@{d}mm" for c in ("1", "4") for d in p7.DEPTHS_MM if d <= 30]
            assert set(V["paired"]) == set(const) and V["holm_family_size"] == 2 * len(const)
            dom = lambda k: R["strict_success_pct"] >= T[k]["strict_success_pct"] and R["water_rate_g_s"] >= T[k]["water_rate_g_s"]
            assert set(V["constant_depths_dominated_by_4RG2"]) == {k for k in const if dom(k)}
            assert V["dominates_every_constant_depth"] == all(dom(k) for k in const)
            g = V["frontier_gap"]["both"]
            assert V["above_frontier_significant"] == (g["ci95_pct"][0] > 0)
            for v in T.values():
                assert v["strict_success_pct"] <= v["mechanical_success_pct"] + 1e-9
        assert set(J["stress"][reg]["cobble"]) == {str(k) for k in p7.COBBLES}
        assert set(J["stress"][reg]["cohesion"]) == {str(k) for k in p7.COHESIONS}
    for hop in ("nominal", "enlarged"):
        T, B = J["r1_boundary"][hop]["table"], J["r1_boundary"][hop]["boundary"]
        for c in ("1", "4"):
            assert B[c]["first_depth_below_100pct_mm"] == next(d for d in p7.DEPTHS_MM if T[f"{c}@{d}mm"]["strict_success_pct"] < 100)


def test_merged_canonical_files_hold_the_same_episodes(J):
    """The merged benchmark, draw 2, shallow-reference and governor files must be built from the same (current) episodes as
    shallow_start_governor.json; a merge from outdated part files would show here."""
    import artifact_hashes as ah
    new = ("shallow_start_governor.json", "multibody_crosscheck_rg2.json", "velocity_reversals.json", "strong_soil_precobble_depth.json")
    for n in new:                                     # each result was produced by the current plant, governor and script
        ah.assert_fresh(ah._RES + n, ah.GATES[ah._RES + n])
    L = lambda n: json.load(open(os.path.join(os.path.dirname(OUT), n)))
    B, D2, S, G = (L(n) for n in ("optionb_benchmark.json", "optionb_benchmark_draw2.json", "optionb_shallow_ref.json",
                                  "optionb_reference_governor.json"))
    K = {"1": "fixed_conservative", "3c": "mhe_p_cobble_guard", "4": "mhe_qpcbf"}
    for r in ("1", "2"):
        t1, t2 = J["draws"][r]["draw1"]["table"], J["draws"][r]["draw2"]["table"]
        got = [(t1[a], B["regimes"][r]["controllers"][k]) for a, k in K.items()] + [(t2[a], D2["regimes"][r]["controllers"][k]) for a, k in K.items()]
        for a in ("3c", "4"):
            got += [(t1[a + "-shallow"], S["regimes"][r]["shallow"][K[a]]), (t2[a + "-shallow"], S["draw2"]["regimes"][r]["shallow"][K[a]])]
        got += [(t1["4-RG"], G["regimes"][r]["mhe_qpcbf_rg"]), (t2["4-RG"], G["draw2"]["regimes"][r]["mhe_qpcbf_rg"]),
                (t1["4-shallow"], G["regimes"][r]["comparator_headlines"]["mhe_qpcbf_shallow"])]
        for a, b in got:
            assert a["strict_success_pct"] == pytest.approx(b["success_rate_pct"], abs=1e-6), (r, a, b["success_rate_pct"])


def p7_names():
    return ("1", "3c", "4", "4-shallow", "4-RG", "4-RG2")
