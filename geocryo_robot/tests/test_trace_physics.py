"""
Trace-level physics gates.

1. Longitudinal slip coupling: on Regime 1 scenario 26 with a fixed commanded depth and drum speed, the 2.95x
   cobble strictly increases drum-1 torque at entry, the planar-wedge torque is strictly increasing in cohesion
   (no (1 - s) feed factor), the open-loop trace has no step-to-step (period-2, sign-reversing) velocity reversal, and every
   velocity change is Newtonian: at every sub-step |dv_x/dt| equals |sum F_x| / m (T - R + F_c,x over the rover
   mass) to 1e-4 relative, or is smaller only where the v_x >= 0 floor clips a decelerating step (no algebraic
   impulse jump). The Newtonian check runs on the fixed-depth open-loop trace and on the heave-constrained
   closed-loop (MHE + QP-CBF + contact) scenario 26 benchmark trace; max |dv_x/dt| is printed for both. The
   reversal gate runs on the open-loop trace (none allowed) and on all 16 closed-loop benchmark traces (8 controllers x
   2 regimes); a period-2 event is excluded only if both of its sign reversals fall on a discrete emergency-fallback
   on/off switch of the controller. The Regime 2 traces are not free of reversals: they hold exactly the 27
   pinned events of R2_REVERSALS, Regime 1 holds none, and a 28th or a different event fails. The same runs with 4x
   finer rover sub-steps must converge (a live run of controller 4 through the cobble and the stored comparison of
   all seven controllers with events). (The earlier
   numeric bound max |dv_x/dt| <= 4.0 m/s^2 is replaced by this exact Newtonian check -- the opposing-drum
   pitch-depth seesaw at a cobble genuinely produces 5.44 m/s^2 on the uncontrolled fixed-depth trace.)
2. Static CoG balance and unilateral axle loads (opposing front/rear centreline drums: each axle carries
   >= 40 % of the lunar weight at rest; N >= 0 at every step, wheel_liftoff logged exactly when an axle load
   reaches zero, vertical load balance).
3. Hot-column mass conservation <= 1e-11 kg, zero continuum sublimation below 110 K, melt / triple-point guard.
4. The identifiability FIM is computed on the benchmark plant (c(T_s, w_i) law, 2.0 s thermocouple lag) with one
   canonical eigen-decomposition and finite CRLBs where the FIM has full rank.
5. The MuJoCo cross-check is fresh with respect to the MJCF and the rover model, matches the static axle loads and has
   no NaN.
Freshness gates (FIM, MuJoCo) use scripts/artifact_hashes.py: they pass when the result and its sources match the
verified SHA-256 digests in benchmarks/results/artifact_hashes.json (e.g. a fresh clone), and otherwise apply the
original rule that the result is newer than every source.
"""
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from geocryo_robot.physics import rover_dynamics as rd  # noqa: E402
from geocryo_robot.physics.terramechanics import compute_cutting_force_vectorized, LUNAR_G  # noqa: E402
from geocryo_robot.thermo import cryo_thermodynamics as ct  # noqa: E402
from artifact_hashes import assert_fresh  # noqa: E402

RES = os.path.join(ROOT, "benchmarks", "results")


@pytest.fixture(scope="module")
def s26():
    import optionb_scenario26_trace as t
    return t.run_trace()


def _walk(o, path="$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, f"{path}[{i}]")
    elif isinstance(o, float):
        yield path, o


# --------------------------------------------------------------------------------------------------------------
def test_cobble_torque_monotonic_and_no_chatter(s26):
    rows = s26["rows"]
    k1 = next(r["step"] for r in rows if r["cobble_hit_drum1"])
    pre, post = rows[k1 - 1], rows[k1]
    print(f"\n[TP-T1] cobble entry step {k1}: c {pre['c_drum1_Pa']:.0f} -> {post['c_drum1_Pa']:.0f} Pa, drum-1 torque "
          f"{pre['drum1_torque']:.2f} -> {post['drum1_torque']:.2f} N m, slip {pre['slip']:.4f} -> {post['slip']:.4f}, "
          f"v {pre['v_act']:.4f} -> {post['v_act']:.4f} m/s")
    assert post["c_drum1_Pa"] > 2.5 * pre["c_drum1_Pa"], "scenario 26 must apply the ~2.95x cobble to drum 1"
    assert post["drum1_torque"] > pre["drum1_torque"], "the cobble must strictly increase drum-1 torque"

    # dtau/dc > 0 at fixed depth and drum speed through the full coupled chain (no slip / feed factor)
    torques = []
    for c in (2000.0, 4000.0, 8000.0, 16000.0, 27000.0):
        rov = rd.RoverDynamics(1, dtype=torch.float64)
        coh = torch.tensor([[c, 2000.0]], dtype=torch.float64)
        P, _, _, _ = compute_cutting_force_vectorized(alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0, cohesion=coh,
                                                      bulk_density=torch.full((1, 2), 1650.0, dtype=torch.float64),
                                                      cut_depth=torch.full((1, 2), 0.03, dtype=torch.float64),
                                                      gravity=LUNAR_G)
        out = rov.step_from_wedge(P, torch.full((1,), 14.0, dtype=torch.float64), torch.full((1,), 0.03, dtype=torch.float64),
                                  0.3, 1.0 / 60.0)
        torques.append(float(out["tau_resist"][0, 0]))
    print(f"[TP-T1] tau_resist(c) at 30 mm: {[round(t, 2) for t in torques]} N m")
    assert all(b > a for a, b in zip(torques, torques[1:])), "drum torque must be strictly increasing in cohesion"

    # step-to-step chatter: a period-2 sign-reversing oscillation of the velocity increments (+, -, + or -, +, -),
    # each increment larger than 1 mm/s (the algebraic-slip chatter of the pre-Option-B model)
    v = np.array([r["v_act"] for r in rows])
    dv = np.diff(v)
    big = np.abs(dv) > 1e-3
    alt = (np.sign(dv[:-2]) * np.sign(dv[1:-1]) < 0) & (np.sign(dv[1:-1]) * np.sign(dv[2:]) < 0) & big[:-2] & big[1:-1] & big[2:]
    n_rev = int(np.sum((np.sign(dv[:-1]) * np.sign(dv[1:]) < 0) & big[:-1] & big[1:]))
    a_max = max(r["a_x_abs_max"] for r in rows)
    k_max = max(rows, key=lambda r: r["a_x_abs_max"])["step"]
    print(f"[TP-T1] period-2 velocity chatter events: {int(alt.sum())}; sign reversals of dv (|dv| > 1 mm/s): {n_rev}; "
          f"v in [{v.min():.3f}, {v.max():.3f}] m/s")
    print(f"[TP-T1] fixed-depth open-loop trace: max |dv_x/dt| = {a_max:.3f} m/s^2 at step {k_max}")
    assert all(0.0 <= r["slip"] <= 1.0 for r in rows)
    assert int(alt.sum()) == 0, "step-to-step (period-2) velocity chatter detected"
    _assert_newtonian(rows, "a_x_abs_max", "a_x_newton_abs_max", "v_floor_hit", "fixed-depth open-loop")

    # closed-loop benchmark traces (optionb_fig5_trace.json: 8 controllers x 2 regimes, seed 7). a == F/m holds at every step
    # of every trace. Regime 1 has no velocity reversal; Regime 2 (scenario 32) has exactly the 27 of R2_REVERSALS. The only
    # exclusion is a discrete controller mode switch: a period-2 event is
    # attributed to the emergency fallback, not to the plant, only if BOTH of its sign reversals coincide with a
    # fallback on/off transition. Alignment: v_act[k] is the speed at the end of step k (a_x_kin[k] = (v[k] - v[k-1]) / dt,
    # asserted below), so the increment dv[j] = v[j+1] - v[j] is made in step j+1 under fallback[j+1], and event i
    # (increments in steps i+1, i+2, i+3) reverses sign at the starts of steps i+2 and i+3.
    TRC = json.load(open(os.path.join(RES, "optionb_fig5_trace.json")))["regimes"]
    n_tr, plant_ev, switch_ev = 0, [], []
    for rg in ("1", "2"):
        for name, t in TRC[rg]["controllers"].items():
            n_tr += 1
            vh = np.array(t["v_act_m_s"], dtype=float); dvh = np.diff(vh); bigh = np.abs(dvh) > 1e-3
            assert np.allclose(np.array(t["a_x_kin_m_s2"][1:], dtype=float) * t["dt_s"], dvh, rtol=0.0, atol=1e-6), \
                f"R{rg} {name}: v_act / a_x_kin step alignment changed"
            alth = ((np.sign(dvh[:-2]) * np.sign(dvh[1:-1]) < 0) & (np.sign(dvh[1:-1]) * np.sign(dvh[2:]) < 0)
                    & bigh[:-2] & bigh[1:-1] & bigh[2:])
            tg = np.diff(np.array(t["fallback"], dtype=int)) != 0      # tg[j]: the fallback switches at step j+1
            sw = tg[1:-1] & tg[2:]                                       # event i: switches at steps i+2 and i+3
            assert len(sw) == len(alth)
            plant_ev += [(f"R{rg}", name, int(i)) for i in np.nonzero(alth & ~sw)[0]]
            switch_ev += [(f"R{rg}", name, int(i)) for i in np.nonzero(alth & sw)[0]]
            _assert_newtonian([{"a": a, "n": n, "f": f} for a, n, f in zip(t["a_x_abs_max_m_s2"], t["a_x_newton_abs_max_m_s2"],
                                                                           t["v_floor_hit"])], "a", "n", "f", f"R{rg} {name}")
    print(f"[TP-T1] closed-loop traces: {n_tr}; period-2 chatter events on plant steps {len(plant_ev)}; excluded "
          f"(both reversals on an emergency-fallback on/off switch) {len(switch_ev)}: {switch_ev}")
    assert n_tr == 16, f"expected 16 closed-loop traces (8 controllers x 2 regimes), found {n_tr}"
    print(f"[TP-T1] pinned velocity reversals: {sorted(plant_ev)}")
    assert not [e for e in plant_ev if e[0] != "R2"], "velocity reversal in Regime 1"
    assert len(R2_REVERSALS) == 27 and len(plant_ev) <= 27, f"{len(plant_ev)} velocity reversals, 27 are pinned"
    assert sorted(plant_ev) == sorted(("R2", k, i) for k, i in R2_REVERSALS), \
        f"velocity reversals changed: {sorted(set((k, i) for _, k, i in plant_ev) ^ R2_REVERSALS)}"
    _assert_substep_convergence()

    # Newtonian check on the heave-constrained closed-loop trace (scenario 26, MHE + QP-CBF + contact barrier)
    tr = TRC["1"]["controllers"]["mhe_qpcbf"]
    hrows = [{"a": a, "n": n, "f": f} for a, n, f in zip(tr["a_x_abs_max_m_s2"], tr["a_x_newton_abs_max_m_s2"],
                                                        tr["v_floor_hit"])]
    ah = max(tr["a_x_abs_max_m_s2"]); kh = int(np.argmax(tr["a_x_abs_max_m_s2"]))
    print(f"[TP-T1] heave-constrained trace (R1 sc. 26, mhe_qpcbf + contact): max |dv_x/dt| = {ah:.3f} m/s^2 at step "
          f"{kh}")
    _assert_newtonian(hrows, "a", "n", "f", "heave-constrained closed-loop")


R2_REVERSALS = {(k, i) for k, steps in {
    "fixed_conservative": (202, 215, 231, 245, 246), "mhe_qpcbf_no_contact": (216, 269, 274, 275, 366, 404, 405, 406),
    "continuous_mhe_p": (209, 210), "mhe_p_cobble_guard": (199,), "mhe_qpcbf": (216, 269, 274, 275, 366, 404, 405, 406),
    "true_state_qpcbf": (217,), "mpc_n5": (269, 406)}.items() for i in steps}


def _assert_substep_convergence():
    """2 ms against 0.5 ms rover sub-steps. Asserted is what holds: the trajectories converge and no velocity step grows
    without bound. The step index of a single reversal may move with the sub-step and is not asserted."""
    import velocity_reversal_audit as vr
    # live: controller 4 through the cobble contact (steps 200-221) and its pinned reversal at step 216
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as ex:      # the two runs side by side
        r = vr.compare(*[q.result() for q in [ex.submit(vr.run, "mhe_qpcbf", h, 224) for h in (2.0e-3, 0.5e-3)]])
    print(f"[TP-T1] 4x sub-step refinement, controller 4, 224 steps: {r}")
    assert np.isfinite(r["max_abs_diff_mm_s"]) and r["max_abs_diff_mm_s"] < 10.0 and r["rms_diff_mm_s"] < 1.0
    assert r["travel_diff_pct"] < 0.5 and 216 in r["events_2ms"] and 216 in r["events_0p5ms"]
    # stored: every controller with a reversal, through the last pinned event
    V = json.load(open(os.path.join(RES, "velocity_reversals.json")))
    C = V["refinement"]["controllers"]
    assert {(e["controller"], e["first_step"]) for e in V["events"]} == R2_REVERSALS and set(C) == {k for k, _ in R2_REVERSALS}
    assert V["refinement"]["substeps_ms"] == [2.0, 0.5] and V["refinement"]["n_steps"] > max(i for _, i in R2_REVERSALS) + 4
    for k, c in C.items():
        assert c["travel_diff_pct"] < 1.0 and c["rms_diff_mm_s"] < 15.0, f"{k}: no sub-step convergence {c}"
        assert c["largest_step_0p5ms_mm_s"] < 1.3 * c["largest_step_2ms_mm_s"], f"{k}: velocity step grows under refinement {c}"
        assert len(c["events_0p5ms"]) <= len(c["events_2ms"]) + 1, f"{k}: reversals multiply under refinement {c}"
    for k in ("mhe_qpcbf", "mhe_qpcbf_no_contact", "mpc_n5"):
        assert C[k]["max_abs_diff_mm_s"] < 5.0, f"{k}: no pointwise convergence {C[k]}"


def _assert_newtonian(rows, k_a, k_n, k_f, name):
    """|dv/dt| (max over the sub-steps, from the integrated velocity) must equal the Newtonian |sum F_x| / m (max over
    the same sub-steps) wherever the v_x >= 0 floor was not hit, and may only be smaller where it was."""
    a = np.array([r[k_a] for r in rows]); n = np.array([r[k_n] for r in rows]); f = np.array([r[k_f] for r in rows])
    # tolerance: 1e-4 relative + 1e-3 m/s^2 absolute (~10x the float32 velocity quantisation v * 2^-23 / h at
    # v <= 1.5 m/s, h = 2 ms); an algebraic velocity jump would be O(1) m/s^2
    free = ~f
    excess = np.abs(a - n) - 1e-4 * n
    worst = float(excess[free].max()) if free.any() else 0.0
    print(f"[TP-T1] {name}: max |dv/dt| {a.max():.4f} vs max |sum F_x|/m {n.max():.4f} m/s^2; unclipped steps "
          f"{int(free.sum())}/{len(a)}, worst |dv/dt - |F|/m| beyond 1e-4 rel = {worst:.2e} m/s^2; "
          f"floor-clipped steps {int(f.sum())}")
    assert worst <= 1e-3, f"{name}: |dv/dt| departs from |sum F_x|/m (algebraic velocity jump)"
    assert np.all(a[f] <= n[f] * (1.0 + 1e-4) + 1e-3), f"{name}: floor-clipped step exceeds the Newtonian bound"


def test_rover_static_balance_and_unilateral_loads(s26):
    ref = rd.static_reference()
    share_f, share_r = ref["N_f"] / rd.W_LUNAR, ref["N_r"] / rd.W_LUNAR
    print(f"\n[TP-T2] static axle loads: front {ref['N_f']:.2f} N ({100 * share_f:.1f}%), rear {ref['N_r']:.2f} N "
          f"({100 * share_r:.1f}%) of W = {rd.W_LUNAR:.2f} N; layout {rd.DRUM_LAYOUT}, y_d = {rd.DRUM_Y}")
    assert share_f >= 0.40 and share_r >= 0.40
    assert rd.DRUM_Y == 0.0
    assert abs(ref["N_f"] + ref["N_r"] - rd.W_LUNAR) < 1e-9

    rows = s26["rows"]
    Nf = np.array([r["N_front"] for r in rows]); Nr = np.array([r["N_rear"] for r in rows])
    lift = np.array([r["wheel_liftoff"] for r in rows]); mn = np.array([r["min_axle_load_N"] for r in rows])
    assert np.all(Nf >= 0.0) and np.all(Nr >= 0.0), "axle loads must be compressive (unilateral contact)"
    assert np.all(mn >= 0.0)
    # wheel_liftoff is logged exactly: True iff some axle load reached zero during the step (sub-step minimum)
    assert np.array_equal(lift, mn <= 0.0)
    assert np.all(lift[np.minimum(Nf, Nr) <= 0.0]), "an end-of-step zero axle load must be flagged"
    print(f"[TP-T2] scenario 26 (fixed depth/speed): lift-off on {int(lift.sum())}/{len(rows)} steps, "
          f"min axle load {mn.min():.2f} N")

    # vertical balance and clamped loads through the step API, including a forced lift-off
    rov = rd.RoverDynamics(1, dtype=torch.float64)
    P = torch.tensor([[700.0, 700.0]], dtype=torch.float64)
    d = torch.full((1,), 0.04, dtype=torch.float64)
    for _ in range(120):
        o = rov.step(P, torch.full((1, 2), 10.0, dtype=torch.float64), d, 0.3, 1.0 / 60.0)
        V = max(rd.W_LUNAR - float(o["F_net"][0, 2]), 0.0)
        assert float(o["N_front"]) >= 0.0 and float(o["N_rear"]) >= 0.0
        assert abs(float(o["N_front"] + o["N_rear"]) - V) < 1e-9
        demand_neg = min(float(o["N_front_demand"]), float(o["N_rear_demand"])) <= 0.0
        if demand_neg:
            assert bool(o["wheel_liftoff"])
    # the MJCF uses the same chassis COM
    xml = open(os.path.join(ROOT, "usd", "geocryo_rover.xml")).read()
    assert f'pos="{rd.CHASSIS_COM[0]} {rd.CHASSIS_COM[1]} {rd.CHASSIS_COM[2]}" mass="{rd.M_CHASSIS}"' in xml


def test_hot_column_mass_conservation_1e11_and_guards():
    import thermal_conservation_audit as tca
    hot = tca.run_column(200.0, 0.10, 4000.0, 0.05, 600)
    print(f"\n[TP-T3] hot column: mass residual {hot['mass_residual_kg_per_m2']:.3e} kg/m^2 "
          f"({hot['mass_residual_kg_per_footprint']:.3e} kg per footprint), energy residual {hot['energy_residual_pct']:.4f}%, "
          f"escaped {hot['escaped_vapor_kg_per_m2']:.3e} kg/m^2, T_max {hot['T_max_K']:.1f} K")
    assert hot["escaped_vapor_kg_per_m2"] > 1e-6, "the hot column must actually sublimate and vent"
    assert hot["mass_residual_kg_per_m2"] <= 1e-11
    assert hot["mass_residual_kg_per_footprint"] <= 1e-11
    assert hot["energy_residual_pct"] < 1.0

    # below the Murphy-Koop floor: exactly zero continuum sublimation and venting
    col = ct.ThermalColumn(num_envs=1, num_drums=2, n_z=16, initial_T=77.2, initial_ice_wt=0.10, device="cpu")
    M0 = col._total_ice_mass().clone()
    q = torch.full((1, 2), 300.0, dtype=torch.float64)
    for _ in range(300):
        col.step(q, 1.0 / 60.0, enable_sublimation=True)
    print(f"[TP-T3] cold column: T_max {col.T.max().item():.2f} K, escaped {col.M_escape.max().item():.3e} kg/m^2")
    assert col.T.max().item() < ct.MURPHY_KOOP_T_MIN
    assert float(col.M_escape.abs().max()) == 0.0
    assert torch.equal(col._total_ice_mass(), M0), "no ice may sublimate below 110 K"
    assert bool(col.below_continuum_validity.all())

    # melt guard: triple-point clamp and sticky flag once an ice-bearing cell reaches 273.15 K
    T = torch.tensor([260.0, 273.0, 273.15, 300.0, 345.0], dtype=torch.float64)
    P = ct.compute_saturation_pressure(T)
    assert torch.all(P[2:] == ct.P_TRIPLE) and torch.all(P[:2] < ct.P_TRIPLE)
    melt = tca.run_column(205.0, 0.10, 12000.0, 0.05, 600)
    print(f"[TP-T3] melt run: T_max {melt['T_max_K']:.1f} K, melt flagged at t = {melt['time_to_melt_s']} s")
    assert melt["melt_exceeded"] and melt["T_max_K"] >= ct.T_MELT and melt["time_to_melt_s"] is not None
    assert melt["mass_residual_kg_per_m2"] <= 1e-11
    col2 = ct.ThermalColumn(num_envs=1, num_drums=1, n_z=16, initial_T=150.0, initial_ice_wt=0.10, device="cpu")
    col2.step(torch.full((1, 1), 100.0, dtype=torch.float64), 0.05)
    assert not bool(col2.melt_exceeded.any())

    consts = json.load(open(os.path.join(RES, "thermal_constants.json")))
    for k in ("alpha_s", "d_p_m", "L_s_J_per_kg", "D_K_formula_or_ref", "P0_Pa", "murphy_koop_T_min_K"):
        assert k in consts, k
    assert consts["murphy_koop_T_min_K"] == 110.0 and consts["L_s_J_per_kg"] == ct.L_SUB


def test_fim_uses_benchmark_plant_and_sensor_lag():
    from geocryo_robot.benchmarks import identifiability_analysis as ia
    path = os.path.join(RES, "identifiability_fim.json")
    J = json.load(open(path))
    srcs = [os.path.join(ROOT, "benchmarks", "identifiability_analysis.py"),
            os.path.join(ROOT, "scripts", "identifiability_fim.py")]
    assert_fresh(path, srcs)
    m = J["model"]
    assert m["plant"] == "benchmark" and m["tau_tc_s"] == 2.0 and ia.TAU_TC_S == 2.0
    assert "sigma_BTS(T_s, w_i) / sigma_BTS(77.2 K, 0.03)" in m["cohesion_law"]
    assert set(m["pulses_s"]) == {"pulse_0p15s", "dwell_3s"}

    # the forward model really uses the benchmark cohesion law and the lag
    from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device="cpu")
    T, w = torch.tensor(80.0, dtype=torch.float64), torch.tensor(0.05, dtype=torch.float64)
    expect = 2000.0 * sm.compute_bts(T, w) / sm.compute_bts(torch.tensor(77.2, dtype=torch.float64),
                                                              torch.tensor(0.03, dtype=torch.float64))
    assert abs(float(ia.benchmark_cohesion(torch.tensor(2000.0, dtype=torch.float64), 80.0, w)) - float(expect)) < 1e-9
    for p in ("pulse_0p15s", "dwell_3s"):
        nr = J["cases"][p]["nominal_response_30mm_12rad_s"]
        assert 0.0 < nr["lag_attenuation"] < 1.0, "the 2 s thermocouple lag must attenuate the surface rise"
    assert J["cases"]["pulse_0p15s"]["nominal_response_30mm_12rad_s"]["lag_attenuation"] < 0.10

    # one canonical eigen-decomposition per case, consistent with I_eff, and finite CRLBs where full rank
    for p, sets in J["cases"].items():
        for sname in ("installed", "hypothetical_Fz"):
            for d in ("single_depth", "multi_depth"):
                c = sets[sname][d]
                assert "eigenvectors_ascending" not in c and "eigenvalues" not in c
                ev = np.array(c["eigenvalues_descending"])
                assert np.all(np.diff(ev) <= 0.0)
                I = np.array(c["I_eff"]); V = np.array(c["eigenvectors_columns_c_phi_wi"])
                np.testing.assert_allclose(I @ V, V * ev, atol=1e-8 * max(1.0, ev[0]))
                assert c["rank"] == int((ev > c["rank_tolerance"]).sum())
                if c["rank"] == 3:
                    assert all(v is not None and math.isfinite(v) and v > 0 for v in c["crlb"]), (p, sname, d)
    can = J["canonical"]
    assert can["pulse"] == m["primary_pulse"] == "dwell_3s" and can["sensors"] == "installed"
    assert can["multi_depth"] == J["cases"]["dwell_3s"]["installed"]["multi_depth"]
    for p in J["cases"]:
        md = J["cases"][p]["installed"]["multi_depth"]
        print(f"\n[TP-T4] {p} installed multi-depth: eig {['%.4g' % v for v in md['eigenvalues_descending']]}, "
              f"rank {md['rank']}, kappa {md['condition_number']:.4g}, CRLB {md['crlb']}")


def test_mujoco_crosscheck_refreshed():
    path = os.path.join(RES, "multibody_crosscheck.json")
    J = json.load(open(path))
    assert_fresh(path, [os.path.join(ROOT, "usd", "geocryo_rover.xml"), os.path.join(ROOT, "physics", "rover_dynamics.py")],
                 strict=True)
    ref = rd.static_reference()
    sl = J["batched_model"]["static_axle_loads_N"]
    assert abs(sl["front"] - ref["N_f"]) < 1e-9 and abs(sl["rear"] - ref["N_r"]) < 1e-9
    assert sl["rear"] >= 60.0
    bad = [p for p, v in _walk(J) if not math.isfinite(v)]
    assert not bad, f"non-finite values: {bad[:5]}"
    for name, tj in J["trajectories"].items():
        for variant, c in tj["multibody"].items():
            yc = c["yaw_couple"]
            assert yc["drum_lateral_offset_y_d_m"] == rd.DRUM_Y == 0.0
            assert yc["layout"] == rd.DRUM_LAYOUT and yc["M_z_peak_abs_Nm"] == 0.0
            assert c["wheel_slip"]["definition"].startswith("signed slip")
            print(f"\n[TP-T5] {name} {variant}: pitch RMSE {c['pitch_rmse_deg']:.3f} deg, slip RMSE "
                  f"{c['wheel_slip']['rmse']:.3f}, airborne {c['multibody_only']['axle_airborne_steps']}, "
                  f"yaw final {c['multibody_only']['yaw_change_final_deg']:.1f} deg, structural M_z (symmetric steps) "
                  f"{yc['M_z_mean_in_symmetric_cut_steps_Nm']}")
    assert J["batched_model"]["drum_layout"] == rd.DRUM_LAYOUT
    assert any("opposing front/rear drums on the centreline" in s for s in J["discrepancy_sources"])
