"""
Energy-balance and phase-map gates.

  1  Eq. (9): the heat of each drum is eta max(tau omega - F_x v_x, 0) with the signed soil force (front drum, rear drum,
     dragged drum), and the power removed by max(., 0) is reported
  2  rover-level energy balance (separate from the thermal-column check): shaft + wheel work = work on the soil + slip +
     rolling losses + kinetic energy, and the deposited heat never exceeds the mechanical work supplied
  3  the block-batched evaluation of the phase map equals separate runs of the benchmark functions
  4  phase_map.json: complete, finite, and its verdicts follow from its own numbers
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

OUT = os.path.join(ROOT, "benchmarks", "results", "phase_map.json")
TOL = 1e-6


@pytest.fixture(scope="module")
def pb():
    torch.set_num_threads(1)
    import phase_map_blocks as m
    return m


def _one_step(P, omega, v=0.30, dt=1.0 / 60.0, params=None):
    rv = rd.RoverDynamics(1, dtype=torch.float64, params=params)
    rv.v_x[:] = v
    d = torch.tensor([0.030], dtype=torch.float64)
    P = torch.tensor([P], dtype=torch.float64)
    M = rd.M_TOTAL
    v0 = float(rv.v_x[0])
    o = rv.step_from_wedge(None, torch.tensor([omega], dtype=torch.float64), d, v, dt,
                           cut={"wedge_fn": lambda face: P, "h_ahead": torch.zeros(1, 2, dtype=torch.float64), "depth_old": d})
    return o, 0.5 * M * (float(rv.v_x[0]) ** 2 - v0 ** 2) / dt


@pytest.mark.parametrize("P,omega,case", [((300.0, 300.0), 14.0, "cutting"), ((300.0, 300.0), 0.0, "dragged"),
                                          ((150.0, 420.0), 14.0, "asymmetric"),
                                          ((2.0 * rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS, 200.0), 14.0, "front stalled")])
def test_eq9_signed_work_and_step_energy_balance(P, omega, case):
    o, dKE = _one_step(P, omega)
    shaft, soil, clip = o["P_drum_mech_d"][0], o["P_soil_d"][0], o["P_soil_clip_d"][0]
    Fx = o["F_body"][0, :, 0]
    assert float(clip.sum()) == 0.0
    if case == "cutting":
        assert float(Fx[0]) > 0.0 > float(Fx[1])
        assert float(soil[0]) < float(shaft[0]) < float(shaft[1]) + 1e-9 < float(soil[1])       # front pushes, rear is pushed
    if case == "dragged":
        assert torch.all(shaft == 0.0) and torch.all(Fx < 0.0) and torch.all(soil > 0.0)
    if case == "front stalled":
        assert float(shaft[0]) == 0.0 and float(Fx[0]) < 0.0 and float(soil[0]) > 0.0
    supply = float(shaft.sum() + o["P_wheel_mech_signed"][0])
    loss = float(soil.sum() + o["P_wheel_slip_loss"][0] + o["P_rolling_loss"][0]) - float(o["P_v_floor"][0])
    # the kinetic term is taken from the velocity STATE, not from the logged force work
    assert supply == pytest.approx(loss + dKE, rel=1e-9, abs=1e-9)


def test_eq9_near_stall_drum_does_no_negative_soil_work():
    """A drum close to stall that is pushed forward faster than its buckets move. Eq. (3) reverses its
    horizontal force, so the soil work is positive and nothing is clipped; the model without the reversal (v_reg_cut=None)
    would extract work from the soil, which the clamp removes and logs."""
    P = 0.97 * rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS
    f, _ = _one_step((P, P), 14.0)
    assert torch.all(f["P_soil_clip_d"] == 0.0) and torch.all(f["P_soil_d"] >= 0.0)
    o, _ = _one_step((P, P), 14.0, params=rd.RoverDynamicsParams(v_reg_cut=None))
    assert 14.0 * 0.03 * rd.DRUM_RADIUS < 0.30                     # bucket speed below the travel speed
    assert float(o["P_soil_d"][0, 0]) == 0.0 and float(o["P_soil_clip_d"][0, 0]) > 0.0
    assert float(o["P_soil_d"][0, 1]) > 0.0


def _balance(r):
    sup = r["drum_mech_energy_J"] + r["E_wheel_mech_J"]
    res = (sup - (r["E_soil_J"] - r["E_soil_clip_J"]) - r["E_wheel_slip_J"] - r["E_rolling_J"] - r["E_kinetic_J"]
           + r["E_v_floor_J"])
    return sup, np.abs(res / sup)


@pytest.mark.parametrize("reg,n", [(1, 300), (2, 200)])
def test_rover_level_energy_balance(pb, reg, n):
    """Every drum state of the closed loop, 50 scenarios: deposited heat <= drum + wheel mechanical work."""
    for ctrl in (pb.CTRL1, pb.CTRL4):
        r = pb.run_blocks([pb.block(ctrl, reg, 7)], n_steps=n)[0]
        sup, res = _balance(r)
        ratio = r["Q_soil_J"] / sup
        print(f"\n[energy] R{reg} {ctrl}: heat / supplied work max {ratio.max():.4f}, before eta "
              f"{(r['E_soil_J'] / sup).max():.4f}, closure {res.max():.1e}, clipped {r['E_soil_clip_J'].max():.2e} J")
        assert ratio.max() <= 1.0 + TOL
        assert res.max() < 5e-6                                     # float32 plant


@pytest.mark.parametrize("reg,n", [(1, 80), (2, 60)])
def test_block_batch_equals_separate_runs(pb, reg, n):
    ob, rg = pb.ob, pb.rg
    sm, ref = ob.strength()
    count = ("success", "stall_steps", "liftoff_steps", "overtemp_steps", "melt")
    sc = pb.block_scenarios(pb.block(pb.CTRL4, reg, 17, cobble=2.0))
    blocks = [pb.block(pb.CTRL4, reg, 7), pb.block(pb.CTRL4, reg, 17, cobble=2.0), pb.block(pb.SHALLOW, reg, 17, cobble=2.0)]
    r = pb.run_blocks(blocks, n_steps=n)
    g = pb.run_blocks([pb.block(pb.RG, reg, 7), pb.block(pb.RG, reg, 17, cobble=2.0)], n_steps=n)
    for got, want in ((r[1], ob.evaluate(sc, pb.CTRL4, reg, 17, sm, ref, n_steps=n)),
                      (r[2], ob.evaluate(sc, pb.CTRL4, reg, 17, sm, ref, n_steps=n, depth_ref="shallow")),
                      (g[1], rg.evaluate_rg(sc, reg, 17, sm, ref, rg.selected_params(reg), n_steps=n))):
        for k in count:
            assert np.array_equal(got[k], want[k]), k
        for k in ("water_rate_g_s", "T_s_max_K", "min_axle_load_N", "Q_soil_J", "distance_m"):
            assert np.allclose(got[k], want[k], rtol=1e-4, atol=1e-3), k


def _bad(o):
    if isinstance(o, dict):
        return any(_bad(v) for v in o.values())
    if isinstance(o, list):
        return any(_bad(v) for v in o)
    return isinstance(o, float) and not math.isfinite(o)


def test_phase_map_json():
    J = json.load(open(OUT))
    assert not _bad(J)
    assert J["eq9_energy_balance"]["heat_over_supply_max"] <= 1.0 + TOL
    for reg in ("1", "2"):
        for draw, n in (("draw1", 250), ("draw2", 50)):
            F = J["pareto_frontier"][reg][draw]
            P = F["points"]
            R = P["mhe_qpcbf_rg"]
            const = [k for k in P if "@" in k]
            assert len(const) == 12 and all(p["n_episodes"] == n for p in P.values())
            dom = lambda k: (R["strict_success_pct"] >= P[k]["strict_success_pct"] and R["water_rate_g_s"] >= P[k]["water_rate_g_s"]
                             and (R["strict_success_pct"] > P[k]["strict_success_pct"] or R["water_rate_g_s"] > P[k]["water_rate_g_s"]))
            v = F["dominance"]["both"]
            assert set(v["dominated_by_4RG"]) == {k for k in const if dom(k)}
            assert v["4RG_dominates_every_constant_depth"] == all(dom(k) for k in const)
        assert set(J["cobble_sweep"][reg]["table"]) == {"1.0", "1.5", "2.0", "2.5", "3.5", "4.5"}
        assert set(J["cohesion_sweep"][reg]["table"]) == {"0.3", "1.0", "3.0"}
        # the x1.0 cohesion blocks are the canonical configurations again: same strict success
        for c in ("fixed_conservative", "mhe_qpcbf", "mhe_qpcbf_shallow", "mhe_qpcbf_rg"):
            a = J["cohesion_sweep"][reg]["table"]["1.0"]["controllers"][c]
            b = J["pareto_frontier"][reg]["draw1"]["points"][c]
            assert abs(a["strict_success_pct"] - b["strict_success_pct"]) <= 0.8
            assert a["water_rate_g_s"] == pytest.approx(b["water_rate_g_s"], rel=2e-3)
    assert len(J["governor_grid"]["table"]) == 14
