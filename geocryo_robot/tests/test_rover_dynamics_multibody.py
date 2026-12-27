"""
Verification gates: coupled rover dynamics, 633 W power budget and the independent
3D multibody (MuJoCo) cross-validation.

Test 1 follows the analytic-trim gate agreed for this project: under Eq. 1 the counter-rotating drums
cancel horizontally but their vertical components add, so a symmetric cut has a genuine static pitch
trim. The gate checks exact horizontal cancellation (drum frame), zero pitching moment from the
horizontal components, and that the integrated pitch settles on the independently computed analytic
static trim to within 0.01 deg (no spurious oscillation or drift).
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics import rover_dynamics as rd
from geocryo_robot.physics.terramechanics import compute_cutting_force_vectorized, LUNAR_G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_PATH = os.path.join(ROOT, "benchmarks", "results", "multibody_crosscheck.json")
FIG_ISO = os.path.join(ROOT, "paper", "figures", "fig_multibody_render_iso.png")
FIG_SIDE = os.path.join(ROOT, "paper", "figures", "fig_multibody_render_side.png")

DT = 1.0 / 60.0
V_CMD = 0.30
C_DRY, RHO, D_TGT = 1800.0, 1650.0, 0.045
D_DOT_MAX = 0.05


def _wedge(c1, c2, d):
    """Planar-wedge resultant of the two drums at depth d (B = 1), benchmark geometry."""
    coh = torch.tensor([[c1, c2]], dtype=torch.float64)
    rho = torch.full((1, 2), RHO, dtype=torch.float64)
    depth = d.reshape(1, -1).expand(1, 2).to(torch.float64)      # one depth, or one per drum (front, rear)
    P, _, _, _ = compute_cutting_force_vectorized(alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0, cohesion=coh,
                                                  bulk_density=rho, cut_depth=depth, gravity=LUNAR_G)
    return P


def _run_cut(n_steps, cobble_x=None, cobble_dx=0.0, mult=3.0, omega=14.0, P_override=None):
    rover = rd.RoverDynamics(1, dtype=torch.float64)
    depth = torch.zeros(1, dtype=torch.float64)
    log = []
    for k in range(n_steps):
        depth = torch.clamp(depth + D_DOT_MAX * DT, max=D_TGT)
        d_cut = torch.clamp(depth + rover.depth_offset(), min=0.0)
        c1 = c2 = C_DRY
        if cobble_x is not None:
            x = float(rover.x[0])
            c1 = C_DRY * (mult if abs(x - cobble_x) < 0.04 else 1.0)
            c2 = C_DRY * (mult if abs(x - (cobble_x + cobble_dx)) < 0.04 else 1.0)
        P = _wedge(c1, c2, d_cut) if P_override is None else P_override
        out = rover.step_from_wedge(P, torch.full((1,), omega, dtype=torch.float64), depth, V_CMD, DT,
                                    face_depth=d_cut.reshape(1, -1).expand(1, 2))
        log.append({k2: v.detach().clone() for k2, v in out.items()})
    return rover, log


def _cat(log, key):
    return torch.stack([o[key].reshape(-1) for o in log]).squeeze(-1).numpy()


# --------------------------------------------------------------------------------------------
def test_symmetric_cut_zero_net_force_and_pitch():
    rover, log = _run_cut(n_steps=720)                       # 12 s; depth reaches 45 mm after 0.9 s
    fx_drum = np.abs(_cat(log, "F_x_net_drum_frame"))
    my_h = np.abs(_cat(log, "M_y_horizontal"))
    # pitch-surge coupling: the start-up acceleration pitches the rover by up to ~0.05 deg, so the two drums
    # briefly cut at different depths and the cut is not symmetric. Exact cancellation holds in the steady cut.
    print(f"\n[RD-T1] start-up transient: max |net F_x| = {fx_drum.max():.3e} N, max |M_y,horizontal| = {my_h.max():.3e} N m")
    fx_drum, my_h = fx_drum[-180:], my_h[-180:]               # last 3 s, constant depth and load
    print(f"[RD-T1] last 3 s: max |net F_x| (drum frame) = {fx_drum.max():.3e} N, max |M_y,horizontal| = {my_h.max():.3e} N m")
    assert fx_drum.max() < 1e-6, "counter-rotating drums must cancel horizontally (Gate 1 exactness)"
    assert my_h.max() < 1e-6, "horizontal drum forces must contribute no pitching moment"

    # inertial-frame horizontal force is exactly the projection of the summed vertical force
    theta = _cat(log, "theta")
    Fz_body = np.array([float(o["F_body"][0, :, 2].sum()) for o in log])
    fx_inertial = _cat(log, "F_net")[:, 0] if _cat(log, "F_net").ndim == 2 else np.array([float(o["F_net"][0, 0]) for o in log])
    Fx_body = np.array([float(o['F_body'][0, :, 0].sum()) for o in log])      # nonzero only in the start-up transient
    np.testing.assert_allclose(fx_inertial, Fx_body * np.cos(theta) + Fz_body * np.sin(theta), rtol=0, atol=1e-9)

    # independent analytic static trim from Table 1 masses, the contact geometry and k_theta
    o = log[-1]
    beta = float(o["beta"][0]); F = o["F_body"][0].numpy()
    xe, ze = rover.x_e, rover.z_e
    # drum 1 on the front boom (+x), drum 2 on the mirrored rear boom (-x), y_d = 0
    px = [rd.BOOM_PIVOTS[j][0] + rd.BOOM_DIR[j] * rd.BOOM_LENGTH * math.cos(beta) - xe for j in range(2)]
    M_v = -(px[0] * F[0, 2] + px[1] * F[1, 2])
    assert abs(F[0, 2] - F[1, 2]) < 1e-9
    masses = [(rd.M_CHASSIS, rd.CHASSIS_COM[0], rd.CHASSIS_COM[2]), (4 * rd.M_WHEEL, 0.0, 0.0)]
    for j in range(2):
        ox, _, oz = rd.BOOM_PIVOTS[j]
        e = rd.BOOM_DIR[j]
        masses += [(rd.M_BOOM_EACH, ox + e * rd.BOOM_COM * math.cos(beta), oz - rd.BOOM_COM * math.sin(beta)),
                   (rd.M_DRUM, ox + e * rd.BOOM_LENGTH * math.cos(beta), oz - rd.BOOM_LENGTH * math.sin(beta))]
    assert abs(sum(m for m, _, _ in masses) - 108.0) < 1e-12
    x_cg = sum(m * x for m, x, _ in masses) / 108.0 - xe
    z_cg = sum(m * z for m, _, z in masses) / 108.0 - ze
    W = 108.0 * LUNAR_G
    theta_trim = (M_v + W * (x_cg - rover.x_cg_ref)) / (rover.k_theta - W * z_cg)
    assert abs(theta_trim - float(rover.static_trim(o["F_body"][..., 2].new_tensor([[np.hypot(F[0, 0], F[0, 2])] * 2]),
                                                    o["beta"]))) < 1e-9
    steady = theta[-180:]                                     # last 3 s, constant depth and load
    dev = np.degrees(np.abs(steady - theta_trim)).max()
    rate = np.degrees(np.abs(_cat(log, "theta_dot")[-180:])).max()
    print(f"[RD-T1] analytic static trim = {math.degrees(theta_trim):.4f} deg (nose-up < 0), "
          f"max |theta - trim| (steady) = {dev:.2e} deg, max |theta_dot| (steady) = {rate:.2e} deg/s")
    # mirrored front/rear contact points: the vertical drum reactions produce no pitching moment, so the analytic
    # trim of a symmetric cut is exactly zero and the cut is a pure heave (non-zero net vertical drum force)
    assert abs(M_v) < 1e-9 and abs(math.degrees(theta_trim)) < 1e-9
    assert float(o["F_net"][0, 2]) > 10.0, "a symmetric cut must load the rover vertically (pure heave)"
    assert dev < 0.01, "pitch must settle on the analytic static trim within 0.01 deg"
    assert rate < 0.01


def test_asymmetric_cobble_nonzero_imu_pitch_and_slip():
    # centreline layout: the rear drum meets the cobble one drum separation (~2.05 m) after the front drum
    rover, log = _run_cut(n_steps=300, cobble_x=0.45, cobble_dx=rd.DRUM_SEPARATION_REF, mult=3.0)
    theta = _cat(log, "theta"); rate = _cat(log, "theta_dot"); slip = _cat(log, "slip"); tip = _cat(log, "tip_margin")
    fx_drum = _cat(log, "F_x_net_drum_frame")
    peak_th, peak_rate = math.degrees(np.abs(theta).max()), math.degrees(np.abs(rate).max())
    print(f"\n[RD-T2] peak |theta| = {peak_th:.3f} deg, peak |theta_dot| = {peak_rate:.3f} deg/s, "
          f"slip in [{slip.min():.4f}, {slip.max():.4f}], min tip margin = {tip.min():.3f}, "
          f"peak |net F_x| (drum frame) = {np.abs(fx_drum).max():.1f} N, distance = {float(rover.x[0]):.3f} m")
    # Threshold 0.15 deg: with the RASSOR 2.0 opposing front/rear drums on the centreline, the counter-rotating drum
    # pair cancels the net horizontal force and the static pitching moment of a symmetric cut exactly; a front-drum
    # cobble only perturbs one drum of a mirrored pair carried by a 50/50-loaded chassis, so the excited pitch
    # (0.421 deg on this trace) is small. This is a model-response gate (non-zero cobble pitch excitation), not an
    # IMU-detectability claim.
    assert peak_th > 0.15
    assert peak_rate > 1.0
    assert np.all(slip >= 0.0) and np.all(slip <= 1.0)
    assert slip.max() > 0.0
    assert np.all(np.isfinite(tip))
    assert np.abs(fx_drum).max() > 1.0, "asymmetric cobble must break the horizontal cancellation"
    # the asymmetric encounter is genuinely different from the symmetric cut
    _, log_sym = _run_cut(n_steps=300)
    assert np.abs(theta - _cat(log_sym, "theta")).max() > math.radians(0.1)

    # the benchmark environment feeds the real (non-zero) IMU pitch/rate into the observations
    from geocryo_robot import run_paper_benchmarks as rpb
    from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=rpb.DEVICE)
    ref = sm.compute_bts(torch.tensor(77.2, device=rpb.DEVICE), torch.tensor(0.03, device=rpb.DEVICE))
    sc = rpb.generate_stressing_psr_scenarios(50)[26:28]
    r = rpb.evaluate_batch(sc, "fixed_conservative", sm, ref, rpb.REGIMES[1], trace_env=0)
    tr = r["trace"]
    p_true, p_meas = np.array(tr["pitch_deg"]), np.array(tr["imu_pitch_meas_deg"])
    print(f"[RD-T2] benchmark env: peak |pitch| = {np.abs(p_true).max():.3f} deg, "
          f"IMU meas-true RMS = {np.sqrt(np.mean((p_meas - p_true) ** 2)):.3f} deg")
    assert np.abs(p_true).max() > 0.05, "closed-loop IMU pitch must not be hardcoded to zero"
    assert np.corrcoef(p_true, p_meas)[0, 1] > 0.5, "IMU measurement must track the true pitch"


def test_electrical_power_model_and_633w_budget():
    # cutting at 45 mm, 14 rad/s
    _, log = _run_cut(n_steps=240)
    o = log[-1]
    P_elec = float(o["P_elec"][0])
    expect = (float(o["P_drum_mech"][0]) / rd.ETA_DRIVE + float(o["P_boom_mech"][0]) / rd.ETA_BOOM
              + float(o["P_mob_mech"][0]) / rd.ETA_MOB + rd.P_BASE)
    drum = float((o["tau_drum"][0] * o["omega_act"][0]).abs().sum())
    print(f"\n[RD-T3] cutting: P_elec = {P_elec:.1f} W (drums {drum:.1f} W mech, boom "
          f"{float(o['P_boom_mech'][0]):.2f} W, mobility {float(o['P_mob_mech'][0]):.2f} W, base {rd.P_BASE} W)")
    assert math.isfinite(P_elec) and P_elec > rd.P_BASE
    assert abs(P_elec - expect) < 1e-9
    assert abs(float(o["P_drum_mech"][0]) - drum) < 1e-9 and drum > 0.0

    # stall (coupled chain): drum 2 meets a resisting torque of 2x the 150 N m stall limit. Its reaction pushes
    # the rover forward (s = 0, full feed), so it stalls: omega_2 = 0 and its mechanical work is exactly 0 W.
    # (A simultaneous stall of BOTH drums is not reachable in the coupled model: the two stall-level vertical
    # reactions, 2 x 116 N, exceed the 175 N lunar weight, the wheels unload, s -> 1 and the feed vanishes.)
    P_one = torch.tensor([[88.0, 2.0 * rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS]], dtype=torch.float64)
    _, log_s = _run_cut(n_steps=60, P_override=P_one)
    for o in log_s:
        assert bool(o["stalled"][0, 1]) and not bool(o["stalled"][0, 0])
        assert float(o["omega_act"][0, 1]) == 0.0
        assert float((o["tau_drum"][0, 1] * o["omega_act"][0, 1]).abs()) == 0.0
        drum1 = float((o["tau_drum"][0, 0] * o["omega_act"][0, 0]).abs())
        assert abs(float(o["P_drum_mech"][0]) - drum1) < 1e-9
        assert float(o["P_elec"][0]) >= rd.P_BASE
    # both drums stalled (omega = 0 from the motor law) through the rigid-body/power step
    rover = rd.RoverDynamics(1, dtype=torch.float64)
    P_cap = torch.full((1, 2), rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS, dtype=torch.float64)   # tau = 150 N m
    for _ in range(30):
        o2 = rover.step(P_cap, torch.zeros(1, 2, dtype=torch.float64), torch.full((1,), 0.02, dtype=torch.float64),
                        V_CMD, DT, slip=torch.zeros(1, dtype=torch.float64))
        assert float(o2["P_drum_mech"][0]) == 0.0
        assert float(o2["P_elec"][0]) >= rd.P_BASE
    print(f"[RD-T3] stall: drum-2 stalled P_drum_mech = {float(log_s[-1]['P_drum_mech'][0]):.1f} W (drum 1 only), "
          f"both stalled P_drum_mech = {float(o2['P_drum_mech'][0])} W, P_elec = {float(o2['P_elec'][0]):.2f} W")

    # 633 W budget exceedance statistics
    logger = rd.PowerBudgetLogger(1)
    series = _cat(log, "P_elec")
    for p in series:
        logger.update(torch.tensor([p]))
    s = logger.summary()
    frac = float(s["frac_steps_over_633W"][0])
    print(f"[RD-T3] mean {float(s['P_elec_mean_W'][0]):.1f} W, peak {float(s['P_elec_peak_W'][0]):.1f} W, "
          f"fraction of steps > 633 W = {frac:.3f}")
    assert 0.0 <= frac <= 1.0
    # the logger accumulates in float32 (count / n); reproduce that arithmetic exactly
    expect_frac = float(torch.tensor(float(np.sum(series.astype(np.float32) > 633.0))) / len(series))
    assert abs(frac - expect_frac) < 1e-12
    assert abs(float(s["P_elec_peak_W"][0]) - series.max()) < 1e-3


def test_multibody_crosscheck_json_valid():
    assert os.path.exists(JSON_PATH), "run scripts/multibody_crosscheck.py first"
    with open(JSON_PATH) as f:
        J = json.load(f)
    eng = J["engine"]
    assert eng["name"] in ("MuJoCo", "Isaac Lab / PhysX 5")
    assert isinstance(eng["version"], str) and len(eng["version"]) > 0
    if eng["name"] == "MuJoCo":
        import mujoco
        assert eng["version"] == mujoco.__version__
        assert "PhysX" not in json.dumps(J["engine"])
    assert abs(J["model"]["total_mass_kg"] - 108.0) <= 0.1
    assert abs(J["model"]["gravity_m_s2"] - 1.62) < 1e-9
    assert set(J["trajectories"]) == {"A_regime1_cobble_emergency_retraction", "B_regime2_sustained_warm_rim_cut"}
    for name, tj in J["trajectories"].items():
        for variant, c in tj["multibody"].items():
            for v in (c["pitch_rmse_deg"], c["net_horizontal_reaction"]["wheel_ground_horizontal_reaction_rmse_N"],
                      c["wheel_slip"]["rmse"], c["pitch_rate_rmse_deg_s"], c["tip_over_margin_min"]["batched"],
                      c["tip_over_margin_min"]["multibody"]):
                assert math.isfinite(v), (name, variant)
            assert c["pitch_peak_abs_deg"]["batched"] > 0.05 and c["pitch_peak_abs_deg"]["multibody"] > 0.05
            assert c["pitch_excitation_nonzero"]["batched"] and c["pitch_excitation_nonzero"]["multibody"]
            # metrics recomputed from the stored traces must match the reported ones
        tr = tj["traces"]
        pb, pm = np.array(tr["pitch_deg_batched"]), np.array(tr["pitch_deg_multibody_yaw_locked"])
        assert abs(np.sqrt(np.mean((pb - pm) ** 2)) - tj["multibody"]["yaw_locked"]["pitch_rmse_deg"]) < 1e-9
        print(f"\n[RD-T4] {name}: yaw-locked pitch RMSE {tj['multibody']['yaw_locked']['pitch_rmse_deg']:.3f} deg, "
              f"r = {tj['multibody']['yaw_locked']['pitch_pearson_r']:.3f}; free 6-DOF RMSE "
              f"{tj['multibody']['free_6dof']['pitch_rmse_deg']:.3f} deg")


@pytest.mark.parametrize("path", [FIG_ISO, FIG_SIDE])
def test_3d_renders_exist_and_nonblank(path):
    if not os.path.isfile(os.path.join(ROOT, "paper", "main.tex")):
        pytest.skip("Manuscript source omitted from public code-only release")
    from PIL import Image
    assert os.path.exists(path), path
    img = Image.open(path)
    w, h = img.size
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    print(f"\n[RD-T5] {os.path.basename(path)}: {w}x{h}, RGB std = {rgb.std():.2f}")
    assert w >= 1200 and h >= 800
    assert rgb.std() > 15.0


def test_substep_cutting_model_consistent_and_convergent():
    """The plant re-evaluates the pitch/heave-coupled cut depths, planar-wedge resultants and drum motor at
    every rover integration sub-step (RoverDynamics.step(cut=...)). (a) With one sub-step and a constant boom depth it must
    reproduce the per-control-step hold model exactly (float64); (b) the pitch trajectory must converge as the sub-step
    shrinks (Regime 2 control step, deep cut, nose-down transient); (c) the step-mean bookkeeping must be consistent:
    excavated depth only where the step-mean drum speed exceeds OMEGA_MIN_EXC, and drum shaft power = mean(tau omega)."""
    B = 6
    g = torch.Generator().manual_seed(1)
    coh = 3000.0 + 20000.0 * torch.rand(B, 2, generator=g, dtype=torch.float64)
    rho = torch.full((B, 2), RHO, dtype=torch.float64)
    fee = lambda f: compute_cutting_force_vectorized(60.0, 20.0, 38.0, coh, rho, f, gravity=LUNAR_G)[0]
    om = torch.tensor([14.0, 14.0, 0.0, 14.0, 7.0, 20.0], dtype=torch.float64)
    dep = torch.tensor([0.02, 0.03, 0.035, 0.045, 0.05, 0.0], dtype=torch.float64)
    h = torch.zeros(B, 2, dtype=torch.float64)
    for dt in (1.0 / 60.0, 0.05):
        P1 = rd.RoverDynamicsParams()
        P1.max_substep = 1.0
        a = rd.RoverDynamics(B, dtype=torch.float64, params=P1)
        b = rd.RoverDynamics(B, dtype=torch.float64, params=P1)
        err = 0.0
        for _ in range(40):
            face = torch.clamp(a.drum_cut_depths(dep) + h, min=0.0)
            oa = a.step_from_wedge(fee(face), om, dep, V_CMD, dt, face_depth=face)
            ob = b.step_from_wedge(None, om, dep, V_CMD, dt, cut={"wedge_fn": fee, "h_ahead": h, "depth_old": dep})
            for k in ("theta", "theta_dot", "v_act", "x", "N_front", "N_rear", "P_drum_mech", "P_elec", "F_body",
                      "tau_drum", "omega_act"):
                err = max(err, float((oa[k] - ob[k]).abs().max()))
            assert torch.equal(oa["stalled"], ob["stalled"]) and torch.equal(oa["dragged"], ob["dragged"])
        print(f"\n[RD-T6] dt {dt:.4f} s, one sub-step: max |hold - sub-step model| over 40 steps = {err:.2e}")
        assert err == 0.0
    traj = {}
    for ms in (2.0, 1.0, 0.25):
        P = rd.RoverDynamicsParams()
        P.max_substep = ms * 1e-3
        r = rd.RoverDynamics(1, dtype=torch.float64, params=P)
        c1 = torch.tensor([[9000.0, 9000.0]], dtype=torch.float64)
        w = lambda f: compute_cutting_force_vectorized(60.0, 20.0, 38.0, c1, rho[:1], f, gravity=LUNAR_G)[0]
        d_prev, th = torch.zeros(1, dtype=torch.float64), []
        for k in range(60):
            d = torch.full((1,), min(0.04, 0.04 * (k + 1) / 10), dtype=torch.float64)
            o = r.step_from_wedge(None, torch.full((1,), 14.0, dtype=torch.float64), d, 0.06, 0.05,
                                  cut={"wedge_fn": w, "h_ahead": torch.zeros(1, 2, dtype=torch.float64), "depth_old": d_prev})
            d_prev = d
            th.append(float(o["theta"][0]))
            exc_ok = torch.where(o["omega_act_mean"] > rd.OMEGA_MIN_EXC, torch.ones_like(o["d_exc"]), o["d_exc"] == 0.0)
            assert bool(exc_ok.all()) and bool((o["d_exc"] <= o["d_cut_mean"] + 1e-15).all())
            assert abs(float(o["P_drum_mech"][0]) - float(o["P_drum_mech_d"].sum())) < 1e-9
        traj[ms] = np.asarray(th)
    e2, e1 = (float(np.abs(traj[m] - traj[0.25]).max()) for m in (2.0, 1.0))
    print(f"[RD-T6] pitch error vs 0.25 ms sub-steps over 3 s: 2 ms {e2:.2e} rad, 1 ms {e1:.2e} rad")
    assert e1 < e2 < 1e-4
