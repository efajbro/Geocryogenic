"""
Verification gates: continuous MHE-P baseline (3d), receding-horizon MPC (7), the instant-reaction
QP-CBF torque barrier, and the completeness of the full coupled Gate 5 benchmark + paired statistics.
"""
import json
import math
import os
import sys
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.env import excavation_interface as xi
from geocryo_robot.brain.safety_shield import (
    ContinuousMHEPController, ContinuousMHEPParams, RecedingHorizonMPC, RecedingHorizonMPCParams,
    TorqueResistanceObserver, TorqueThermalQPCBF, TorqueThermalCBFParams,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "benchmarks", "results")
DEVICE = "cpu"
KKT_TOL = 1e-9

MAIN_KEYS = ["fixed_conservative", "pid_feedback", "rppo_heuristic_shield", "ppo_non_recurrent", "rppo_mhe_qpcbf",
             "cbf_rppo_mhe_qpcbf", "oracle_rule", "receding_horizon_mpc"]
ABL_KEYS = ["rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe", "rppo_continuous_mhe_p",
            "fixed_nominal_qpcbf", "rppo_truestate_qpcbf"]
LEARNED = {"rppo_heuristic_shield", "ppo_non_recurrent", "rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf", "receding_horizon_mpc",
           "rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe", "rppo_continuous_mhe_p",
           "rppo_truestate_qpcbf"}


def _rpb():
    from geocryo_robot import run_paper_benchmarks as rpb
    return rpb


# ---------------------------------------------------------------------------
#  1. Continuous MHE-P (3d) is smooth, monotone and switch-free
# ---------------------------------------------------------------------------

def test_continuous_mhe_controller_is_smooth():
    rpb = _rpb()
    for rid in (1, 2):
        T_safe = xi.REGIMES[rid]["T_safe"]
        ctl = ContinuousMHEPController(ContinuousMHEPParams(
            T_safe=T_safe, T_band=rpb.MHEP_T_BAND_K, tau_safe=xi.TAU_SAFE, tau_band=rpb.MHEP_TAU_BAND_NM,
            d_dot_min=xi.D_DOT_MIN, d_dot_max=xi.D_DOT_MAX, omega_max=xi.OMEGA_MAX))
        T_hat = torch.arange(T_safe - 25.0, T_safe + 5.0 + 1e-9, 0.5, dtype=torch.float64)
        assert len(T_hat) == 61
        for omega_nom in (4.0, 14.0, 24.0):
            om_nom = torch.full_like(T_hat, omega_nom)
            omega, _, _ = ctl.command(om_nom, torch.zeros_like(T_hat), T_hat, torch.zeros_like(T_hat))
            steps = torch.diff(omega)
            assert bool((steps <= 1e-12).all()), "omega(T_hat) must be monotonically non-increasing"
            max_jump = float(steps.abs().max())
            assert max_jump < 0.10 * omega_nom, f"max adjacent jump {max_jump:.4f} >= 0.1 omega_nom"
            # full speed below the band, exactly zero at and above T_safe, strictly inside (no binary switch)
            assert torch.allclose(omega[T_hat <= T_safe - rpb.MHEP_T_BAND_K], om_nom[T_hat <= T_safe - rpb.MHEP_T_BAND_K])
            assert bool((omega[T_hat >= T_safe] == 0.0).all())
            inside = (T_hat > T_safe - rpb.MHEP_T_BAND_K) & (T_hat < T_safe)
            assert bool(((omega[inside] > 0) & (omega[inside] < omega_nom)).all())
            assert int(torch.unique(omega).numel()) >= 30, "continuous map takes many distinct values"
        # torque channel: continuous, monotone retraction reaching d_dot_min at tau_m >= tau_safe
        tau = torch.arange(80.0, 140.0 + 1e-9, 0.5, dtype=torch.float64)
        _, d_dot, _ = ctl.command(torch.full_like(tau, 14.0), torch.full_like(tau, xi.D_DOT_MAX),
                                  torch.full_like(tau, T_safe - 30.0), tau)
        assert bool((torch.diff(d_dot) <= 1e-12).all())
        assert float(torch.diff(d_dot).abs().max()) < 0.10 * (xi.D_DOT_MAX - xi.D_DOT_MIN)
        assert torch.allclose(d_dot[tau >= xi.TAU_SAFE], torch.full_like(d_dot[tau >= xi.TAU_SAFE], xi.D_DOT_MIN))
        assert torch.allclose(d_dot[tau <= xi.TAU_SAFE - rpb.MHEP_TAU_BAND_NM],
                              torch.full_like(d_dot[tau <= xi.TAU_SAFE - rpb.MHEP_TAU_BAND_NM], xi.D_DOT_MAX))
        print(f"\n[MPC-T1] regime {rid}: T_safe {T_safe} K, omega(T_hat) max step / omega_nom = "
              f"{0.5 / rpb.MHEP_T_BAND_K:.4f} (< 0.10), d_dot(tau_m) continuous to d_dot_min at {xi.TAU_SAFE} N m")


# ---------------------------------------------------------------------------
#  2. Receding-horizon MPC: constraints, box limits, compute time
# ---------------------------------------------------------------------------

def test_mpc_constraints_and_compute_timing():
    rpb = _rpb()
    mc = xi.controller_model_constants(DEVICE)
    dt = xi.REGIMES[1]["dt"]
    T_safe = xi.REGIMES[1]["T_safe"]
    p = RecedingHorizonMPCParams(N_p=rpb.MPC_HORIZON, tau_safe=xi.TAU_SAFE, k_unc=xi.K_UNC, T_safe=T_safe,
                                 kappa_T=mc["kappa_T"], d_dot_min=xi.D_DOT_MIN, d_dot_max=xi.D_DOT_MAX,
                                 omega_max=xi.OMEGA_MAX, d_max=xi.D_MAX, boom_tau=xi.BOOM_TAU, w_rate=rpb.MPC_RATE_WEIGHT)
    assert p.N_p == 5
    # env 0: torque-constrained (d_cap ~ 41 mm, nominal plunges to 60 mm)
    # env 1: thermal-constrained (T_hat 0.3 K below T_safe, full drum speed requested)
    # env 2: both;  env 3: unconstrained (nominal must be reproduced)
    d0 = torch.tensor([0.040, 0.030, 0.045, 0.020], dtype=torch.float64)
    c = torch.tensor([12000.0, 9000.0, 11000.0, 3000.0], dtype=torch.float64)
    sig = torch.tensor([2.0, 1.0, 1.5, 1.0], dtype=torch.float64)
    T_hat = torch.tensor([120.0, T_safe - 0.3, T_safe - 0.5, 110.0], dtype=torch.float64)
    d_nom = torch.tensor([0.060, 0.030, 0.060, 0.020], dtype=torch.float64)
    om_nom = torch.tensor([14.0, 24.0, 24.0, 12.0], dtype=torch.float64)
    mpc = RecedingHorizonMPC(4, p, dt, mc["k_c"], mc["k_g"], mc["rho_nominal"])
    t0 = time.perf_counter()
    d_dot, omega, info = mpc.step(d0, c, sig, T_hat, d_nom, om_nom)
    ms_per_step = (time.perf_counter() - t0) * 1e3 / 4
    assert not bool(info["infeasible"].any()) and not bool(info["solver_failure"].any())
    assert torch.isfinite(d_dot).all() and torch.isfinite(omega).all()
    assert bool(((d_dot >= p.d_dot_min - 1e-12) & (d_dot <= p.d_dot_max + 1e-12)).all())
    assert bool(((omega >= -1e-12) & (omega <= p.omega_max + 1e-12)).all())
    for i in range(4):
        x = mpc.x_warm[i]
        assert x is not None and x.shape == (2 * p.N_p,)
        dpred, tau, T = mpc.predict(x, float(d0[i]), float(c[i]), float(T_hat[i]))
        assert float((tau + p.k_unc * float(sig[i]) - p.tau_safe).max()) <= 1e-3, "torque constraint"
        assert float((T - p.T_safe).max()) <= 1e-3, "thermal constraint"
        assert float(dpred.min()) >= -1e-3 and float(dpred.max()) <= p.d_max + 1e-3, "depth limits"
        assert np.all(x[:p.N_p] >= p.d_dot_min - 1e-9) and np.all(x[:p.N_p] <= p.d_dot_max + 1e-9)
        assert np.all(x[p.N_p:] >= -1e-9) and np.all(x[p.N_p:] <= p.omega_max + 1e-9)
    # the constraints are genuinely active where intended (non-vacuous test)
    assert bool(info["torque_active"][0]) and bool(info["thermal_active"][1])
    assert bool(info["torque_active"][2] | info["thermal_active"][2])
    assert float(omega[1]) < float(om_nom[1]) - 1.0, "thermal constraint must throttle the drum"
    assert not bool(info["torque_active"][3]) and not bool(info["thermal_active"][3])
    solve_ms = np.asarray(mpc.solve_ms)
    assert np.all(np.isfinite(solve_ms)) and np.all(solve_ms > 0) and math.isfinite(ms_per_step) and ms_per_step > 0
    print(f"\n[MPC-T2] MPC N_p={p.N_p}: u0 = {[(round(float(a), 4), round(float(b), 3)) for a, b in zip(d_dot, omega)]}; "
          f"ms/step {ms_per_step:.3f}, per-solve ms {solve_ms.round(3).tolist()}, "
          f"max accepted violation {mpc.max_accepted_violation:.2e}")


def test_mpc_thermal_rate_limit_matches_qpcbf(monkeypatch):
    """The MPC enforces the thermal barrier condition of the QP-CBF, heating rate <= gamma_T (T_safe - T),
    at every predicted step, with a correct analytic Jacobian, and never allows more heating than the plain bound T <= T_safe."""
    import scipy.optimize
    mc = xi.controller_model_constants(DEVICE)
    real, jac_err = scipy.optimize.minimize, []

    def checked(fun, x0, **kw):
        con = kw["constraints"][0]
        x = np.asarray(x0, float) + 1e-3
        J, h = con["jac"](x), 1e-6
        fd = np.stack([(con["fun"](x + h * e) - con["fun"](x - h * e)) / (2 * h) for e in np.eye(len(x))], axis=1)
        jac_err.append(float(np.abs(J - fd).max() / max(1.0, np.abs(fd).max())))
        return real(fun, x0, **kw)

    monkeypatch.setattr(scipy.optimize, "minimize", checked)
    n = 40
    g = torch.Generator().manual_seed(3)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g, dtype=torch.float64)
    n_active = 0
    for reg in (1, 2):
        dt, T_safe = xi.REGIMES[reg]["dt"], xi.REGIMES[reg]["T_safe"]
        p = RecedingHorizonMPCParams(tau_safe=xi.TAU_SAFE, k_unc=xi.K_UNC, T_safe=T_safe, gamma_T=xi.GAMMA_T,
                                     kappa_T=mc["kappa_T"], d_max=xi.D_MAX, boom_tau=xi.BOOM_TAU)
        mpc = RecedingHorizonMPC(n, p, dt, mc["k_c"], mc["k_g"], mc["rho_nominal"])
        d0, c, T_hat = r(0.005, 0.03), r(3000.0, 9000.0), T_safe - r(0.0, 4.0)        # torque-feasible states
        _, _, info = mpc.step(d0, c, torch.ones(n, dtype=torch.float64), T_hat, r(0.01, 0.05),
                              torch.full((n,), 14.0, dtype=torch.float64))
        assert not bool(info["infeasible"].any()) and not bool(info["solver_failure"].any())
        for i in range(n):
            _, tau, T = mpc.predict(mpc.x_warm[i], float(d0[i]), float(c[i]), float(T_hat[i]))
            T_k = np.concatenate([[float(T_hat[i])], T[:-1]])
            rate = np.diff(np.concatenate([[float(T_hat[i])], T])) / dt
            assert float((rate - p.gamma_T * (T_safe - T_k)).max()) <= 1e-5, "thermal approach-rate limit"
            assert float(T.max()) <= T_safe + 1e-6
        n_active += int(info["thermal_active"].sum())
    assert n_active > n, "the limit is active on most states near T_safe (non-vacuous test)"
    assert jac_err and max(jac_err) < 1e-5, max(jac_err)


# ---------------------------------------------------------------------------
#  3. Upgraded QP-CBF: same-step reaction to a raw torque spike, KKT intact
# ---------------------------------------------------------------------------

def _qp(n, T_safe=155.0):
    mc = xi.controller_model_constants(DEVICE)
    obs = TorqueResistanceObserver(n, k_c=mc["k_c"], k_g=mc["k_g"], rho_nom=mc["rho_nominal"], dt=1.0 / 60.0,
                                   device=DEVICE)
    qp = TorqueThermalQPCBF(n, TorqueThermalCBFParams(
        tau_safe=xi.TAU_SAFE, k_unc=xi.K_UNC, gamma_tau=xi.GAMMA_TAU, T_safe=T_safe, gamma_T=xi.GAMMA_T,
        kappa_T=mc["kappa_T"], d_dot_min=xi.D_DOT_MIN, d_dot_max=xi.D_DOT_MAX, omega_max=xi.OMEGA_MAX),
        dt=1.0 / 60.0, device=DEVICE)
    return qp, obs


def _assert_kkt(qp, u, info, tol=KKT_TOL):
    k = qp.verify_kkt(u, info)
    assert float(k["dual_min"]) >= 0.0, "lambda >= 0"
    assert float(k["primal_max_violation"]) <= tol
    assert float(k["stationarity_max"]) <= tol
    assert float(k["complementarity_max"]) <= tol
    return k


def test_upgraded_qpcbf_instant_cobble_reaction():
    # (a) step 0 of a cobble: fresh observer (c_hat = prior 5 kPa, sigma_tau = 0: the 0.25 s LS window has not
    #     seen the spike), raw torque 135 N m > tau_safe, nominal command keeps plunging
    n = 3
    qp, obs = _qp(n)
    d = torch.tensor([0.040, 0.050, 0.030])
    c_hat, sigma = obs.c_hat.clone(), obs.sigma.clone()
    assert torch.allclose(c_hat, torch.full((n,), 5000.0)) and float(sigma.abs().max()) == 0.0
    tau_pred = obs.tau_pred(d, c_hat) + qp.p.k_unc * sigma
    assert float(tau_pred.max()) < 70.0, "observer-based torque bound is still low (no spike seen)"
    T_hat = torch.full((n,), 120.0)
    u_nom = torch.tensor([[0.05, 14.0], [0.02, 20.0], [0.0, 10.0]])
    tau_m = torch.full((n,), 135.0)
    u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs, tau_meas=tau_m)
    assert bool(info["feasible"].all()), "the spike is answered by the QP itself, not by the emergency fallback"
    assert bool((u[:, 0] < 0).all()), f"immediate retraction required on the spike step, got d_dot {u[:, 0].tolist()}"
    assert bool(info["torque_active"].all()) and bool(info["torque_meas_branch"].all())
    assert torch.allclose(info["h_tau"], torch.full((n,), xi.TAU_SAFE - 135.0, dtype=torch.float64))
    k = _assert_kkt(qp, u, info)
    # the Gate 4 barrier (no tau_m) would still plunge on this step: this is the 0.25 s lag being removed
    u_old, _ = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs)
    assert bool((u_old[:, 0] >= 0).all())
    print(f"\n[MPC-T3] tau_m = 135 N m, c_hat = 5 kPa: d_dot upgraded {u[:, 0].tolist()} vs Gate-4 {u_old[:, 0].tolist()}; "
          f"KKT dual_min {float(k['dual_min']):.1e} primal {float(k['primal_max_violation']):.1e} "
          f"stat {float(k['stationarity_max']):.1e} compl {float(k['complementarity_max']):.1e}")

    # (b) Gate 4 KKT on 1000 randomized states WITH the measured-torque term (tau_m ~ U(0, 200) N m)
    N = 1000
    qp, obs = _qp(N)
    g = torch.Generator().manual_seed(11)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(N, generator=g)
    d, c_hat, sigma, T_hat = r(0.0, 0.06), r(1000.0, 40000.0), r(0.0, 30.0), r(100.0, 170.0)
    u_nom = torch.stack([r(-0.15, 0.10), r(0.0, 30.0)], dim=1)
    tau_m = r(0.0, 200.0)
    u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs, tau_meas=tau_m)
    f = info["feasible"]
    assert int(f.sum()) >= 200 and int(info["torque_meas_branch"][f].sum()) > 50
    assert int(info["torque_active"].sum()) > 0 and int(info["thermal_active"].sum()) > 0
    k = _assert_kkt(qp, u, info)
    spike = f & (tau_m >= xi.TAU_SAFE)
    assert bool((u[spike, 0] < 0).all()), "every feasible state with tau_m >= tau_safe retracts"
    # infeasible states fall back to the deterministic emergency retract
    assert bool((u[~f, 0] == xi.D_DOT_MIN).all()) and bool((u[~f, 1] == 0.0).all())

    # (c) 601 x 601 global-optimality check of the upgraded QP
    M = 60
    qp, obs = _qp(M)
    g = torch.Generator().manual_seed(5)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(M, generator=g)
    d, c_hat, sigma, T_hat = r(0.0, 0.06), r(1000.0, 40000.0), r(0.0, 30.0), r(100.0, 170.0)
    u_nom = torch.stack([r(-0.15, 0.10), r(0.0, 30.0)], dim=1)
    u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs, tau_meas=r(0.0, 200.0))
    p = qp.p
    dd = torch.linspace(p.d_dot_min, p.d_dot_max, 601, dtype=torch.float64)
    om = torch.linspace(0.0, p.omega_max, 601, dtype=torch.float64)
    U = torch.stack(torch.meshgrid(dd, om, indexing="ij"), -1).reshape(-1, 2)
    checked = 0
    for kk in info["feasible"].nonzero(as_tuple=True)[0].tolist():
        Gk, hk, un = info["G"][kk], info["h"][kk], info["u_nom"][kk]
        feas = ((U @ Gk.T) <= hk + 1e-12).all(-1)
        if feas.sum() < 10:
            continue
        best = (0.5 * (qp.W * (U - un) ** 2).sum(-1))[feas].min()
        c_qp = 0.5 * (qp.W * (info["u64"][kk] - un) ** 2).sum()
        assert c_qp <= best + 1e-9
        checked += 1
    assert checked >= 20
    print(f"[MPC-T3] randomized: {int(f.sum())}/{N} feasible, measured-branch active "
          f"{int(info['torque_meas_branch'].sum())}/{M} in the grid set; 601x601 grid optimality on {checked} problems")

    # (d) plant level: ExcavationPlant.qp_filter feeds the raw torque sensor of the same step
    from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
    rpb = _rpb()
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=DEVICE)
    ref = sm.compute_bts(torch.tensor(77.2), torch.tensor(0.03))
    sc = rpb.generate_stressing_psr_scenarios(50)[:2]
    plant = xi.ExcavationPlant(xi.scenario_tensors(sc, sm, ref, DEVICE), xi.REGIMES[1], sm, ref, DEVICE)
    plant.depth = torch.full((2,), 0.04)
    s = plant.sense()
    s["meas"]["torque"][:, 0] = torch.tensor([135.0, 20.0])
    u, info = plant.qp_filter(torch.tensor([[0.05, 14.0], [0.05, 14.0]]))
    assert float(u[0, 0]) < 0 and bool(info["torque_meas_branch"][0]) and bool(info["torque_active"][0])
    # a low raw torque (20 N m) leaves the torque barrier inactive and the nominal plunge untouched
    assert not bool(info["torque_active"][1]) and float(u[1, 0]) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
#  4. Full coupled benchmark JSONs complete, fresh, NaN-free
# ---------------------------------------------------------------------------

def _load_strict(path):
    bad = []
    with open(path) as f:
        data = json.load(f, parse_constant=lambda c: bad.append(c) or float("nan"))
    assert not bad, f"{os.path.basename(path)} contains non-finite constants {set(bad)}"
    return data


def _walk_numbers(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk_numbers(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk_numbers(v, f"{path}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


# The benchmark JSONs of the learned-policy study are not distributed with this code.
@pytest.mark.skip(reason="learned-policy benchmark JSONs not distributed")
def test_full_benchmark_json_complete_and_no_nans():
    files = {n: os.path.join(RES, n) for n in ("gate5_baseline_comparison.json", "regime2_thermal_stress.json",
                                               "paired_stats.json")}
    sources = [os.path.join(ROOT, p) for p in ("run_paper_benchmarks.py", "brain/safety_shield.py",
                                               "env/excavation_interface.py")]
    newest_src = max(os.path.getmtime(p) for p in sources)
    data = {}
    for n, path in files.items():
        assert os.path.isfile(path), path
        assert os.path.getmtime(path) >= newest_src, f"{n} is older than its sources (stale)"
        d = _load_strict(path)
        assert d.get("pillar") == 3 and d.get("enable_rover_dynamics") is True
        assert d["generated_unix"] >= newest_src - 1.0
        time.strptime(d["generated_utc"], "%Y-%m-%dT%H:%M:%SZ")
        nonfinite = [p for p, v in _walk_numbers(d) if not math.isfinite(v)]
        assert not nonfinite, f"{n}: non-finite values at {nonfinite[:5]}"
        data[n] = d
    for tex in ("table_controller_comparison.tex", "table_regime2_comparison.tex", "table_ablations.tex",
                "table_paired_stats.tex"):
        assert os.path.getmtime(os.path.join(RES, tex)) >= newest_src, f"{tex} stale"

    rover_keys = ("P_elec_mean_W", "P_elec_peak_W", "frac_steps_over_633W", "pitch_peak_deg", "slip_mean",
                  "tip_margin_min", "wheel_liftoff_episodes")
    metric_keys = ("throughput_mean_g_s", "specific_energy_mean_J_g", "volatile_loss_mean_pct", "escaped_water_mean_mg",
                   "T_surface_max_K", "P_vapor_max_Pa", "stall_steps_per_50_scenarios", "interventions_mean_per_episode",
                   "success_rate_pct", "p_fail_upper_95pct")
    for n in ("gate5_baseline_comparison.json", "regime2_thermal_stress.json"):
        d = data[n]
        main = {c["controller_key"]: c for c in d["controllers"]}
        abl = {c["controller_key"]: c for c in d["ablations"]["controllers"]}
        assert list(main) == MAIN_KEYS, f"{n}: main controllers {list(main)}"
        assert list(abl) == ABL_KEYS, f"{n}: ablations {list(abl)}"
        for key, c in {**main, **abl}.items():
            for m in metric_keys:
                assert m in c, f"{n} {key}: {m} missing"
            for m in rover_keys:
                assert m in c["rover_dynamics"], f"{n} {key}: rover metric {m} missing"
            cp = c["compute"]
            assert cp["ms_per_step_mean"] > 0 and cp["ms_per_step_p95"] > 0 and c["ms_per_step"] > 0
            # no cherry-picking: every learned controller evaluated with all 3 seeds on all 50 scenarios
            if key in LEARNED:
                assert c["n_policy_seeds"] == 3 and c["n_episodes"] == 150
                assert [s["seed"] for s in c["per_seed"]] == [42, 43, 44]
            else:
                assert c["n_episodes"] == 50
        mp = main["receding_horizon_mpc"]["compute"]
        assert mp["mpc_solve_ms_mean"] > 0 and mp["mpc_solve_ms_p95"] >= mp["mpc_solve_ms_mean"] * 0.5
    timing = data["gate5_baseline_comparison.json"]["compute_timing_single_env"]["controllers"]
    assert set(timing) == set(MAIN_KEYS + ABL_KEYS)

    ps = data["paired_stats.json"]
    comps = ["pid_feedback", "rppo_heuristic_shield", "rppo_depth_speed_heuristic", "rppo_depth_speed_heuristic_mhe",
             "rppo_continuous_mhe_p", "ppo_non_recurrent", "fixed_nominal_qpcbf", "rppo_truestate_qpcbf", "oracle_rule",
             "receding_horizon_mpc"]
    wanted = {"regime1": ["stall_steps", "throughput_g_s", "P_elec_mean_W"],
              "regime2": ["stall_steps", "escaped_water_mg", "T_surface_max_K", "throughput_g_s", "P_elec_mean_W"]}
    assert set(ps["references"]) == {"rppo_mhe_qpcbf", "cbf_rppo_mhe_qpcbf"}
    for ref, regs in ps["references"].items():
        for reg, metrics in wanted.items():
            for m in metrics:
                for k in comps:
                    t = regs[reg][m][k]
                    assert t["n_pairs"] == 50 and 0.0 <= t["p_value"] <= 1.0
            for k in comps:
                es = regs[reg]["episode_success"][k]
                mc = es["mcnemar_exact_majority_vote"]
                assert mc["n_pairs"] == 50 and 0.0 <= mc["p_value"] <= 1.0
                assert len(es["mcnemar_exact_per_seed"]) == 3
                assert all(0.0 <= t["p_value"] <= 1.0 for t in es["mcnemar_exact_per_seed"])
                assert 0.0 <= es["wilcoxon_seed_averaged_success_rate"]["p_value"] <= 1.0
    r1 = ps["references"]["rppo_mhe_qpcbf"]["regime1"]
    print("\n[MPC-T4] fresh JSONs (generated", data["gate5_baseline_comparison.json"]["generated_utc"], "); "
          f"R1 stall p (5 vs 7) = {r1['stall_steps']['receding_horizon_mpc']['p_value']:.3g}, "
          f"R1 success McNemar p (5 vs 3d) = "
          f"{r1['episode_success']['rppo_continuous_mhe_p']['mcnemar_exact_majority_vote']['p_value']:.3g}")
