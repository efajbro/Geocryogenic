#!/usr/bin/env python3
"""
GeoCryo-Dig - verification numbers of the sub-step plant, the contact-temperature estimator and the MPC thermal bound.

Writes benchmarks/results/phase4_plant_verification.json (each section merged into the existing file):

  --substep       sub-stepped cutting model (RoverDynamics.step(cut=...)): (a) with one sub-step and a constant boom depth
                  it reproduces the per-control-step hold model (float64, 40 steps, both control periods); (b) pitch
                  trajectory error at 2 ms and 1 ms sub-steps against 0.25 ms (Regime 2 control step, deep cut, 3 s).
                  Same computation as tests/test_rover_dynamics_multibody.py::test_substep_cutting_model_consistent_and_convergent.
  --conservation  bookkeeping of benchmark episodes (noise seed 7): terrain mass removed vs captured payload + spill
                  (float32 terrain), column mass residual (kg/m^2) and energy residual (%), frictional heat vs
                  ETA_CUT x drum mechanical energy. Regime 2 scenario 32 (controllers 2, 4, 1), Regime 1 scenario 26 (4).
  --mpc           controller 7 on Regime 2 scenario 32 (noise seed 7) with the thermal approach-rate limit
                  q_k <= gamma_T (T_safe - T_k), gamma_T = 0.5 1/s (production), and with the plain bound
                  T_{k+1} <= T_safe (identical to gamma_T = 1/dt): fallback share, peak surface temperature, solver failures.
  --estimator     contact-temperature estimate on the held-out scenario seeds 9001 (Regime 1) / 9002 (Regime 2), noise
                  seed 7, controllers 1, 3c and 4 (50 scenarios each): RMSE of the installed 3.0 s affine estimator
                  (ThermocoupleMHE, in the loop) against the true front-face temperature, and of the lag-inversion
                  alternative (affine fit of the inverted reading z_k = (y_k - (1-a) y_{k-1}) / a over N = 30
                  samples), evaluated offline on the same noisy readings.

Run (CPU, one section per process; each section takes < 10 min):
  python3 scripts/phase4_plant_verification.py --substep | --conservation | --mpc | --estimator
"""
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(ROOT))

import numpy as np                                                                                          # noqa: E402
import torch                                                                                                # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(ROOT, "benchmarks", "results", "phase4_plant_verification.json")
SEED = 7


def substep():
    import geocryo_robot.physics.rover_dynamics as rd
    from geocryo_robot.physics.terramechanics import compute_cutting_force_vectorized, LUNAR_G
    B, rho_v = 6, 1600.0
    g = torch.Generator().manual_seed(1)
    coh = 3000.0 + 20000.0 * torch.rand(B, 2, generator=g, dtype=torch.float64)
    rho = torch.full((B, 2), rho_v, dtype=torch.float64)
    fee = lambda f: compute_cutting_force_vectorized(60.0, 20.0, 38.0, coh, rho, f, gravity=LUNAR_G)[0]
    om = torch.tensor([14.0, 14.0, 0.0, 14.0, 7.0, 20.0], dtype=torch.float64)
    dep = torch.tensor([0.02, 0.03, 0.035, 0.045, 0.05, 0.0], dtype=torch.float64)
    h = torch.zeros(B, 2, dtype=torch.float64)
    eq = {}
    for dt, lab in ((1.0 / 60.0, "regime1_dt"), (0.05, "regime2_dt")):
        P1 = rd.RoverDynamicsParams()
        P1.max_substep = 1.0
        a, b = rd.RoverDynamics(B, dtype=torch.float64, params=P1), rd.RoverDynamics(B, dtype=torch.float64, params=P1)
        err = 0.0
        for _ in range(40):
            face = torch.clamp(a.drum_cut_depths(dep) + h, min=0.0)
            oa = a.step_from_wedge(fee(face), om, dep, 0.3, dt, face_depth=face)
            ob_ = b.step_from_wedge(None, om, dep, 0.3, dt, cut={"wedge_fn": fee, "h_ahead": h, "depth_old": dep})
            for k in ("theta", "theta_dot", "v_act", "x", "N_front", "N_rear", "P_drum_mech", "P_elec", "F_body",
                      "tau_drum", "omega_act"):
                err = max(err, float((oa[k] - ob_[k]).abs().max()))
        eq[lab] = err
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
        traj[ms] = np.asarray(th)
    return {"definition": "(a) max |hold model - sub-step model| with one sub-step and constant boom depth over 40 steps of "
                          "6 environments (theta, rates, speed, travel, axle loads, powers, wrench, drum torque/speed), "
                          "float64; (b) max pitch error over 3 s (60 Regime 2 steps, 40 mm cut ramp, 9 kPa) against "
                          "0.25 ms sub-steps",
            "equivalence_max_abs_diff_one_substep": eq,
            "pitch_error_vs_0p25ms_rad": {"2ms": float(np.abs(traj[2.0] - traj[0.25]).max()),
                                          "1ms": float(np.abs(traj[1.0] - traj[0.25]).max())},
            "production_max_substep_s": float(rd.RoverDynamicsParams().max_substep)}


def conservation():
    import run_optionb_benchmark as ob
    import geocryo_robot.env.excavation_interface as xi
    sm, ref = ob.strength()
    out = {}
    for reg, idx, keys in ((2, 32, ("pid_baseline", "mhe_qpcbf", "fixed_conservative")), (1, 26, ("mhe_qpcbf",))):
        for key in keys:
            cap, orig = {}, xi.ExcavationPlant.__init__

            def init(self, *a, **k):
                orig(self, *a, **k)
                cap["p"] = self
                cap["h0"] = self.terrain.h_terrain.double().sum().item()
            xi.ExcavationPlant.__init__ = init
            try:
                t0 = time.time()
                r = ob.evaluate([ob.scenarios(reg)[idx]], key, reg, SEED, sm, ref)
            finally:
                xi.ExcavationPlant.__init__ = orig
            p = cap["p"]
            dh = cap["h0"] - p.terrain.h_terrain.double().sum().item()
            m_terrain = dh * p.terrain.res * p.terrain.res * float(p.rho[0])
            m_cred = float(p.payload.double().sum() + p.spilled_g.double().sum() / 1000.0)
            _, e_pct = p.col.compute_energy_residual()
            out[f"R{reg}_{idx}_{key}"] = {
                "terrain_removed_kg": m_terrain, "payload_plus_spill_kg": m_cred,
                "terrain_mass_relative_residual": abs(m_terrain - m_cred) / max(m_cred, 1e-12),
                "column_mass_residual_kg_m2": float(p.col.compute_mass_balance_residual().abs().max()),
                "column_energy_residual_pct": float(torch.as_tensor(e_pct).abs().max()),
                "Q_cut_minus_eta_E_mech_J": float((p.Q_cut_J - xi.ETA_CUT * p.E_mech).abs().max()),
                "Q_cut_J": float(p.Q_cut_J.max()), "regolith_rate_g_s": float(r["regolith_rate_g_s"][0]),
                "runtime_s": time.time() - t0}
            print(f"  conservation R{reg} #{idx} {key}: {json.dumps({k: v for k, v in out[f'R{reg}_{idx}_{key}'].items() if 'resid' in k})}",
                  flush=True)
    vals = list(out.values())
    out["summary"] = {"terrain_mass_relative_residual_range": [min(v["terrain_mass_relative_residual"] for v in vals),
                                                               max(v["terrain_mass_relative_residual"] for v in vals)],
                      "column_mass_residual_kg_m2_max": max(v["column_mass_residual_kg_m2"] for v in vals),
                      "column_energy_residual_pct_max": max(v["column_energy_residual_pct"] for v in vals),
                      "note": "the terrain height map is float32: its residual is round-off of the height sums"}
    return out


def mpc():
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    base = ob.RecedingHorizonMPC

    class OldBound(base):
        """plain bound T_{k+1} <= T_safe, i.e. the approach-rate limit with gamma_T = 1/dt"""
        def __init__(self, num_envs, params, dt, *a, **k):
            params.gamma_T = 1.0 / dt
            super().__init__(num_envs, params, dt, *a, **k)

    out = {}
    for lab, cls in (("rate_limit_gamma_T_0p5", base), ("previous_bound_T_next_le_T_safe", OldBound)):
        ob.RecedingHorizonMPC = cls
        try:
            t0 = time.time()
            r = ob.evaluate([ob.scenarios(2)[32]], "mpc_n5", 2, SEED, sm, ref)
        finally:
            ob.RecedingHorizonMPC = base
        n = ob.REGIMES[2]["n_steps"]
        out[lab] = {"fallback_frac": float(r["fallback_frac"][0]), "T_s_max_K": float(r["T_s_max_K"][0]),
                    "solver_failure_steps": int(r["solver_failure_steps"][0]), "n_steps": n,
                    "success": bool(r["success"][0] > 0.5), "regolith_rate_g_s": float(r["regolith_rate_g_s"][0]),
                    "runtime_s": time.time() - t0}
        print(f"  MPC R2 #32 {lab}: {out[lab]}", flush=True)
    out["scenario"] = {"regime": 2, "index": 32, "noise_seed": SEED}
    return out


def _lag_inversion_gain(N, a):
    """pre-Phase-4 estimator: affine least-squares fit T_0 + s k of z_k = (y_k - (1-a) y_{k-1}) / a over the last N
    samples, evaluated at the newest sample; returned as weights on the N + 1 readings (oldest first)"""
    k = np.arange(N)
    X = np.stack([np.ones(N), k], 1)
    w = np.array([1.0, N - 1.0]) @ np.linalg.pinv(X)
    g = np.zeros(N + 1)
    g[1:] += w / a
    g[:-1] -= w * (1 - a) / a
    return g


def estimator():
    import run_optionb_benchmark as ob
    from geocryo_robot.brain.latent_identifier import NoisySensorModel, ThermocoupleMHE
    sm, ref = ob.strength()
    rec = {}
    m_orig, u_orig = NoisySensorModel.measure, ThermocoupleMHE.update

    def measure(self, *a, **k):
        rec.setdefault("T", []).append(a[4][:, 0].detach().double().clone())
        return m_orig(self, *a, **k)

    def update(self, y):
        rec.setdefault("y", []).append(y.detach().double().clone())
        h = u_orig(self, y)
        rec.setdefault("h", []).append(h.detach().double().clone())
        rec["N"], rec["a"] = self.N, float(self.a)
        return h
    out = {}
    NoisySensorModel.measure, ThermocoupleMHE.update = measure, update
    try:
        for reg, seed in ((1, 9001), (2, 9002)):
            dt = ob.REGIMES[reg]["dt"]
            for key in ("fixed_conservative", "mhe_p_cobble_guard", "mhe_qpcbf"):
                rec.clear()
                t0 = time.time()
                ob.evaluate(ob.scenarios(reg, seed=seed), key, reg, SEED, sm, ref)
                T, Y, H = (torch.stack(rec[q], 1).numpy() for q in ("T", "y", "h"))         # [B, n]
                N_old = 30
                g = _lag_inversion_gain(N_old, dt / (2.0 + dt))
                Yp = np.concatenate([np.repeat(Y[:, :1], N_old, 1), Y], 1)
                H_old = np.stack([Yp[:, k:k + N_old + 1] @ g for k in range(Y.shape[1])], 1)
                out[f"R{reg}_{key}"] = {"scenario_seed": seed, "n_envs": int(T.shape[0]), "n_steps": int(T.shape[1]),
                                        "window_samples": int(rec["N"]), "window_s": rec["N"] * dt,
                                        "affine_3s_rmse_K": float(np.sqrt(np.mean((H - T) ** 2))),
                                        "lag_inversion_N30_rmse_K": float(np.sqrt(np.mean((H_old - T) ** 2))),
                                        "runtime_s": time.time() - t0}
                print(f"  estimator R{reg} {key}: {out[f'R{reg}_{key}']}", flush=True)
    finally:
        NoisySensorModel.measure, ThermocoupleMHE.update = m_orig, u_orig
    v = [x for x in out.values()]
    out["summary"] = {"affine_3s_rmse_K_range": [min(x["affine_3s_rmse_K"] for x in v), max(x["affine_3s_rmse_K"] for x in v)],
                      "lag_inversion_N30_rmse_K_range": [min(x["lag_inversion_N30_rmse_K"] for x in v),
                                                         max(x["lag_inversion_N30_rmse_K"] for x in v)],
                      "thermocouple": "first-order lag 2.0 s, Gaussian noise 0.5 K (NoisySensorModel, A9)"}
    return out


SECTIONS = {"--substep": substep, "--conservation": conservation, "--mpc": mpc, "--estimator": estimator}


def main():
    todo = [s for s in sys.argv[1:] if s in SECTIONS]
    if not todo:
        raise SystemExit(__doc__)
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in todo:
        t0 = time.time()
        data[s[2:]] = SECTIONS[s]()
        data[s[2:]]["generated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        data[s[2:]]["section_runtime_s"] = time.time() - t0
    data["option_b_phase"] = "4"
    with open(OUT + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print("wrote", OUT, "sections:", ", ".join(todo))


if __name__ == "__main__":
    main()
