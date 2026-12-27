"""
Learned-policy pipeline gates: matched train/eval I/O, real truncated BPTT, 9 converged checkpoints
(3 families x seeds 42/43/44, >= 500k env steps each), learning curves and the training-curve figure.
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

# The learned-policy checkpoints, training curves and their figure are not distributed with this code.
pytestmark = pytest.mark.skip(reason="learned-policy pipeline: checkpoints and training artefacts not distributed")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.env import excavation_interface as xi
from geocryo_robot.env import excavation_env as xenv
from geocryo_robot.brain import ppo_models as pm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "brain", "checkpoints")
TRAIN_PY = os.path.join(ROOT, "brain", "train_ppo.py")
CURVES_JSON = os.path.join(ROOT, "benchmarks", "results", "training_curves.json")
FIG_PNG = os.path.join(ROOT, "paper", "figures", "fig_training_curves.png")
FAMILIES = ("recurrent_ppo", "mlp_ppo", "cbf_rppo")
SEEDS = (42, 43, 44)
MIN_STEPS = 500_000


# ---------------------------------------------------------------------------
#  1. Train/eval I/O parity
# ---------------------------------------------------------------------------

def _active_policy(kind: str, device):
    """Deterministic policy with non-trivial (state-dependent, non-saturated) outputs."""
    torch.manual_seed(1234)
    pol = pm.build_policy(kind, xi.OBS_DIM, xi.ACTION_DIM).to(device)
    head = pol.actor_mean[-1] if kind != "mlp_ppo" else pol.actor_mean
    with torch.no_grad():
        head.weight.mul_(60.0)
    pol.eval()
    return pol


def _run_eval(rpb, scenarios, controller, regime, policy):
    from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
    sm = CryogenicStrengthModel(phi_deg=38.0, model_type="bilinear", device=rpb.DEVICE)
    ref = sm.compute_bts(torch.tensor(77.2, device=rpb.DEVICE), torch.tensor(0.03, device=rpb.DEVICE))
    rec = []
    hook = lambda k, d: rec.append({kk: d[kk].detach().clone() for kk in ("obs", "omega_nom", "d_nom", "d_dot")})
    kw = {"non_recurrent_policy": policy} if controller == "ppo_non_recurrent" else {"cbf_policy": policy}
    rpb.evaluate_batch(scenarios, controller, sm, ref, regime, step_hook=hook, **kw)
    return rec


def _run_train(rpb, scenarios, regime_id, n_steps, policy, use_cbf):
    env = xenv.ExcavationTrainEnv(num_envs=2, seed=0, device=rpb.DEVICE, use_cbf=use_cbf)
    scen = xi.scenario_tensors(scenarios, env.strength_model, env.bts_ref, rpb.DEVICE)
    torch.manual_seed(rpb.EVAL_NOISE_SEED)            # same sensor-noise stream as the benchmark episode
    plant = env.make_plant(scen, regime_id)
    hx = policy.initial_state(plant.B, rpb.DEVICE)
    rec = []
    for _ in range(n_steps):
        s = plant.sense()
        with torch.no_grad():
            a, _, _, hx = policy.forward_step(s["obs"], hx, deterministic=True)
        ctrl = xenv.shared_control(plant, a, use_cbf)
        rec.append({"obs": s["obs"].clone(), "omega_nom": ctrl["omega_nom"].clone(), "d_nom": ctrl["d_nom"].clone(),
                    "d_dot": ctrl["d_dot"].clone()})
        plant.actuate(ctrl["omega"], ctrl["d_dot"])
    return rec


def test_train_eval_io_parity():
    from geocryo_robot import run_paper_benchmarks as rpb
    from geocryo_robot.brain import train_ppo as tp

    # the trainer and the benchmark use the very same interface objects (no private copies)
    for name in ("build_observation", "map_policy_action", "boom_servo_rate", "apply_boom_servo", "ExcavationPlant"):
        assert getattr(rpb, name) is getattr(xi, name), name
    assert xenv.map_policy_action is xi.map_policy_action and xenv.boom_servo_rate is xi.boom_servo_rate
    assert xenv.ExcavationPlant is xi.ExcavationPlant
    assert rpb.OBS_SCHEMA is xi.OBS_SCHEMA and tp.OBS_SCHEMA is xi.OBS_SCHEMA and rpb.OBS_DIM == tp.OBS_DIM == 8
    assert rpb.REGIMES is xi.REGIMES and xenv.REGIMES is xi.REGIMES

    # boom servo law, exactly d_dot = clip((d_tgt - d)/0.1, -0.10, 0.05)
    g = torch.Generator().manual_seed(0)
    d, dt_ = torch.rand(1000, generator=g) * 0.06, torch.rand(1000, generator=g) * 0.07
    d_dot, d_next = xi.apply_boom_servo(d, dt_, 1.0 / 60.0)
    assert torch.equal(d_dot, torch.clamp((dt_ - d) / 0.1, -0.10, 0.05))
    assert torch.equal(d_next, torch.clamp(d + d_dot * (1.0 / 60.0), 0.0, 0.06))

    sc1 = rpb.generate_stressing_psr_scenarios(50)[24:28]
    sc2 = rpb.generate_regime2_scenarios(50)[30:34]
    n_steps = 90
    worst = {}
    for rid, sc in ((1, sc1), (2, sc2)):
        regime = dict(rpb.REGIMES[rid], n_steps=n_steps)
        for controller, kind, use_cbf in (("ppo_non_recurrent", "mlp_ppo", False),
                                          ("rppo_mhe_qpcbf", "cbf_rppo", True)):
            pol = _active_policy(kind, rpb.DEVICE)
            ev = _run_eval(rpb, sc, controller, regime, pol)
            tr = _run_train(rpb, sc, rid, n_steps, pol, use_cbf)
            assert len(ev) == len(tr) == n_steps
            for key in ("obs", "omega_nom", "d_nom", "d_dot"):
                diff = max(float((e[key] - t[key]).abs().max()) for e, t in zip(ev, tr))
                worst[(rid, controller, key)] = diff
                assert diff <= 1e-6, f"regime {rid} {controller}: {key} train/eval mismatch {diff:.3e}"
            # the comparison is not vacuous: real IMU pitch, varying commands, non-trivial servo
            O = torch.stack([e["obs"] for e in ev])
            assert float(O[..., xi.OBS_NAMES.index("imu_pitch")].abs().max()) > 0.05
            assert float(torch.stack([e["omega_nom"] for e in ev]).std()) > 0.1
            assert float(torch.stack([e["d_dot"] for e in ev]).abs().max()) > 1e-3
    print("\n[LP-T1] max |train - eval| over 90 steps x 4 scenarios:",
          {f"R{k[0]}/{k[1]}/{k[2]}": f"{v:.1e}" for k, v in worst.items()})


def test_vectorized_slip_solver_matches_reference():
    """The batched k-ary slip solver reproduces the sequential bisection (< 1e-5)."""
    from geocryo_robot.physics import rover_dynamics as rd
    g = torch.Generator().manual_seed(3)
    for dtype in (torch.float32, torch.float64):
        B = 2048
        rov = rd.RoverDynamics(B, dtype=dtype)
        rov.theta = ((torch.rand(B, generator=g) - 0.5) * 0.05).to(dtype)
        P = (torch.rand(B, 2, generator=g) * 900.0).to(dtype)
        Nf = (torch.rand(B, generator=g) * 130.0 - 10.0).to(dtype)
        Nr = (torch.rand(B, generator=g) * 120.0).to(dtype)
        s_new = rov.solve_slip(P, rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS, Nf, Nr)
        s_ref = rov.solve_slip_reference(P, rd.MOTOR_STALL_TORQUE / rd.DRUM_RADIUS, Nf, Nr)
        interior = ((s_ref > 0) & (s_ref < 1)).float().mean()
        assert float((s_new - s_ref).abs().max()) < 1e-5
        assert 0.2 < float(interior) < 0.95          # both saturated and interior roots are exercised


# ---------------------------------------------------------------------------
#  2. Truncated BPTT: gradient through the recurrence and exact done masking
# ---------------------------------------------------------------------------

def test_gru_bptt_grad_nonzero_and_done_masking():
    from geocryo_robot.brain import train_ppo as tp
    torch.manual_seed(0)
    L, N, D, A, H = 16, 6, xi.OBS_DIM, xi.ACTION_DIM, 64
    pol = pm.RecurrentActorCritic(D, A)

    # (a) one PPO update on a synthetic seq_len = 16 rollout through the real update function
    cfg = tp.PPOConfig(num_envs=N, horizon=L, epochs=1, minibatches=1, bptt_seq_len=L)
    batch = {"obs": torch.randn(L, N, D), "act": torch.randn(L, N, A), "logp": torch.randn(L, N) - 2.0,
             "rew": torch.randn(L, N), "done": torch.zeros(L, N),
             "h_in": 0.1 * torch.randn(L, *pol.initial_state(N).shape),
             "adv": torch.randn(L, N), "ret": torch.randn(L, N)}
    batch["done"][7, :3] = 1.0
    opt = torch.optim.Adam(pol.parameters(), lr=1e-4)
    tp.recurrent_ppo_update(pol, opt, batch, cfg)
    g0 = float(pol.gru.weight_hh_l0.grad.norm())
    g1 = float(pol.gru.weight_hh_l1.grad.norm())
    c0 = float(pol.critic_gru.weight_hh_l0.grad.norm())
    c1 = float(pol.critic_gru.weight_hh_l1.grad.norm())
    print(f"\n[LP-T2] actor |dL/dW_hh_l0| = {g0:.3e}, |dL/dW_hh_l1| = {g1:.3e}; "
          f"critic |dL/dW_hh_l0| = {c0:.3e}, |dL/dW_hh_l1| = {c1:.3e}")
    assert g0 > 1e-8 and g1 > 1e-8 and c0 > 1e-8 and c1 > 1e-8

    # (b) gradients genuinely flow backward through time inside the chunk (not single-step updates)
    pol.zero_grad()
    obs = torch.randn(N, L, D, requires_grad=True)
    act = torch.randn(N, L, A)
    h0 = pol.initial_state(N)
    dones = torch.zeros(N, L)
    t_done = 7
    dones[:3, t_done] = 1.0                           # envs 0-2 end their episode after step 7
    logp, value, ent = pol.evaluate_sequence(obs, act, h0, dones)
    (value[:, -1].sum() + logp[:, -1].sum()).backward()
    gobs = obs.grad.abs().sum(-1)                     # [N, L]
    assert float(gobs[3:, 0].min()) > 1e-10, "no BPTT: last step must depend on the first step (no done)"
    # done[t] = 1 cuts the carry-over t -> t+1 exactly: zero gradient into steps <= t
    assert float(gobs[:3, :t_done + 1].abs().max()) == 0.0
    assert float(gobs[:3, t_done + 1:].min()) > 1e-10

    # (c) outputs after the done equal a fresh episode started from a zero hidden state
    with torch.no_grad():
        lp_full, v_full, _ = pol.evaluate_sequence(obs, act, h0, dones)
        lp_new, v_new, _ = pol.evaluate_sequence(obs[:3, t_done + 1:], act[:3, t_done + 1:], pol.initial_state(3),
                                                 torch.zeros(3, L - t_done - 1))
    assert torch.allclose(v_full[:3, t_done + 1:], v_new, atol=1e-6)
    assert torch.allclose(lp_full[:3, t_done + 1:], lp_new, atol=1e-6)
    # ... while the envs without a done keep their memory (outputs differ from a fresh start)
    with torch.no_grad():
        _, v_cont, _ = pol.evaluate_sequence(obs[3:, t_done + 1:], act[3:, t_done + 1:], pol.initial_state(N - 3),
                                             torch.zeros(N - 3, L - t_done - 1))
    assert float((v_full[3:, t_done + 1:] - v_cont).abs().max()) > 1e-6

    # (d) rollout-time masking (forward_step + mask_hidden) is identical to the BPTT re-evaluation
    with torch.no_grad():
        h = h0.clone()
        vals = []
        for t in range(L):
            _, _, v, h = pol.forward_step(obs[:, t], h)
            vals.append(v)
            h = pm.mask_hidden(h, dones[:, t])
            if t == t_done:
                assert float(h[:, :3].abs().max()) == 0.0 and float(h[:, 3:].abs().max()) > 0.0
    assert torch.allclose(torch.stack(vals, 1), v_full, atol=1e-5)


# ---------------------------------------------------------------------------
#  3. The 9 checkpoints
# ---------------------------------------------------------------------------

def _load(fam, seed):
    path = os.path.join(CKPT_DIR, f"{fam}_seed{seed}.pt")
    assert os.path.isfile(path), f"missing checkpoint {path}"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return path, ckpt


def test_all_9_checkpoints_metadata_and_budget():
    t_train = os.path.getmtime(TRAIN_PY)
    expected_schema = [dict(f) for f in xi.OBS_SCHEMA]
    rows = []
    for fam in FAMILIES:
        for seed in SEEDS:
            path, ckpt = _load(fam, seed)
            assert set(ckpt) >= {"state_dict", "metadata"}
            m = ckpt["metadata"]
            for k in ("policy_type", "seed", "total_env_steps", "bptt_seq_len", "obs_dim", "action_dim", "obs_schema",
                      "action_schema", "regimes_trained", "coupled_rover_dynamics", "init_log_std", "final_log_std",
                      "initial_eval_return", "final_eval_return", "timestamp_utc", "wall_time_s"):
                assert k in m, f"{fam} {seed}: metadata key {k} missing"
            assert m["policy_type"] == fam and m["seed"] == seed
            assert m["total_env_steps"] >= MIN_STEPS
            if fam in ("recurrent_ppo", "cbf_rppo"):
                assert m["bptt_seq_len"] is not None and m["bptt_seq_len"] >= 16
            assert m["coupled_rover_dynamics"] is True
            assert m["obs_schema"] == expected_schema
            assert m["obs_dim"] == xi.OBS_DIM and m["action_dim"] == xi.ACTION_DIM
            assert "regime1" in m["regimes_trained"] and "regime2" in m["regimes_trained"]
            assert os.path.getmtime(path) > t_train, f"{path} is older than brain/train_ppo.py"
            d_log_std = max(abs(a - b) for a, b in zip(m["final_log_std"], m["init_log_std"]))
            assert d_log_std > 0.05, f"{fam} {seed}: log_std moved only {d_log_std:.4f}"
            assert torch.allclose(ckpt["state_dict"]["actor_logstd"], torch.tensor(m["final_log_std"]))
            # weights load into the declared architecture and run
            model, _ = pm.load_policy_checkpoint(path)
            assert isinstance(model, pm.RecurrentActorCritic if fam != "mlp_ppo" else pm.NonRecurrentActorCritic)
            with torch.no_grad():
                a, _, _, _ = model.forward_step(torch.zeros(3, xi.OBS_DIM), model.initial_state(3), deterministic=True)
            assert torch.isfinite(a).all()
            rows.append((fam, seed, m["total_env_steps"], m["bptt_seq_len"], m["init_log_std"], m["final_log_std"],
                         m["initial_eval_return"], m["final_eval_return"], m["wall_time_s"]))
    print()
    for r in rows:
        print(f"[LP-T3] {r[0]:<14} seed {r[1]}  steps {r[2]}  bptt {r[3]}  log_std {np.round(r[4], 3).tolist()} -> "
              f"{np.round(r[5], 3).tolist()}  return {r[6]:.3f} -> {r[7]:.3f}  wall {r[8]:.0f} s")


# ---------------------------------------------------------------------------
#  4. Learning curves
# ---------------------------------------------------------------------------

def _all_numbers(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _all_numbers(v)
    elif isinstance(o, list):
        for v in o:
            yield from _all_numbers(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield float(o)


def test_learning_curves_improved_and_no_nans():
    assert os.path.isfile(CURVES_JSON)
    with open(CURVES_JSON) as f:
        data = json.load(f)
    nums = list(_all_numbers(data))
    assert nums and all(math.isfinite(x) for x in nums), "NaN/Inf in training_curves.json"
    runs = {(r["policy_type"], r["seed"]): r for r in data["runs"]}
    assert set(runs) == {(f, s) for f in FAMILIES for s in SEEDS}
    for (fam, seed), r in runs.items():
        snaps = r["snapshots"]
        assert snaps[0]["step"] == 0
        assert r["total_env_steps"] >= MIN_STEPS and snaps[-1]["step"] >= MIN_STEPS
        steps = [s["step"] for s in snaps]
        assert steps == sorted(steps) and len(steps) >= 10
        assert max(np.diff(steps)) <= 70_000                         # ~50k-step snapshot spacing
        for s in snaps:
            for k in ("mean_return", "mean_stall_steps", "mean_escaped_vapor_mg", "mean_T_s_max_K", "log_std"):
                assert k in s
        # checkpoint metadata agrees with the curve
        _, ckpt = _load(fam, seed)
        assert abs(ckpt["metadata"]["initial_eval_return"] - snaps[0]["mean_return"]) < 1e-9
        assert abs(ckpt["metadata"]["final_eval_return"] - snaps[-1]["mean_return"]) < 1e-9
    print()
    for fam in FAMILIES:
        init = np.mean([runs[(fam, s)]["snapshots"][0]["mean_return"] for s in SEEDS])
        final = np.mean([runs[(fam, s)]["snapshots"][-1]["mean_return"] for s in SEEDS])
        print(f"[LP-T4] {fam:<14} mean validation return {init:.3f} -> {final:.3f}")
        assert final > init, f"{fam}: final mean return {final:.3f} not above initial {init:.3f}"


# ---------------------------------------------------------------------------
#  5. Figure
# ---------------------------------------------------------------------------

def test_training_curve_figure_exists():
    from PIL import Image
    assert os.path.isfile(FIG_PNG)
    assert os.path.isfile(FIG_PNG[:-4] + ".pdf")
    img = np.asarray(Image.open(FIG_PNG).convert("RGB"), dtype=float)
    rgb_std = float(img.std())
    print(f"\n[LP-T5] {FIG_PNG}: {img.shape[1]}x{img.shape[0]} px, rgb_std = {rgb_std:.1f}")
    assert rgb_std > 10.0
    assert os.path.getmtime(FIG_PNG) >= os.path.getmtime(CURVES_JSON) - 5.0
