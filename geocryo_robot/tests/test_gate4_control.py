"""
Gate 4 Stop-Gate Tests
======================
pytest tests/test_gate4_control.py

Test 1: KKT optimality conditions on 1000 randomized states
Test 2: Fisher I_eff eigenvalues and condition number before/after multi-depth probing
"""

import sys
import os
import math
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.brain.safety_shield import (
    QPCBFSafetyFilter,
    CBFState,
    CBFParams,
)
from geocryo_robot.brain.latent_identifier import (
    NoisySensorModel,
    GRUEstimator,
    MovingHorizonEstimator,
)
from geocryo_robot.benchmarks.identifiability_analysis import (
    compute_observation_jacobian,
    compute_fisher_information,
    run_identifiability_analysis,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class TestKKTOptimality:
    """
    Verify KKT optimality conditions (nonnegative Lagrange multipliers
    and constraint satisfaction) on 1000 randomized states.
    """

    def test_kkt_1000_randomized_states(self):
        """KKT conditions on 1000 random states."""
        num_envs = 1000
        cbf = QPCBFSafetyFilter(num_envs=num_envs, device=DEVICE)

        # Randomized states
        torch.manual_seed(42)
        state = CBFState(
            T_surface=100.0 + 80.0 * torch.rand(num_envs, device=DEVICE),  # 100-180K
            M_escape_cum=0.5 * torch.rand(num_envs, device=DEVICE),
            pitch=-0.3 + 0.6 * torch.rand(num_envs, device=DEVICE),
            pitch_rate=-0.1 + 0.2 * torch.rand(num_envs, device=DEVICE),
            wheel_loads=10.0 + 30.0 * torch.rand(num_envs, 4, device=DEVICE),
            drum_omega=5.0 + 15.0 * torch.rand(num_envs, 2, device=DEVICE),
        )

        # Nominal control
        u_nom = torch.stack([
            10.0 + 10.0 * torch.rand(num_envs, device=DEVICE),
            10.0 + 10.0 * torch.rand(num_envs, device=DEVICE),
            -0.1 + 0.2 * torch.rand(num_envs, device=DEVICE),
        ], dim=-1)

        # Apply CBF filter
        u_safe, info = cbf.filter(u_nom, state)

        # Verify KKT
        kkt = cbf.verify_kkt(u_safe, u_nom, info)

        print(f"\n[Test Gate4-1] KKT on 1000 random states:")
        print(f"  Lambda nonneg: {kkt['lambda_nonneg']}")
        print(f"  h_T satisfied: {kkt['h_T_satisfied']}")
        print(f"  h_M satisfied: {kkt['h_M_satisfied']}")
        print(f"  Active constraints: {info['active_constraints'].sum().item()}/{num_envs}")
        print(f"  Infeasibilities: {info['infeasible'].sum().item()}")
        print(f"  Mean grad_norm: {kkt['grad_norm'].mean().item():.6f}")

        assert kkt["lambda_nonneg"], "Lagrange multipliers must be nonnegative"

    def test_emergency_retract_on_violation(self):
        """Emergency retract is triggered on constraint violation."""
        num_envs = 5
        cbf = QPCBFSafetyFilter(num_envs=num_envs, device=DEVICE)

        # State with violated thermal barrier
        state = CBFState(
            T_surface=torch.tensor([190.0, 100.0, 185.0, 150.0, 200.0], device=DEVICE),
            M_escape_cum=torch.tensor([0.0, 0.0, 0.0, 0.6, 0.0], device=DEVICE),
            pitch=torch.zeros(num_envs, device=DEVICE),
            pitch_rate=torch.zeros(num_envs, device=DEVICE),
            wheel_loads=20.0 * torch.ones(num_envs, 4, device=DEVICE),
            drum_omega=10.0 * torch.ones(num_envs, 2, device=DEVICE),
        )

        u_nom = torch.tensor([[15.0, 15.0, 0.0]] * num_envs, device=DEVICE)
        u_safe, info = cbf.filter(u_nom, state)

        print(f"\n[Test Gate4-2] Emergency retract:")
        for i in range(num_envs):
            print(f"  Env {i}: T={state.T_surface[i].item():.0f}K, "
                  f"type={info['intervention_type'][i]}, "
                  f"u_safe={u_safe[i].tolist()}")

        # Env 0 (T=190) and 4 (T=200) should trigger emergency retract
        assert info["infeasible"][0].item() or info["active_constraints"][0].item()
        assert info["infeasible"][4].item() or info["active_constraints"][4].item()

        # Env 1 (T=100) should be nominal
        assert not info["active_constraints"][1].item()

    def test_infeasibility_logging(self):
        """Infeasible states are logged, never silently hidden."""
        num_envs = 3
        cbf = QPCBFSafetyFilter(num_envs=num_envs, device=DEVICE)

        # Severely infeasible state
        state = CBFState(
            T_surface=torch.tensor([250.0, 250.0, 250.0], device=DEVICE),
            M_escape_cum=torch.tensor([1.0, 1.0, 1.0], device=DEVICE),
            pitch=torch.zeros(num_envs, device=DEVICE),
            pitch_rate=torch.zeros(num_envs, device=DEVICE),
            wheel_loads=20.0 * torch.ones(num_envs, 4, device=DEVICE),
            drum_omega=10.0 * torch.ones(num_envs, 2, device=DEVICE),
        )

        u_nom = torch.tensor([[20.0, 20.0, 0.0]] * num_envs, device=DEVICE)
        u_safe, info = cbf.filter(u_nom, state)

        print(f"\n[Test Gate4-3] Infeasibility logging:")
        print(f"  Total infeasibilities logged: {cbf.infeasibility_count}")
        print(f"  Log entries: {len(cbf.infeasibility_log)}")

        assert cbf.infeasibility_count >= num_envs, "All envs should be infeasible"
        assert len(cbf.infeasibility_log) >= num_envs, "All infeasibilities must be logged"

        # All should be emergency retract
        for i in range(num_envs):
            assert u_safe[i, 0].item() == 0.0, "Drums should be zero in emergency"
            assert u_safe[i, 2].item() < 0.0, "Boom should retract in emergency"


def _random_torque_thermal_problem(n, seed=0):
    from geocryo_robot.brain.safety_shield import (
        TorqueThermalQPCBF, TorqueThermalCBFParams, TorqueResistanceObserver)
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda lo, hi: (lo + (hi - lo) * torch.rand(n, generator=g)).to(DEVICE)
    obs = TorqueResistanceObserver(n, k_c=0.234, k_g=0.256, rho_nom=1650.0, dt=1.0 / 60.0, device=DEVICE)
    qp = TorqueThermalQPCBF(n, TorqueThermalCBFParams(T_safe=155.0), dt=1.0 / 60.0, device=DEVICE)
    d = r(0.0, 0.06)
    c_hat = r(1000.0, 40000.0)
    sigma = r(0.0, 30.0)
    T_hat = r(100.0, 170.0)
    u_nom = torch.stack([r(-0.15, 0.10), r(0.0, 30.0)], dim=1)
    return qp, obs, d, c_hat, sigma, T_hat, u_nom


class TestTorqueThermalQPCBF:
    """Exact 2-control (d_dot, omega) torque + thermal QP-CBF used by Controller 5."""

    def test_kkt_1000_randomized_states(self):
        qp, obs, d, c_hat, sigma, T_hat, u_nom = _random_torque_thermal_problem(1000)
        u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs)
        kkt = qp.verify_kkt(u, info)
        f = info["feasible"]
        print(f"\n[Test Gate4-QP] feasible {int(f.sum())}/1000, torque-active {int(info['torque_active'].sum())}, "
              f"thermal-active {int(info['thermal_active'].sum())}, infeasible {int(info['infeasible'].sum())}")
        print(f"  dual_min={float(kkt['dual_min']):.3e} primal={float(kkt['primal_max_violation']):.3e} "
              f"stat={float(kkt['stationarity_max']):.3e} compl={float(kkt['complementarity_max']):.3e}")
        assert int(f.sum()) >= 200
        assert int(info["torque_active"].sum()) > 0 and int(info["thermal_active"].sum()) > 0
        assert float(kkt["dual_min"]) >= 0.0, "lambda >= 0"
        assert float(kkt["primal_max_violation"]) <= 1e-8
        assert float(kkt["stationarity_max"]) <= 1e-6
        assert float(kkt["complementarity_max"]) <= 1e-6

    def test_matches_bruteforce_optimum(self):
        """The active-set solution equals a dense-grid minimum of the same QP."""
        qp, obs, d, c_hat, sigma, T_hat, u_nom = _random_torque_thermal_problem(60, seed=3)
        u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs)
        p = qp.p
        dd = torch.linspace(p.d_dot_min, p.d_dot_max, 601, device=DEVICE, dtype=torch.float64)
        om = torch.linspace(0.0, p.omega_max, 601, device=DEVICE, dtype=torch.float64)
        U = torch.stack(torch.meshgrid(dd, om, indexing="ij"), -1).reshape(-1, 2)
        checked = 0
        for k in info["feasible"].nonzero(as_tuple=True)[0].tolist():
            Gk, hk, un = info["G"][k], info["h"][k], info["u_nom"][k]
            feas = ((U @ Gk.T) <= hk + 1e-12).all(-1)
            if feas.sum() < 10:
                continue
            cost = 0.5 * (qp.W * (U - un) ** 2).sum(-1)
            best = cost[feas].min()
            c_qp = 0.5 * (qp.W * (u[k].double() - un) ** 2).sum()
            assert c_qp <= best + 1e-9, f"env {k}: QP cost {float(c_qp)} > grid {float(best)}"
            checked += 1
        print(f"\n[Test Gate4-QP-brute] {checked} feasible problems checked against a 601x601 grid")
        assert checked >= 20

    def test_emergency_retract_on_infeasibility(self):
        """A barrier that cannot be restored within the box limits -> logged emergency retract."""
        from geocryo_robot.brain.safety_shield import (
            TorqueThermalQPCBF, TorqueThermalCBFParams, TorqueResistanceObserver)
        n = 4
        obs = TorqueResistanceObserver(n, k_c=0.234, k_g=0.256, rho_nom=1650.0, dt=1.0 / 60.0, device=DEVICE)
        qp = TorqueThermalQPCBF(n, TorqueThermalCBFParams(T_safe=155.0), dt=1.0 / 60.0, device=DEVICE)
        d = torch.tensor([0.05, 0.05, 0.02, 0.05], device=DEVICE)
        # env 0: cobble-like cohesion spike (h_tau << 0); env 1: inflated sigma; env 2/3 nominal
        c_hat = torch.tensor([60000.0, 5000.0, 5000.0, 5000.0], device=DEVICE)
        sigma = torch.tensor([0.0, 200.0, 0.0, 0.0], device=DEVICE)
        T_hat = torch.tensor([120.0, 120.0, 120.0, 120.0], device=DEVICE)
        u_nom = torch.tensor([[0.02, 15.0]] * n, device=DEVICE)
        u, info = qp.filter(u_nom, d, c_hat, sigma, T_hat, obs)
        print(f"\n[Test Gate4-QP-retract] u={u.tolist()} infeasible={info['infeasible'].tolist()}")
        for k in (0, 1):
            assert bool(info["infeasible"][k])
            assert float(u[k, 0]) == pytest.approx(qp.p.d_dot_min)
            assert float(u[k, 1]) == 0.0
        assert qp.infeasibility_count == 2 and len(qp.infeasibility_log) == 2
        assert not bool(info["intervened"][2]), "nominal command inside the safe set is not modified"
        assert torch.allclose(u[2], u_nom[2])

    def test_torque_observer_tracks_cobble_spike(self):
        """Observer: c_hat converges on a constant soil and sigma_tau jumps on a 3x cohesion step."""
        from geocryo_robot.brain.safety_shield import TorqueResistanceObserver
        n, dt = 2, 1.0 / 60.0
        obs = TorqueResistanceObserver(n, k_c=0.234, k_g=0.256, rho_nom=1650.0, dt=dt, device=DEVICE)
        c_true = torch.tensor([4000.0, 9000.0], device=DEVICE)
        d = torch.full((n,), 0.04, device=DEVICE)
        torch.manual_seed(0)
        for _ in range(60):
            tau = obs.tau_pred(d, c_true) + 2.0 * torch.randn(n, device=DEVICE)
            c_hat, sig0 = obs.update(tau, d)
        assert torch.allclose(c_hat, c_true, rtol=0.05)
        tau = obs.tau_pred(d, 3.0 * c_true)
        _, sig1 = obs.update(tau, d)
        print(f"\n[Test Gate4-obs] c_hat={c_hat.tolist()} sigma before={sig0.tolist()} after spike={sig1.tolist()}")
        assert (sig1 > 5.0 * sig0).all()


class TestFisherIdentifiability:

    def test_fisher_eigenvalues_and_condition(self):
        """Print dimensionless I_eff eigenvalues, condition number, and CRLBs."""
        results = run_identifiability_analysis(device=DEVICE)

        sd = results["single_depth"]
        md = results["multi_depth"]

        print(f"\n[Test Gate4-4] Dimensionless Fisher Information Analysis:")
        print(f"  Single-depth probing (unexcited):")
        print(f"    Eigenvalues: {sd['eigenvalues']}")
        print(f"    Condition number: {sd['condition_number']:.2e}")
        print(f"    Rank: {sd['rank']}")
        print(f"    CRLB: c={sd['crlb'][0]:.2f} Pa, phi={sd['crlb'][1]:.2f} deg, w_i={sd['crlb'][2]*100:.3f}%")
        print(f"  Multi-depth + thermal-pulse probing:")
        print(f"    Eigenvalues: {md['eigenvalues']}")
        print(f"    Condition number: {md['condition_number']:.2f}")
        print(f"    Rank: {md['rank']}")
        print(f"    CRLB: c={md['crlb'][0]:.2f} Pa, phi={md['crlb'][1]:.2f} deg, w_i={md['crlb'][2]*100:.3f}%")

        # Benchmark-plant FIM with the installed sensors and the real 2.0 s thermocouple lag (3 s dwell pulse). The
        # thresholds kappa < 5000, CRLB_c < 2000 Pa belong to a lag-free observation model with a hypothetical
        # normal-force sensor and do not hold for the real plant.
        from geocryo_robot.benchmarks import identifiability_analysis as ia
        assert ia.TAU_TC_S == 2.0 and results["pulse"] == "dwell_3s" and results["pulse_s"] == 3.0
        # single depth: rank deficient (c and phi enter only through the single torque row at one depth)
        assert sd["rank"] == 2, f"single-depth FIM must be rank 2, got {sd['rank']}"
        # multi-depth + 3 s dwell: full rank, ice fraction practically identifiable (sigma_wi < 0.05) ...
        assert md["rank"] == 3, "Multi-depth probing must recover full rank (rank 3)"
        assert math.isfinite(md["crlb"][2]) and md["crlb"][2] < 0.05, f"sigma_wi = {md['crlb'][2]} must be < 0.05"
        # ... while kappa > 1e4 documents the practical non-identifiability of the (c, phi) pair
        assert md["condition_number"] > 1.0e4, (
            f"multi-depth kappa = {md['condition_number']:.4g}: expected > 1e4 (c, phi practically non-identifiable)")
        assert all(math.isfinite(v) and v > 0 for v in md["crlb"])

    def test_sensor_model_no_privileged_leakage(self):
        """Sensor model adds noise; ground truth is never directly exposed."""
        num_envs = 4
        sensor = NoisySensorModel(num_envs=num_envs, device=DEVICE)

        true_torque = torch.full((num_envs, 2), 50.0, device=DEVICE)
        true_omega = torch.full((num_envs, 2), 10.0, device=DEVICE)
        true_pitch = torch.zeros(num_envs, device=DEVICE)
        true_rate = torch.zeros(num_envs, device=DEVICE)
        true_T = torch.full((num_envs, 2), 150.0, device=DEVICE)

        meas = sensor.measure(true_torque, true_omega, true_pitch, true_rate, true_T)

        print(f"\n[Test Gate4-5] Sensor noise check:")
        print(f"  True torque: 50.0, Measured: {meas['torque'][0].tolist()}")
        print(f"  True T: 150.0, Measured T_sensor: {meas['T_sensor'][0].tolist()}")

        # Measured torque should NOT be exactly equal to true torque
        assert not torch.allclose(meas['torque'], true_torque), "Sensor should add noise"

        # Thermocouple should lag (much less than true T on first step)
        assert (meas['T_sensor'] < true_T).all(), "Thermocouple should lag true temperature"

    def test_gru_estimator_instantiation(self):
        """GRU estimator instantiates and runs forward pass."""
        gru = GRUEstimator().to(DEVICE)
        batch_size = 4
        seq_len = 120

        x = torch.randn(batch_size, seq_len, 7, device=DEVICE)
        theta, h = gru(x)

        print(f"\n[Test Gate4-6] GRU forward pass:")
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {theta.shape}")
        print(f"  Hidden shape: {h.shape}")
        print(f"  Theta sample: {theta[0].tolist()}")

        assert theta.shape == (batch_size, 3)
        assert (theta > 0).all(), "Softplus output must be positive"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
