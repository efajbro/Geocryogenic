"""
Gate 1 Stop-Gate Tests
======================
pytest tests/test_gate1_mechanics.py

Test 1: Frictionless vertical blade alpha=90, phi=delta=0 => N_gamma=0.5, beta*=45
Test 2: Single-drum engagement produces chassis pitch/yaw; symmetric drums cancel
Test 3: Double-pass yields 0 kg additional mass on pass 2
Test 4: Hard stall test: omega=0 when resistance >= 150 N*m, zero leakage
"""

import sys
import os
import math
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import (
    compute_wedge_bearing_capacity_factors,
    compute_cutting_force_vectorized,
    compute_drum_external_wrench,
    apply_motor_stall,
    DRUM_RADIUS,
    DRUM_WIDTH,
    MOTOR_STALL_TORQUE,
)
from geocryo_robot.physics.regolith_callback import (
    TerrainInventory,
    BucketMassInventory,
    RegolithCallback,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ==========================================================================
# TEST 1: Analytical verification of frictionless vertical blade
# ==========================================================================
class TestWedgeMechanicsAnalytical:

    def test_frictionless_vertical_ngamma(self):
        """N_gamma = 0.5000 +/- 1e-3 for alpha=90, phi=delta=0, beta=45."""
        alpha = torch.tensor(math.pi / 2, device=DEVICE)
        delta = torch.tensor(0.0, device=DEVICE)
        phi = torch.tensor(0.0, device=DEVICE)
        beta = torch.tensor(math.pi / 4, device=DEVICE)

        N_gamma, N_q, N_c = compute_wedge_bearing_capacity_factors(
            alpha, delta, phi, beta,
        )

        print(f"\n[Test 1a] N_gamma(beta=45deg) = {N_gamma.item():.6f} (expected 0.5000)")
        print(f"[Test 1a] N_q(beta=45deg)     = {N_q.item():.6f}")
        print(f"[Test 1a] N_c(beta=45deg)     = {N_c.item():.6f}")

        assert abs(N_gamma.item() - 0.5) < 1e-3, (
            f"N_gamma = {N_gamma.item()}, expected 0.5000 +/- 1e-3"
        )

    def test_frictionless_vertical_beta_star(self):
        """Optimal failure plane beta* ~ 45 deg for alpha=90, phi=delta=0."""
        cohesion = torch.tensor([[1000.0]], device=DEVICE)
        density = torch.tensor([[1600.0]], device=DEVICE)
        depth = torch.tensor([[0.05]], device=DEVICE)

        P_min, F_x, F_z, beta_star = compute_cutting_force_vectorized(
            alpha_deg=90.0,
            delta_deg=0.0,
            phi_deg=0.0,
            cohesion=cohesion,
            bulk_density=density,
            cut_depth=depth,
            gravity=1.62,
            n_beta=256,
            device=DEVICE,
        )

        beta_star_deg = beta_star.item() * 180.0 / math.pi
        print(f"\n[Test 1b] beta* = {beta_star_deg:.2f} deg (expected ~45.0 deg)")
        print(f"[Test 1b] P_min = {P_min.item():.4f} N")

        assert abs(beta_star_deg - 45.0) < 2.0, (
            f"beta* = {beta_star_deg} deg, expected ~45 deg"
        )

    def test_zero_depth_zero_force(self):
        """Zero cut depth produces zero force."""
        cohesion = torch.tensor([[5000.0]], device=DEVICE)
        density = torch.tensor([[1800.0]], device=DEVICE)
        depth = torch.tensor([[0.0]], device=DEVICE)

        P_min, F_x, F_z, _ = compute_cutting_force_vectorized(
            alpha_deg=60.0, delta_deg=20.0, phi_deg=35.0,
            cohesion=cohesion, bulk_density=density, cut_depth=depth,
            device=DEVICE,
        )

        print(f"\n[Test 1c] P_min at d=0: {P_min.item():.6f} N (expected 0.0)")
        assert P_min.item() < 1e-6


# ==========================================================================
# TEST 2: Chassis pitch/yaw reaction; symmetric cancellation
# ==========================================================================
class TestChassisReaction:

    def test_single_drum_pitch_reaction(self):
        """Single drum produces nonzero chassis pitch torque."""
        F_x = torch.tensor([[50.0]], device=DEVICE)
        F_z = torch.tensor([[30.0]], device=DEVICE)
        omega = torch.tensor([[5.0]], device=DEVICE)

        drum_pos = torch.tensor([[[1.0, 0.0, -0.2]]], device=DEVICE)
        chassis_com = torch.tensor([[0.0, 0.0, 0.0]], device=DEVICE)

        force_3d, torque_3d = compute_drum_external_wrench(
            F_x, F_z, omega, drum_pos, chassis_com,
        )

        print(f"\n[Test 2a] Force 3D:  {force_3d[0, 0].tolist()}")
        print(f"[Test 2a] Torque 3D: {torque_3d[0, 0].tolist()}")

        pitch_torque = torque_3d[0, 0, 1].item()
        print(f"[Test 2a] Pitch torque (Y-axis): {pitch_torque:.4f} N*m")
        assert abs(pitch_torque) > 1.0, (
            f"Pitch torque = {pitch_torque}, expected nonzero"
        )

    def test_symmetric_drums_cancel_horizontal(self):
        """Two counter-rotating drums with same soil cancel net F_x."""
        F_x = torch.tensor([[40.0, 40.0]], device=DEVICE)
        F_z = torch.tensor([[20.0, 20.0]], device=DEVICE)
        omega = torch.tensor([[5.0, -5.0]], device=DEVICE)

        drum_pos = torch.tensor([[[1.0, -0.2, -0.2], [1.0, 0.2, -0.2]]], device=DEVICE)
        chassis_com = torch.tensor([[0.0, 0.0, 0.0]], device=DEVICE)

        force_3d, torque_3d = compute_drum_external_wrench(
            F_x, F_z, omega, drum_pos, chassis_com,
        )

        net_fx = force_3d[0, :, 0].sum().item()
        print(f"\n[Test 2b] Drum 0 F_x: {force_3d[0, 0, 0].item():.4f}")
        print(f"[Test 2b] Drum 1 F_x: {force_3d[0, 1, 0].item():.4f}")
        print(f"[Test 2b] Net horizontal force: {net_fx:.6f} N (expected ~0)")

        assert abs(net_fx) < 1e-3, (
            f"Net F_x = {net_fx}, should cancel for symmetric counter-rotating drums"
        )

        net_yaw = torque_3d[0, :, 2].sum().item()
        print(f"[Test 2b] Net yaw torque: {net_yaw:.4f} N*m")


# ==========================================================================
# TEST 3: Double-pass terrain conservation
# ==========================================================================
class TestTerrainConservation:

    def test_double_pass_zero_mass(self):
        """Second excavation pass at same location yields 0 additional depth."""
        num_envs = 2
        terrain = TerrainInventory(num_envs, device=DEVICE)

        env_ids = torch.arange(num_envs, device=DEVICE)
        drum_x = torch.tensor([0.5, 0.5], device=DEVICE)
        drum_y = torch.tensor([0.0, 0.0], device=DEVICE)
        nominal_depth = torch.tensor([0.05, 0.05], device=DEVICE)

        actual_1 = terrain.excavate(env_ids, drum_x, drum_y, nominal_depth)
        print(f"\n[Test 3] Pass 1 actual depth: {actual_1.tolist()} m")

        actual_2 = terrain.excavate(env_ids, drum_x, drum_y, nominal_depth)
        print(f"[Test 3] Pass 2 actual depth: {actual_2.tolist()} m")

        mass_pass2 = actual_2.sum().item()
        print(f"[Test 3] Total additional depth on pass 2: {mass_pass2:.8f} m")

        assert mass_pass2 < 1e-6, (
            f"Pass 2 depth = {mass_pass2}, expected 0.0 (terrain already excavated)"
        )

    def test_partial_reexcavation(self):
        """Deeper second pass only gets the remaining unexcavated depth."""
        num_envs = 1
        terrain = TerrainInventory(num_envs, device=DEVICE)

        env_ids = torch.arange(num_envs, device=DEVICE)
        drum_x = torch.tensor([1.0], device=DEVICE)
        drum_y = torch.tensor([0.0], device=DEVICE)

        actual_1 = terrain.excavate(env_ids, drum_x, drum_y,
                                     torch.tensor([0.03], device=DEVICE))

        actual_2 = terrain.excavate(env_ids, drum_x, drum_y,
                                     torch.tensor([0.05], device=DEVICE))

        print(f"\n[Test 3b] Pass 1: {actual_1.item()*100:.1f} cm")
        print(f"[Test 3b] Pass 2: {actual_2.item()*100:.1f} cm (expected ~2.0 cm)")

        assert abs(actual_2.item() - 0.02) < 0.005, (
            f"Pass 2 depth = {actual_2.item()}, expected ~0.02 m"
        )


# ==========================================================================
# TEST 4: Hard stall test
# ==========================================================================
class TestMotorStall:

    def test_stall_at_limit(self):
        """omega = 0 when resistance >= 150 N*m."""
        resistance = torch.tensor([[150.0, 160.0, 200.0, 149.9]], device=DEVICE)
        cmd_omega = torch.tensor([[10.0, 10.0, 10.0, 10.0]], device=DEVICE)

        actual_omega, stalled = apply_motor_stall(resistance, cmd_omega)

        print(f"\n[Test 4] Resistance:    {resistance[0].tolist()}")
        print(f"[Test 4] Actual omega:  {actual_omega[0].tolist()}")
        print(f"[Test 4] Stalled:       {stalled[0].tolist()}")

        assert actual_omega[0, 0].item() == 0.0, "Should stall at exactly 150 N*m"
        assert stalled[0, 0].item() == True, "Should be stalled at 150 N*m"
        assert actual_omega[0, 1].item() == 0.0, "Should stall above 150 N*m"
        assert stalled[0, 1].item() == True
        assert actual_omega[0, 2].item() == 0.0, "Should stall well above 150 N*m"
        assert actual_omega[0, 3].item() > 0.0, "Should NOT stall below 150 N*m"
        assert stalled[0, 3].item() == False

    def test_zero_leakage_at_stall(self):
        """No mechanical power output when stalled (P = tau * omega = 0)."""
        resistance = torch.tensor([[200.0]], device=DEVICE)
        cmd_omega = torch.tensor([[20.0]], device=DEVICE)

        actual_omega, stalled = apply_motor_stall(resistance, cmd_omega)

        power = resistance * actual_omega
        print(f"\n[Test 4b] Power at stall: {power.item():.10f} W (expected 0.0)")
        assert power.item() == 0.0, "Zero power at stall (no servo leakage)"

    def test_droop_characteristic(self):
        """Motor speed decreases with increasing load (DC motor droop)."""
        resistance = torch.tensor([[0.0, 50.0, 100.0, 140.0]], device=DEVICE)
        cmd_omega = torch.tensor([[10.0, 10.0, 10.0, 10.0]], device=DEVICE)

        actual_omega, stalled = apply_motor_stall(resistance, cmd_omega)

        print(f"\n[Test 4c] Resistance: {resistance[0].tolist()}")
        print(f"[Test 4c] Omega:      {actual_omega[0].tolist()}")

        for i in range(3):
            assert actual_omega[0, i].item() > actual_omega[0, i + 1].item(), (
                f"Speed should decrease with load"
            )

        assert actual_omega[0, 0].item() == cmd_omega[0, 0].item()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
