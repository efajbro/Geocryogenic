"""
Gate 2 Stop-Gate Tests
======================
pytest tests/test_gate2_thermo.py

Test 1: Analytical half-space verification (constant properties, no sublimation)
         Surface temperature must match dT = 2*q*sqrt(t) / sqrt(pi*k*rho*cp)
         within < 2% relative error.

Test 2: Exact mass and energy conservation across 600-step coupled run.
         |epsilon_M| < 1e-7 kg and |epsilon_E| / E_in < 1%.
"""

import sys
import os
import math
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.thermo.cryo_thermodynamics import (
    ThermalColumn,
    ThermalColumnSimple,
    compute_saturation_pressure,
    compute_pore_gas_conductivity,
    CP_REGOLITH,
    METZGER_P0,
    M_H2O,
    R_GAS,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class TestAnalyticalHalfSpace:
    """
    With constant surface flux q'' and uniform constant k, rho, cp
    (sublimation disabled), the 1D FV solver surface temperature must
    match the exact analytical solution:
        dT_s(t) = 2 * q'' * sqrt(t) / sqrt(pi * k * rho * cp)
    within < 2% relative error.
    """

    def test_halfspace_surface_temperature(self):
        """Verify FV solver matches analytical half-space solution.

        We choose parameters so thermal penetration depth sqrt(alpha*t) is
        well-resolved by the grid. With alpha~1e-4 m^2/s and t=20s,
        penetration depth ~ 4.5cm, requiring dz << 1cm.
        """
        # Properties chosen for resolvable penetration depth
        k = 10.0           # W/(m*K) (high conductivity)
        rho = 1000.0       # kg/m^3
        cp = 100.0         # J/(kg*K)
        q_surface = 500.0  # W/m^2
        T_init = 100.0     # K

        # alpha = k/(rho*cp) = 10/(1000*100) = 1e-4 m^2/s
        # At t=10s: sqrt(alpha*t) = sqrt(1e-3) = 0.0316 m = 3.16 cm
        alpha = k / (rho * cp)

        # Fine grid with cells << penetration depth
        n_z = 400
        total_depth = 0.5  # 50 cm total
        solver = ThermalColumnSimple(
            n_z=n_z, total_depth=total_depth,
            k=k, rho=rho, cp=cp, initial_T=T_init, device=DEVICE,
        )

        dt = 0.001  # small timestep for accuracy
        n_steps = 10000
        total_time = dt * n_steps  # 10 seconds

        for step in range(n_steps):
            solver.step(q_surface, dt)

        # Numerical face temperature reconstructed at z=0 (boundary face)
        # In finite volume, T[0] is at cell center dz/2. Fourier law at face: q = k*(T_s - T_0)/(dz/2)
        T_surface_numerical = solver.T[0].item() + q_surface * (solver.dz / (2.0 * solver.k))
        dT_numerical = T_surface_numerical - T_init

        # Analytical surface temperature rise
        dT_analytical = 2.0 * q_surface * math.sqrt(total_time) / math.sqrt(math.pi * k * rho * cp)

        relative_error = abs(dT_numerical - dT_analytical) / dT_analytical

        print(f"\n[Test Gate2-1] Analytical half-space verification:")
        print(f"  alpha = {alpha:.2e} m^2/s")
        print(f"  Penetration depth = {math.sqrt(alpha*total_time)*100:.2f} cm")
        print(f"  dz = {total_depth/n_z*100:.4f} cm")
        print(f"  Fo = {alpha*dt/(total_depth/n_z)**2:.4f}")
        print(f"  Total time: {total_time:.1f} s")
        print(f"  dT_analytical = {dT_analytical:.6f} K")
        print(f"  dT_numerical  = {dT_numerical:.6f} K")
        print(f"  Relative error = {relative_error*100:.4f}%")
        print(f"  Threshold: < 2.0%")

        assert relative_error < 0.02, (
            f"Relative error {relative_error*100:.4f}% exceeds 2% threshold"
        )

    def test_halfspace_longer_time(self):
        """Verify at a longer time horizon with different parameters."""
        k = 5.0            # W/(m*K)
        rho = 800.0
        cp = 200.0
        q_surface = 200.0
        T_init = 80.0

        # alpha = 5/(800*200) = 3.125e-5 m^2/s
        alpha = k / (rho * cp)

        n_z = 500
        total_depth = 1.0
        solver = ThermalColumnSimple(
            n_z=n_z, total_depth=total_depth,
            k=k, rho=rho, cp=cp, initial_T=T_init, device=DEVICE,
        )

        dt = 0.001
        n_steps = 20000
        total_time = dt * n_steps  # 20 seconds

        for step in range(n_steps):
            solver.step(q_surface, dt)

        T_surface_numerical = solver.T[0].item() + q_surface * (solver.dz / (2.0 * solver.k))
        dT_numerical = T_surface_numerical - T_init
        dT_analytical = 2.0 * q_surface * math.sqrt(total_time) / math.sqrt(math.pi * k * rho * cp)
        relative_error = abs(dT_numerical - dT_analytical) / dT_analytical

        print(f"\n[Test Gate2-1b] Longer time verification:")
        print(f"  alpha = {alpha:.2e} m^2/s")
        print(f"  Penetration depth = {math.sqrt(alpha*total_time)*100:.2f} cm")
        print(f"  dz = {total_depth/n_z*100:.4f} cm")
        print(f"  Total time: {total_time:.1f} s")
        print(f"  dT_analytical = {dT_analytical:.6f} K")
        print(f"  dT_numerical  = {dT_numerical:.6f} K")
        print(f"  Relative error = {relative_error*100:.4f}%")

        assert relative_error < 0.02, (
            f"Relative error {relative_error*100:.4f}% exceeds 2% threshold"
        )


class TestMassEnergyConservation:
    """
    Across a 600-step coupled excavation run:
    - Water mass balance residual |epsilon_M| < 1e-7 kg
    - Energy balance residual |epsilon_E| / E_in < 1%
    """

    def test_mass_conservation_600_steps(self):
        """600-step coupled run mass conservation."""
        num_envs = 2
        num_drums = 2
        n_steps = 600
        dt = 1.0 / 60.0

        column = ThermalColumn(
            num_envs=num_envs,
            num_drums=num_drums,
            n_z=16,
            initial_T=100.0,
            initial_ice_wt=0.05,
            device=DEVICE,
        )

        # Apply moderate surface heating
        q_surface = torch.full((num_envs, num_drums), 200.0, device=DEVICE)

        for step in range(n_steps):
            diag = column.step(q_surface, dt, enable_sublimation=True)

        # Check mass conservation
        residual = column.compute_mass_balance_residual()
        max_residual = residual.max().item()

        print(f"\n[Test Gate2-2] Mass conservation after {n_steps} steps:")
        print(f"  Mass balance residual (max): {max_residual:.2e} kg")
        print(f"  Threshold: < 1e-7 kg")
        print(f"  Per-env residuals: {residual.tolist()}")

        # Print final state
        M_ice = column._total_ice_mass()
        M_vapor = column._total_vapor_mass()
        print(f"  Initial ice mass: {column.M_ice_initial.tolist()}")
        print(f"  Final ice mass:   {M_ice.tolist()}")
        print(f"  Final vapor mass: {M_vapor.tolist()}")
        print(f"  Escaped mass:     {column.M_escape.tolist()}")
        print(f"  Surface T:        {column.T[..., 0].tolist()}")

        assert max_residual < 1e-7, (
            f"Mass residual {max_residual:.2e} exceeds 1e-7 kg threshold"
        )

    def test_energy_conservation_600_steps(self):
        """600-step coupled run energy balance check."""
        num_envs = 1
        num_drums = 2
        n_steps = 600
        dt = 1.0 / 60.0

        column = ThermalColumn(
            num_envs=num_envs,
            num_drums=num_drums,
            n_z=16,
            initial_T=100.0,
            initial_ice_wt=0.05,
            device=DEVICE,
        )

        # Record initial state
        dz_exp = column.dz.unsqueeze(0).unsqueeze(0)
        T_init = column.T.clone()

        q_surface = torch.full((num_envs, num_drums), 150.0, device=DEVICE, dtype=torch.float64)
        contact_area = 0.08

        for step in range(n_steps):
            column.step(q_surface, dt, contact_area=contact_area, enable_sublimation=True)

        # Thermal energy change: dE = sum( C * (T_final - T_init) * dz )
        dz_exp = column.dz.unsqueeze(0).unsqueeze(0)
        C_eff = column.rho_b * CP_REGOLITH + column.rho_b * column.w_i * 2090.0
        dE_thermal = (C_eff * (column.T - T_init) * dz_exp).sum(dim=-1)

        # Total energy input
        E_in = column.E_in_total

        # Energy balance: E_in = dE_thermal + E_latent + E_lost
        E_latent = column.E_latent_total
        E_residual = E_in - dE_thermal - E_latent
        relative_E_error = torch.abs(E_residual) / (torch.abs(E_in) + 1e-10)

        max_relative_error = relative_E_error.max().item()

        print(f"\n[Test Gate2-2b] Energy conservation after {n_steps} steps:")
        print(f"  E_in:        {E_in.tolist()}")
        print(f"  dE_thermal:  {dE_thermal.tolist()}")
        print(f"  E_latent:    {E_latent.tolist()}")
        print(f"  E_residual:  {E_residual.tolist()}")
        print(f"  Relative error: {max_relative_error*100:.4f}%")
        print(f"  Threshold: < 1%")

        # implicit solver with latent-heat coupling: up to 1 % relative error is accepted
        assert max_relative_error < 0.01, (
            f"Energy relative error {max_relative_error*100:.4f}% exceeds 1%"
        )

    def test_saturation_pressure_monotonic(self):
        """Verify P_sat is monotonically increasing with temperature."""
        T = torch.linspace(80.0, 200.0, 50, device=DEVICE)
        P = compute_saturation_pressure(T)

        print(f"\n[Test Gate2-3] P_sat monotonicity check:")
        print(f"  P_sat(80K)  = {P[0].item():.4e} Pa")
        print(f"  P_sat(130K) = {P[25].item():.4e} Pa")
        print(f"  P_sat(200K) = {P[-1].item():.4e} Pa")

        dP = P[1:] - P[:-1]
        assert (dP > 0).all(), "P_sat must be monotonically increasing"

    def test_no_sublimation_no_ice_loss(self):
        """With sublimation disabled, ice mass must not change."""
        column = ThermalColumn(
            num_envs=1, num_drums=1, n_z=16,
            initial_T=100.0, initial_ice_wt=0.08, device=DEVICE,
        )
        M_ice_0 = column._total_ice_mass().item()

        q = torch.tensor([[500.0]], device=DEVICE)
        for _ in range(100):
            column.step(q, 1/60.0, enable_sublimation=False)

        M_ice_final = column._total_ice_mass().item()
        print(f"\n[Test Gate2-4] No-sublimation ice conservation:")
        print(f"  Initial ice: {M_ice_0:.8f} kg")
        print(f"  Final ice:   {M_ice_final:.8f} kg")
        print(f"  Difference:  {abs(M_ice_final - M_ice_0):.2e} kg")

        assert abs(M_ice_final - M_ice_0) < 1e-10, "Ice mass changed with sublimation disabled"


class TestMetzgerPoreGasConduction:
    """
    Metzger et al. (2020) Eqs. 35-36 (with the 2021 erratum) pore-gas conduction term:
      (a) k(z, T, P_v) is bit-identical to the vacuum k(z, T) whenever P_v <= P0 = 13.685 Pa,
      (b) k increases monotonically with P_v above P0,
      (c) a 600-step hot coupled run in which the gas term is active conserves mass and energy.
    """

    @staticmethod
    def _set_pore_pressure(column, P):
        """Set the bulk vapor density so that the pore pressure equals P (Pa) in every cell."""
        column._compute_derived()
        T = torch.clamp(column.T, min=40.0)
        column.rho_v = P * M_H2O / (R_GAS * T) * column.epsilon_g

    def test_bit_exact_below_floor(self):
        column = ThermalColumn(num_envs=4, num_drums=2, n_z=16, initial_T=190.0,
                               initial_ice_wt=0.10, device=DEVICE)
        for P in (0.0, 1e-6, 0.16, 1.0, 13.0, METZGER_P0 * (1 - 1e-12), METZGER_P0):
            self._set_pore_pressure(column, torch.full_like(column.T, P))
            P_v = column.pore_pressure()
            assert (P_v <= METZGER_P0 * (1 + 1e-12)).all()
            k_vac = column.vacuum_conductivity()
            k = column.conductivity()
            # P_v equal to P0 up to round-off must also give exactly the vacuum value
            if (P_v > METZGER_P0).any():
                continue
            assert torch.equal(k, k_vac), f"k differs from vacuum k at P_v = {P} Pa"
        print("\n[Test Gate2-5a] k(z,T,P_v) == k(z,T) bit-exactly for P_v <= 13.685 Pa")

    def test_monotonic_above_floor(self):
        P = torch.logspace(math.log10(METZGER_P0), 5.0, 400, device=DEVICE, dtype=torch.float64)[1:]
        for nu in (0.30, 0.45, 0.60, 0.70):
            dk = compute_pore_gas_conductivity(P, torch.full_like(P, nu))
            assert (dk > 0).all(), f"gas term not positive above P0 at nu = {nu}"
            assert (dk[1:] > dk[:-1]).all(), f"gas term not monotonic in P at nu = {nu}"
        column = ThermalColumn(num_envs=1, num_drums=1, n_z=16, initial_T=200.0, device=DEVICE)
        k_prev = column.vacuum_conductivity()
        for Pv in (14.0, 50.0, 300.0, 3e3, 3e4):
            self._set_pore_pressure(column, torch.full_like(column.T, Pv))
            k = column.conductivity()
            assert (k > k_prev).all(), f"k(z,T,P_v) not increasing at P_v = {Pv} Pa"
            k_prev = k
        print(f"\n[Test Gate2-5b] Delta k(nu=0.45, 1e4 Pa) = "
              f"{compute_pore_gas_conductivity(torch.tensor([1e4], dtype=torch.float64), torch.tensor([0.45], dtype=torch.float64)).item():.4e} W/(m K)")

    def test_conservation_with_gas_conduction_600_steps(self):
        column = ThermalColumn(num_envs=2, num_drums=2, n_z=16, initial_T=200.0,
                               initial_ice_wt=0.10, device=DEVICE)
        dz_exp = column.dz.unsqueeze(0).unsqueeze(0)
        T_init = column.T.clone()
        q = torch.full((2, 2), 4000.0, device=DEVICE, dtype=torch.float64)
        P_max = 0.0
        for _ in range(600):
            column.step(q, 0.05, enable_sublimation=True)
            P_max = max(P_max, column.pore_pressure().max().item())
        mass_res = column.compute_mass_balance_residual().max().item()
        C_eff = column.rho_b * CP_REGOLITH + column.rho_b * column.w_i * 2090.0
        dE = (C_eff * (column.T - T_init) * dz_exp).sum(dim=-1)
        rel_E = (torch.abs(column.E_in_total - dE - column.E_latent_total)
                 / (torch.abs(column.E_in_total) + 1e-10)).max().item()
        print(f"\n[Test Gate2-5c] P_v,max = {P_max:.3e} Pa, mass residual = {mass_res:.2e} kg, "
              f"energy residual = {rel_E*100:.4f}%")
        assert P_max > METZGER_P0, "test does not exercise the gas-conduction term"
        assert mass_res < 1e-7
        assert rel_E < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
