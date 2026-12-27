import time
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    MOTOR_STALL_TORQUE,
    DRUM_RADIUS,
    DRUM_WIDTH,
    LUNAR_G,
)
from geocryo_robot.physics.regolith_callback import (
    TerrainInventory,
    BucketMassInventory,
)
from geocryo_robot.thermo.cryo_thermodynamics import ThermalColumn
from geocryo_robot.benchmarks.validate_empirical import CryogenicStrengthModel
from geocryo_robot.brain.safety_shield import QPCBFSafetyFilter, CBFState
from geocryo_robot.run_paper_benchmarks import generate_paired_scenarios

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

def test_controllers_batch():
    scenarios = generate_paired_scenarios(25)
    B = len(scenarios)
    controllers = [
        ("fixed_conservative", "1. Fixed Conservative Schedule"),
        ("pid_feedback", "2. Classical PID Controller"),
        ("rl_heuristic_shield", "3. RL + Heuristic Threshold Shield"),
        ("rl_non_recurrent", "4. Parameter-Blind Non-Recurrent RL"),
        ("mhe_model_based_qp", "5. Transparent MHE + Formal QP-CBF (Ours)"),
        ("oracle_rl", "6. Privileged Oracle RL (Upper Bound)"),
    ]

    strength_model = CryogenicStrengthModel(phi_deg=38.0, device=DEVICE)
    bts_ref = strength_model.compute_bts(torch.tensor(77.2, device=DEVICE), torch.tensor(0.03, device=DEVICE))

    print("\n" + "=" * 90, flush=True)
    print(f"{'Controller Name':<42} | {'Specific Energy (J/g)':<21} | {'Loss Frac':<11} | {'Stalls':<8} | {'Succ Rate'}", flush=True)
    print("-" * 90, flush=True)

    for c_key, c_name in controllers:
        env_ids = torch.arange(B, device=DEVICE)
        T_init = torch.tensor([s["ambient_temp"] for s in scenarios], device=DEVICE, dtype=torch.float64).unsqueeze(1).unsqueeze(2).expand(B, 2, 16)
        w_ice = torch.tensor([s["ice_content"] for s in scenarios], device=DEVICE, dtype=torch.float64).unsqueeze(1).unsqueeze(2).expand(B, 2, 16)
        c_dry = torch.tensor([s["cohesion_dry"] for s in scenarios], device=DEVICE, dtype=torch.float32)
        d_target = torch.tensor([s["cut_depth_target"] for s in scenarios], device=DEVICE, dtype=torch.float32)
        rho_b = torch.tensor([[s["bulk_density"], s["bulk_density"]] for s in scenarios], device=DEVICE, dtype=torch.float32)

        col = ThermalColumn(num_envs=B, num_drums=2, n_z=16, device=DEVICE)
        col.T = T_init.clone()
        col.w_i = w_ice.clone()
        col._compute_derived()
        col.M_ice_initial = col._total_ice_mass().clone()
        col.M_vapor_initial = col._total_vapor_mass().clone()

        terrain = TerrainInventory(num_envs=B, device=DEVICE)
        bucket = BucketMassInventory(num_envs=B, num_drums=2, device=DEVICE)
        cbf = QPCBFSafetyFilter(num_envs=B, device=DEVICE)

        total_energy_J = torch.zeros(B, device=DEVICE)
        stalls = torch.zeros(B, device=DEVICE)
        overtemps = torch.zeros(B, device=DEVICE)
        pid_integral = torch.zeros(B, device=DEVICE)
        nominal_omega = 15.0
        dt = 1.0 / 60.0

        for step in range(300):
            T_surf = col.T[:, 0, 0].float()
            ice_surf = col.w_i[:, 0, 0].float()
            bts_val = strength_model.compute_bts(T_surf, ice_surf)
            # Scaled cryogenic strength grounded in Liu et al.
            c_dyn = c_dry * (bts_val / bts_ref)

            # Controller depth & omega commands
            if c_key == "fixed_conservative":
                omega = torch.full((B,), 8.0, device=DEVICE)
                d_cmd = torch.clamp(d_target, max=0.025)
            elif c_key == "pid_feedback":
                t_err = 130.0 - T_surf
                pid_integral += t_err * dt
                p_out = 0.15 * t_err + 0.01 * pid_integral
                omega = torch.clamp(nominal_omega + p_out, min=4.0, max=22.0)
                d_cmd = d_target
            elif c_key == "rl_heuristic_shield":
                omega = torch.full((B,), 18.0, device=DEVICE)
                mask = T_surf > 110.0
                omega[mask] *= 0.20
                d_cmd = d_target
            elif c_key == "rl_non_recurrent":
                omega = torch.full((B,), 22.0, device=DEVICE)
                d_cmd = d_target
            elif c_key == "mhe_model_based_qp":
                u_nom = torch.full((B, 3), 18.0, device=DEVICE)
                u_nom[:, 2] = 0.0
                state = CBFState(
                    T_surface=T_surf,
                    M_escape_cum=col.M_escape.sum(dim=-1).float(),
                    pitch=torch.zeros(B, device=DEVICE),
                    pitch_rate=torch.zeros(B, device=DEVICE),
                    wheel_loads=torch.full((B, 4), 25.0, device=DEVICE),
                    drum_omega=torch.full((B, 2), nominal_omega, device=DEVICE),
                )
                u_safe, _ = cbf.filter(u_nom, state)
                omega = u_safe[:, 0]
                d_cmd = d_target
            elif c_key == "oracle_rl":
                headroom = torch.clamp(145.0 - T_surf, min=0.0)
                omega = torch.clamp(6.0 + 0.4 * headroom, min=6.0, max=24.0)
                d_cmd = d_target

            actual_d = terrain.excavate(
                env_ids,
                torch.full((B,), step * 0.005, device=DEVICE),
                torch.zeros(B, device=DEVICE),
                d_cmd,
            )

            cohesion_t = torch.stack([c_dyn, c_dyn], dim=1)
            cut_depth_t = torch.stack([actual_d, actual_d], dim=1)

            P_min, _, _, _ = compute_cutting_force_vectorized(
                alpha_deg=60.0, delta_deg=20.0, phi_deg=38.0,
                cohesion=cohesion_t, bulk_density=rho_b,
                cut_depth=cut_depth_t, gravity=LUNAR_G, device=DEVICE,
            )

            tau_resist = P_min[:, 0] * DRUM_RADIUS
            stall_mask = tau_resist >= MOTOR_STALL_TORQUE
            stalls += stall_mask.float()
            torque_factor = torch.clamp(1.0 - tau_resist / MOTOR_STALL_TORQUE, min=0.0)
            actual_omega = torch.where(stall_mask, torch.zeros_like(omega), omega * torque_factor)

            q_friction = 0.85 * torch.minimum(tau_resist, torch.tensor(MOTOR_STALL_TORQUE, device=DEVICE)) * actual_omega / 0.08
            q_surface = torch.stack([q_friction, q_friction], dim=1).to(torch.float64)

            col.step(q_surface, dt, enable_sublimation=True)
            overtemps += (T_surf > 175.0).float()
            total_energy_J += tau_resist * actual_omega * dt

            sweep_vol = actual_d * DRUM_WIDTH * (actual_omega * DRUM_RADIUS * dt)
            captured_mass = sweep_vol * rho_b[:, 0]
            captured_t = torch.stack([captured_mass, captured_mass], dim=1)
            bucket.update(captured_t, torch.zeros(B, 2, device=DEVICE), dt)

        w_ice_vec = torch.tensor([s["ice_content"] for s in scenarios], device=DEVICE)
        retained_water_g = torch.clamp(bucket.mass.sum(dim=-1) * w_ice_vec * 1000.0, min=1e-4)
        escaped_water_g = col.M_escape.sum(dim=-1).float() * 0.08 * 1000.0

        specific_energy_J_per_g = total_energy_J / retained_water_g
        total_water_g = retained_water_g + escaped_water_g
        f_loss = escaped_water_g / torch.clamp(total_water_g, min=1e-4)
        success = (stalls == 0) & (overtemps == 0) & (f_loss < 0.15)

        mean_e = specific_energy_J_per_g.mean().item()
        std_e = specific_energy_J_per_g.std().item()
        mean_floss = f_loss.mean().item() * 100.0
        succ_rate = success.float().mean().item() * 100.0
        stall_count = int(stalls.sum().item())

        print(f"{c_name:<42} | {mean_e:8.2f} +/- {std_e:6.2f} J/g  | {mean_floss:6.2f}%    | {stall_count:<8} | {succ_rate:5.1f}%", flush=True)

    print("=" * 90, flush=True)

if __name__ == "__main__":
    test_controllers_batch()
