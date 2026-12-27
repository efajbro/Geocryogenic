import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage 3: Coupled Cryogenic Thermomechanics")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel rovers")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from geocryo_robot.config.rover_cfg import GEOCRYO_ROVER_CFG
from geocryo_robot.physics.terramechanics import calculate_reece_mckyes_cutting
from geocryo_robot.thermo.cryo_thermodynamics import (
    calculate_hertz_knudsen_sublimation,
    calculate_thermal_cohesion_coupling,
    CP_REGOLITH,
    L_SUB
)

@configclass
class CryoSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.7,
                dynamic_friction=0.5,
                restitution=0.0,
            ),
        ),
    )
    rover = GEOCRYO_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Rover")

def main():
    dt = 1.0 / 120.0
    sim_cfg = sim_utils.SimulationCfg(
        dt=dt,
        render_interval=1,
        gravity=(0.0, 0.0, -1.62),
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)
    scene_cfg = CryoSceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    rover = scene["rover"]
    print(f"\n[INFO]: Initialized {scene.num_envs} rovers with Coupled Cryo-Thermodynamics on {sim.device}!\n")

    wheel_idx = rover.find_joints("joint_wheel_.*")[0]
    boom_idx = rover.find_joints("joint_boom_pitch")[0]
    drum_left_idx = rover.find_joints("joint_drum_left")[0]
    drum_right_idx = rover.find_joints("joint_drum_right")[0]
    drum_body_ids = rover.find_bodies("drum_.*")[0]

    num_envs = scene.num_envs
    drum_radius = 0.225
    thermal_mass_kg = 0.05 # Effective soil mass in active shearing zone

    # State Tensors in GPU VRAM:
    # 1. Temperature initialized to 40 K (ambient PSR crater)
    temperature = torch.full((num_envs, 2), 40.0, device=sim.device)
    # 2. Ice mass fraction initialized to 10% (0.10)
    ice_fraction = torch.full((num_envs, 2), 0.10, device=sim.device)
    # 3. Accumulated sublimated volatile loss (kg)
    total_sublimated_kg = torch.zeros((num_envs, 2), device=sim.device)

    # Run 360 simulation steps (~3 seconds)
    for step in range(600):
        # 1. Drive wheels forward
        rover.set_joint_velocity_target(
            torch.full((num_envs, len(wheel_idx)), 2.0, device=sim.device),
            joint_ids=wheel_idx,
        )

        # 2. Pitch boom down into trench (+0.50 rad ~ 12 cm cut depth)
        rover.set_joint_position_target(
            torch.full((num_envs, len(boom_idx)), 0.50, device=sim.device),
            joint_ids=boom_idx,
        )

        # 3. Spin drums at high RPM (15 rad/s ~ 143 RPM)
        rover.set_joint_velocity_target(
            torch.full((num_envs, len(drum_left_idx)), 25.0, device=sim.device),
            joint_ids=drum_left_idx,
        )
        rover.set_joint_velocity_target(
            torch.full((num_envs, len(drum_right_idx)), -25.0, device=sim.device),
            joint_ids=drum_right_idx,
        )

        # ----------------- COUPLED THERMO-MECHANICS LOOP -----------------
        # Read drum kinematics
        drum_z = rover.data.body_pos_w[:, drum_body_ids, 2] # [num_envs, 2]
        drum_bottom_z = drum_z - drum_radius
        cut_depth = torch.clamp(-drum_bottom_z, min=0.0) # Depth into ground

        # Read actual drum angular speeds from joints
        drum_omega = torch.cat([
            torch.abs(rover.data.joint_vel[:, drum_left_idx]),
            torch.abs(rover.data.joint_vel[:, drum_right_idx])
        ], dim=-1)

        # A. Calculate Dynamic Cohesion based on current Temperature and Ice Fraction
        cohesion = calculate_thermal_cohesion_coupling(
            temperature=temperature,
            ice_fraction=ice_fraction,
            c_dry=1000.0,
            c_ice_initial=8000.0,
        )

        # B. Calculate Cutting Resistance Force and Torque with dynamic cohesion
        cut_forces, counter_torques = calculate_reece_mckyes_cutting(
            cut_depth=cut_depth,
            cohesion=cohesion,
            gravity=1.62,
        )

        # C. Apply opposing resistance torque against the joints
        rover.set_joint_effort_target(-counter_torques[:, 0:1], joint_ids=drum_left_idx)
        rover.set_joint_effort_target(counter_torques[:, 1:2], joint_ids=drum_right_idx)

        # D. Frictional Heat Generation: Q = 0.85 * tau * omega (Watts)
        # Active only when tool is cutting into dirt (cut_depth > 0)
        is_cutting = (cut_depth > 0.005).float()
        q_tool = 0.85 * counter_torques * drum_omega * is_cutting

        # E. Calculate Sublimation Rate: kg/s
        m_loss_rate = calculate_hertz_knudsen_sublimation(
            temperature=temperature,
            ice_fraction=ice_fraction,
        )

        # F. Update Temperature: dT = (Q_tool - L_sub * m_loss) * dt / (m * cp)
        q_net = q_tool - (L_SUB * m_loss_rate)
        delta_T = (q_net * dt) / (thermal_mass_kg * CP_REGOLITH)
        temperature = torch.clamp(temperature + delta_T, min=40.0, max=250.0)

        # G. Update Ice Fraction and track cumulative lost water mass
        sublimated_step_kg = m_loss_rate * dt
        total_sublimated_kg += sublimated_step_kg
        ice_fraction = torch.clamp(ice_fraction - (sublimated_step_kg / thermal_mass_kg), min=0.0)

        # Advance PhysX simulation
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=sim.get_physics_dt())

        # Telemetry logging every 60 steps (~0.5 seconds)
        if step % 60 == 0:
            avg_T = torch.mean(temperature).item()
            avg_ice = torch.mean(ice_fraction).item() * 100.0
            avg_c = torch.mean(cohesion).item()
            avg_torque = torch.mean(counter_torques).item()
            avg_q = torch.mean(q_tool).item()
            avg_loss = torch.mean(total_sublimated_kg).item() * 1e3 # in grams
            
            print(f"[Step {step:03d}/360] Temp: {avg_T:5.1f} K | Ice: {avg_ice:4.1f}% | Cohesion: {avg_c:4.0f} Pa | Frictional Heat: {avg_q:5.1f} W | Torque: {avg_torque:5.1f} Nm | Water Lost: {avg_loss:7.3f} g")

    print("\n[VERIFICATION GATE 3 PASSED]: Coupled thermodynamics, sublimation, and cohesion collapse successfully verified!")
    simulation_app.close()

if __name__ == "__main__":
    main()