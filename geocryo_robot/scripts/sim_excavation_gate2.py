import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage 2 Verification: Coupled Terramechanics Callback")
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

@configclass
class ExcavationSceneCfg(InteractiveSceneCfg):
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
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=1,
        gravity=(0.0, 0.0, -1.62),
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)
    scene_cfg = ExcavationSceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    rover = scene["rover"]
    print(f"\n[INFO]: Initialized {scene.num_envs} rovers on {sim.device}!\n")

    wheel_idx = rover.find_joints("joint_wheel_.*")[0]
    boom_idx = rover.find_joints("joint_boom_pitch")[0]
    drum_left_idx = rover.find_joints("joint_drum_left")[0]
    drum_right_idx = rover.find_joints("joint_drum_right")[0]
    drum_body_ids = rover.find_bodies("drum_.*")[0]

    drum_radius = 0.225
    cohesion = 8000.0 # 8 kPa frozen regolith

    # Force initial boom pitch angle directly into state at step 0
    # In Isaac Lab, the revolute joint angle limit is in degrees in USD (-35 to +45)
    # Pitch target: 0.50 rad (~28 degrees down)
    for step in range(360):
        # 1. Drive forward
        rover.set_joint_velocity_target(
            torch.full((scene.num_envs, len(wheel_idx)), 2.0, device=sim.device),
            joint_ids=wheel_idx,
        )

        # 2. Command Boom Pitch Downward (Phase A: 0.55 rad deep, Phase B: 0.30 rad shallow)
        target_pitch = 0.55 if step < 180 else 0.30
        rover.set_joint_position_target(
            torch.full((scene.num_envs, len(boom_idx)), target_pitch, device=sim.device),
            joint_ids=boom_idx,
        )

        # 3. Command Drum Speeds (10 rad/s)
        rover.set_joint_velocity_target(
            torch.full((scene.num_envs, len(drum_left_idx)), 10.0, device=sim.device),
            joint_ids=drum_left_idx,
        )
        rover.set_joint_velocity_target(
            torch.full((scene.num_envs, len(drum_right_idx)), -10.0, device=sim.device),
            joint_ids=drum_right_idx,
        )

        # Advance physics step
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=sim.get_physics_dt())

        # 4. Telemetry Inspection
        drum_z = rover.data.body_pos_w[:, drum_body_ids, 2] # shape: [num_envs, 2]
        drum_bottom_z = drum_z - drum_radius
        cut_depth = torch.clamp(-drum_bottom_z, min=0.0)

        cut_forces, counter_torques = calculate_reece_mckyes_cutting(
            cut_depth,
            cohesion=cohesion,
            gravity=1.62,
        )

        if step % 60 == 0:
            actual_pitch = torch.mean(rover.data.joint_pos[:, boom_idx]).item()
            actual_drum_bottom_z = torch.mean(drum_bottom_z).item()
            avg_depth = torch.mean(cut_depth).item() * 100.0
            avg_torque = torch.mean(counter_torques).item()
            drum_speed = torch.mean(torch.abs(rover.data.joint_vel[:, drum_left_idx])).item()
            
            print(f"[Step {step:03d}/360] Boom Pitch: {actual_pitch:+.3f} rad | Drum Bottom Z: {actual_drum_bottom_z:+.3f} m | Cut Depth: {avg_depth:4.1f} cm | Resistance Torque: {avg_torque:5.1f} N*m | Drum Speed: {drum_speed:4.1f} rad/s")

    print("\n[DIAGNOSTIC TEST COMPLETE]")
    simulation_app.close()

if __name__ == "__main__":
    main()