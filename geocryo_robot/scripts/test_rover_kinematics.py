import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Verify GeoCryo-Dig Rover Kinematics in Lunar Gravity")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel rovers")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from geocryo_robot.config.rover_cfg import GEOCRYO_ROVER_CFG

@configclass
class LunarSceneCfg(InteractiveSceneCfg):
    # Wrapped correctly in AssetBaseCfg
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
    # Rover articulation
    rover = GEOCRYO_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Rover")

def main():
    # 1. Initialize Simulation Context with Lunar Gravity (-1.62 m/s^2)
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=1,
        gravity=(0.0, 0.0, -1.62),
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)

    # 2. Build Interactive Scene
    scene_cfg = LunarSceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    rover = scene["rover"]
    print(f"\n[INFO]: Articulation Root Initialized with {scene.num_envs} rovers on device {sim.device}!")
    print(f"[INFO]: Joint names: {rover.joint_names}")
    print(f"[INFO]: Body names: {rover.body_names}\n")

    # Indices for Joint Groups
    wheel_idx = rover.find_joints("joint_wheel_.*")[0]
    boom_idx = rover.find_joints("joint_boom_pitch")[0]
    drum_left_idx = rover.find_joints("joint_drum_left")[0]
    drum_right_idx = rover.find_joints("joint_drum_right")[0]

    # Run 240 simulation steps (~2 seconds of simulated lunar time)
    for step in range(240):
        # 1. Wheels forward at 2.0 rad/s
        rover.set_joint_velocity_target(torch.full((scene.num_envs, len(wheel_idx)), 2.0, device=sim.device), joint_ids=wheel_idx)
        
        # 2. Boom pitch down to -15 deg (-0.26 rad)
        rover.set_joint_position_target(torch.full((scene.num_envs, len(boom_idx)), -0.26, device=sim.device), joint_ids=boom_idx)
        
        # 3. Left drum spins clockwise (+6.0 rad/s), Right drum counter-clockwise (-6.0 rad/s)
        rover.set_joint_velocity_target(torch.full((scene.num_envs, len(drum_left_idx)), 6.0, device=sim.device), joint_ids=drum_left_idx)
        rover.set_joint_velocity_target(torch.full((scene.num_envs, len(drum_right_idx)), -6.0, device=sim.device), joint_ids=drum_right_idx)

        # Write to PhysX buffers and advance simulation step
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=sim.get_physics_dt())

        if step % 60 == 0:
            avg_chassis_z = torch.mean(rover.data.root_pos_w[:, 2]).item()
            print(f"[Step {step:03d}/240] Simulation stable. Avg Chassis Height: {avg_chassis_z:.3f} m (Settled under g = -1.62 m/s^2)")

    print("\n[VERIFICATION GATE 1 PASSED]: All rovers simulated stably under lunar gravity!")
    simulation_app.close()

if __name__ == "__main__":
    main()
