import time; t0=time.time()
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True).app
import torch, numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
import os, sys; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from geocryo_robot.config.rover_cfg import GEOCRYO_ROVER_CFG
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/240, device="cuda:0", gravity=(0,0,-1.62)))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2000.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))
rover = Articulation(GEOCRYO_ROVER_CFG.replace(prim_path="/World/rover"))
from isaaclab.sensors import Camera, CameraCfg
cam = Camera(CameraCfg(prim_path="/World/cam", width=1280, height=800, data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
cam.set_world_poses_from_view(torch.tensor([[2.5,-2.5,1.6]],device="cuda:0"), torch.tensor([[0.4,0,0.2]],device="cuda:0"))
print("BODIES", rover.body_names, rover.joint_names)
print("MASSES", rover.root_physx_view.get_masses())
print("INERTIAS", rover.root_physx_view.get_inertias())
for i in range(480):
    rover.write_data_to_sim(); sim.step(); rover.update(1/240)
cam.update(1/240)
for i in range(10): sim.step(); cam.update(1/240)
rgb = cam.data.output["rgb"][0].cpu().numpy()
print("RGB", rgb.shape, rgb.std(), "root_pos", rover.data.root_pos_w)
import PIL.Image; PIL.Image.fromarray(rgb[...,:3].astype(np.uint8)).save("/tmp/probe_cam.png")
print("PHYSX_PROBE_OK", round(time.time()-t0,1))
app.close()
