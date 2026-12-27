"""
Independent 3D multibody cross-validation of the batched coupled rover dynamics.

Engine: MuJoCo (MUJOCO_GL=egl). Isaac Lab / PhysX 5 was probed first and is not usable headless on
this WSL2 install (omni.rtx cannot create a GPU device; SimulationContext crashes), see
benchmarks/results/isaaclab_probe.json.

What is compared
  * Two trajectories are produced by the real Gate 5 closed-loop environment
    (run_paper_benchmarks.evaluate_batch, enable_rover_dynamics=True, full 50-scenario batch so that
    the traced episode is exactly the benchmark episode):
      A  Regime 1, scenario 26 (2.95x cobble under the front drum), controller 3c (sensor-reactive
         MHE-P cobble guard, which latches the emergency boom retraction d_dot = -0.10 m/s), sensor-noise
         seed 7, 5 s at 60 Hz.
      B  Regime 2, scenario 32, controller 4 (MHE + QP-CBF, thermal throttling), noise seed 7,
         30 s sustained cut at 20 Hz.
    Both trajectories come from the deterministic benchmark (scripts/run_optionb_benchmark.py,
    full 50-scenario batch); no learned policy is evaluated.
  * The per-step drum soil forces F_1, F_2 (drum frame), drum speeds, boom angle beta(t) and the
    commanded travel speed of the trace are injected unchanged into the MuJoCo model
    (usd/geocryo_rover.xml, built 1-to-1 from Table 1 / the URDF / the USD).
  * MuJoCo integrates the full rigid multibody (free-floating chassis, 4 wheel joints, boom joint with a
    stiff position servo, 2 drum joints with torque-limited speed servos). Wheel-soil forces are
    evaluated from MuJoCo's own wheel kinematics with the same Bekker load-sinkage (nonlinear,
    unilateral, no linearisation) and Janosi-Hanamoto traction laws as the batched model, and
    applied with mj_applyFT; native MuJoCo contacts are disabled.
  * Two MuJoCo variants: 'free_6dof' (all chassis DOF free) and 'yaw_locked' (lateral slide and yaw
    removed). Drum layout (URDF / MJCF): RASSOR 2.0 opposing drums on the
    chassis centreline (y_d = 0): drum 1 on the FRONT boom (pivot x = +0.50 m), drum 2 on the counter-rotating
    REAR boom (pivot x = -0.50 m, mirrored), both booms driven to the same angle beta. Their horizontal soil
    forces F_x,1 = -P_1 sin(alpha+delta) and F_x,2 = +P_2 sin(alpha+delta) cancel for P_1 = P_2 and, with y_d = 0,
    the structural yaw couple is identically zero (yaw_couple reports M_z from the injected forces). The chassis
    COM is centred (50/50 static axle loads).
  * The batched model has longitudinal rover inertia (v_x state, speed-servoed wheels, signed
    slip), unscaled drum forces and unilateral axle loads; wheel slip is compared as the signed slip
    s = (v_w - v_x) / max(v_w, v_x) in both engines.
  * The injected drum forces carry the exact FEE resultant direction (down-cutting mirror pair) and
    the passive drag of non-rotating drums; the drum payloads m_pay,j(t) of the trace are added to the MuJoCo drum
    body masses at every control step (point mass at the drum axle); the batched pitch equation now contains the
    d'Alembert surge-pitch moment about the moving elastic centre (its absence produced the Trajectory A pitch
    anti-correlation r = -0.848). A 10-scenario batch (5 Regime 1 + 5 Regime 2 episodes of controller 4, yaw-locked
    replay) is reported under "batch_validation". The injected drag of a NON-rotating drum is passive Coulomb friction
    in both engines: in MuJoCo its horizontal part opposes MuJoCo's own travel velocity (it never drives reverse travel;
    injecting the batched static reaction open-loop pushed two Regime 2 replays 2-8 m backwards).

  * "fixed_conservative_replay" replays controller 1 the same way (the batch scenarios of both
    regimes plus its Regime 2 lift-off scenarios). --fixed-conservative computes only this section and merges it into the
    existing JSON; the section carries its own timestamp, because the other sections may then predate it.
    --main-only (for 10-minute job limits) computes every other section and carries the existing controller 1
    section over unchanged; run --fixed-conservative right after it to refresh that section.

Run:  MUJOCO_GL=egl python3 scripts/multibody_crosscheck.py [--fixed-conservative | --main-only]
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
import json
import math
import time
import datetime

import numpy as np
import torch
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))

from geocryo_robot.physics import rover_dynamics as rd  # noqa: E402
from geocryo_robot.physics.terramechanics import DRUM_RADIUS, DRUM_WIDTH, LUNAR_G  # noqa: E402

RESULTS = os.path.join(ROOT, "benchmarks", "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
MJCF_PATH = os.path.join(ROOT, "usd", "geocryo_rover.xml")
MJ_DT = 0.001
SETTLE_S = 4.0
BOOM_KP, BOOM_KV, BOOM_EFFORT = 1.0e5, 2.5e3, 400.0
WHEEL_KV, WHEEL_EFFORT = 100.0, 80.0
DRUM_KV, DRUM_EFFORT = 50.0, 150.0
LAT_VEPS = 0.01                     # m/s, regularisation of the lateral Coulomb shear
TRENCH_HALF_W = rd.DRUM_Y + DRUM_WIDTH / 2.0
# Render-only: low-angle polar sun, 18 deg above the horizon (lunar south-pole illumination), unit vector of
# the light travel direction. No effect on the physics.
SUN_ELEVATION_DEG = 18.0
_SUN_AZ = math.atan2(-0.6, -0.25)
SUN_DIR = (math.cos(math.radians(SUN_ELEVATION_DEG)) * math.cos(_SUN_AZ),
           math.cos(math.radians(SUN_ELEVATION_DEG)) * math.sin(_SUN_AZ),
           -math.sin(math.radians(SUN_ELEVATION_DEG)))


# ---------------------------------------------------------------------------
#  MJCF (1-to-1 with Table 1 / URDF / USD)
# ---------------------------------------------------------------------------

def build_mjcf(yaw_locked: bool) -> str:
    ref = rd.static_reference()
    beta0 = rd.boom_angle_for_depth_scalar(0.0, ref["z_sink_mean"])
    z0 = rd.WHEEL_RADIUS - ref["z_sink_mean"]
    cx, cy, cz = rd.CHASSIS_SIZE
    if yaw_locked:
        base_joints = ('<joint name="root_x" type="slide" axis="1 0 0" damping="0"/>\n'
                       '      <joint name="root_z" type="slide" axis="0 0 1" damping="0"/>\n'
                       '      <joint name="root_pitch" type="hinge" axis="0 1 0" damping="0"/>\n'
                       '      <joint name="root_roll" type="hinge" axis="1 0 0" damping="0"/>')
    else:
        base_joints = '<freejoint name="root"/>'

    def wheel(name, x, y):
        spokes = "".join(
            f'<geom type="box" size="0.012 0.078 0.16" euler="0 {a:.4f} 0" material="hub" contype="0" conaffinity="0"/>'
            for a in (0.0, math.pi / 3, 2 * math.pi / 3))
        grousers = "".join(
            f'<geom type="box" size="0.012 0.077 0.012" pos="{0.198*math.cos(a):.4f} 0 {0.198*math.sin(a):.4f}" '
            f'euler="0 {-a:.4f} 0" material="tire" contype="0" conaffinity="0"/>' for a in np.linspace(0, 2 * math.pi, 18, endpoint=False))
        return f'''
      <body name="{name}" pos="{x} {y} 0">
        <joint name="joint_{name}" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="{rd.M_WHEEL}" diaginertia="{rd.WHEEL_INERTIA[0]} {rd.WHEEL_INERTIA[1]} {rd.WHEEL_INERTIA[2]}"/>
        <geom type="cylinder" size="{rd.WHEEL_RADIUS - 0.012} {rd.WHEEL_WIDTH/2}" zaxis="0 1 0" material="tire" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.07 {rd.WHEEL_WIDTH/2 + 0.004}" zaxis="0 1 0" material="hub" contype="0" conaffinity="0"/>
        {spokes}{grousers}
      </body>'''

    def drum(name, y):
        teeth = "".join(
            f'<geom type="box" size="0.035 {DRUM_WIDTH/2 - 0.01:.3f} 0.012" pos="{(DRUM_RADIUS-0.01)*math.cos(a):.4f} 0 {(DRUM_RADIUS-0.01)*math.sin(a):.4f}" '
            f'euler="0 {-a + 0.6:.4f} 0" material="tooth" contype="0" conaffinity="0"/>' for a in np.linspace(0, 2 * math.pi, 10, endpoint=False))
        return f'''
        <body name="{name}" pos="{rd.BOOM_LENGTH} {y} 0">
          <joint name="joint_{name}" type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="{rd.M_DRUM}" diaginertia="{rd.DRUM_INERTIA[0]} {rd.DRUM_INERTIA[1]} {rd.DRUM_INERTIA[2]}"/>
          <geom type="cylinder" size="{DRUM_RADIUS - 0.02} {DRUM_WIDTH/2 - 0.03}" zaxis="0 1 0" material="drum" contype="0" conaffinity="0"/>
          <geom type="cylinder" size="{DRUM_RADIUS} 0.012" pos="0 {DRUM_WIDTH/2 - 0.012} 0" zaxis="0 1 0" material="drumrim" contype="0" conaffinity="0"/>
          <geom type="cylinder" size="{DRUM_RADIUS} 0.012" pos="0 {-DRUM_WIDTH/2 + 0.012} 0" zaxis="0 1 0" material="drumrim" contype="0" conaffinity="0"/>
          {teeth}
        </body>'''

    def boom(name, pivot, quat, drum_name):
        # rear boom: rotated 180 deg about z, so its local +x points rearward and its local hinge axis +y is world -y;
        # the same joint angle beta therefore lowers both drums (mirror images)
        return f'''
      <body name="{name}" pos="{pivot[0]} {pivot[1]} {pivot[2]}" quat="{quat}">
        <joint name="joint_{name}" type="hinge" axis="0 1 0" range="{rd.BOOM_LIMITS[0]} {rd.BOOM_LIMITS[1]}"/>
        <inertial pos="{rd.BOOM_COM} 0 0" mass="{rd.M_BOOM_EACH}" diaginertia="{rd.BOOM_INERTIA_EACH[0]} {rd.BOOM_INERTIA_EACH[1]} {rd.BOOM_INERTIA_EACH[2]}"/>
        <geom type="box" size="{rd.BOOM_LENGTH/2} 0.03 0.035" pos="{rd.BOOM_LENGTH/2} 0.21 0" material="boom" contype="0" conaffinity="0"/>
        <geom type="box" size="{rd.BOOM_LENGTH/2} 0.03 0.035" pos="{rd.BOOM_LENGTH/2} -0.21 0" material="boom" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.05 0.24" zaxis="0 1 0" material="hub" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.04 0.235" pos="{rd.BOOM_LENGTH} 0 0" zaxis="0 1 0" material="hub" contype="0" conaffinity="0"/>
        {drum(drum_name, 0.0)}
      </body>'''

    trench_floor = "".join(
        f'<geom name="trench_{i}" type="box" size="0.05 {TRENCH_HALF_W:.3f} 0.25" pos="-50 0 -0.3" material="trench" contype="0" conaffinity="0"/>'
        for i in range(24))
    rng = np.random.RandomState(3)
    rocks = "".join(
        f'<geom type="ellipsoid" size="{s:.3f} {s*rng.uniform(0.7,1.1):.3f} {s*0.6:.3f}" pos="{x:.3f} {y:.3f} {s*0.15:.3f}" '
        f'euler="0 0 {rng.uniform(0, 3.14):.2f}" material="rock" contype="0" conaffinity="0"/>'
        for x, y, s in zip(rng.uniform(-3, 6, 70), np.concatenate([rng.uniform(-4, -0.6, 35), rng.uniform(0.6, 4, 35)]),
                           rng.uniform(0.012, 0.06, 70)))

    return f'''<mujoco model="geocryo_rover">
  <!-- Generated by scripts/multibody_crosscheck.py from physics/rover_dynamics.py constants
       (Table 1, urdf/geocryo_rover.urdf, usd/geocryo_rover.usd). Total mass {rd.M_TOTAL} kg.
       All geoms are visual (contype=conaffinity=0); wheel-soil forces are Bekker/Janosi-Hanamoto
       forces applied from Python. inertiafromgeom=false: only the <inertial> elements carry mass. -->
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="{MJ_DT}" gravity="0 0 {-LUNAR_G}" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1200" fovy="40"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.08 0.08 0.09" diffuse="0.14 0.14 0.15" specular="0.04 0.04 0.04"/>
    <map znear="0.01" zfar="60" shadowclip="7" shadowscale="0.9"/>
  </visual>
  <!-- Visual appearance only: flight-hardware materials, black lunar sky and an ~18 deg polar sun.
       No mass, inertia, joint, contact or actuator parameter depends on anything in <asset> or the lights. -->
  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0" width="256" height="256"/>
    <texture name="regolith" type="2d" builtin="flat" mark="random" random="0.22" rgb1="0.50 0.49 0.47" markrgb="0.40 0.39 0.38" width="1024" height="1024"/>
    <texture name="trenchtex" type="2d" builtin="flat" mark="random" random="0.30" rgb1="0.37 0.36 0.35" markrgb="0.28 0.27 0.26" width="512" height="512"/>
    <material name="regolith" texture="regolith" texrepeat="14 14" texuniform="true" specular="0.02" shininess="0"/>
    <material name="trench" texture="trenchtex" texrepeat="14 14" texuniform="true" specular="0.02" shininess="0"/>
    <material name="rock" rgba="0.42 0.41 0.40 1" specular="0.04"/>
    <material name="cobble" rgba="0.24 0.23 0.22 1" specular="0.15" shininess="0.2"/>
    <material name="chassis" rgba="0.72 0.75 0.78 1" specular="0.55" shininess="0.6"/>
    <material name="panel" rgba="0.05 0.07 0.11 1" specular="0.7" shininess="0.8"/>
    <material name="boom" rgba="0.22 0.25 0.29 1" specular="0.4" shininess="0.5"/>
    <material name="drum" rgba="0.45 0.50 0.56 1" specular="0.6" shininess="0.6"/>
    <material name="drumrim" rgba="0.50 0.53 0.57 1" specular="0.6" shininess="0.6"/>
    <material name="tooth" rgba="0.18 0.20 0.23 1" specular="0.5" shininess="0.5"/>
    <material name="tire" rgba="0.16 0.17 0.19 1" specular="0.1" shininess="0.1"/>
    <material name="hub" rgba="0.64 0.66 0.69 1" specular="0.7" shininess="0.6"/>
    <material name="gold" rgba="0.80 0.62 0.22 1" specular="0.75" shininess="0.8"/>
  </asset>
  <worldbody>
    <light name="sun" directional="true" pos="0 0 6" dir="{SUN_DIR[0]:.4f} {SUN_DIR[1]:.4f} {SUN_DIR[2]:.4f}" diffuse="0.80 0.78 0.74" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill" directional="true" pos="0 0 6" dir="0.4 0.3 -0.5" diffuse="0.07 0.07 0.08" specular="0 0 0" castshadow="false"/>
    <geom name="ground_left" type="box" size="20 9.5 0.25" pos="0 {TRENCH_HALF_W + 9.5:.4f} -0.25" material="regolith" contype="0" conaffinity="0"/>
    <geom name="ground_right" type="box" size="20 9.5 0.25" pos="0 {-TRENCH_HALF_W - 9.5:.4f} -0.25" material="regolith" contype="0" conaffinity="0"/>
    <geom name="ground_behind" type="box" size="10 {TRENCH_HALF_W:.4f} 0.25" pos="-10 0 -0.25" material="regolith" contype="0" conaffinity="0"/>
    <geom name="ground_ahead" type="box" size="10 {TRENCH_HALF_W:.4f} 0.25" pos="10 0 -0.25" material="regolith" contype="0" conaffinity="0"/>
    <geom name="ground_middle" type="box" size="0.5 {TRENCH_HALF_W:.4f} 0.25" pos="-50 0 -0.25" material="regolith" contype="0" conaffinity="0"/>
    {trench_floor}
    <geom name="cobble" type="ellipsoid" size="0.25 0.075 0.06" pos="-50 0 -1" material="cobble" contype="0" conaffinity="0"/>
    <geom name="cobble_b" type="ellipsoid" size="0.06 0.05 0.045" pos="-50 0 -1" material="cobble" contype="0" conaffinity="0"/>
    {rocks}
    <body name="base_link" pos="0 0 {z0:.5f}">
      {base_joints}
      <inertial pos="{rd.CHASSIS_COM[0]} {rd.CHASSIS_COM[1]} {rd.CHASSIS_COM[2]}" mass="{rd.M_CHASSIS}" diaginertia="{rd.CHASSIS_INERTIA[0]} {rd.CHASSIS_INERTIA[1]} {rd.CHASSIS_INERTIA[2]}"/>
      <geom type="box" size="{cx/2} {cy/2} {cz/2}" pos="0 0 0.1" material="chassis" contype="0" conaffinity="0"/>
      <geom type="box" size="{cx/2 - 0.04} {cy/2 - 0.03} 0.006" pos="-0.02 0 0.256" material="panel" contype="0" conaffinity="0"/>
      <geom type="box" size="0.12 0.18 0.03" pos="-0.3 0 0.28" material="gold" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.015 0.13" pos="0.38 0 0.38" material="hub" contype="0" conaffinity="0"/>
      <geom type="box" size="0.04 0.09 0.035" pos="0.40 0 0.52" material="hub" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.022 0.012" pos="0.445 0.045 0.52" zaxis="1 0 0" material="panel" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.022 0.012" pos="0.445 -0.045 0.52" zaxis="1 0 0" material="panel" contype="0" conaffinity="0"/>
      {wheel("wheel_fl", rd.WHEEL_X, rd.WHEEL_Y)}{wheel("wheel_fr", rd.WHEEL_X, -rd.WHEEL_Y)}{wheel("wheel_rl", -rd.WHEEL_X, rd.WHEEL_Y)}{wheel("wheel_rr", -rd.WHEEL_X, -rd.WHEEL_Y)}
      {boom("boom_front", rd.BOOM_PIVOTS[0], "1 0 0 0", "drum_front")}{boom("boom_rear", rd.BOOM_PIVOTS[1], "0 0 0 1", "drum_rear")}
    </body>
  </worldbody>
  <actuator>
    <position name="boom_front_servo" joint="joint_boom_front" kp="{BOOM_KP}" kv="{BOOM_KV}" forcerange="{-BOOM_EFFORT} {BOOM_EFFORT}" ctrlrange="-1 1"/>
    <position name="boom_rear_servo" joint="joint_boom_rear" kp="{BOOM_KP}" kv="{BOOM_KV}" forcerange="{-BOOM_EFFORT} {BOOM_EFFORT}" ctrlrange="-1 1"/>
    <velocity name="wheel_fl_motor" joint="joint_wheel_fl" kv="{WHEEL_KV}" forcerange="{-WHEEL_EFFORT} {WHEEL_EFFORT}"/>
    <velocity name="wheel_fr_motor" joint="joint_wheel_fr" kv="{WHEEL_KV}" forcerange="{-WHEEL_EFFORT} {WHEEL_EFFORT}"/>
    <velocity name="wheel_rl_motor" joint="joint_wheel_rl" kv="{WHEEL_KV}" forcerange="{-WHEEL_EFFORT} {WHEEL_EFFORT}"/>
    <velocity name="wheel_rr_motor" joint="joint_wheel_rr" kv="{WHEEL_KV}" forcerange="{-WHEEL_EFFORT} {WHEEL_EFFORT}"/>
    <velocity name="drum_front_motor" joint="joint_drum_front" kv="{DRUM_KV}" forcerange="{-DRUM_EFFORT} {DRUM_EFFORT}"/>
    <velocity name="drum_rear_motor" joint="joint_drum_rear" kv="{DRUM_KV}" forcerange="{-DRUM_EFFORT} {DRUM_EFFORT}"/>
  </actuator>
</mujoco>
'''


# ---------------------------------------------------------------------------
#  Gate 5 trajectories (batched coupled model, closed loop)
# ---------------------------------------------------------------------------

def generate_trajectories():
    """Gate 5 trajectories from the deterministic benchmark (full 50-scenario batch, noise seed 7)."""
    sys.path.insert(0, HERE)
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    specs = {
        "A_regime1_cobble_emergency_retraction": dict(
            regime=1, idx=26, controller="mhe_p_cobble_guard",
            description="Regime 1 scenario 26 (2.95x cobble under the front drum), Option B controller 3c sensor-reactive "
                        "MHE-P + ground-contact band (cobble guard latching the emergency boom retraction "
                        "d_dot = -0.10 m/s), noise seed 7"),
        "B_regime2_sustained_warm_rim_cut": dict(
            regime=2, idx=32, controller="mhe_qpcbf",
            description="Regime 2 scenario 32, 30 s sustained cut with thermal throttling, Option B controller 4 "
                        "MHE + QP-CBF with the ground-contact (heave) barrier min(N_f, N_r) >= 17.5 N, noise seed 7"),
    }
    out = {}
    for name, s in specs.items():
        t0 = time.time()
        sc = ob.scenarios(s["regime"])
        r = ob.evaluate(sc, s["controller"], s["regime"], ob.NOISE_SEEDS[0], sm, ref, trace_env=s["idx"])
        tr = r.pop("trace")
        tr["description"] = s["description"]
        print(f"  [{name}] batched closed-loop trace generated in {time.time() - t0:.1f} s", flush=True)
        out[name] = tr
    return out


BATCH_SPECS = {1: [0, 10, 20, 26, 40], 2: [5, 15, 25, 32, 45]}
BATCH_CONTROLLER = "mhe_qpcbf"
FC_CONTROLLER = "fixed_conservative"
FC_MAX_LIFTOFF = 5              # lift-off scenarios replayed per regime (those with the most batched lift-off steps)


def _replay_row(tr, reg, i, controller):
    """Yaw-locked MuJoCo replay of one batched trace -> the agreement row of the batch tables."""
    t0 = time.time()
    _, mj, _ = replay(tr, yaw_locked=True)
    c = compare(tr, mj)
    row = {"regime": reg, "scenario": i, "controller": controller, "n_steps": c["n_steps"],
           "pitch_rmse_deg": c["pitch_rmse_deg"], "pitch_pearson_r": c["pitch_pearson_r"],
           "slip_rmse": c["wheel_slip"]["rmse"],
           "axle_load_rmse_N": c["axle_load_rmse_N"]["both"],
           "axle_load_rmse_front_N": c["axle_load_rmse_N"]["front"],
           "axle_load_rmse_rear_N": c["axle_load_rmse_N"]["rear"],
           "airborne_steps_multibody": c["multibody_only"]["axle_airborne_steps"],
           "liftoff_steps_batched": c["batched_wheel_liftoff_steps"],
           "distance_m_batched": c["multibody_only"]["distance_m"]["batched"],
           "distance_m_multibody": c["multibody_only"]["distance_m"]["multibody"],
           "grounded_pitch_rmse_deg": c["grounded_only"]["pitch_rmse_deg"],
           "grounded_pitch_pearson_r": c["grounded_only"]["pitch_pearson_r"],
           "payload_final_kg": c["payload_final_kg"], "wall_time_s": time.time() - t0}
    vals = [v for k, v in row.items() if isinstance(v, float)]
    row["has_nan"] = bool(any(not math.isfinite(v) for v in vals if v is not None))
    print(f"  [{controller} R{reg} #{i}] pitch RMSE {row['pitch_rmse_deg']:.3f} deg r {row['pitch_pearson_r']:.3f} "
          f"slip RMSE {row['slip_rmse']:.4f} N RMSE {row['axle_load_rmse_N']:.2f} N airborne "
          f"{row['airborne_steps_multibody']} (batched lift-off {row['liftoff_steps_batched']}) dist "
          f"{row['distance_m_batched']:.3f}/{row['distance_m_multibody']:.3f} m", flush=True)
    return row


def _fc_regime(reg):
    """Controller 1 in one regime: full 50-scenario batch (noise seed 7), replay of the batch scenarios and of the
    lift-off scenarios."""
    sys.path.insert(0, HERE)
    torch.set_num_threads(1)
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    sc = ob.scenarios(reg)
    r = ob.evaluate(sc, FC_CONTROLLER, reg, ob.NOISE_SEEDS[0], sm, ref, trace_env=list(range(len(sc))))
    lift = np.asarray(r["liftoff_steps"])
    lifted = [int(i) for i in np.argsort(-lift, kind="stable") if lift[i] > 0]
    chosen = lifted[:FC_MAX_LIFTOFF]
    rows = []
    for i in sorted(set(BATCH_SPECS[reg]) | set(chosen)):
        row = _replay_row(r["traces"][i], reg, i, FC_CONTROLLER)
        row["selected_as"] = "+".join([s for s, t in (("batch", i in BATCH_SPECS[reg]), ("liftoff", i in chosen)) if t])
        rows.append(row)
    return {"rows": rows, "liftoff_scenarios_batched": {str(i): int(lift[i]) for i in sorted(lifted)},
            "liftoff_scenarios_replayed": sorted(chosen), "n_scenarios_simulated": len(sc)}


def fixed_conservative_replay():
    """MuJoCo replay of controller 1, including its Regime 2 lift-off scenarios."""
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(2) as pool:
        res = dict(zip((1, 2), pool.map(_fc_regime, (1, 2))))
    per = {}
    for reg, R in res.items():
        a = lambda k: np.array([np.nan if r_[k] is None else r_[k] for r_ in R["rows"]], float)
        per[str(reg)] = {"n": len(R["rows"]), "pitch_rmse_deg_mean": float(a("pitch_rmse_deg").mean()),
                         "pitch_pearson_r_mean": float(np.nanmean(a("pitch_pearson_r"))),
                         "pitch_pearson_r_min": float(np.nanmin(a("pitch_pearson_r"))),
                         "axle_load_rmse_N_mean": float(a("axle_load_rmse_N").mean()),
                         "airborne_steps_multibody_total": int(a("airborne_steps_multibody").sum()),
                         "liftoff_steps_batched_total": int(a("liftoff_steps_batched").sum()),
                         "distance_gap_m_mean": float((a("distance_m_batched") - a("distance_m_multibody")).mean()),
                         "liftoff_scenarios_batched": R["liftoff_scenarios_batched"],
                         "n_liftoff_scenarios_batched": len(R["liftoff_scenarios_batched"]),
                         "liftoff_scenarios_replayed": R["liftoff_scenarios_replayed"],
                         "n_scenarios_simulated": R["n_scenarios_simulated"]}
    rows = res[1]["rows"] + res[2]["rows"]
    return {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "option_b_phase": "4",
            "controller": FC_CONTROLLER, "noise_seed": 7, "variant": "yaw_locked", "rows": rows, "per_regime": per,
            "n_nan_rows": int(sum(r_["has_nan"] for r_ in rows)),
            "selection": f"batch scenarios {BATCH_SPECS} plus up to {FC_MAX_LIFTOFF} scenarios per regime with the most "
                         "batched lift-off steps",
            "note": "computed on the Phase 4 Step 1 plant; sections of this file with an earlier timestamp_utc were "
                    "computed on the Phase 3A plant until the Step 2 regeneration"}


def batch_validation():
    """10-scenario batch: 5 Regime 1 + 5 Regime 2 episodes of controller 4 (noise seed 7), each replayed in the
    yaw-locked MuJoCo model with the same injected drum forces and payloads."""
    sys.path.insert(0, HERE)
    import run_optionb_benchmark as ob
    sm, ref = ob.strength()
    rows = []
    for reg, idxs in BATCH_SPECS.items():
        sc = ob.scenarios(reg)
        r = ob.evaluate(sc, BATCH_CONTROLLER, reg, ob.NOISE_SEEDS[0], sm, ref, trace_env=list(idxs))
        for i in idxs:
            rows.append(_replay_row(r["traces"][i], reg, i, BATCH_CONTROLLER))
    arr = lambda k: np.array([r_[k] for r_ in rows], float)
    summ = {}
    for reg in (1, 2):
        sel = [r_ for r_ in rows if r_["regime"] == reg]
        a = lambda k: np.array([r_[k] for r_ in sel], float)
        summ[str(reg)] = {"n": len(sel), "pitch_rmse_deg_mean": float(a("pitch_rmse_deg").mean()),
                          "pitch_pearson_r_mean": float(np.nanmean(a("pitch_pearson_r"))),
                          "pitch_pearson_r_min": float(np.nanmin(a("pitch_pearson_r"))),
                          "slip_rmse_mean": float(a("slip_rmse").mean()),
                          "axle_load_rmse_N_mean": float(a("axle_load_rmse_N").mean()),
                          "airborne_steps_total": int(a("airborne_steps_multibody").sum()),
                          "distance_gap_m_mean": float((a("distance_m_batched") - a("distance_m_multibody")).mean())}
    return {"controller": BATCH_CONTROLLER, "noise_seed": 7, "variant": "yaw_locked", "scenarios": BATCH_SPECS,
            "n_scenarios": len(rows), "rows": rows, "per_regime": summ,
            "n_nan_rows": int(sum(r_["has_nan"] for r_ in rows)),
            "pitch_pearson_r_positive_all": bool(np.all(arr("pitch_pearson_r") > 0))}


# ---------------------------------------------------------------------------
#  MuJoCo replay with the same drum forces
# ---------------------------------------------------------------------------

class MujocoRover:
    def __init__(self, yaw_locked: bool):
        self.yaw_locked = yaw_locked
        self.m = mujoco.MjModel.from_xml_string(build_mjcf(yaw_locked))
        self.d = mujoco.MjData(self.m)
        bid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.chassis = bid("base_link")
        self.wheels = [bid(n) for n in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")]
        self.front = np.array([True, True, False, False])
        self.drums = [bid("drum_front"), bid("drum_rear")]
        self.drum_mass0 = [float(self.m.body_mass[b]) for b in self.drums]
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.boom_qs = [self.m.jnt_qposadr[jid("joint_boom_front")], self.m.jnt_qposadr[jid("joint_boom_rear")]]
        self.boom_q = self.boom_qs[0]
        self.drum1_dof = self.m.jnt_dofadr[jid("joint_drum_front")]
        self.ref = rd.static_reference()
        self.beta0 = rd.boom_angle_for_depth_scalar(0.0, self.ref["z_sink_mean"])
        self.tau_d = None
        self._vel = np.zeros(6)
        self.total_mass = float(self.m.body_mass.sum())
        self.body_masses = {mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i): float(self.m.body_mass[i])
                            for i in range(self.m.nbody) if self.m.body_mass[i] > 0}
        for q in self.boom_qs:
            self.d.qpos[q] = self.beta0
        mujoco.mj_forward(self.m, self.d)

    def R(self):
        return self.d.xmat[self.chassis].reshape(3, 3)

    def pitch(self):
        R = self.R()
        return math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))

    def roll_yaw(self):
        R = self.R()
        return math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])

    def body_vel(self, b, local=False):
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, self._vel, 1 if local else 0)
        return self._vel[:3].copy(), self._vel[3:].copy()

    def pitch_rate(self):
        return self.body_vel(self.chassis, local=True)[0][1]

    def wheel_forces(self, apply=True):
        """Bekker (nonlinear, unilateral) + Janosi-Hanamoto wheel forces from MuJoCo's own wheel state."""
        R = self.R()
        hx = R[:, 0].copy(); hx[2] = 0.0; hx /= np.linalg.norm(hx)
        hy = np.cross([0.0, 0.0, 1.0], hx)
        y_axle = R[:, 1]
        p = np.stack([self.d.xpos[w] for w in self.wheels])
        vel = [self.body_vel(w) for w in self.wheels]
        w_ang = np.stack([v[0] for v in vel]); v_lin = np.stack([v[1] for v in vel])
        z = np.clip(rd.WHEEL_RADIUS - p[:, 2], 0.0, None)
        zdot = -v_lin[:, 2]
        zt = torch.tensor(z, dtype=torch.float64)
        N_el = rd.bekker_wheel_load(zt).numpy()
        dNdz = rd.bekker_K() * math.sqrt(2.0 * rd.WHEEL_RADIUS) * np.sqrt(z)
        N = np.where(z > 0, np.clip(N_el + self.tau_d * dNdz * zdot, 0.0, None), 0.0)
        v_long = v_lin @ hx; v_lat = v_lin @ hy
        u = (w_ang @ y_axle) * rd.WHEEL_RADIUS
        s = np.clip((u - v_long) / np.maximum(np.maximum(np.abs(u), np.abs(v_long)), 1e-3), -1.0, 1.0)
        T = rd.janosi_wheel_traction(torch.tensor(s), torch.tensor(N), zt).numpy()
        Rr = np.where(N > 0, rd.rolling_resistance(z), 0.0) * np.tanh(v_long / LAT_VEPS)
        F_long = T - Rr
        F_lat = -math.tan(math.radians(rd.PHI_SURF_DEG)) * N * np.tanh(v_lat / LAT_VEPS)
        if apply:
            for i, w in enumerate(self.wheels):
                F = F_long[i] * hx + F_lat[i] * hy + np.array([0.0, 0.0, N[i]])
                pt = p[i] - np.array([0.0, 0.0, rd.WHEEL_RADIUS])
                mujoco.mj_applyFT(self.m, self.d, F, np.zeros(3), pt, w, self.d.qfrc_applied)
        return {"N": N, "s": s, "T": T, "R": Rr, "F_long": F_long, "z": z}

    def drum_contact_world(self, j):
        return self.d.xpos[self.drums[j]] - DRUM_RADIUS * self.R()[:, 2]

    def apply_drum_forces(self, F_body):
        R = self.R()
        for j in range(2):
            mujoco.mj_applyFT(self.m, self.d, R @ F_body[j], np.zeros(3), self.drum_contact_world(j),
                              self.drums[j], self.d.qfrc_applied)

    def set_payload(self, pay):
        """Drum payload (kg) as a point mass at each drum axle (the drum body origin): only body_mass changes."""
        for j in range(2):
            self.m.body_mass[self.drums[j]] = self.drum_mass0[j] + float(pay[j])

    def set_ctrl(self, beta_t, beta_dot_t, v_cmd, omega_abs):
        self.d.ctrl[0] = beta_t + (BOOM_KV / BOOM_KP) * beta_dot_t      # ramp-lag feedforward, front boom
        self.d.ctrl[1] = self.d.ctrl[0]                                  # rear boom (mirrored joint, same angle)
        self.d.ctrl[2:6] = v_cmd / rd.WHEEL_RADIUS
        # paper sense sigma_j = +1/-1; the rear drum's local axis is world -y (rotated boom), so the same local
        # command sign gives the opposite world rotation sense (counter-rotation)
        self.d.ctrl[6] = -omega_abs[0]
        self.d.ctrl[7] = -omega_abs[1]

    def forward_velocity(self):
        R = self.R()
        hx = R[:, 0].copy(); hx[2] = 0.0; hx /= np.linalg.norm(hx)
        return float(self.body_vel(self.chassis)[1] @ hx)

    def substep(self, F_body, dragged=None):
        self.d.qfrc_applied[:] = 0.0
        wf = self.wheel_forces(apply=True)
        if F_body is not None:
            if dragged is not None and dragged.any():
                # passive (Coulomb) ploughing drag of a non-rotating drum: the injected force is the batched model's
                # drag / static reaction, which opposes the travel; it may never drive the MuJoCo rover backwards, so
                # its horizontal part follows MuJoCo's own travel velocity: unchanged while v_x >= 0, reversed with
                # tanh(v_x / V_REG) once v_x < 0 (friction opposes the reverse motion)
                v = self.forward_velocity()
                if v < 0.0:
                    F_body = F_body.copy()
                    for j in range(2):
                        if dragged[j]:
                            F_body[j, 0] = abs(F_body[j, 0]) * (-math.tanh(v / LAT_VEPS))
            self.apply_drum_forces(F_body)
        mujoco.mj_step(self.m, self.d)
        return wf


def replay(trace, yaw_locked: bool, snapshot_steps=()):
    rover = MujocoRover(yaw_locked)
    rover.tau_d = rd.RoverDynamics(1).tau_d
    dt = trace["dt_s"]
    n_sub = int(round(dt / MJ_DT))
    v_cmd = trace["v_cmd_m_s"]
    n = len(trace["t_s"])
    F = np.zeros((n, 2, 3))
    F[:, 0, 0], F[:, 0, 2] = trace["Fx_drum1_N"], trace["Fz_drum1_N"]
    F[:, 1, 0], F[:, 1, 2] = trace["Fx_drum2_N"], trace["Fz_drum2_N"]
    beta = np.array(trace["beta_rad"])
    om = np.stack([trace["omega_drum1"], trace["omega_drum2"]], axis=1)
    pay = np.stack([trace.get("payload_drum1_kg", [0.0] * n), trace.get("payload_drum2_kg", [0.0] * n)], axis=1)
    drg = np.stack([np.asarray(trace.get("dragged_drum1", [False] * n), dtype=bool),
                    np.asarray(trace.get("dragged_drum2", [False] * n), dtype=bool)], axis=1)

    # settle at rest attitude (drums on the surface, no cutting load), rolling at v_cmd, drums spinning
    n_settle = int(SETTLE_S / MJ_DT)
    for i in range(n_settle):
        ramp = min(1.0, i / (0.5 * n_settle))
        rover.set_ctrl(rover.beta0, 0.0, v_cmd * ramp, om[0] * ramp)
        rover.substep(None)
    rest_pitch = rover.pitch()
    rest_roll, rest_yaw = rover.roll_yaw()
    x0 = float(rover.d.xpos[rover.chassis][0])
    contact0 = rover.drum_contact_world(0).copy()
    contact0_2 = rover.drum_contact_world(1).copy()

    rec = {k: [] for k in ("pitch_deg", "pitch_rate_deg_s", "slip_mean", "N_front", "N_rear", "tip_margin",
                           "wheel_horizontal_reaction", "roll_deg", "yaw_deg", "boom_err_deg", "x_m",
                           "boom_torque_Nm", "drum_omega_err")}
    snaps = {}
    beta_prev = rover.beta0
    for k in range(n):
        bdot = (beta[k] - beta_prev) / dt
        rover.set_payload(pay[k])
        for i in range(n_sub):
            bt = beta_prev + (beta[k] - beta_prev) * (i + 1) / n_sub
            rover.set_ctrl(bt, bdot, v_cmd, om[k])
            wf = rover.substep(F[k], drg[k])
        beta_prev = beta[k]
        roll, yaw = rover.roll_yaw()
        rec["pitch_deg"].append(math.degrees(rover.pitch() - rest_pitch))
        rec["pitch_rate_deg_s"].append(math.degrees(rover.pitch_rate()))
        rec["slip_mean"].append(float(np.mean(wf["s"])))
        Nf, Nr = float(wf["N"][rover.front].sum()), float(wf["N"][~rover.front].sum())
        rec["N_front"].append(Nf); rec["N_rear"].append(Nr)
        rec["tip_margin"].append(min(Nf, Nr) / rd.W_LUNAR)
        rec["wheel_horizontal_reaction"].append(float(wf["F_long"].sum()))
        rec["roll_deg"].append(math.degrees(roll - rest_roll))
        rec["yaw_deg"].append(math.degrees(yaw - rest_yaw))
        rec["boom_err_deg"].append(math.degrees(rover.d.qpos[rover.boom_q] - beta[k]))
        rec.setdefault("boom_rear_err_deg", []).append(math.degrees(rover.d.qpos[rover.boom_qs[1]] - beta[k]))
        rec["x_m"].append(float(rover.d.xpos[rover.chassis][0]) - x0)
        rec["boom_torque_Nm"].append(float(rover.d.actuator_force[0]))
        rec["drum_omega_err"].append(float(abs(rover.d.ctrl[6] - rover.d.qvel[rover.drum1_dof])))
        if k in snapshot_steps:
            snaps[k] = {"qpos": rover.d.qpos.copy(), "qvel": rover.d.qvel.copy(),
                        "contact1": rover.drum_contact_world(0).copy(), "contact2": rover.drum_contact_world(1).copy()}
    return rover, rec, {"rest_pitch_deg": math.degrees(rest_pitch), "x0": x0, "contact0": contact0, "contact0_drum2": contact0_2,
                        "snapshots": snaps}


# ---------------------------------------------------------------------------
#  Metrics
# ---------------------------------------------------------------------------

def _rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _yaw_couple(trace):
    """Yaw couple of the injected drum forces about the chassis centre line, M_z = -sum_j y_j F_x,j (N m)."""
    fx1, fx2 = np.array(trace["Fx_drum1_N"]), np.array(trace["Fx_drum2_N"])
    mz = -(rd.DRUM_Y * fx1 + (-rd.DRUM_Y) * fx2)
    sym = np.isclose(fx1, -fx2, rtol=1e-9, atol=1e-9) & (np.abs(fx1) > 1e-9)
    return {"drum_lateral_offset_y_d_m": rd.DRUM_Y, "layout": rd.DRUM_LAYOUT,
            "M_z_mean_Nm": float(mz.mean()), "M_z_peak_abs_Nm": float(np.max(np.abs(mz))),
            "symmetric_cut_steps": int(sym.sum()),
            "M_z_mean_in_symmetric_cut_steps_Nm": float(mz[sym].mean()) if sym.any() else None,
            "net_Fx_drum_frame_peak_abs_N": float(np.max(np.abs(fx1 + fx2))),
            "note": "M_z = -sum_j y_j F_x,j of the injected drum forces; both drums on the centreline (y_d = 0), so "
                    "the structural yaw couple of the Phase 1 side-by-side layout is absent (identically zero)"}


def _grounded(trace, mj, pb, pm, sb, sm_):
    """Agreement restricted to the surrogate's validity regime: steps where BOTH engines have both axles loaded
    (batched: no wheel_liftoff in the step; MuJoCo: tip margin > 0)."""
    gb = ~np.array(trace.get("wheel_liftoff", [False] * len(pb)), dtype=bool)
    gm = np.array(mj["tip_margin"]) > 0.0
    g = gb & gm
    n = int(g.sum())
    return {"n_grounded_steps": n, "n_steps": int(len(pb)), "grounded_fraction": n / max(len(pb), 1),
            "pitch_rmse_deg": _rmse(pb[g], pm[g]) if n else None,
            "pitch_pearson_r": _pearson(pb[g], pm[g]) if n > 2 else None,
            "slip_rmse": _rmse(sb[g], sm_[g]) if n else None,
            "definition": "steps with batched wheel_liftoff == False AND MuJoCo min-axle tip margin > 0"}


def _distance_attribution(trace, mj):
    """Split the batched-vs-MuJoCo travel-distance gap by mechanism, per control step.

    The batched longitudinal state is clamped at v_x >= 0 (rover_dynamics.step: v_new = clamp(v + h a, min=0)): when
    the net backward force (drum F_x + rolling resistance) exceeds the maximum Janosi-Hanamoto thrust at slip s = 1,
    the batched rover stops instead of being pushed backwards. MuJoCo integrates the same applied force laws without
    that floor, so the rover moves backwards with its wheels spinning forward (s = 1)."""
    xb = np.asarray(trace["x_m"], float); xb = xb - xb[0]
    xm = np.asarray(mj["x_m"], float)
    dxb = np.diff(np.concatenate([[0.0], xb])); dxm = np.diff(np.concatenate([[0.0], xm]))
    floor = np.asarray(trace.get("v_floor_hit", [False] * len(xb)), dtype=bool)
    back = dxm < 0.0
    gap = dxb - dxm
    return {
        "batched_distance_m": float(xb[-1]), "multibody_distance_m": float(xm[-1]),
        "gap_total_m": float(gap.sum()),
        "batched_v_floor_steps": int(floor.sum()),
        "gap_in_batched_v_floor_steps_m": float(gap[floor].sum()),
        "multibody_backward_travel_m": float(-dxm[back].sum()),
        "multibody_backward_steps": int(back.sum()),
        "gap_in_multibody_backward_steps_m": float(gap[back].sum()),
        "gap_in_other_steps_m": float(gap[~(floor | back)].sum()),
        "multibody_min_forward_velocity_m_s": float(np.min(dxm) / float(trace["dt_s"])),
        "mechanism": ("batched v_x >= 0 floor (no reverse travel): when the net backward drum force plus rolling "
                      "resistance exceeds the maximum Janosi-Hanamoto thrust at s = 1, the batched rover stops while "
                      "MuJoCo (same applied wheel / drum force laws, no floor) is pushed backwards with the wheels "
                      "spinning forward. Not a cross-check bug and not a Janosi-vs-Coulomb difference (all MuJoCo "
                      "geoms are visual-only; wheel-soil forces are the same Bekker / Janosi-Hanamoto laws)."),
    }


def compare(trace, mj):
    pb = np.array(trace["pitch_deg"]); pm = np.array(mj["pitch_deg"])
    sb = np.array(trace.get("slip_signed", trace["slip"])); sm_ = np.array(mj["slip_mean"])
    hb = np.array(trace["wheel_horizontal_reaction_N"]); hm = np.array(mj["wheel_horizontal_reaction"])
    Fx_inj = np.array(trace["Fx_drum1_N"]) + np.array(trace["Fx_drum2_N"])
    return {
        "n_steps": int(len(pb)),
        "pitch_rmse_deg": _rmse(pb, pm),
        "pitch_peak_abs_deg": {"batched": float(np.max(np.abs(pb))), "multibody": float(np.max(np.abs(pm)))},
        "pitch_pearson_r": _pearson(pb, pm),
        "pitch_mean_deg": {"batched": float(pb.mean()), "multibody": float(pm.mean())},
        "pitch_rate_peak_abs_deg_s": {"batched": float(np.max(np.abs(trace["pitch_rate_deg_s"]))),
                                      "multibody": float(np.max(np.abs(mj["pitch_rate_deg_s"])))},
        "pitch_rate_rmse_deg_s": _rmse(trace["pitch_rate_deg_s"], mj["pitch_rate_deg_s"]),
        "net_horizontal_reaction": {
            "wheel_ground_horizontal_reaction_rmse_N": _rmse(hb, hm),
            "wheel_ground_horizontal_reaction_mean_N": {"batched": float(hb.mean()), "multibody": float(hm.mean())},
            "wheel_ground_horizontal_reaction_peak_abs_N": {"batched": float(np.max(np.abs(hb))),
                                                           "multibody": float(np.max(np.abs(hm)))},
            "injected_drum_net_Fx_drum_frame_rmse_N": 0.0,
            "injected_drum_net_Fx_drum_frame_peak_abs_N": float(np.max(np.abs(Fx_inj))),
            "note": ("drum forces are injected identically into both engines (their difference is zero by "
                     "construction); the engine-dependent horizontal reaction is the wheel-ground force "
                     "sum(T_i - R_i) that balances it"),
        },
        "wheel_slip": {"batched_mean": float(sb.mean()), "multibody_mean": float(sm_.mean()),
                       "batched_peak": float(sb.max()), "multibody_peak": float(sm_.max()),
                       "multibody_min": float(sm_.min()), "rmse": _rmse(sb, sm_),
                       "pearson_r": _pearson(sb, sm_),
                       "definition": "signed slip s = (v_w - v_x) / max(v_w, v_x) in [-1, 1] in both engines "
                                     "(batched: rover v_x state; multibody: mean of the four wheels)"},
        "tip_over_margin_min": {"batched": float(np.min(trace["tip_margin"])),
                                "multibody": float(np.min(mj["tip_margin"])),
                                "note": "both engines unilateral (axle loads >= 0); 0 = an axle has lifted off"},
        "axle_load_rmse_N": {"front": _rmse(trace["N_front_N"], mj["N_front"]),
                             "rear": _rmse(trace["N_rear_N"], mj["N_rear"]),
                             "both": _rmse(np.concatenate([trace["N_front_N"], trace["N_rear_N"]]),
                                           np.concatenate([mj["N_front"], mj["N_rear"]]))},
        "payload_final_kg": [float(trace.get("payload_drum1_kg", [0.0])[-1]), float(trace.get("payload_drum2_kg", [0.0])[-1])],
        "multibody_only": {
            "roll_peak_abs_deg": float(np.max(np.abs(mj["roll_deg"]))),
            "yaw_change_final_deg": float(mj["yaw_deg"][-1]),
            "yaw_peak_abs_deg": float(np.max(np.abs(mj["yaw_deg"]))),
            "boom_tracking_rmse_deg": float(np.sqrt(np.mean(np.square(mj["boom_err_deg"])))),
            "boom_servo_torque_peak_abs_Nm": float(np.max(np.abs(mj["boom_torque_Nm"]))),
            "distance_m": {"batched": float(trace["x_m"][-1] - trace["x_m"][0]), "multibody": float(mj["x_m"][-1])},
            "axle_airborne_steps": int(np.sum(np.array(mj["tip_margin"]) <= 0.0)),
        },
        "grounded_only": _grounded(trace, mj, pb, pm, sb, sm_),
        "travel_distance_attribution": _distance_attribution(trace, mj),
        "batched_wheel_liftoff_steps": int(np.sum(np.array(trace.get("wheel_liftoff", [False] * len(pb)), dtype=bool))),
        "batched_min_axle_load_N": float(np.min(trace.get("min_axle_load_N", [float("nan")]))),
        "batched_max_abs_dvdt_m_s2": float(np.max(trace.get("a_x_abs_max_m_s2", [float("nan")]))),
        "yaw_couple": _yaw_couple(trace),
        "pitch_excitation_nonzero": {"batched": bool(np.max(np.abs(pb)) > 0.05),
                                     "multibody": bool(np.max(np.abs(pm)) > 0.05)},
    }


# ---------------------------------------------------------------------------
#  Renders
# ---------------------------------------------------------------------------

def _set_geom(m, name, pos, size=None, quat=None):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    m.geom_pos[g] = pos
    if size is not None:
        m.geom_size[g] = size
    if quat is not None:
        m.geom_quat[g] = quat


def stage_scene(rover, trace, info, k, cobble_world):
    m, d = rover.m, rover.d
    snap = info["snapshots"][k]
    d.qpos[:] = snap["qpos"]; d.qvel[:] = snap["qvel"]
    mujoco.mj_forward(m, d)
    # two centreline trenches: the front drum's (from its start to its current face) and the rear drum's
    x1s, x1f = float(info["contact0"][0]) - 0.02, float(snap["contact1"][0])
    x2s, x2f = float(info["contact0_drum2"][0]) - 0.02, float(snap["contact2"][0])
    _set_geom(m, "ground_ahead", [x1f + 10.0, 0.0, -0.25])
    _set_geom(m, "ground_behind", [x2s - 10.0, 0.0, -0.25])
    if x2f < x1s:
        _set_geom(m, "ground_middle", [0.5 * (x2f + x1s), 0.0, -0.25], [0.5 * (x1s - x2f), TRENCH_HALF_W, 0.25])
    xs = np.array(trace["x_m"][:k + 1]) - trace["x_m"][0]
    for j, (xa0, xb0, key) in enumerate(((x1s, x1f, "depth_cut_m"), (x2s, min(x2f, x1s) if x2f < x1s else x2f, "depth_cut_drum2_m"))):
        depth = np.array(trace[key][:k + 1])
        edges = np.linspace(xa0, xb0, 13)
        for i in range(12):
            xa, xb = edges[i], edges[i + 1]
            frac = (0.5 * (xa + xb) - xa0) / max(xb0 - xa0, 1e-6)
            dd = float(np.interp(frac * xs[-1], xs, depth)) if xs[-1] > 0 else float(depth[-1])
            dd = max(dd, 0.004)
            _set_geom(m, f"trench_{12 * j + i}", [0.5 * (xa + xb), 0.0, -dd - 0.25], [0.5 * abs(xb - xa) + 1e-4, TRENCH_HALF_W, 0.25])
    (cx, cy, cz), yaw = cobble_world
    _set_geom(m, "cobble", [cx, cy, cz], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    _set_geom(m, "cobble_b", [cx + 0.12, cy + 0.33, -0.01])


def render(rover, path, lookat, distance, azimuth, elevation, sun_dir, width=1600, height=1000):
    sun = mujoco.mj_name2id(rover.m, mujoco.mjtObj.mjOBJ_LIGHT, "sun")
    rover.m.light_dir[sun] = np.asarray(sun_dir, float) / np.linalg.norm(sun_dir)
    mujoco.mj_forward(rover.m, rover.d)        # world light directions are computed in mj_kinematics
    renderer = mujoco.Renderer(rover.m, height=height, width=width)
    try:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        opt = mujoco.MjvOption()
        renderer.update_scene(rover.d, camera=cam, scene_option=opt)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
        img = renderer.render().copy()
    finally:
        renderer.close()                      # clean EGL teardown
    from PIL import Image
    Image.fromarray(img).save(path)
    return img.shape, float(img.std())


# ---------------------------------------------------------------------------

def _jsonable(o, path="$"):
    """numpy scalars/arrays -> Python floats/lists (logged), so the result JSON is always serialisable."""
    if isinstance(o, dict):
        return {k: _jsonable(v, f"{path}.{k}") for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v, f"{path}[{i}]") for i, v in enumerate(o)]
    if isinstance(o, np.ndarray):
        print(f"  (json) ndarray {o.shape} at {path} -> list")
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def _previous_fixed_conservative():
    """--main-only: the controller 1 section of the existing JSON (None if there is none)."""
    path = os.path.join(RESULTS, "multibody_crosscheck.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("fixed_conservative_replay")


def main_fixed_conservative():
    """Only the controller 1 section, merged into the existing JSON (every other section is left untouched)."""
    t0 = time.time()
    sec = fixed_conservative_replay()
    sec["runtime_s"] = time.time() - t0
    path = os.path.join(RESULTS, "multibody_crosscheck.json")
    with open(path) as f:
        out = json.load(f)
    out["fixed_conservative_replay"] = _jsonable(sec)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{'reg':>3} {'scen':>4} {'selected':>14} {'pitch RMSE deg':>15} {'r':>7} {'axle RMSE N':>12} {'airborne MJ':>12} "
          f"{'lift-off batched':>17} {'dist batched/MJ m':>18}")
    for r_ in sec["rows"]:
        print(f"{r_['regime']:3d} {r_['scenario']:4d} {r_['selected_as']:>14} {r_['pitch_rmse_deg']:15.3f} "
              f"{r_['pitch_pearson_r']:7.3f} {r_['axle_load_rmse_N']:12.2f} {r_['airborne_steps_multibody']:12d} "
              f"{r_['liftoff_steps_batched']:17d} {r_['distance_m_batched']:9.2f}/{r_['distance_m_multibody']:.2f}")
    for reg, p in sec["per_regime"].items():
        print(f"R{reg}: batched lift-off in {p['n_liftoff_scenarios_batched']}/{p['n_scenarios_simulated']} scenarios; means over "
              f"{p['n']} replays: pitch RMSE {p['pitch_rmse_deg_mean']:.3f} deg, r {p['pitch_pearson_r_mean']:.3f} (min "
              f"{p['pitch_pearson_r_min']:.3f}), axle-load RMSE {p['axle_load_rmse_N_mean']:.2f} N, airborne steps MuJoCo "
              f"{p['airborne_steps_multibody_total']} / batched lift-off steps {p['liftoff_steps_batched_total']}")
    print(f"merged fixed_conservative_replay into {path} ({sec['runtime_s']:.1f} s)")


def main():
    if "--fixed-conservative" in sys.argv[1:]:
        return main_fixed_conservative()
    t_start = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(MJCF_PATH, "w") as f:
        f.write(build_mjcf(yaw_locked=False))
    print(f"MuJoCo {mujoco.__version__} (MUJOCO_GL={os.environ.get('MUJOCO_GL')}); MJCF written to {MJCF_PATH}")

    print("Generating Gate 5 trajectories with the batched coupled model ...", flush=True)
    trajs = generate_trajectories()

    trA = trajs["A_regime1_cobble_emergency_retraction"]
    hit1 = np.array(trA["cobble_hit"]); dd = np.diff(np.concatenate([[0.0], trA["depth_m"]])) / trA["dt_s"]
    k_first = int(np.argmax(hit1 > 0)) if hit1.any() else len(hit1) // 2
    # iso view once the drums are 0.44 m past the cobble: trench and cobble zone both in the open
    k_iso = min(int(np.searchsorted(np.array(trA["x_m"]), trA["x_m"][k_first] + 0.44)), len(hit1) - 1)
    k_retract = int(np.argmin(dd))
    snaps_A = (k_iso, k_retract, k_first)

    results = {}
    mj_infos = {}
    for name, tr in trajs.items():
        results[name] = {"description": tr["description"], "scenario": tr["scenario"], "controller": tr["controller"],
                         "dt_s": tr["dt_s"], "v_cmd_m_s": tr["v_cmd_m_s"],
                         "batched_episode_metrics": tr["episode_metrics"], "multibody": {}}
        for variant in ("yaw_locked", "free_6dof"):
            t0 = time.time()
            rover, mj, info = replay(tr, yaw_locked=(variant == "yaw_locked"),
                                     snapshot_steps=snaps_A if name.startswith("A_") else ())
            cmp = compare(tr, mj)
            cmp["multibody_rest_pitch_abs_deg"] = info["rest_pitch_deg"]
            cmp["wall_time_s"] = time.time() - t0
            results[name]["multibody"][variant] = cmp
            mj_infos[(name, variant)] = (rover, mj, info)
            print(f"  [{name} | {variant}] pitch RMSE {cmp['pitch_rmse_deg']:.3f} deg, r = {cmp['pitch_pearson_r']:.3f}, "
                  f"peak {cmp['pitch_peak_abs_deg']['batched']:.3f} / {cmp['pitch_peak_abs_deg']['multibody']:.3f} deg, "
                  f"yaw final {cmp['multibody_only']['yaw_change_final_deg']:.1f} deg "
                  f"({cmp['wall_time_s']:.1f} s)", flush=True)
        results[name]["traces"] = {
            "t_s": tr["t_s"], "pitch_deg_batched": tr["pitch_deg"],
            "pitch_deg_multibody_yaw_locked": mj_infos[(name, "yaw_locked")][1]["pitch_deg"],
            "pitch_deg_multibody_free_6dof": mj_infos[(name, "free_6dof")][1]["pitch_deg"],
            "slip_batched": tr["slip"], "slip_multibody_yaw_locked": mj_infos[(name, "yaw_locked")][1]["slip_mean"],
            "tip_margin_batched": tr["tip_margin"],
            "tip_margin_multibody_yaw_locked": mj_infos[(name, "yaw_locked")][1]["tip_margin"],
        }

    # ---- renders (Trajectory A, yaw-locked replay) ----
    rover, mj, info = mj_infos[("A_regime1_cobble_emergency_retraction", "yaw_locked")]
    k0 = snaps_A[2]
    c1 = info["snapshots"][k0]["contact1"]
    # cobble placed where MuJoCo's front drum is when the injected cobble load starts (|x - x_c| < 40 mm); the
    # front drum grinds off its top, the remnant protrudes from the trench floor at the local cut depth
    d_cob = float(max(trA["depth_cut_m"][k0:k0 + 20]))
    c_center = np.array([c1[0] + 0.04, 0.0, -d_cob - 0.029])
    cobble_world = (c_center, 0.0)                              # long axis along the centreline track
    renders = {}
    stage_scene(rover, trA, info, snaps_A[0], cobble_world)
    base = rover.d.xpos[rover.chassis].copy()
    shp, sd = render(rover, os.path.join(FIG_DIR, "fig_multibody_render_iso.png"),
                     lookat=[base[0] + 0.20, 0.0, 0.05], distance=3.7, azimuth=-118.0, elevation=-36.0,
                     sun_dir=SUN_DIR)
    renders["fig_multibody_render_iso.png"] = {"step": snaps_A[0], "t_s": trA["t_s"][snaps_A[0]], "shape": list(shp),
                                               "rgb_std": sd,
                                               "event": "front-drum trench through the cobble zone (0.44 m past the cobble), rear-drum trench behind"}
    stage_scene(rover, trA, info, snaps_A[1], cobble_world)
    base = rover.d.xpos[rover.chassis].copy()
    shp, sd = render(rover, os.path.join(FIG_DIR, "fig_multibody_render_side.png"),
                     lookat=[base[0] + 0.0, 0.0, 0.12], distance=3.5, azimuth=-90.0, elevation=-6.0,
                     sun_dir=SUN_DIR)
    renders["fig_multibody_render_side.png"] = {"step": snaps_A[1], "t_s": trA["t_s"][snaps_A[1]], "shape": list(shp),
                                                "rgb_std": sd, "event": "emergency boom retraction (most negative depth rate)"}

    print("10-scenario batch validation ...", flush=True)
    batch = batch_validation()
    probe_path = os.path.join(RESULTS, "isaaclab_probe.json")
    probe = json.load(open(probe_path)) if os.path.exists(probe_path) else None
    rdm = rd.RoverDynamics(1)
    m_free = mj_infos[("A_regime1_cobble_emergency_retraction", "free_6dof")][0]
    out = {
        "engine": {"name": "MuJoCo", "version": mujoco.__version__, "render_backend": f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}",
                   "timestep_s": MJ_DT, "integrator": "implicitfast", "python_bindings": "mujoco (pip)"},
        "engine_selection": {
            "isaac_lab_probe": probe,
            "reason": "Isaac Lab / PhysX 5 failed the headless probe on WSL2 (omni.rtx: 'No device could be created'; "
                      "SimulationContext crashed before any physics step), so MuJoCo was locked as the independent engine. "
                      "No PhysX result is reported anywhere.",
        },
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": {
            "mjcf": "usd/geocryo_rover.xml",
            "total_mass_kg": m_free.total_mass, "table1_total_mass_kg": rd.M_TOTAL,
            "mass_matches_table1_within_0p1kg": bool(abs(m_free.total_mass - 108.0) <= 0.1),
            "body_masses_kg": m_free.body_masses,
            "wheel_radius_m": rd.WHEEL_RADIUS, "wheel_width_m": rd.WHEEL_WIDTH, "wheelbase_m": rd.WHEELBASE,
            "boom_length_m": rd.BOOM_LENGTH, "drum_radius_m": DRUM_RADIUS, "drum_width_m": DRUM_WIDTH,
            "gravity_m_s2": -float(m_free.m.opt.gravity[2]),
            "inertias": "diagonal inertias of urdf/geocryo_rover.urdf for every body",
            "wheel_soil": "Bekker n=1 rigid-wheel load-sinkage (nonlinear, unilateral) + stiffness-proportional damping "
                          "(same time constant as the batched c_theta/k_theta) + Janosi-Hanamoto thrust + compaction "
                          "resistance, from MuJoCo wheel kinematics; lateral Coulomb shear tan(phi) N tanh(v_y/0.01)",
            "actuators": {"boom": f"position servo kp={BOOM_KP}, kv={BOOM_KV}, |tau|<={BOOM_EFFORT} N m (Isaac cfg effort limit)",
                          "wheels": f"velocity servo kv={WHEEL_KV}, |tau|<={WHEEL_EFFORT} N m",
                          "drums": f"velocity servo kv={DRUM_KV}, |tau|<={DRUM_EFFORT} N m (stall limit)"},
        },
        "batched_model": {"module": "physics/rover_dynamics.py", "drum_layout": rd.DRUM_LAYOUT,
                          "drum_x_ref_m": list(rd.DRUM_X_REF), "drum_lateral_offset_y_d_m": rd.DRUM_Y,
                          "chassis_com_m": list(rd.CHASSIS_COM), "k_theta_Nm_rad": rdm.k_theta, "c_theta_Nms_rad": rdm.c_theta,
                          "A_ref_kgm2": rdm.A_ref, "elastic_centre_x_m": rdm.x_e,
                          "pitch_natural_frequency_Hz": math.sqrt(rdm.k_theta / rdm.A_ref) / (2 * math.pi),
                          "static_axle_loads_N": {"front": rdm.ref["N_f"], "rear": rdm.ref["N_r"]}},
        "pitch_sign_convention": "rotation about +y, positive = nose down, relative to the static rest attitude",
        "batched_surrogate_validity": {
            "valid_regime": "grounded contact only: N_front > 0 AND N_rear > 0 (both axles loaded)",
            "statement": "the planar batched surrogate is valid strictly in the grounded contact regime. Its pitch "
                         "equation is written about the ground-level elastic centre E with quasi-static heave; once an "
                         "axle lifts off it neither rotates about the centre of mass nor integrates free flight, so "
                         "pitch / slip agreement with the 6-DOF MuJoCo model is only claimed while both axles are "
                         "loaded. The Phase 2A-Patch ground-contact barrier (min(N_hat_f, N_hat_r) >= 17.5 N) keeps "
                         "the controlled trajectories inside this regime except at unforeseen cobble impacts.",
            "grounded_step_metrics": "trajectories.*.multibody.*.grounded_only (steps where both engines have both "
                                     "axles loaded)",
        },
        "trajectories": results,
        "renders": renders,
        "discrepancy_sources": [
            "batched pitch stiffness is the Bekker law linearised at the static axle loads; MuJoCo uses the nonlinear "
            "z^1.5 law and unilateral contact, so the two separate once an axle unloads or lifts off",
            "batched heave is quasi-static (no vertical inertia); MuJoCo integrates heave, roll and wheel dynamics",
            "batched longitudinal state is floored at v_x >= 0 (no reverse travel); MuJoCo has no such floor, so under a "
            "net backward drum force exceeding the maximum wheel thrust it moves backwards (see "
            "trajectories.*.multibody.*.travel_distance_attribution)",
            "batched longitudinal dynamics: one rigid mass, wheels speed-servoed exactly to v_w (slip from the v_x state); "
            "MuJoCo: wheel inertia and finite-gain, torque-limited wheel velocity servos (kv 100, 80 N m)",
            "batched boom motion is an exact kinematic input (angular impulse at control-step boundaries); MuJoCo tracks it "
            "with a finite-bandwidth torque-limited servo",
            "drum layout (Option B Phase 2A): RASSOR 2.0 opposing front/rear drums on the centreline (y_d = 0); the "
            "structural yaw couple of the Phase 1 side-by-side layout is identically zero (see "
            "trajectories.*.multibody.*.yaw_couple), so any free 6-DOF yaw comes only from MuJoCo's lateral wheel shear "
            "and roll dynamics, which the planar batched model does not have",
            "the front and rear booms are servoed to the same angle in both engines; MuJoCo tracks it with two "
            "finite-bandwidth torque-limited servos",
            "both engines use unilateral wheel contact; the batched model clamps the linear-spring demand at zero and removes "
            "the lifted axle's stiffness, MuJoCo integrates the nonlinear unilateral Bekker contact with heave",
        ],
        "batch_validation": batch,
        "fixed_conservative_replay": (_previous_fixed_conservative() if "--main-only" in sys.argv[1:]
                                      else fixed_conservative_replay()),
        "runtime_s": time.time() - t_start,
    }
    out = _jsonable(out)
    with open(os.path.join(RESULTS, "multibody_crosscheck.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {os.path.join(RESULTS, 'multibody_crosscheck.json')} ({time.time() - t_start:.1f} s)")


if __name__ == "__main__":
    main()
