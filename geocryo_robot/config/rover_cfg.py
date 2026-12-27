import os
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

USD_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "usd/geocryo_rover.usd")

GEOCRYO_ROVER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=5.0,
            max_angular_velocity=20.0,
            max_depenetration_velocity=1.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.35),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "joint_boom_pitch": 0.0,
            "joint_wheel_.*": 0.0,
            "joint_drum_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["joint_wheel_.*"],
            effort_limit=80.0,
            velocity_limit=10.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "boom": ImplicitActuatorCfg(
            joint_names_expr=["joint_boom_pitch"],
            effort_limit=400.0,
            velocity_limit=1.0,
            stiffness=5000.0,
            damping=500.0,
        ),
        "drums": ImplicitActuatorCfg(
            joint_names_expr=["joint_drum_.*"],
            effort_limit=150.0,
            velocity_limit=15.0,
            stiffness=0.0,
            damping=5.0,
        ),
    },
)
