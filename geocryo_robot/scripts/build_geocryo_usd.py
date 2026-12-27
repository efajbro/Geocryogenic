import os, argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app_launcher = AppLauncher(parser.parse_args())
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "usd/geocryo_rover.usd")
if os.path.exists(out_path):
    os.remove(out_path)
stage = Usd.Stage.CreateNew(out_path)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

root = "/geocryo_rover"
root_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
stage.SetDefaultPrim(root_prim)
UsdPhysics.ArticulationRootAPI.Apply(root_prim)

chassis = f"{root}/base_link"
cp = UsdGeom.Xform.Define(stage, chassis).GetPrim()
UsdPhysics.RigidBodyAPI.Apply(cp)
m = UsdPhysics.MassAPI.Apply(cp)
m.CreateMassAttr(60.0)
m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.1))

cb = UsdGeom.Cube.Define(stage, f"{chassis}/collision")
cb.CreateSizeAttr(1.0)
cb.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, 0.1))
cb.AddScaleOp().Set(Gf.Vec3f(1.0, 0.6, 0.3))
UsdPhysics.CollisionAPI.Apply(cb.GetPrim())

wheels = {
    "wheel_fl": (0.35, 0.38, 0.0),
    "wheel_fr": (0.35, -0.38, 0.0),
    "wheel_rl": (-0.35, 0.38, 0.0),
    "wheel_rr": (-0.35, -0.38, 0.0)
}
for name, pos in wheels.items():
    wp = f"{root}/{name}"
    w = UsdGeom.Xform.Define(stage, wp)
    w.AddTranslateOp().Set(Gf.Vec3f(*pos))
    UsdPhysics.RigidBodyAPI.Apply(w.GetPrim())
    UsdPhysics.MassAPI.Apply(w.GetPrim()).CreateMassAttr(4.0)
    c = UsdGeom.Cylinder.Define(stage, f"{wp}/collision")
    c.CreateRadiusAttr(0.2)
    c.CreateHeightAttr(0.15)
    c.CreateAxisAttr(UsdGeom.Tokens.y)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    j = UsdPhysics.RevoluteJoint.Define(stage, f"{chassis}/joint_{name}")
    j.CreateAxisAttr("Y")
    j.CreateBody0Rel().SetTargets([Sdf.Path(chassis)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(wp)])
    j.CreateLocalPos0Attr(Gf.Vec3f(*pos))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

boom = f"{root}/boom_arm"
bp = UsdGeom.Xform.Define(stage, boom)
bp.AddTranslateOp().Set(Gf.Vec3f(0.5, 0.0, 0.15))
UsdPhysics.RigidBodyAPI.Apply(bp.GetPrim())
bm = UsdPhysics.MassAPI.Apply(bp.GetPrim())
bm.CreateMassAttr(8.0)
bm.CreateCenterOfMassAttr(Gf.Vec3f(0.25, 0, 0))
bc = UsdGeom.Cube.Define(stage, f"{boom}/collision")
bc.CreateSizeAttr(1.0)
bc.AddTranslateOp().Set(Gf.Vec3f(0.25, 0, 0))
bc.AddScaleOp().Set(Gf.Vec3f(0.5, 0.2, 0.08))
UsdPhysics.CollisionAPI.Apply(bc.GetPrim())
bj = UsdPhysics.RevoluteJoint.Define(stage, f"{chassis}/joint_boom_pitch")
bj.CreateAxisAttr("Y")
bj.CreateBody0Rel().SetTargets([Sdf.Path(chassis)])
bj.CreateBody1Rel().SetTargets([Sdf.Path(boom)])
bj.CreateLocalPos0Attr(Gf.Vec3f(0.5, 0, 0.15))
bj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
bj.CreateLowerLimitAttr(-35.0)
bj.CreateUpperLimitAttr(45.0)

# Cutting drums: Rigid bodies with mass, but WITHOUT rigid floor colliders
drums = {
    "drum_left": (0.55, 0.22, 0.0),
    "drum_right": (0.55, -0.22, 0.0)
}
for name, pos in drums.items():
    dp = f"{root}/{name}"
    d = UsdGeom.Xform.Define(stage, dp)
    d.AddTranslateOp().Set(Gf.Vec3f(0.5 + pos[0], pos[1], 0.15 + pos[2]))
    UsdPhysics.RigidBodyAPI.Apply(d.GetPrim())
    UsdPhysics.MassAPI.Apply(d.GetPrim()).CreateMassAttr(12.0)
    dj = UsdPhysics.RevoluteJoint.Define(stage, f"{boom}/joint_{name}")
    dj.CreateAxisAttr("Y")
    dj.CreateBody0Rel().SetTargets([Sdf.Path(boom)])
    dj.CreateBody1Rel().SetTargets([Sdf.Path(dp)])
    dj.CreateLocalPos0Attr(Gf.Vec3f(*pos))
    dj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

stage.GetRootLayer().Save()
print("\n[SUCCESS] geocryo_rover.usd compiled for subsurface terramechanics!\n")
simulation_app.close()