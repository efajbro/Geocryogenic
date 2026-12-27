import time; t0=time.time()
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdPhysics
import os
st = Usd.Stage.Open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "usd", "geocryo_rover.usd"))
for p in st.Traverse():
    m = UsdPhysics.MassAPI(p)
    ma = m.GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
    print("PRIM", p.GetPath(), p.GetTypeName(), ma)
print("PROBE_OK", round(time.time()-t0,1))
app.close()
