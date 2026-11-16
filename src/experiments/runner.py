from __future__ import annotations
import pandas as pd
from typing import Callable, Dict, Any
from ..sim.microgrid_simulator import MicrogridParams, MicrogridState, step

def run(df: pd.DataFrame, prm: MicrogridParams, st0: MicrogridState,
        controller: Callable[[MicrogridState,float,float,int], Dict[str,Any]]) -> pd.DataFrame:
    st = st0
    rows=[]
    for i,(ts,r) in enumerate(df.iterrows()):
        a = controller(st, float(r["load_kw"]), float(r["pv_kw"]), i)
        st, kpi = step(st, float(r["load_kw"]), float(r["pv_kw"]), a, prm)
        rows.append({"timestamp": ts, **kpi})
    return pd.DataFrame(rows).set_index("timestamp")
