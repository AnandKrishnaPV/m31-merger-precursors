#!/usr/bin/env python
"""AllWISE catalog (2010-2011 mean photometry) for the M31 search box, via IRSA TAP.
Real archival data only. Output: data/m31/allwise_psd.parquet (ellipse-filtered)."""
from pathlib import Path
import sys
import pyvo
sys.path.insert(0, str(Path(__file__).parent))
from fetch_m31_neowise import in_ellipse

ROOT = Path(__file__).resolve().parents[1]
cols = ("cntr,designation,ra,dec,w1mpro,w1sigmpro,w1snr,w2mpro,w2sigmpro,w2snr,w3mpro,w3sigmpro,"
        "w4mpro,w4sigmpro,nb,na,cc_flags,ext_flg,ph_qual,var_flg,w1rchi2,w2rchi2,"
        "j_m_2mass,h_m_2mass,k_m_2mass")
q = (f"SELECT {cols} FROM allwise_p3as_psd WHERE CONTAINS(POINT('ICRS',ra,dec),"
     "POLYGON('ICRS',8.3,39.8,13.1,39.8,13.1,42.8,8.3,42.8))=1")
df = pyvo.dal.TAPService("https://irsa.ipac.caltech.edu/TAP").run_async(q).to_table().to_pandas()
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
df = df[in_ellipse(df.ra.to_numpy(), df.dec.to_numpy())]
df.to_parquet(ROOT / "data/m31/allwise_psd.parquet", index=False)
print(len(df), "AllWISE sources in ellipse")
