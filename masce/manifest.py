"""Require a real, approved manifest and verify session-disjoint splits and files."""
import argparse,csv,hashlib,json
from pathlib import Path
def validate(path,root):
    root=Path(root).resolve()
    with open(path,encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Empty manifest; provide authorized data")
    ids=set(); sessions={}; counts={}
    for r in rows:
        sid=r["sample_id"]; session=r["session_id"]; split=r["split"]; scenario=r["scenario"]
        if not sid or sid in ids or not session or split not in {"train","validation","test"} or scenario not in {"indoor","outdoor","document"}: raise ValueError("Invalid ID, split or scenario")
        ids.add(sid)
        if session in sessions and sessions[session]!=split: raise ValueError("Session leakage: "+session)
        sessions[session]=split
        p=(root/r["relative_path"]).resolve()
        if not p.is_relative_to(root) or not p.is_file(): raise ValueError("Missing or unsafe relative file")
        with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest.lower()!=r["sha256"].lower(): raise ValueError("Checksum mismatch: "+sid)
        k=split+"/"+scenario; counts[k]=counts.get(k,0)+1
    return {"samples":len(ids),"sessions":len(sessions),"counts":counts,"limitation":"Session IDs checked; near duplicates and participant leakage require separate audits."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest");p.add_argument("root");a=p.parse_args();print(json.dumps(validate(a.manifest,a.root),indent=2))
