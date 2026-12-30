"""Compute independent metrics from authorized raw observations, not paper tables."""
import csv,json,math,statistics,argparse
from pathlib import Path

def read_csv(path):
    with open(path,encoding="utf-8",newline="") as f: return list(csv.DictReader(f))

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def ocr(rows):
    if not rows: raise ValueError("No OCR rows")
    import unicodedata
    pairs=[(unicodedata.normalize("NFC",r["reference"]),unicodedata.normalize("NFC",r["prediction"])) for r in rows]
    n=sum(len(a) for a,b in pairs)
    if not n: raise ValueError("No reference characters")
    d=sum(edit_distance(a,b) for a,b in pairs)
    return {"records":len(rows),"reference_characters":n,"edit_errors":d,"cer":d/n,"character_accuracy_pct":100*(1-d/n),"normalization":"NFC; case and whitespace retained"}

def binary(value):
    if value not in ("0","1"): raise ValueError("Expected 0 or 1")
    return int(value)

def tasks(rows):
    if not rows: raise ValueError("No task rows")
    if len({r["task_id"] for r in rows}) != len(rows): raise ValueError("Duplicate task_id")
    sessions={}
    for r in rows:
        n=int(r["overload_events"]); s=r["session_id"]
        if not s or n<0: raise ValueError("Invalid session or count")
        sessions[s]=sessions.get(s,0)+n
    sats=[float(r["satisfaction"]) for r in rows if r["satisfaction"]!=""]
    if any(not 1<=x<=5 for x in sats): raise ValueError("Satisfaction outside 1–5")
    nav=[r for r in rows if binary(r["navigation_applicable"])]
    return {"tasks":len(rows),"sessions":len(sessions),"completion_pct":100*statistics.mean(binary(r["completed"]) for r in rows),
            "navigation_tasks":len(nav),"incorrect_navigation_pct":100*statistics.mean(binary(r["incorrect_navigation"]) for r in nav) if nav else None,
            "mean_satisfaction":statistics.mean(sats) if sats else None,"satisfaction_observations":len(sats),
            "overload_events_per_session":statistics.mean(sessions.values())}

def profile(rows):
    if not rows: raise ValueError("No latency rows")
    groups={}
    for r in rows:
        if binary(r["warmup"]): continue
        groups.setdefault(r["device"],[]).append(float(r["end_to_end_ms"]))
    def summary(v):
        if not all(math.isfinite(x) and x>=0 for x in v): raise ValueError("Invalid latency")
        v=sorted(v)
        return {"n":len(v),"mean_ms":statistics.mean(v),"sample_sd_ms":statistics.stdev(v) if len(v)>1 else None,"p50_ms":statistics.median(v),"p95_ms":v[math.ceil(.95*len(v))-1]}
    if not groups: raise ValueError("No measured runs")
    return {k:summary(v) for k,v in groups.items()}

def detection(gt,pred,iou="coco"):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    a=COCO(str(gt)); predictions=json.loads(Path(pred).read_text())
    if not predictions: raise ValueError("Empty prediction list; explicitly verify missing predictions")
    if any(p["image_id"] not in a.imgs or p["category_id"] not in a.cats for p in predictions): raise ValueError("Unknown image/category")
    b=a.loadRes(predictions); e=COCOeval(a,b,"bbox")
    if iou=="ap50": e.params.iouThrs=np.array([.5])
    e.evaluate();e.accumulate();e.summarize()
    precision=e.eval["precision"][:,:,:,0,-1]
    valid=precision[precision>=0]
    if not len(valid): raise ValueError("No valid evaluated categories")
    return {"map_pct":float(valid.mean()*100),"iou_protocol":iou,"images":len(a.imgs)}

def main():
    p=argparse.ArgumentParser(); p.add_argument("metric",choices=["ocr","tasks","profile","detection"]); p.add_argument("input");p.add_argument("--predictions");p.add_argument("--iou",choices=["coco","ap50"],default="coco");p.add_argument("--output")
    a=p.parse_args()
    if a.metric=="detection":
        if not a.predictions: p.error("--predictions required")
        result=detection(a.input,a.predictions,a.iou)
    else: result=globals()[a.metric](read_csv(a.input))
    out=json.dumps(result,indent=2,allow_nan=False); print(out)
    if a.output: Path(a.output).write_text(out+"\n",encoding="utf-8")
if __name__=="__main__":main()
