"""Time an explicitly supplied adapter; does not claim hardware or end-to-end scope."""
import argparse,csv,importlib,platform,time
from pathlib import Path
def benchmark(adapter,inputs,path,device,warmup=5,repeats=20):
    if not inputs or warmup<0 or repeats<1: raise ValueError("No inputs or invalid runs")
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["device","run_id","warmup","end_to_end_ms","host"])
        for i in range(warmup+repeats):
            start=time.perf_counter_ns()
            adapter(inputs[i%len(inputs)])
            elapsed=(time.perf_counter_ns()-start)/1e6
            w.writerow([device,i,int(i<warmup),elapsed,platform.machine()])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("adapter",help="module:function; adapter must block until all measured processing completes");p.add_argument("input_dir");p.add_argument("output");p.add_argument("--device",required=True);p.add_argument("--warmup",type=int,default=5);p.add_argument("--repeats",type=int,default=20);a=p.parse_args()
    mod,func=a.adapter.split(":"); benchmark(getattr(importlib.import_module(mod),func),sorted(p for p in Path(a.input_dir).iterdir() if p.is_file()),a.output,a.device,a.warmup,a.repeats)
