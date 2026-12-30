"""Arithmetic verification of transcribed, author-reported aggregates only."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/"reported"
def table(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f: return list(csv.reader(f))
def number(s): return float(s.replace(",","").replace("%",""))
def audit():
    ds=table("table_2_dataset_split.csv")
    rows=ds[1:4]; total=ds[4]
    partitions=[sum(number(x) for x in r[1:4])==number(r[4]) for r in rows]
    columns=[sum(number(r[k]) for r in rows)==number(total[k]) for k in range(1,5)]
    c=table("table_7_conditions.csv"); means={}
    for i,label in enumerate(c[0][1:],1):
        vals=[number(r[i]) for r in c[1:-1] if r[i]!="—"]
        calculated=statistics.mean(vals); reported=number(c[-1][i])
        means[label]={"computed_pct":round(calculated,4),"reported_pct":reported,"matches_1dp":abs(calculated-reported)<=.05000001}
    board=table("table_5_device_budgets.csv")
    latency={board[0][i]:{"stage_sum_ms":sum(number(r[i].split()[0]) for r in board[2:6]),"reported_ms":number(board[1][i].split()[0])} for i in (1,2)}
    return {"evidence":"manuscript aggregate arithmetic only","partition_sums_match":all(partitions),"column_sums_match":all(columns),"condition_means":means,"board_stage_sums":latency}
if __name__=="__main__": print(json.dumps(audit(),indent=2))
