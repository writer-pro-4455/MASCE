"""Fit three router weights on authorized validation confidence/correctness rows."""
import argparse,json,math
from pathlib import Path
from .routing import sigmoid
from .evaluate import read_csv,binary
def fit(rows,iterations=1500,lr=.05):
    if not rows or any(r["split"]!="validation" for r in rows): raise ValueError("Use nonempty validation-only records")
    x=[[float(r[k]) for k in ("reply_confidence","alignment","text_confidence")] for r in rows]
    y=[binary(r["correct"]) for r in rows]
    if len(set(y))<2 or any(not 0<=v<=1 for a in x for v in a): raise ValueError("Need both correctness classes and bounded confidences")
    w=[0.,0.,0.]
    for _ in range(iterations):
        error=[sigmoid(sum(a*b for a,b in zip(v,w)))-label for v,label in zip(x,y)]
        w=[a-lr*sum(e*v[j] for e,v in zip(error,x))/len(x) for j,a in enumerate(w)]
    p=[sigmoid(sum(a*b for a,b in zip(v,w))) for v in x]
    return {"weights":w,"threshold":.72,"validation_n":len(x),"validation_brier":sum((a-b)**2 for a,b in zip(p,y))/len(y),"method":"reference logistic gradient descent, no intercept; not original learned weights"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("validation_csv");p.add_argument("output");a=p.parse_args();Path(a.output).write_text(json.dumps(fit(read_csv(a.validation_csv)),indent=2)+"\n")
