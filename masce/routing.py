"""Reference implementation of MASCE Equations 1–3; never actuates hardware."""
import math

def sigmoid(x):
    return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))

def route(reply, alignment, text, weights, urgency, threshold=.72):
    if text is None:
        return {"status":"clarify", "reason":"missing_text_confidence"}
    x=[reply,alignment,text]
    if len(weights)!=3 or len(urgency)!=3 or not all(math.isfinite(v) for v in [*x,*weights,*urgency,threshold]):
        raise ValueError("Expected three finite weights, confidence inputs and urgency scores")
    if not all(0 <= v <= 1 for v in [*x,threshold]):
        raise ValueError("Confidence and threshold must be in [0,1]")
    rho=sigmoid(sum(a*b for a,b in zip(x,weights)))
    if rho < threshold:
        return {"status":"clarify","rho":rho}
    e=[math.exp(v-max(urgency)) for v in urgency]
    p=[v/sum(e) for v in e]
    k=max(range(3),key=p.__getitem__)
    return {"status":"eligible","rho":rho,"priorities":p,"tier":k+1,
            "intended_feedback":["warning + haptic","directional haptic + speech","speech"][k]}
