"""Market context on closed candles. This module cannot authorize an alert or an order."""
from scanner import detect_causal_pivots, permits
from indicators import atr, ema
import numpy as np


# Context references never grant eligibility for alerts. The live gate stays separate.
REFERENCES = {
    "GRIMES_CH06_R01": ("M15", "Grimes pp. 150–153"),
    "GRIMES_CH06_R02": ("M15", "Grimes pp. 154–162"),
    "GRIMES_CH06_R07": ("M15", "Grimes pp. 181–182"),
    "GRIMES_CH06_R08": ("M15", "Grimes pp. 183–186"),
    "ELDER_CH41_R02": ("M15", "Elder p. 172"),
    "RASCHKE_CH19_R01": ("D1", "Raschke & Connors pp. 109–110"),
    "RASCHKE_CH20_R01": ("D1", "Raschke & Connors p. 115"),
}


def failed_retest(df, vol):
    """A two-sided geometric screen, not a prediction. Pivots have one closed bar on either side."""
    window=df.tail(65)
    ph,pl=detect_causal_pivots(window)
    matches=[]
    for sign,peaks,troughs in [(1,ph,pl),(-1,pl,ph)]:
        high=sign*(window.High if sign==1 else window.Low).to_numpy()
        close=sign*window.Close.to_numpy()
        # A pair of separate touches, then a close beyond both, all before the retest.
        for a,_ in reversed(peaks):
            if a<len(close)-13:break
            for b,trough in reversed(troughs):
                if b<=a:break
                if b>=len(close)-2:continue
                pull=sign*float(trough)
                if np.min(close[a+1:-1])<pull or high[a]<=pull:continue
                if np.any(high[a+1:b+1]>=high[a]):continue
                for k in range(a,max(-1,a-6),-1):
                    old=[i for i,_v in peaks if k-30<=i<=k-2]
                    if len(old)<2:continue
                    level=max(high[old])
                    touches=[i for i in old if high[i]>=level-.25*vol]
                    if touches[-1]-touches[0]<2 or close[k]<=level or close[k-1]>level:continue
                    if np.max(close[touches[0]:k])>level or high[a]<np.max(high[k:a+1]):continue
                    if high[a]-level<.15*vol or (high[a]-pull)/(high[a]-level)<.5:continue
                    retest=high[b+1:]
                    if retest.max()>high[a]+.5*vol or np.any(close[b+1:]>high[a]):continue
                    if retest.max()<=pull+.25*(high[a]-pull):continue
                    # A fresh sweep/rejection or a break of the reaction low after a lower high.
                    sweep=high[-1]>high[a] and high[b+1:-1].max(initial=-np.inf)<=high[a] and close[-1]<high[a]
                    failed=close[-1]<pull and retest.argmax()<len(retest)-1 and retest.max()<high[a]
                    if not sweep and not failed:continue
                    matches.append((sign,float(level*sign),float(high[a]*sign),float(pull*sign),sweep))
                    break
                if matches and matches[-1][0]==sign:break
            if matches:break
    return matches[0] if len(matches)==1 else None


def market_context(df, signals, states, flags, digits, valid_frames=True):
    def result(stage, evidence, scenarios=()):
        daily=[{"rule":i, "timeframe":"D1", "source":REFERENCES[i][1], "label":"Inside day / NR4" if i=="RASCHKE_CH19_R01" else "Volatility contraction"} for i in flags if i in REFERENCES and REFERENCES[i][0]=="D1" and valid_frames]
        return dict(stage=stage, evidence=evidence, scenarios=list(scenarios), daily_context=daily, timeframe="M15", review_only=True)

    def case(rule, label, condition, direction=None):
        gate = "Review only"
        if direction:
            if not valid_frames or len(states)!=2 or any(x not in ("GREEN","RED","BLUE") for x in states):
                gate = "Check H1 / H4"
            elif not permits(direction,states):
                gate = "Impulse veto"
            else:
                gate = "Check on close"
        return dict(rule=rule,label=label,condition=condition,filter=gate,timeframe=REFERENCES[rule][0],source=REFERENCES[rule][1])

    if len(df)<40:
        return result("Insufficient history","Wait for more closed M15 bars.")
    fmt=lambda x:f"{x:.{digits}f}"
    last=df.iloc[-1]
    prev=df.iloc[-2]
    past=df.iloc[:-1].tail(120)
    vol=float(atr(past,14).iloc[-1])
    if not np.isfinite(vol) or vol<=0:
        return result("Unclear","No usable recent range.")
    match=failed_retest(df,vol)
    if match:
        sign,level,extreme,pull,sweep=match
        what="Upside" if sign>0 else "Downside"
        detail="Retest swept the extreme and closed back inside." if sweep else "The retest stalled and the reaction swing broke."
        return result(what+" breakout under pressure",f"Repeated level {fmt(level)}   /   Extreme {fmt(extreme)}   /   Reaction {fmt(pull)}",[
            case("GRIMES_CH06_R08","Grimes · Failed breakout",detail+" Check the original thrust.", "SHORT" if sign>0 else "LONG")])
    if signals:
        s=signals[0]
        return result("Failed break of "+("support" if s.direction=="LONG" else "resistance"),
                      s.detail,[case(s.rule_id,"Grimes · Failure test", "Closed-bar pattern only. Check the higher frames, news and account limits.",s.direction)])
    # Keep only levels that were confirmed and unbroken before this candle.
    ph,pl=detect_causal_pivots(past)
    high=past.High.to_numpy()
    low=past.Low.to_numpy()
    ha=[v for j,v in ph if high[j+1:].max()<=v and v>=prev.Close]
    la=[v for j,v in pl if low[j+1:].min()>=v and v<=prev.Close]
    c=float(last.Close)
    ceiling=[v for v in ha if v>=c]
    floor=[v for v in la if v<=c]
    roof=min(ceiling,default=np.inf)
    base=max(floor,default=-np.inf)
    e=ema(df.Close,20)
    up=c>e.iloc[-1] and e.iloc[-1]>e.iloc[-5]
    down=c<e.iloc[-1] and e.iloc[-1]<e.iloc[-5]
    nr=roof-c<=.5*vol
    ns=c-base<=.5*vol
    if nr and ns:
        return result("Between nearby swings",f"Support {fmt(base)} and resistance {fmt(roof)} are both close. Wait for separation.")
    if nr or ns:
        side="resistance" if nr else "support"
        level=roof if nr else base
        # Include the far edge only if several intact swings form a single tight cluster.
        edge=max(v for v in ceiling if v<=roof+.35*vol) if nr else min(v for v in floor if v>=base-.35*vol)
        motion=("Recovery toward " if nr and c>e.iloc[-1] and c>prev.Close else
                "Decline toward " if ns and c<e.iloc[-1] and c<prev.Close else "Near ")
        band=" to ".join(map(fmt,sorted([level,edge]))) if edge!=level else fmt(level)
        over,under=("above","below") if nr else ("below","above")
        return result(motion+side, f"Last {fmt(c)}   /   Intact {side} {band}   /   No confirmed break of this level",[
            case("GRIMES_CH06_R01","Grimes · Failure test",f"Probe {over} {fmt(level)}, then close back {under} it on that bar or the next.","SHORT" if nr else "LONG"),
            case("GRIMES_CH06_R07","Grimes · First pullback",f"Strong close {over} {fmt(edge)}, then a small pullback and renewed momentum.")])
    crossed_up=[v for v in ha if c>v]
    crossed_down=[v for v in la if c<v]
    if crossed_up or crossed_down:
        level=max(crossed_up) if crossed_up else min(crossed_down)
        return result("Break above resistance" if crossed_up else "Break below support",
                      f"Close crossed the prior swing at {fmt(level)}. Follow-through is unconfirmed.",[
                      case("GRIMES_CH06_R07","Grimes · First pullback","Look for expansion, a controlled first pullback and resumption."),
                      case("GRIMES_CH06_R08","Grimes · Failed breakout","If price returns inside, check for a reversal and failed retest.")])
    if "ELDER_CH41_R02" in flags:
        return result("M15 compression","A narrow channel gives no direction.",[case("ELDER_CH41_R02","Elder · Channel width","Wait for range expansion. A narrow channel alone gives no entry.")])
    if (up and c<prev.Close) or (down and c>prev.Close):
        return result("Pullback in "+("an uptrend" if up else "a downtrend"),"Price moved against the slope of EMA20. Check the trend structure.",[
            case("GRIMES_CH06_R02","Grimes · Simple pullback","Look for a controlled retracement and recovery at a structural level.")])
    return result("Rising" if up else "Falling" if down else "Mixed structure",
                  "No matching setup at the current level. Wait for a pullback or a test of a swing.")
