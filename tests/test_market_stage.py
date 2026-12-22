import pandas as pd
import numpy as np
from market_stage import market_context, failed_retest

def example():
    # Repeated peaks, expansion, initial reaction, lower high and loss of the reaction low
    c=np.r_[np.linspace(94,96,40),98,100,98,99,100,98,99,102,104,102,103,101]
    return pd.DataFrame(dict(Open=c,High=c+.1,Low=c-.1,Close=c))

def test_retest_needs_completed_reaction():
    df=example()
    assert failed_retest(df,1)[0]==1
    assert not failed_retest(df.iloc[:-1],1)
    reflected=200-df
    reflected[['High','Low']]=reflected[['Low','High']].values
    assert failed_retest(reflected,1)[0]==-1
    df.loc[df.index[-1],"Close"]=102.5
    assert not failed_retest(df,1)

def test_context_and_daily_isolation():
    df=example()
    out=market_context(df,[],["GREEN","BLUE"],["RASCHKE_CH19_R01"],2)
    assert out["review_only"]
    assert out["scenarios"][0]["rule"]=="GRIMES_CH06_R08"
    assert out["scenarios"][0]["filter"]=="Impulse veto"
    assert out["daily_context"][0]["timeframe"]=="D1"
    assert all(x["timeframe"]=="M15" for x in out["scenarios"])
    missing=market_context(df,[],[],["RASCHKE_CH19_R01"],2,False)
    assert not missing["daily_context"]
    assert missing["scenarios"][0]["filter"]=="Check H1 / H4"

def test_no_false_match_for_flat_or_short_history():
    assert not market_context(example().iloc[:20],[],[],[],2)["scenarios"]
    assert not market_context(example()*0+100,[],[],[],2)["scenarios"]
