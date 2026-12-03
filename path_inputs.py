"""Unselected hourly price-path labels for fixed mechanical exit definitions."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
HOUR=3600000
SEAL=1763164799999
@njit
def build_tree(v,high):
    n=1
    while n<len(v):n*=2
    tree=np.full(n*2,-np.inf if high else np.inf)
    tree[n:n+len(v)]=v
    for i in range(n-1,0,-1):
        tree[i]=max(tree[2*i],tree[2*i+1]) if high else min(tree[2*i],tree[2*i+1])
    return tree
@njit
def extreme(tree,l,r,high):
    z=-np.inf if high else np.inf
    n=len(tree)//2;l+=n;r+=n+1
    while l<r:
        if l%2:
            z=max(z,tree[l]) if high else min(z,tree[l]);l+=1
        if r%2:
            r-=1;z=max(z,tree[r]) if high else min(z,tree[r])
        l//=2;r//=2
    return z
@njit
def first_cross(tree,start,end,value,high):
    if start>end:return -1
    n=len(tree)//2;i=start+n
    while True:
        while i%2==0:i//=2
        ok=tree[i]>=value if high else tree[i]<=value
        if ok:
            while i<n:
                i=i*2
                good=tree[i]>=value if high else tree[i]<=value
                if not good:i+=1
            j=i-n
            return j if j<=end else -1
        i+=1
        if (i & -i)==i:return -1
@njit
def segments(t):
    out=np.empty(len(t),dtype=np.int64)
    if len(t):out[-1]=len(t)-1
    for i in range(len(t)-2,-1,-1):out[i]=out[i+1] if t[i+1]-t[i]==HOUR else i
    return out
@njit
def static(t,op,hi,lo,cl,flow,sig,opp,mode,p,x,ix,endtime,ma,mi,se):
    out=np.full((len(ix),9),np.nan)
    nxtlong=np.flatnonzero(opp==-1) if mode==2 else np.flatnonzero(flow<0)
    nxtshort=np.flatnonzero(opp==1) if mode==2 else np.flatnonzero(flow>0)
    for k,i in enumerate(ix):
        side=sig[i];j=i+1
        if side==0 or j>=len(t) or t[j]!=t[i]+HOUR:continue
        end=se[j]
        if t[end]>endtime:end=np.searchsorted(t,endtime,side="right")-1
        if end<j:continue
        ent=op[j];z=-1;why=-1;px=0.;xt=0
        if mode==0:
            z=j+p-1
            if z<=end:why=0;px=cl[z];xt=t[z]
            else:z=-1
        elif mode==2 or mode==3:
            hits=nxtlong if side==1 else nxtshort
            ix0=np.searchsorted(hits,j)
            if ix0<len(hits) and hits[ix0]+1<=end:
                z=hits[ix0]+1;px=op[z];xt=t[z]-HOUR+1;why=mode
        elif mode==4:
            trg=ent*(1+side*p/10000)
            armed=first_cross(ma if side==1 else mi,j,end,trg,side==1)
            if armed>=0 and armed<end:
                stop=ent*(1+side*x/10000)
                hit=first_cross(mi if side==1 else ma,armed+1,end,stop,side==-1)
                if hit>=0:
                    z=hit
                    gap=op[z]<=stop if side==1 else op[z]>=stop
                    px=op[z] if gap else stop;why=10 if gap else 11
                    xt=t[z]-HOUR+1 if gap else t[z]
        if z<0:
            if t[end]==SEAL:z=end;why=12;px=cl[z];xt=t[z]
            elif end+1<len(t) and t[end+1]-t[end]!=HOUR:z=end;why=13;px=np.nan;xt=t[z]
            else:continue
        last=z if why in (0,12,13) else z-1
        peak=0.;adverse=0.
        if last>=j:
            highest=extreme(ma,j,last,True);lowest=extreme(mi,j,last,False)
            peak=max(0.,10000*(highest/ent-1) if side==1 else 10000*(1-lowest/ent))
            adverse=min(0.,10000*(lowest/ent-1) if side==1 else 10000*(1-highest/ent))
        gross=10000*side*(px/ent-1)
        if why!=13:peak=max(peak,gross);adverse=min(adverse,gross)
        out[k]=np.array([j,z,xt,px,gross,peak,adverse,why,ent])
    return out

def run(s):
    p=next(Path('reference').rglob(s+'.native.parquet'))
    b=pd.read_parquet(p)
    t=b.index.to_numpy(dtype='datetime64[ms]').view('int64');assert t.max()<=SEAL
    op,hi,lo,cl=[b[c].to_numpy(dtype=float) for c in ('open','high','low','close')]
    flow=(2*b.taker_buy_quote_volume-b.quote_volume).to_numpy(dtype=float)
    h=hashlib.sha256();[h.update(np.ascontiguousarray(v).tobytes()) for v in (t,op,hi,lo,cl,flow)]
    ma=build_tree(hi,True);mi=build_tree(lo,False);se=segments(t)
    out=Path('strict');out.mkdir(exist_ok=True)
    arms=[('E4_'+str(k),0,k,0) for k in (1,4,16,64)]+[('E3',3,0,0)]+[('BE_X'+str(x)+'_T'+str(k),4,k,x) for x in (16,20,30,50,100) for k in (30,50,100,200)]
    ix=np.arange(len(t));names=[]
    for side in (-1,1):
        sig=np.full(len(b),side,dtype='int8')
        for name,mode,param,x in arms:
            vals=static(t,op,hi,lo,cl,flow,sig,sig,mode,param,x,ix,SEAL,ma,mi,se)
            valid=np.isfinite(vals[:,0]);v=vals[valid]
            df=pd.DataFrame(dict(i=ix[valid].astype('int32'),z=v[:,1].astype('int32'),exit_px=v[:,3],mfe_bp=v[:,5],mae_bp=v[:,6],reason=v[:,7].astype('int8')))
            fn='path_'+str(side)+'_'+name+'.parquet';df.to_parquet(out/fn,index=False,compression='zstd');names.append(fn)
    (out/'path_receipt.json').write_text(json.dumps(dict(coin=s,n=len(t),ohlc_flow_sha=h.hexdigest(),last_ms=int(t[-1]),files=names)))
