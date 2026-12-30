"""Search for exact positivity certificates by linear programming (scipy/HiGHS), then rounding to rational numbers.
The result does not rest on this file: research/checks/check28_band_theorem.py verifies every certificate with integers only."""
import time
import numpy as np
from fractions import Fraction as Fr
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, csr_matrix, diags
def build(E,cons,extra):
    n=len(next(iter(E))); box=[max(m[i] for m in E)+extra[i] for i in range(n)]
    rows={}; cols=[]; data=[]
    for m in E: rows.setdefault(m,len(rows))
    for k,g in enumerate(cons):
        gm=[max(m[i] for m in g) for i in range(n)]
        if any(box[i]<gm[i] for i in range(n)): continue
        for m in np.ndindex(*[box[i]-gm[i]+1 for i in range(n)]):
            j=len(cols); cols.append((k,tuple(int(x) for x in m)))
            for mm,c in g.items(): data.append((rows.setdefault(tuple(a+b for a,b in zip(m,mm)),len(rows)),j,int(c)))
    return rows,cols,data
def propagate(R,C,byrow,b,alive):
    # a row with b=0 in which every live column has a positive coefficient forces those columns to zero
    ch=True
    while ch:
        ch=False
        for i in range(R):
            if b[i]==0:
                L=[(j,c) for j,c in byrow[i] if alive[j]]
                if L and all(c>0 for _,c in L):
                    for j,_ in L: alive[j]=False
                    ch=True
    return alive
def residual(E,cons,sig):
    res={m:Fr(c) for m,c in E.items()}
    for g,sg in zip(cons,sig):
        for m,q in sg.items():
            assert q>=0
            for mm,c in g.items():
                k=tuple(a+b for a,b in zip(m,mm)); res[k]=res.get(k,Fr(0))-q*c
    return {m:c for m,c in res.items() if c!=0}
def certify(E,cons,extra=(0,0,0),name='',tl=50,cap=1e-3,itmax=40,verbose=True):
    t0=time.time(); say=lambda *a: print('  ',*a,flush=True)
    rows,cols,data=build(E,cons,extra); R,C=len(rows),len(cols); bi=[0]*R
    for m,c in E.items(): bi[rows[m]]=int(c)
    byrow=[[] for _ in range(R)]
    for i,j,c in data: byrow[i].append((j,c))
    alive=propagate(R,C,byrow,bi,[True]*C); forced=set(); 
    A0=coo_matrix(([float(d[2]) for d in data],([d[0] for d in data],[d[1] for d in data])),shape=(R,C)).tocsr(); b0=np.array([float(x) for x in bi])
    sr=np.maximum(1,np.maximum(np.abs(b0),(abs(A0).max(axis=1).toarray().ravel() if C else np.zeros(R)))); B0=(diags(1/sr)@A0).tocsr(); bs=b0/sr
    for it in range(itmax):
        J=[j for j in range(C) if alive[j]]; live=[i for i in range(R) if any(alive[j] for j,_ in byrow[i])]; ls=set(live)
        if any(bi[i]<0 for i in range(R) if i not in ls): say('infeasible: negative coefficient without column'); return None
        if any(bi[i]>0 and i in forced for i in range(R) if i not in ls): say('forced row without column'); return None
        if not J: say('no column left'); return None
        fr=[i for i in live if i not in forced]; fo=[i for i in live if i in forced]
        Aub=hstack([B0[fr][:,J],csr_matrix(np.ones((len(fr),1)))]).tocsr(); kw=dict(A_ub=Aub,b_ub=bs[fr],bounds=[(0,None)]*len(J)+[(None,cap)],method='highs',options={'time_limit':tl})
        if fo: kw.update(A_eq=hstack([B0[fo][:,J],csr_matrix((len(fo),1))]).tocsr(),b_eq=bs[fo])
        res=linprog(np.r_[np.zeros(len(J)),-1.],**kw)
        if res.x is None: say('it',it,res.message,'%.1fs'%(time.time()-t0)); return None
        t=res.x[-1]; say(name,'it %d rows %d cols %d forced %d t=%.3g  %.1fs'%(it,len(fr),len(J),len(fo),t,time.time()-t0))
        if t>1e-9: d=res.x[:-1]; break
        if t<-1e-7: say('infeasible'); return None
        y=-res.ineqlin.marginals; new=[fr[k] for k in range(len(fr)) if y[k]>1e-7]; z=res.lower.marginals[:-1]; dead=[J[k] for k in range(len(J)) if z[k]>1e-7]
        if not new and not dead: say('no progress'); return None
        forced|=set(new)
        for j in dead: alive[j]=False
        # propagate: forced or zero rows whose live columns all have positive coefficient and zero right side
        ch=True
        while ch:
            ch=False
            for i in range(R):
                if bi[i]==0:
                    L=[(j,c) for j,c in byrow[i] if alive[j]]
                    if L and all(c>0 for _,c in L):
                        for j,_ in L: alive[j]=False
                        ch=True
    else: return None
    J=[j for j in range(C) if alive[j]]; pos={j:k for k,j in enumerate(J)}; fo=[i for i in sorted(forced) if any(alive[j] for j,_ in byrow[i])]
    for i in forced:
        if i not in fo and bi[i]!=0: say('forced row with non-zero right side lost its columns'); return None
    red=[]
    for i in fo:
        r_={pos[j]:Fr(c) for j,c in byrow[i] if alive[j]}; rhs=Fr(bi[i])
        for pc,(pr,ph) in red:
            if pc in r_:
                f=r_.pop(pc)
                for q,c in pr.items():
                    if q!=pc:
                        v=r_.get(q,Fr(0))-f*c
                        if v==0: r_.pop(q,None)
                        else: r_[q]=v
                rhs-=f*ph
        if not r_:
            if rhs!=0: say('forced rows inconsistent'); return None
            continue
        pc=max(r_,key=lambda q:d[q]); f=r_[pc]; red.append((pc,({q:c/f for q,c in r_.items()},rhs/f)))
    piv={pc for pc,_ in red}
    for dn in (2**6,2**10,2**16,2**24,2**34):
        val=[None]*len(J)
        for k in range(len(J)):
            if k not in piv: val[k]=Fr(int(round(d[k]*dn)),dn) if d[k]>0 else Fr(0)
        for pc,(r_,rhs) in reversed(red): val[pc]=rhs-sum((c*val[q] for q,c in r_.items() if q!=pc),Fr(0))
        if min(val)<0: say('denominator %d gives a negative multiplier %.3g'%(dn,float(min(val)))); continue
        sig=[{} for _ in cons]
        for k,j in enumerate(J):
            if val[k]!=0: sig[cols[j][0]][cols[j][1]]=val[k]
        left=residual(E,cons,sig); mn=min(left.values()) if left else 0
        if mn>=0: say('EXACT certificate, denominator bound %d, multipliers %s, residual terms %d  %.1fs'%(dn,[len(x) for x in sig],len(left),time.time()-t0)); return sig,left
        say('denominator %d: residual has a negative coefficient %.3g'%(dn,float(mn)))
    return None
