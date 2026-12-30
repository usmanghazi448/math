"""Numerical check of Theorems 1-2 with learners that satisfy the assumptions (OLS, bounded data, f = 0.1).

Case A: components have different limits. Case B: three components share one limit (C singular along sum-zero directions)."""
import os
import sys
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.estimators import simplex_weights as simplex
def feats(X,k): return np.column_stack([np.ones(len(X)),X]) if k=='lin' else np.column_stack([np.ones(len(X)),X,X**2,X[:,0]*X[:,1]])
def reg(z,W): A=np.column_stack([np.ones(len(z)),W]); b=np.linalg.lstsq(A,z,rcond=None)[0]; return b[1:],z-A@b
def pop(case,N,rng):
    X=rng.uniform(-1,1,(N,2)); u=rng.uniform(-1,1,N)
    y=5+2*X[:,0]+u if case=='B' else 5+2*X[:,0]+2*X[:,1]**2+(0.4+0.8*(X[:,1]+1))*u
    return X,y
def limits(X,y):
    psi=(y-y.mean())**2; r=[]
    for k in('quad','lin'):
        P=feats(X,k); g=P@np.linalg.lstsq(P,y,rcond=None)[0]; r.append(reg(psi,np.column_stack([(g-g.mean())**2,g]))[1])
    P=feats(X,'quad'); r.append(psi-P@np.linalg.lstsq(P,psi,rcond=None)[0]); x=X[:,0]; r.append(reg(psi,np.column_stack([(x-x.mean())**2,x]))[1])
    r=np.array(r); return r-r.mean(1,keepdims=True)
def one(X,y,n,rng):
    N=len(y); s=rng.choice(N,n,replace=False); ys=y[s]; c=n/(n-1); s2=ys.var(ddof=1); z=(ys-ys.mean())**2*c; V=[];E=[]; F=np.array_split(np.arange(n),5)
    for k,t in(('quad','cal'),('lin','cal'),('quad','ss')):
        P=feats(X,k); g=np.empty(n);G=[];S=[]
        for fo in F:
            tr=np.setdiff1d(np.arange(n),fo); yt=ys[tr] if t=='cal' else (ys[tr]-ys[tr].mean())**2
            p=P@np.linalg.lstsq(P[s[tr]],yt,rcond=None)[0]; g[fo]=p[s[fo]]; G.append(p.mean()); S.append(p.var(ddof=1))
        if t=='cal': b,e=reg(z,np.column_stack([(g-g.mean())**2*c,g])); V.append(s2+b@[np.mean(S)-g.var(ddof=1),np.mean(G)-g.mean()]); E.append(e)
        else: V.append(s2+np.mean(G)-g.mean()); E.append(z-g)
    x=X[:,0]; xs=x[s]; b,e=reg(z,np.column_stack([(xs-xs.mean())**2*c,xs])); V.append(s2+b@[x.var(ddof=1)-xs.var(ddof=1),x.mean()-xs.mean()]); E.append(e)
    C=np.cov(np.array(E)); w=simplex(C); return s,np.array(V),w,np.sqrt((1-n/N)*(w@C@w)/n)
for case in 'AB':
    print('Case',case)
    for n,R in((100,3000),(400,3000),(1600,1500),(6400,500)):
        rng=np.random.default_rng([7,n,ord(case)]); X,y=pop(case,10*n if n>=1600 else 16000,rng); N=len(y); f=n/N; T=y.var(ddof=1); r=limits(X,y); C=np.cov(r); w0=simplex(C); q=w0@C@w0; comb=w0@r
        e=[];rem=[];cov=0;W=[];ec=[]
        for _ in range(R):
            s,V,w,se=one(X,y,n,rng); v=w@V-T; e.append(v); rem.append(np.sqrt(n)*(v-comb[s].mean())); cov+=abs(v)<=1.96*se; W.append(w); ec.append((V-T)**2)
        e=np.array(e); k=n/(1-f)
        print(f" n={n:5d} n*MSE/(1-f)={k*np.mean(e**2):.4f} theory={q:.4f} | rms sqrt(n)*remainder={np.sqrt(np.mean(np.square(rem))):.4f} | coverage={100*cov/R:.1f} | components theory={np.round(np.diag(C),4)} | equal weights={C.mean():.4f} | w limit={np.round(w0,2)} mean={np.round(np.mean(W,0),2)} sd={np.round(np.std(W,0),2)}",flush=True)
