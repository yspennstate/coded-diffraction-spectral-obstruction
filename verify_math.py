#!/usr/bin/env python3
"""Independent direct Fourier checks and exact fourth-root moment enumeration."""
import itertools, json, math, os
from fractions import Fraction
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.linalg.blas import zgemm
ROOT=Path(__file__).resolve().parent

def mm(A,B):return zgemm(1.,np.asarray(A,order='F'),np.asarray(B,order='F'))
def mul(z,w):return (z[0]*w[0]-z[1]*w[1],z[0]*w[1]+z[1]*w[0])
def conj(z):return (z[0],-z[1])
roots=[(1,0),(0,1),(-1,0),(0,-1)]
exact=[]
for p in [3,4,5]:
    totals=[[0,0] for _ in range(p)];normsum=0;n=0
    for d in itertools.product(roots,repeat=p):
        gamma=mul(d[0],conj(d[1]));ws=[]
        for j in range(p):
            z=mul(mul(gamma,conj(d[j])),d[(j+1)%p]);ws.append(z)
            totals[j][0]+=z[0];totals[j][1]+=z[1]
            if j: normsum+=2*(z[0]**2+z[1]**2)
        assert ws[0]==(1,0);n+=1
    assert totals==[[n,0]]+[[0,0]]*(p-1)
    variance=Fraction(3,16)*Fraction(normsum,n)
    assert variance==Fraction(3*(p-1),8)
    exact.append(dict(p=p,instances=n,variance=str(variance)))
a=sp.sqrt(3)/2;b=sp.Rational(1,2)
assert sp.simplify((a+b)**2/2-(sp.Rational(1,2)+a*b))==0
assert sp.simplify(2*a*a*b*b*(sp.Symbol('p')-1)-sp.Rational(3,8)*(sp.Symbol('p')-1))==0
rng=np.random.default_rng(20261211);maxerr=maxgram=maxswap=maxres=0.;cases=0
for p in [3,4,5,8,16,32,64]:
    j=np.arange(p);F=np.exp(-2j*np.pi*j[:,None]*j[None,:]/p)/math.sqrt(p)
    for L in [1,2,4,8,16]:
        for av in [math.sqrt(3)/2,1/math.sqrt(2)]:
            bv=math.sqrt(1-av*av);beta=np.zeros(p,complex);beta[:2]=[av,bv]
            swapped=np.zeros(p,complex);swapped[:2]=[bv,av]
            for rep in range(2):
                d=np.exp(2j*np.pi*rng.random((L,p)))
                M=np.zeros((p,p),complex);Gr=np.zeros_like(M)
                for dl in d:
                    X=F*dl[None,:];q=p*abs(X@beta)**2;qs=p*abs(X@swapped)**2
                    maxswap=max(maxswap,float(max(abs(q-qs))))
                    assert max(q)<=2+1e-12
                    M+=mm(X.conj().T,np.minimum(q,2)[:,None]*X)/L
                    Gr+=mm(X.conj().T,X)/L
                # Independent formula, no imports from figure-generation code.
                w=np.zeros(p,complex)
                for dl in d:
                    for t in range(p): w[t]+=dl[0]*dl[1].conjugate()*dl[t].conjugate()*dl[(t+1)%p]/L
                C=np.zeros_like(M)
                for t in range(p):C[t,(t+1)%p]=w[t];C[(t+1)%p,t]=w[t].conjugate()
                maxerr=max(maxerr,float(np.max(abs(M-np.eye(p)-av*bv*C))))
                maxgram=max(maxgram,float(np.max(abs(Gr-np.eye(p)))))
                ev,v=eigh(C);v=v[:,-1];lam=ev[-1]
                res=float(np.linalg.norm(C@v-lam*v));maxres=max(maxres,res)
                deficit=np.sum((1-abs(w))*(abs(v)**2+np.roll(abs(v)**2,-1)))
                D=min(1-abs(w[-1]),1-abs(w[1]))
                assert 2-lam>=deficit-1e-12
                assert deficit>=D*(abs(v[0])**2+abs(v[1])**2)-1e-12
                assert lam<=2+1e-12
                cases+=1
assert max(maxerr,maxgram,maxswap,maxres)<1e-12
mu,muerr=quad(lambda x:min(x,2)*math.exp(-x),0,np.inf,epsabs=1e-13,epsrel=1e-13,points=None)
alpha,alphaerr=quad(lambda x:x*min(x,2)*math.exp(-x),0,np.inf,epsabs=1e-13,epsrel=1e-13)
assert abs(mu-(1-math.exp(-2)))<1e-12
assert abs(alpha-(2-4*math.exp(-2)))<1e-12
report=dict(exact_enumeration=exact,exact_instances=sum(x['instances'] for x in exact),
 direct_instances=cases,total_design_instances=cases+sum(x['instances'] for x in exact),
 max_cycle_entry_error=maxerr,max_normalized_gram_error=maxgram,max_swap_error=maxswap,
 max_eigen_residual=maxres,quadrature_mu=mu,quadrature_alpha=alpha,
 quadrature_gap=alpha-mu,tolerance=1e-12,all_checks_passed=True)
(ROOT/'verification_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
