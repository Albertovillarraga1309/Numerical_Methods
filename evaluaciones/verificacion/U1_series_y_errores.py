import math, numpy as np
from decimal import Decimal, ROUND_DOWN
def chop(x, d):
    if x == 0: return 0.0
    e = math.floor(math.log10(abs(x))) + 1
    f = 10**(d - e)
    return math.trunc(x * f) / f
print("3.1", int('101101',2), 6+0/2+0/4+... if False else 1*4+1*2+0+0*.5+1*.25+1*.125, 0*0.5+1/4+1/8+0/16+1/32)
print("3.2", int('71263',8), 3+1/8+4/64+7/512)
# 3.6
x=5; true=math.exp(-5)
s=0; sp=0
print("3.6 serie directa")
for n in range(20):
    s += (-x)**n/math.factorial(n)
    if n in (0,1,2,3,4,5,9,14,19): print(n+1, s, abs((true-s)/true)*100)
s=0
print("3.6 serie inversa")
for n in range(20):
    s += x**n/math.factorial(n)
    v=1/s
    if n in (0,1,2,3,4,5,9,14,19): print(n+1, v, abs((true-v)/true)*100)
# 3.7
for d in (3,4):
    xx=chop(0.577,d); x2=chop(xx*xx,d); t=chop(3*x2,d); den=chop(1-t,d); den2=chop(den*den,d); num=chop(6*xx,d)
    r = num/den2 if den2!=0 else float('inf')
    print("3.7 d=",d, xx,x2,t,den,den2,num, chop(r,d) if den2 else r)
print("3.7 exacto", 6*0.577/(1-3*0.577**2)**2)
# 3.8
xx=1.37
def p_a(d):
    x2=chop(xx*xx,d); x3=chop(x2*xx,d)
    t1=x3; t2=chop(5*x2,d); t3=chop(6*xx,d)
    y=chop(t1-t2,d); y=chop(y+t3,d); y=chop(y+0.55,d); return x2,x3,t2,t3,y
def p_b(d):
    a=chop(xx-5,d); a=chop(a*xx,d); a=chop(a+6,d); a=chop(a*xx,d); a=chop(a+0.55,d); return a
ex=xx**3-5*xx**2+6*xx+0.55
print("3.8 exact",ex, p_a(3), abs((ex-p_a(3)[-1])/ex)*100, p_b(3), abs((ex-p_b(3))/ex)*100)
# 3.9
nb=20*40*120*8; print("3.9", nb, nb/2**20, "MB")
# 3.10
x=0.3*math.pi; s=0; true=math.cos(x)
for n in range(20):
    s += (-1)**n * x**(2*n)/math.factorial(2*n)
    ea = None
    print("3.10", n+1, f"{s:.12f}", abs((true-s)/true)*100)
    if abs((true-s)/true)*100 < 0.5*10**(2-8): break
# 3.11
a,b,c=1,-5000.002,10
d=5
def roots(d):
    b2=chop(b*b,d); ac=chop(4*a*c,d); disc=chop(b2-ac,d); sq=chop(math.sqrt(disc),d)
    x1=chop(chop(-b+sq,d)/chop(2*a,d),d); x2=chop(chop(-b-sq,d)/chop(2*a,d),d)
    y1=chop(chop(-2*c,d)/chop(b+sq,d),d) ; y2=chop(chop(-2*c,d)/chop(b-sq,d),d)
    return b2,ac,disc,sq,x1,x2,y1,y2
r=roots(5); tr=np.roots([a,b,c]); print("3.11",r, tr)
for v,t in [(r[4],5000),(r[5],0.002),(r[6],0.002),(r[7],5000)]:
    print("   err", v, abs((t-v)/t)*100)
# 3.5 single precision
import numpy as np
n=10000; true=math.pi**4/90
f=np.float32(0)
for i in range(1,n+1): f=np.float32(f+np.float32(1)/np.float32(i)**4)
b=np.float32(0)
for i in range(n,0,-1): b=np.float32(b+np.float32(1)/np.float32(i)**4)
print("3.5", true, float(f), abs((true-f)/true)*100, float(b), abs((true-b)/true)*100)
# epsilon / xmin
e=1.0
while 1+e>1: e/=2
print("eps", e*2, np.finfo(float).eps)
x=1.0
while x/2>0: x/=2
print("xmin", x, np.finfo(float).tiny)
e32=np.float32(1)
while np.float32(1)+e32>np.float32(1): e32=np.float32(e32/np.float32(2))
print("eps32", e32*2)
# 4.17
x=0.1; true=1/(1-x); s=0; prev=None
for n in range(5):
    s+=x**n
    et=abs((true-s)/true)*100; ea=abs((s-prev)/s)*100 if prev is not None else None
    print("4.17",n+1,s,et,ea); prev=s
