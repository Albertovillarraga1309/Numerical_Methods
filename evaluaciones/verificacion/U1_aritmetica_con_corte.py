import math, numpy as np
from decimal import Decimal as D, getcontext, ROUND_DOWN
getcontext().prec=50
def chop(x,d):
    x=D(str(x)) if not isinstance(x,D) else x
    if x==0: return D(0)
    e=x.adjusted()  # exponent of leading digit
    q=D(1).scaleb(e-d+1)
    return x.quantize(q, rounding=ROUND_DOWN)
# 3.7
for d in (3,4):
    x=chop(D('0.577'),d); x2=chop(x*x,d); t=chop(3*x2,d); den=chop(1-t,d); den2=chop(den*den,d); num=chop(6*x,d)
    print('3.7',d,x2,t,den,den2,num, chop(num/den2,d))
ex=6*0.577/(1-3*0.577**2)**2; print('exact',ex)
# 3.8
x=D('1.37')
for d in (3,):
    x2=chop(x*x,d); x3=chop(x2*x,d); t2=chop(5*x2,d); t3=chop(6*x,d)
    y=chop(x3-t2,d); y1=y; y=chop(y+t3,d); y2=y; y=chop(y+D('0.55'),d)
    print('3.8a',x2,x3,t2,t3,y1,y2,y)
    a=chop(x-5,d); a1=a; a=chop(a*x,d); a2=a; a=chop(a+6,d); a3=a; a=chop(a*x,d); a4=a; a=chop(a+D('0.55'),d)
    print('3.8b',a1,a2,a3,a4,a)
exv=1.37**3-5*1.37**2+6*1.37+0.55; print('exact',exv, abs(exv-1.87)/exv*100 if False else None)
# 3.11
d=5; a=D(1); b=chop(D('-5000.002'),d); c=D(10)
b2=chop(b*b,d); ac4=chop(4*a*c,d); disc=chop(b2-ac4,d); sq=chop(disc.sqrt(),d)
x1=chop(chop(-b+sq,d)/2,d); x2=chop(chop(-b-sq,d)/2,d)
den_p=chop(b+sq,d); den_m=chop(b-sq,d)
y1=chop(-2*c/den_p,d) if den_p!=0 else 'inf'; y2=chop(-2*c/den_m,d)
print('3.11',b,b2,ac4,disc,sq,'(3.12)',x1,x2,'(3.13)',den_p,den_m,y1,y2)
