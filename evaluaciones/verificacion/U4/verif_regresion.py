"""Verifica los resultados del banco U4-regresion (Chapra 7.a ed., cap. 17)."""
import numpy as np
from scipy import stats, optimize

def lin(x, y):
    x, y = np.array(x, float), np.array(y, float); n = len(x)
    a1, a0 = np.polyfit(x, y, 1)
    Sr = np.sum((y - a0 - a1*x)**2); St = np.sum((y - y.mean())**2)
    return a0, a1, np.sqrt(Sr/(n-2)), np.sign(a1)*np.sqrt(1-Sr/St), Sr

def poly(x, y, m):
    x, y = np.array(x, float), np.array(y, float); n = len(x)
    c = np.polyfit(x, y, m)[::-1]
    Sr = np.sum((y - np.polyval(c[::-1], x))**2); St = np.sum((y - y.mean())**2)
    return c, 1-Sr/St, np.sqrt(Sr/(n-m-1)), Sr

print("1:")
d = [8.8,9.5,9.8,9.4,10.0,9.4,10.1,9.2,11.3,9.4,10.0,10.4,7.9,10.4,9.8,9.8,9.5,8.9,8.8,10.6,10.1,9.5,9.6,10.2,8.9]
d = np.array(d); s = d.std(ddof=1); t = stats.t.ppf(0.975, 24)
print(len(d), d.sum(), d.mean(), s, s**2, s/d.mean()*100, d.mean()-t*s/5, d.mean()+t*s/5, t)
print(np.histogram(d, bins=np.arange(7.5, 11.51, 0.5))[0], np.sum((d-d.mean())**2))
print("2:", lin([0,2,4,6,9,11,12,15,17,19],[5,6,7,6,9,8,7,10,12,12]))
print("   x(y):", lin([5,6,7,6,9,8,7,10,12,12],[0,2,4,6,9,11,12,15,17,19]))
print("3:", lin([6,7,11,15,17,21,23,29,29,37,39],[29,21,29,14,21,15,7,7,13,0,3]))
x=np.array([2,4,6,7,10,11,14,17,20.]); y=np.array([1,2,5,2,8,7,6,9,12.])
a1=x@y/(x@x); Sr=np.sum((y-a1*x)**2); print("4:", a1, Sr, np.sqrt(Sr/(len(x)-1)), 1-Sr/np.sum((y-y.mean())**2))
x5=[1,2,3,4,5,6,7,8,9]; y5=[1,1.5,2,3,4,5,8,10,13]
print("5:", lin(x5,y5), poly(x5,y5,2))
print("6:", poly([3,4,5,7,8,9,11,12],[1.6,3.6,4.4,3.4,2.2,2.8,3.8,4.6],3))
def mult(x1,x2,y):
    A=np.column_stack([np.ones(len(y)),x1,x2]); y=np.array(y,float)
    c,*_=np.linalg.lstsq(A,y,rcond=None); Sr=np.sum((y-A@c)**2); St=np.sum((y-y.mean())**2)
    return c, np.sqrt(Sr/(len(y)-3)), np.sqrt(1-Sr/St), Sr, St
print("7:", mult([0,1,1,2,2,3,3,4,4],[0,1,2,1,2,1,2,1,2],[15.1,17.9,12.7,25.6,20.5,35.1,29.7,45.4,40.2]))
print("8:", mult([0,0,1,2,0,1,2,2,1],[0,2,2,4,4,6,6,2,1],[14,21,11,12,23,23,14,6,11]))
print("9:", poly([0.2,0.5,0.8,1.2,1.7,2.0,2.3],[500,700,1000,1200,2200,2650,3750],2))
N=np.array([1,10,100,1000,1e4,1e5,1e6]); S=np.array([1100,1000,925,800,625,550,420.])
r=lin(np.log10(N),np.log10(S)); print("10:", r, 10**r[0])
T=np.array([26.67,93.33,148.89,315.56]); mu=np.array([1.35,0.085,0.012,0.00075])
r=lin(T,np.log(mu)); print("11 ln-lin:", r, np.exp(r[0]), r[3]**2)
r=lin(np.log10(T),np.log10(mu)); print("11 log-log:", r, r[3]**2)
dd=np.array([0,4,8,12,16,20.]); b=np.array([67,84,98,125,149,185.])
l=lin(dd,b); p=poly(dd,b,2); e=lin(dd,np.log(b))
print("12 lin:", l, l[0]+l[1]*40, 1-l[4]/np.sum((b-b.mean())**2))
print("12 par:", p, np.polyval(p[0][::-1],40))
print("12 exp:", np.exp(e[0]), e[1], np.exp(e[0]+40*e[1]), e[3]**2)
t=np.array([4,8,12,16,20,24.]); c=np.array([1600,1320,1000,890,650,560.])
e=lin(t,np.log(c)); a=np.exp(e[0]); print("13:", a, e[1], np.log(200/a)/e[1], e[3]**2)
v=np.array([10,20,30,40,50,60,70,80.]); F=np.array([25,70,380,550,610,1220,830,1450.])
print("14 lin:", lin(v,F))
r=lin(np.log10(v),np.log10(F)); print("14 log:", 10**r[0], r[1])
p,_=optimize.curve_fit(lambda v,a,b:a*v**b, v, F, p0=[1.6,2]); print("14 nl:", p, np.sum((F-p[0]*v**p[1])**2))
a0,b0=10**r[0],r[1]; print("   Sr log:", np.sum((F-a0*v**b0)**2))
