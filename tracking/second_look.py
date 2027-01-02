"""Second look at boxes without a number. The floor map says where each person should show up in each camera, so a partly hidden box can be matched to them.
Slivers at the picture edge (a shoe, an arm) are removed: too little of the person is in view to count as a sighting."""
import json,cv2,numpy as np,sys,random
def inter(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a): return max(1e-6,(a[2]-a[0])*(a[3]-a[1]))
def iou(a,b): i=inter(a,b); return i/(area(a)+area(b)-i)
class Site:
    def __init__(s,key):
        s.d=json.load(open(f'real/{key}.json'));d=s.d;s.W,s.H,s.G,s.N=d['w'],d['h'],d['grid'],d['steps'];s.ids=[p['id'] for p in d['people']]
        s.B=[[[b[0],b[1:5],b[5]] for b in t] for t in d['boxes']];cap=cv2.VideoCapture(f'real/{key}.mp4');s.F=[cap.read()[1] for _ in range(s.N)]
        s.P={}                                  # smoothed floor position, short gaps filled
        for i in s.ids:
            T=[k for k in range(s.N) if str(i) in d['floor'][k]];X=np.array([d['floor'][k][str(i)] for k in T],float);M={k:np.median(X[[abs(t-k)<=5 for t in T]],0) for k in T}
            for a,b in zip(T,T[1:]):
                if 1<b-a<=20:
                    for k in range(a+1,b): M[k]=M[a]+(M[b]-M[a])*(k-a)/(b-a)
            s.P[i]=M
        s.Hf,s.Hh={},{}
        for c in range(d['cams']):
            A,Ff,Hh=[],[],[]
            for k,t in enumerate(s.B):
                for cc,b,i in t:
                    if cc==c and i and k in s.P[i] and b[0]>5 and b[1]>5 and b[2]<s.W-5 and b[3]<s.H-5 and 1.8<(b[3]-b[1])/(b[2]-b[0])<4.5: A.append(s.P[i][k]);Ff.append(((b[0]+b[2])/2,b[3]));Hh.append(((b[0]+b[2])/2,b[1]))
            if len(A)<60: continue
            A=np.array(A);s.Hf[c]=cv2.findHomography(A,np.array(Ff),cv2.RANSAC,8)[0];s.Hh[c]=cv2.findHomography(A,np.array(Hh),cv2.RANSAC,8)[0]
        S={i:[] for i in s.ids}
        for k in range(0,s.N,3):
            for c,b,i in s.B[k]:
                if i and b[3]-b[1]>60: S[i].append(s.look(k,c,b,b))
        s.M={i:np.median(v,0) for i,v in S.items() if v}
    def expect(s,c,i,k):
        if c not in s.Hf or k not in s.P[i]: return None
        q=np.array([*s.P[i][k],1.]);f=s.Hf[c]@q;h=s.Hh[c]@q
        if f[2]*s.ref(c,0)<=0 or h[2]*s.ref(c,1)<=0: return None
        f,h=f[:2]/f[2],h[:2]/h[2];t=f[1]-h[1]
        if not 8<t<1500: return None
        x=(f[0]+h[0])/2;return [min(f[0],h[0])-.2*t,h[1],max(f[0],h[0])+.2*t,f[1]]
    def ref(s,c,w):
        if not hasattr(s,'_r'): s._r={}
        if (c,w) not in s._r:
            H=(s.Hf,s.Hh)[w][c];v=[(H@np.array([*s.P[i][k],1.]))[2] for k in range(0,s.N,5) for cc,b,i in s.B[k] if cc==c and i>0 and k in s.P[i]];s._r[c,w]=np.sign(np.median(v))
        return s._r[c,w]
    def look(s,k,c,b,e):
        """colour of the upper and lower body, by where the piece sits on the expected body"""
        im=s.F[k][c//s.G*s.H:c//s.G*s.H+s.H,c%s.G*s.W:c%s.G*s.W+s.W];out=[];t=e[3]-e[1];w=b[2]-b[0]
        for lo,hi in((.2,.48),(.52,.88)):
            y0,y1=max(b[1],e[1]+lo*t),min(b[3],e[1]+hi*t)
            if y1-y0<4: out+=[np.nan]*3;continue
            z=im[int(max(0,y0)):int(y1)+1,int(max(0,b[0]+.25*w)):int(b[2]-.25*w)+1]
            out+=list(np.median(cv2.cvtColor(z,cv2.COLOR_BGR2LAB).reshape(-1,3).astype(float),0)) if z.size else [np.nan]*3
        return np.array(out)
    def chains(s,pick):
        cur=[]
        for k,t in enumerate(s.B):
            for j,(c,b,i) in enumerate(t):
                if not pick(k,j): continue
                q=max([q for q in cur if q[0][2]==c and 0<k-q[-1][0]<=3],key=lambda q:iou(q[-1][3],b),default=None)
                if q and iou(q[-1][3],b)>.4: q.append((k,j,c,b))
                else: cur.append([(k,j,c,b)])
        return cur
    def sliver(s,b):
        """touches the edge and shows only a small part of a body"""
        x0,y0,x1,y1=b;e=x0<4 or y0<4 or x1>s.W-4 or y1>s.H-4;w,h=x1-x0,y1-y0;return e and (h<.16*s.H or h<1.15*w and min(w,h)<.25*s.H)
    def decide(s,q,hidden=()):
        """scores for everyone who is not already somewhere else in this camera"""
        o=[]
        for i in s.ids:
            g=[];l=[];busy=0
            for k,j,c,b in q:
                other=[x for n,(cc,x,ii) in enumerate(s.B[k]) if cc==c and ii==i and (k,n) not in hidden];busy+=bool(other);e=s.expect(c,i,k)
                if e is None: g.append(0);continue
                h=e[3]-e[1];mid=abs((b[0]+b[2])/2-(e[0]+e[2])/2)/max(h,30);g.append(inter(b,e)/area(b)*max(0,1-1.5*mid))
                if i in s.M and len(l)<12:
                    v=np.abs(s.look(k,c,b,e)-s.M[i])*[.5,1.6,1.6]*2 if False else np.abs(s.look(k,c,b,e)-s.M[i])*np.array([.5,1.6,1.6,.5,1.6,1.6])
                    if np.isfinite(v).any(): l.append(np.nanmean(v))
            o.append((float(np.mean(g))-(.012*float(np.median(l)) if l else .25),i,round(float(np.mean(g)),2),round(float(np.median(l)),1) if l else None,busy/len(q)))
        return sorted(o,reverse=True)
def choose(o,low,margin):
    f=[x for x in o if x[4]<.15]
    return f[0][1] if f and f[0][0]>low and (len(f)<2 or f[0][0]-f[1][0]>margin) else 0
if __name__=='__main__':
    random.seed(1);S={k:Site(k) for k in('hall7','aisle4')};R=[]
    for key,s in S.items():
        # hidden test: numbered boxes that are small, cut off or partly covered, taken out in short stretches
        Q=s.chains(lambda k,j:s.B[k][j][2]>0 and (s.B[k][j][1][3]-s.B[k][j][1][1]<.2*s.H or s.B[k][j][1][1]<4 or s.B[k][j][1][3]>s.H-4 or any(c==s.B[k][j][0] and n!=j and inter(x,s.B[k][j][1])>.3*area(s.B[k][j][1]) for n,(c,x,_) in enumerate(s.B[k]))) and not s.sliver(s.B[k][j][1]))
        for q in Q:
            a=random.randrange(max(1,len(q)-10));q=q[a:a+random.choice([3,6,12,25])];t=[s.B[k][j][2] for k,j,_,_ in q]
            if len(set(t))>1: continue
            R.append((key,t[0],len(q),s.decide(q,{(k,j) for k,j,_,_ in q})))
    print('hidden stretches',len(R))
    for low in(-.1,0,.1,.2,.3):
        for m in(.05,.1,.15,.25):
            a=[(choose(o,low,m),t,n) for _,t,n,o in R];g=sum(1 for p,t,_ in a if p);print(low,m,'answered',round(g/len(a),2),'right',round(sum(p==t for p,t,_ in a if p)/max(1,g),3),end=' | ')
        print()
