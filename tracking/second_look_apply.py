import json,cv2,numpy as np
from second_look import *
LOW,MAR=.2,.15
# checked by eye and too unclear to keep: (camera, step inside the stretch)
DOUBT={'hall7':{(2,329),(2,574),(5,291),(6,273),(5,302),(6,365),(6,537),(6,12),(2,491),(6,250),(6,221),(6,226),(6,243),(6,269),(2,448)},'aisle4':set()}
if __name__=='__main__':
    for key in('hall7','aisle4'):
        s=Site(key);tot=sum(not b[2] for t in s.B for b in t);drop=0;dup=0
        for k in range(s.N):
            t=[]
            for c,b,i in s.B[k]:
                if not i and s.sliver(b): drop+=1;continue
                if not i and any(cc==c and ii>0 and iou(b,x)>.45 for cc,x,ii in s.B[k]): dup+=1;continue   # a second box on someone who already has one
                t.append([c,b,i])
            s.B[k]=t
        given=[];left=[]
        for r in range(2):
            for q in s.chains(lambda k,j:s.B[k][j][2]==0):
                o=s.decide(q);p=choose(o,LOW,MAR)
                if not p:                       # the same body, straight before or after a numbered box in this camera
                    L=[]
                    for (k,j,c,b),st in((q[0],-1),(q[-1],1)):
                        for z in range(1,9):
                            if 0<=k+st*z<s.N:
                                f=[ii for cc,x,ii in s.B[k+st*z] if cc==c and ii>0 and iou(b,x)>.3 and not any(cc2==c and i2==ii for m,_,_,_ in q for cc2,_,i2 in s.B[m])]
                                if f: L.append(f[0]);break
                    if L and len(set(L))==1: p=L[0]
                if any((q[0][2]+1,k) in DOUBT[key] for k,_,_,_ in q): p=0
                if p:
                    given.append((q,p,o[:2]))
                    for k,j,c,b in q:
                        if not any(cc==c and ii==p for cc,_,ii in s.B[k]): s.B[k][j][2]=p
        for k in range(s.N):
            for a in s.B[k]:
                if a[2]==0 and any(cc==a[0] and ii>0 and inter(a[1],x)>.75*area(a[1]) and area(a[1])<.45*area(x) for cc,x,ii in s.B[k]): a[2]=-1;dup+=1   # a piece inside a box that already has a number
        left=s.chains(lambda k,j:s.B[k][j][2]==0);n0=sum(len(q) for q in left);num=sum(b[2]>0 for t in s.B for b in t)
        print(key,'unsure before',tot,'slivers removed',drop,'pieces of a numbered box',dup,'now numbered',sum(len(q) for q,_,_ in given),'still unsure',n0,'of',num+n0,round(100*num/(num+n0),1))
        W,H,G=s.W,s.H,s.G
        def sheet(L,name):
            R=[]
            for n,(q,p,o) in enumerate(L):
                k,j,c,b=q[len(q)//2];im=s.F[k][c//G*H:c//G*H+H,c%G*W:c%G*W+W].copy();cv2.rectangle(im,(b[0],b[1]),(b[2],b[3]),(0,0,255),1);m=max(b[2]-b[0],b[3]-b[1])+12;x0=max(0,min(W-2*m,(b[0]+b[2])//2-m));y0=max(0,min(H-2*m,(b[1]+b[3])//2-m));z=cv2.resize(im[y0:y0+2*m,x0:x0+2*m],(150,150),interpolation=cv2.INTER_CUBIC);cv2.putText(z,f'{n}: P{p} x{len(q)} c{c+1} {k}',(2,146),0,.42,(0,255,255),1);R.append(z)
            while len(R)%12 or not R:R.append(np.zeros((150,150,3),np.uint8))
            cv2.imwrite(f'out/{key}_{name}.png',np.vstack([np.hstack(R[i:i+12]) for i in range(0,len(R),12)]))
        given.sort(key=lambda g:-len(g[0]));sheet(given,'given');sheet([(q,0,s.decide(q)[:2]) for q in sorted(left,key=len,reverse=True)],'left')
        d=s.d;d['boxes']=[[[c,*map(int,b),int(max(i,0))] for c,b,i in t if i!=-1] for t in s.B];d['given']=[[p,[[k,c,*map(int,b)] for k,j,c,b in q]] for q,p,_ in given];json.dump(d,open(f'out/{key}_new.json','w'))
        # reference: the people
        ref=np.hstack([cv2.resize(cv2.imdecode(np.frombuffer(__import__('base64').b64decode(p['img'].split(',')[1]),np.uint8),1),(68,150)) for p in d['people']]);cv2.imwrite(f'out/{key}_ref.png',ref)
