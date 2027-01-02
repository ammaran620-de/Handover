"""Match strength: how clearly a numbered box looks like its own person rather than anyone else in the clip.
Compared only with sightings from other cameras, or from the same camera at least 5 s away, so a box never vouches for its neighbours."""
import json,cv2,numpy as np,sys,os,onnxruntime as ort
def feats(key):
    """a public appearance model the tracker never used (OpenCV zoo, person_reid_youtu, Apache-2.0), on every second step"""
    f=f'/tmp/str_{key}.npz'
    if os.path.exists(f): z=np.load(f);return z['k'],z['j'],z['f']
    d=json.load(open(f'app/{key}.json'));m=ort.InferenceSession(os.environ['REID'],providers=['CPUExecutionProvider']);cap=cv2.VideoCapture(f'real/{key}.mp4');W,H,G=d['w'],d['h'],d['grid'];K,J,F,buf=[],[],[],[];mu,sd=np.array([.485,.456,.406],np.float32),np.array([.229,.224,.225],np.float32)
    def run(): x=((np.stack(buf).astype(np.float32)/255-mu)/sd).transpose(0,3,1,2);y=m.run(None,{'input':x})[0].reshape(len(x),-1);F.append(y/np.linalg.norm(y,axis=1,keepdims=True));buf.clear()
    for k in range(d['steps']):
        im=cap.read()[1]
        if k%2: continue
        for j,(c,x,y,X,Y,i) in enumerate(d['boxes'][k]):
            t=im[c//G*H:c//G*H+H,c%G*W:c%G*W+W][max(0,int(y)):int(Y)+1,max(0,int(x)):int(X)+1];K.append(k);J.append(j);buf.append(cv2.resize(t,(128,256))[:,:,::-1].copy())
            if len(buf)==32: run()
    if buf: run()
    F=np.concatenate(F);np.savez(f,k=K,j=J,f=F);return np.array(K),np.array(J),F
def margins(key,give=None):
    """margin = similarity to own person minus similarity to the closest other person. give: numbers to test instead of the real ones"""
    d=json.load(open(f'app/{key}.json'));K,J,F=feats(key);b=np.array([d['boxes'][k][j] for k,j in zip(K,J)]);cam,pid=b[:,0].astype(int),b[:,5].astype(int);F=F.copy()
    for c in set(cam): F[cam==c]-=.5*F[cam==c].mean(0)
    F/=np.linalg.norm(F,axis=1,keepdims=True);ids=sorted(set(pid)-{0});h=b[:,4]-b[:,2];S=np.full((len(K),len(ids)),np.nan)
    full=(h>60)&(h>1.5*(b[:,3]-b[:,1]))&(b[:,1]>3)&(b[:,3]<d['w']-3)&(b[:,4]<d['h']-3)
    for a,i in enumerate(ids):
        R=np.where((pid==i)&full)[0][::3]
        for c in set(cam):
            Q=np.where(cam==c)[0];X=F[Q]@F[R].T;X[(cam[R]==c)[None]&(abs(K[Q][:,None]-K[R][None])<50)]=np.nan
            n=(~np.isnan(X)).sum(1);X=np.sort(np.where(np.isnan(X),-9,X),1)[:,::-1][:,:20];S[Q,a]=np.where(n>=20,X.mean(1),np.nan)
    # steady over half a second in the same camera
    T=S.copy();at={}
    for q in range(len(K)):
        if pid[q]: at[cam[q],pid[q],K[q]]=q
    for (c,i,k),q in at.items():
        g=[at[c,i,t] for t in range(k-5,k+6) if (c,i,t) in at];T[q]=np.nanmean(S[g],0) if not np.isnan(S[g]).all() else np.nan
    def mar(p):
        o=np.full(len(K),np.nan)
        for q in range(len(K)):
            if p[q]:
                a=ids.index(p[q]);z=np.delete(T[q],a);o[q]=T[q,a]-np.nanmax(z) if not np.isnan(T[q,a]) and not np.isnan(z).all() else np.nan
        return o
    return d,K,J,cam,pid,ids,h,mar,T
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for key in('aisle4','hall7'):
        d,K,J,cam,pid,ids,h,mar,T=margins(key);own=mar(pid);N=pid>0;print(key,'boxes',len(pid),'numbered',N.sum(),'no value',np.isnan(own[N]).sum())
        bad=[np.array([0 if not p else rng.choice([i for i in ids if i!=p]) for p in pid]) for _ in range(5)];wr=np.concatenate([mar(x)[N] for x in bad]);ok=own[N]
        # the hardest wrong number: the other person who looks most like them
        ho=np.array([0 if not p or np.isnan(T[q]).all() else ids[int(np.nanargmax([-9 if ids[a]==p else v for a,v in enumerate(T[q])]))] for q,p in enumerate(pid)]);hw=mar(ho)[N]
        for t in(0,.02,.05,.08,.1,.15,.2): print(f'  margin>={t}: right numbers {np.mean(ok>=t)*100:.1f}%  random wrong {np.nanmean(wr>=t)*100:.2f}%  most similar wrong {np.nanmean(hw>=t)*100:.2f}%')
