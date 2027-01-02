# adds match strength to every box: 3 strong, 2 medium, 1 weak (looks do not confirm it, the number comes from floor position), 0 nothing to compare with
import json,numpy as np,warnings;warnings.filterwarnings('ignore')
from match_strength import margins
STRONG=.10      # chosen on the 4-camera clip, where under 1% of wrong numbers on purpose reach it
for key in('aisle4','hall7'):
    d,K,J,cam,pid,ids,h,mar,T=margins(key);o=mar(pid);L={(cam[q],pid[q],K[q]):0 if np.isnan(o[q]) else 3 if o[q]>=STRONG else 2 if o[q]>=0 else 1 for q in range(len(K)) if pid[q]};n=[0]*4;last=0
    for k,t in enumerate(d['boxes']):
        for b in t:
            v=0
            if b[5]:
                v=next((L[b[0],b[5],k+s] for s in(0,-1,1,-3,3,-5,5) if (b[0],b[5],k+s) in L),0);n[v]+=1
            b[6:]=[v]
    json.dump(d,open(f'app/{key}.json','w'),separators=(',',':'));print(key,'none/weak/medium/strong',n,[round(x/sum(n)*100,1) for x in n])
