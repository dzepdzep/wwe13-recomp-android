import sys,re,pickle
sys.argv=['x','k14','0']; exec(open('/home/claude/wwe13/tools13/lst2.py').read().split("if sys.argv[1]=='cmp':")[0])
k,kf=load('k14'); w,wf=load('w13')
def ops(idx,funcs,f):
    nxt=min([x for x in funcs if x>f],default=f+4000)
    return [idx.get(a,'?').split(' ')[0] for a in range(f,nxt,4)]
kfs=sorted(kf); wfs=sorted(wf)
import bisect
def sig(o,n=4): return set(tuple(o[i:i+n]) for i in range(len(o)-n+1))
def best(kaddr,top=5):
    ko=ops(k,kfs,kaddr); ks=sig(ko)
    res=[]
    for f in wfs:
        i=bisect.bisect_right(wfs,f)
        nxt=wfs[i] if i<len(wfs) else f+4000
        L=(nxt-f)//4
        if abs(L-len(ko))>len(ko)*0.3+5: continue
        wo=[w.get(a,'?').split(' ')[0] for a in range(f,nxt,4)]
        ws=sig(wo)
        j=len(ks&ws)/max(1,len(ks|ws))
        res.append((j,f))
    res.sort(reverse=True); return len(ko),[('%.2f'%j,hex(f)) for j,f in res[:top]]
for a in sys.argv_in: print(hex(a),best(a))
