import sys,re
sys.argv=['x','k14','0']; exec(open('/home/claude/wwe13/tools13/lst2.py').read().split("if sys.argv[1]=='cmp':")[0])
k,kf=load('k14'); w,wf=load('w13')
def n2(s):
    s=re.sub(r'0x8[0-9a-f]{7}','A',s); s=re.sub(r'-?\d+','N',s); return s
def window(idx,a,L=12): return tuple(n2(idx.get(a+4*i,'??')) for i in range(L))
wmap={}
for a in wf:
    wmap.setdefault(window(w,a),[]).append(a)
def find(kaddr):
    return wmap.get(window(k,kaddr),[])
if __name__=='__main__':
    for x in sys.argv_in: print(hex(x),[hex(a) for a in find(x)])
