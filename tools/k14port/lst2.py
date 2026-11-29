#!/usr/bin/env python3
# Listings of both games. lst2.py k14|w13 ADDR [N];  cmp: lst2.py cmp K14ADDR [N] [OFFSET]
import re,glob,sys,os,pickle
TREES={'w13':'/home/claude/wwe13/wwe13j/generated/default','k14':'/home/claude/k14gen/generated/default'}
def load(t):
    c='/home/claude/wwe13/tools13/idx_%s.pkl'%t
    if os.path.exists(c): return pickle.load(open(c,'rb'))
    idx={}; funcs=set()
    fre=re.compile(r'^DEFINE_REX_FUNC\(sub_([0-9A-F]{8})\)'); lab=re.compile(r'^loc_([0-9A-F]{8}):'); com=re.compile(r'^\t// (.+)$')
    for fn in glob.glob(TREES[t]+'/*_recomp.*.cpp'):
        addr=None
        for l in open(fn,errors='replace'):
            m=fre.match(l)
            if m: addr=int(m.group(1),16); funcs.add(addr); continue
            if addr is None: continue
            m=lab.match(l)
            if m: addr=int(m.group(1),16); continue
            m=com.match(l)
            if m and not l.startswith('\t// ---'):
                idx[addr]=m.group(1).strip(); addr+=4
    r=(idx,funcs); pickle.dump(r,open(c,'wb')); return r
def norm(s):
    s=re.sub(r'0x8[0-9a-f]{7}','ADDR',s)
    return s
if sys.argv[1]=='cmp':
    k,_=load('k14'); w,_=load('w13')
    a=int(sys.argv[2],16); n=int(sys.argv[3]) if len(sys.argv)>3 else 20; off=int(sys.argv[4],16) if len(sys.argv)>4 else 0x1184E0
    for i in range(n):
        x=a+4*i; y=x-off; ks=k.get(x,'??'); ws=w.get(y,'??')
        flag='  ' if norm(ks)==norm(ws) else '!!'
        print('%s %08X %-38s %08X %s'%(flag,x,ks[:38],y,ws))
else:
    idx,_=load(sys.argv[1]); a=int(sys.argv[2],16); n=int(sys.argv[3]) if len(sys.argv)>3 else 20
    for i in range(n): print('%08X  %s'%(a+4*i, idx.get(a+4*i,'??')))
