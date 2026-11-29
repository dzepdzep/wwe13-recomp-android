#!/usr/bin/env python3
# Instruction listing of WWE13's generated code: lst.py ADDR [COUNT] (addresses hex). Index cached.
import re,glob,sys,os,pickle
CACHE='/home/claude/wwe13/tools13/idx.pkl'
def build():
    idx={}
    fre=re.compile(r'^DEFINE_REX_FUNC\(sub_([0-9A-F]{8})\)'); lab=re.compile(r'^loc_([0-9A-F]{8}):'); com=re.compile(r'^\t// (.+)$')
    for fn in glob.glob('/home/claude/wwe13/wwe13j/generated/default/wwe13_recomp.*.cpp'):
        addr=None
        for l in open(fn,errors='replace'):
            m=fre.match(l)
            if m: addr=int(m.group(1),16); continue
            if addr is None: continue
            m=lab.match(l)
            if m: addr=int(m.group(1),16); continue
            m=com.match(l)
            if m and not l.startswith('\t// ---'):
                idx[addr]=m.group(1).strip(); addr+=4
    pickle.dump(idx,open(CACHE,'wb'))
    return idx
idx=pickle.load(open(CACHE,'rb')) if os.path.exists(CACHE) else build()
a=int(sys.argv[1],16); n=int(sys.argv[2]) if len(sys.argv)>2 else 20
for i in range(n):
    x=a+4*i
    print('%08X  %s'%(x, idx.get(x,'??')))
