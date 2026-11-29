import sys,re
sys.argv=['x','k14','0']; exec(open('/home/claude/wwe13/tools13/lst2.py').read().split("if sys.argv[1]=='cmp':")[0])
k,kf=load('k14'); w,wf=load('w13')
OFF=0x1184E0
def refs(idx,lo,hi):
    # map instr addr -> data address it forms (lis + use in next 12 instrs)
    out={}
    for a in range(lo,hi,4):
        s=idx.get(a,'')
        m=re.match(r'lis (r\d+),(-?\d+)$',s)
        if not m: continue
        reg,h=m.group(1),int(m.group(2))
        for j in range(1,16):
            t=idx.get(a+4*j,'')
            m2=re.search(r',(-?\d+)\(%s\)$'%reg,t) or re.match(r'addi r\d+,%s,(-?\d+)$'%reg,t)
            if m2:
                out[a+4*j]=((h<<16)+int(m2.group(1)))&0xFFFFFFFF
            if re.match(r'\w+\.? %s,'%reg,t) and not t.startswith(('st','cmp')) and not m2: break
    return out
kr=refs(k,0x82CA3000,0x82CD2000); wr=refs(w,0x82CA3000-OFF,0x82CD2000-OFF)
def mapdata(d):
    cands={}
    for a,v in kr.items():
        if v==d and (a-OFF) in wr:
            x=wr[a-OFF]; cands[x]=cands.get(x,0)+1
    return cands
if __name__=='__main__':
    for d in sys.argv_in:
        print(hex(d), {hex(a):n for a,n in mapdata(d).items()})
