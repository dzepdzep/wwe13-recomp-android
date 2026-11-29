import re,sys
OFF=0x1184E0
LIB=(0x82CA3000,0x82CD2000)
DATA={0x82001B78:0x820013D8,0x8200F324:0x82011684,0x82020B80:0x82021550,0x820823B0:0x8207CC00,0x8218F308:0x8207CE88,
      0x83946FD0:0x835CC100,0x83946FD4:0x835CC104,0x83946FD8:0x835CC108}
EXTRA={0x82C16978:0x82B00508,0x82C16980:0x82B00510}
def conv(m):
    pre,h=m.group(1),m.group(2)
    v=int(h,16)
    if LIB[0]<=v<LIB[1]: n=v-OFF
    elif v in DATA: n=DATA[v]
    elif v in EXTRA: n=EXTRA[v]
    else: return m.group(0)
    s='%08X'%n
    if h.islower(): s=s.lower()
    return pre+s
unmapped=set()
for src,dst in zip(sys.argv[1::2],sys.argv[2::2]):
    t=open(src).read()
    t=re.sub(r'(sub_|__imp__sub_|0x|loc_)([0-9A-Fa-f]{8})(?![0-9A-Fa-f])',conv,t)
    for mm in re.finditer(r'(?:sub_|0x)(8[23][0-9A-Fa-f]{6})',re.sub(r'//.*','',t)):
        v=int(mm.group(1),16)
        if not (0x82000000<=v-0 and v< 0x82000100) and v!=0x82000000: unmapped.add(mm.group(0))
    open(dst,'w').write(t)
print('remaining 0x82/0x83 code refs (check):',sorted(unmapped))
