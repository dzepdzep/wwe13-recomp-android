import sys, os, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jboy
d = open(sys.argv[1], 'rb').read()
m = jboy.read(d)
for i, me in enumerate(m.meshes[:3]): print('mesh', i, me.layout)
o = jboy.write(m)
print('orig', len(d), 'new', len(o), 'same' if o == d else 'DIFF')
if o != d:
    n = min(len(o), len(d)); first = next((i for i in range(n) if o[i] != d[i]), n)
    print('first diff at', hex(first), d[first-8:first+24].hex(' '), '|', o[first-8:first+24].hex(' '))
