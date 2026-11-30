#!/bin/bash
# The Hardys (SvR 2009 ids 111 Jeff, 112 Matt) -> one WWE '13 character mod folder ($O/hardys), in WSL.
set -e
T=/mnt/e/ROMs/microsoft_xbox360_w/microsoft_xbox360_w/wwe13_tl
C=$T/charport
R="/mnt/d/Ports Work/WWE 13/wwe13-recomp-android/game/tools/charport"
W=$C/w13/ch322/00_EMD
O=$C/out
B="$R/bones_svr09_to_w13.tsv"
MOD=$O/hardys
star() {  # star <id> <name> <ring attire dir> <entrance attire dir>
  local id=$1 n=$2 a02=$3 a04=$4
  python3 -I "$R/convert09.py" $a02/0.JBOY $W/00032202/0000.model "$B" $O/${n}_body02.model | head -1
  python3 -I "$R/convert09.py" $a04/0.JBOY $W/00032204/0000.model "$B" $O/${n}_body04.model | head -1
  local H=$(python3 -I "$R/convert09.py" $a02/0.JBOY $W/00032202/0000.model "$B" /tmp/_b.model | head -1 | sed 's/.*y shift \([0-9.-]*\).*/\1/')
  python3 -I "$R/convert09.py" $a02/2710.JBOY $W/00032202/0000.model "$B" $O/${n}_hair.model --piece $W/00032202/10000.model --shift $H | head -1
  python3 -I "$R/convert09.py" $a02/4e20.JBOY $W/00032202/0000.model "$B" $O/${n}_piece.model --piece $W/00032202/20002.model --shift $H | head -1
  python3 -I "$R/maskgen.py" $O/${n}_mask.dds $O/${n}_body02.model $O/${n}_hair.model
  local X="hair=$O/${n}_hair.model,mask=$O/${n}_mask.dds"  # (the SvR face piece 20000 drew as a stray flap: left out)
  python3 -I "$R/build09.py" $C/w13/ch322 $id $O/work$id 02=$a02,$O/${n}_body02.model,$X 04=$a04,$O/${n}_body04.model,$X
  (cd /tmp && python3 $T/ptools6/pactool.py pack $O/work$id $MOD/pac/ch/ch$id.pac)
  python3 -I "$R/portraits.py" $C/svr09/ssf/SSFA_$id.dds $C/svr09/ssf/SSFC_$id.dds $O/portraits$id
}
rm -rf $MOD; mkdir -p $MOD/pac/ch $MOD/pac/menu
for id in 111 112; do python3 -I /mnt/c/Users/User/AppData/Local/Temp/claude/fefb3cb965306df9/bdc8e388-9935-4e60-94b9-f87ac7f3840e/scratchpad/cp/ssf09.py $C/svr09/pac/DLC_HD.pac $id $C/svr09/ssf > /dev/null; done
star 111 jeff $C/svr09/un/ch111/6F02 $C/svr09/un/ch111/6F04
star 112 matt $C/svr09/un/ch112/7002 $C/svr09/un/ch112/7002
python3 -I "$R/menu13.py" $T/ptools6 $C/w13/menuHD $O/menu_work 111=$O/portraits111 112=$O/portraits112
(cd /tmp && python3 $T/ptools6/pactool.py pack $O/menu_work $MOD/pac/menu/menuHD.pac)
cat > /tmp/plist_hardys.py <<'PY'
import sys, shutil
sys.path.insert(0, '/mnt/e/ROMs/microsoft_xbox360_w/microsoft_xbox360_w/wwe13_tl/ptools6')
import plist
C = '/mnt/e/ROMs/microsoft_xbox360_w/microsoft_xbox360_w/wwe13_tl/charport'
M = C + '/out/hardys'
for s in ('', '_4x3'):
    d, a = f'{M}/plist360{s}.def', f'{M}/plist360{s}.arc'
    shutil.copy(f'{C}/tu/plist360{s}.def', d); shutil.copy(f'{C}/tu/plist360{s}.arc', a)
    for cid in (111, 112):
        plist.add(d, a, 'pac\\ch\\ch%d.pac' % cid, f'{M}/pac/ch/ch{cid}.pac', d, a)
    if s == '':
        plist.replace(d, a, 'pac\\menu\\menuHD.pac', f'{M}/pac/menu/menuHD.pac', a)
PY
python3 /tmp/plist_hardys.py
for id in 111 112; do
  (cd /tmp && python3 "$R/moveset09.py" $C/svr09/pac/misc.pac $C/svr09/pac/ch/chEtc.pac $C/w13iso/waze.bin $T/pacs/chEtc.pac $T/ptools6 $id $O/moves$id.txt "--set=$(cat $O/finishers$id.txt)" | tail -1 > $O/moves$id.patch)
done
SIZE=28:16,29:20,2a:16,2b:18
{
  echo "# The Hardys, converted from WWE SmackDown vs. Raw 2009 (Xbox 360) by game/tools/charport. Record base: Christian (276);"
  echo "# body size = the model template's (Del Rio). id|copy|name|short|DSBD(hex)|titantron|music|entrance|moveset|record bytes"
  echo "111|276|Jeff Hardy|Jeff|457||||$(cat $O/moves111.patch)|$SIZE"
  echo "112|276|Matt Hardy|Matt|461||||$(cat $O/moves112.patch)|$SIZE"
} > $MOD/roster.txt
find $MOD -type f | xargs ls -la | awk '{print $5, $9}'
