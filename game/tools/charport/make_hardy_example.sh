#!/bin/bash
# Jeff Hardy (SvR 2009 id 111) -> WWE '13 test mod files, in WSL.
set -e
T=/mnt/e/ROMs/microsoft_xbox360_w/microsoft_xbox360_w/wwe13_tl
C=$T/charport
R="/mnt/d/Ports Work/WWE 13/wwe13-recomp-android/game/tools/charport"
A=$C/svr09/un/ch111
W=$C/w13/ch322/00_EMD
O=$C/out
B="$R/bones_svr09_to_w13.tsv"
for a in 02 04; do
  python3 -I "$R/convert09.py" $A/6F$a/0.JBOY $W/000322$a/0000.model "$B" $O/jeff_body$a.model | head -1
done
python3 -I "$R/convert09.py" $A/6F02/2710.JBOY $W/00032202/0000.model "$B" $O/jeff_hair.model --piece $W/00032202/10000.model --shift 97.06 | head -1
python3 -I "$R/convert09.py" $A/6F02/4e20.JBOY $W/00032202/0000.model "$B" $O/jeff_piece.model --piece $W/00032202/20002.model --shift 97.06 | head -1
python3 -I "$R/maskgen.py" $O/jeff_body02.model $O/jeff_mask.dds
echo "mask done"
X="hair=$O/jeff_hair.model,piece=$O/jeff_piece.model,mask=$O/jeff_mask.dds"
python3 -I "$R/build09.py" $C/w13/ch322 111 $O/work111 02=$A/6F02,$O/jeff_body02.model,$X 04=$A/6F04,$O/jeff_body04.model,$X
cd /tmp && python3 $T/ptools6/pactool.py pack $O/work111 $O/ch111.pac
python3 $T/ptools6/pactool.py list $O/ch111.pac | cut -c1-140
mkdir -p $O/mod
python3 /mnt/c/Users/User/AppData/Local/Temp/claude/fefb3cb965306df9/bdc8e388-9935-4e60-94b9-f87ac7f3840e/scratchpad/plist_add.py 111
python3 /tmp/plrep.py
