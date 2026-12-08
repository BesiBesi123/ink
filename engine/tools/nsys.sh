#!/bin/bash
# tools/nsys.sh <ntok> <args...>: profile inkcpp with Nsight Systems, print GPU kernel and API time per generated token
N=$1; shift
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2/target-windows-x64/nsys.exe"
D=$(mktemp -d)
"$NSYS" profile -t cuda -o "$D/p" --force-overwrite true "$(dirname "$0")/../target/release/inkcpp.exe" "$@" >/dev/null 2>"$D/err"
grep "tok/s" "$D/err"
"$NSYS" stats -r cuda_gpu_kern_sum,cuda_api_sum -f csv "$D/p.nsys-rep" 2>/dev/null | python -c "
import sys,csv
n=int(sys.argv[1])
for part in sys.stdin.read().split('Processing'):
    rows=[r for r in csv.reader(part.splitlines()) if len(r)>5]
    if not rows: continue
    h=rows[0]; it=h.index('Total Time (ns)'); ic=h.index('Instances') if 'Instances' in h else h.index('Num Calls'); im=h.index('Med (ns)')
    for r in rows[1:12]: print(f'{float(r[it])/1e6/n:8.2f} ms/tok {int(r[ic])/n:7.0f}/tok  med {float(r[im])/1e3:7.1f} us  {r[-1][:40]}')
    print()
" $N
rm -rf "$D"
