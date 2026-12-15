"""Check archived headline numbers without downloading a model or dataset."""
from pathlib import Path
import json
def read(path):
    return json.loads(path.read_text())
rwkv=next(Path('bakeoff/results/stage1').glob('fewstate_rwkv*'))
b=read(rwkv/'budget.json')
assert 'too big to fly' in (rwkv/'sample_story.txt').read_text()
assert b['rom_banks']==71 and b['sram_KiB']==12.8
print('RWKV FP16 bits / estimated ROM bits',round(16*b['unique_params_M']/b['rom_Mbit'],2))
for name in ('gqa7L','yoco7L'):
    folder=next(Path('custom/results/runpod_a100').glob(name+'*'))
    score=min(json.loads(line)['canon_bpb_quant'] for line in (folder/'metrics.jsonl').read_text().splitlines())
    assert score==read(folder/'summary.json')['best_canon_bpb']
    print(name,score,'bits/byte')
d=read(Path('custom/results/floorplan_sky130/floorplan_verified.json'))
rects=[]
for m in d['placements']:
    x,y=m['x_um'],m['y_um']
    r,t=x+m['w_um'],y+m['h_um']
    assert 0<=x<r<=3162 and 0<=y<t<=3162
    assert all(r<=a or x>=c or t<=b or y>=e for a,b,c,e in rects),m
    rects.append((x,y,r,t))
assert len(rects)==68 and sum(m['kind']=='rom' for m in d['placements'])==62
print('68 memory rectangles within die, no overlap')
