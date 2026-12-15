"""Rebuild both illustrations from the archived experiments. Run from the repo root."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

navy,white,blue,gold,gray='#091a2b','#f4f8fa','#49d9cd','#ffb754','#b4cbdb'
def page(tag):
    global fig
    fig=plt.figure(figsize=(14,8),facecolor=navy)
    label(.06,.90,tag,14,blue)
def label(x,y,s,size,color=white):
    fig.text(x,y,s,fontsize=size,color=color,weight='bold',va='center')
def save(name):
    fig.savefig('figures/'+name+'.png',dpi=140)

layout=json.loads(Path('custom/results/floorplan_sky130/floorplan_verified.json').read_text())
page('01    /    SKY130A      •      PLACEMENT STUDY')
label(.06,.75,'A 10 mm² budget',32)
label(.06,.65,'Where does the memory go?',18,gray)
for i,(kind,color,desc) in enumerate([('rom',blue,'256 Kib ROM'),('sram',gold,'4 KiB SRAM')]):
    n=sum(m['kind']==kind for m in layout['placements'])
    label(.06,.48-i*.105,f'{n}  ×  {desc}',24,color)
label(.06,.20,'OpenROAD  /  abstract memory blocks',15)
label(.06,.14,'Nominal die size   3.162 × 3.162 mm',14,gray)
ax=fig.add_axes([.51,.12,.46,.805])
ax.set(xlim=(0,3162),ylim=(0,3162),aspect='equal')
ax.axis('off')
ax.add_patch(Rectangle((0,0),3162,3162,fc='#203b52',ec=gray,lw=2))
for m in layout['placements']:
    ax.add_patch(Rectangle((m['x_um'],m['y_um']),m['w_um'],m['h_um'],
                           fc=blue if m['kind']=='rom' else gold,ec=navy,lw=1.2))
save('die')
run=next(Path('bakeoff/results/stage1').glob('fewstate_rwkv*'))
budget=json.loads((run/'budget.json').read_text())
fp=budget['unique_params_M']*16
rom=budget['rom_Mbit']
page('02    /    RWKV      •      SOFTWARE SAMPLE + STORAGE ESTIMATE')
label(.06,.77,'“Lily wanted to catch it, but she was too big to fly.”',25)
label(.06,.66,'3.44M parameters    /    2-bit trunk    /    12.8 KiB working memory',17,gray)
for i,(desc,value,color) in enumerate([('FP16 reference',fp,gray),('Estimated ROM',rom,blue)]):
    y=.49-i*.14
    label(.06,y,desc,16)
    width=.50*value/fp
    fig.add_artist(Rectangle((.29,y-.028),width,.056,transform=fig.transFigure,fc=color))
    label(.31+width,y,f'{value:.2f} Mbit',16,color)
label(.06,.16,f'≈ {fp/rom:.1f}× smaller',24,gold)
label(.32,.16,'ROM estimate includes vocabulary and encoding overhead.',14,gray)
save('compression')
