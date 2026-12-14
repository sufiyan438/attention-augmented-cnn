"""Fig. 1: MedNet backbone and the block in which the attention module is exchanged.

    python figures/architecture.py
"""
import os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7})
W,H=16.5/2.54,6.6/2.54
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,165); ax.set_ylim(0,66); ax.axis('off')
def box(x,y,w,h,txt,fc='#ffffff',ec='#333333',ls='-',fs=6.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec=ec,lw=0.8,ls=ls))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(x1,y1,x2,y2,cs='arc3'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=0.8,color='#333333',connectionstyle=cs))
# ---- top row: network
y=48; h=12
items=[('Input\n3×224×224',16,'#eeeeee'),('Stage 1\n64 ch\n224×224',15,'#dbe8f5'),('Stage 2\n128 ch\n112×112',15,'#dbe8f5'),
       ('Stage 3\n256 ch\n56×56',15,'#dbe8f5'),('Stage 4\n512 ch\n28×28',15,'#dbe8f5'),('Stage 5\n1024 ch\n14×14',15,'#dbe8f5'),
       ('Global\navg. pool',12,'#eeeeee'),('Dropout 0.4\nFC 1024→256\nFC 256→K',18,'#eeeeee')]
x=3; xs=[]
for t,w,c in items:
    box(x,y,w,h,t,fc=c); xs.append((x,w)); x+=w+4.6
for (x0,w0),(x1,_) in zip(xs[:-1],xs[1:]): arr(x0+w0+0.5,y+h/2,x1-0.5,y+h/2)
ax.text(82.5,63.5,'(a) Backbone: five residual depthwise-separable stages (stride 1 in stage 1, stride 2 afterwards)',ha='center',fontsize=7,style='italic')
# zoom lines from stage 2 to the block
sx,sw=xs[2]
ax.plot([sx,8],[y-0.6,40],color='#999999',lw=0.6,ls=':'); ax.plot([sx+sw,157],[y-0.6,40],color='#999999',lw=0.6,ls=':')
# ---- bottom: one stage
ax.add_patch(FancyBboxPatch((8,4),149,36,boxstyle='round,pad=0.4,rounding_size=1.5',fc='#fafafa',ec='#999999',lw=0.6,ls=':'))
ax.text(82.5,36.5,'(b) One stage (ResidualDS block); only the attention module A(·) changes between the four compared models',ha='center',fontsize=7,style='italic')
yb=19; hb=11
box(11,yb,14,hb,'x\n(C$_{in}$, H, W)',fc='#eeeeee',fs=6)
box(30.5,yb,29,hb,'DS conv 1\n3×3 depthwise (stride s)\n1×1 pointwise, BN, ReLU',fc='#dbe8f5',fs=5.6)
box(64.5,yb,29,hb,'DS conv 2\n3×3 depthwise (stride 1)\n1×1 pointwise, BN, ReLU',fc='#dbe8f5',fs=5.6)
box(98.5,yb-1,25,hb+2,'Attention A(·)\nCBAM | CoordAtt |\nSimAM | FcaNet',fc='#fde9cf',ec='#c26a00',ls='--',fs=6.5,bold=False)
ax.add_patch(plt.Circle((132,yb+hb/2),3.2,fc='white',ec='#333333',lw=0.8)); ax.text(132,yb+hb/2,'+',ha='center',va='center',fontsize=9)
box(139,yb,16,hb,'y\n(C$_{out}$, H/s, W/s)',fc='#eeeeee',fs=5.6)
arr(25.5,yb+hb/2,30,yb+hb/2); arr(60,yb+hb/2,64,yb+hb/2); arr(94,yb+hb/2,98,yb+hb/2); arr(124,yb+hb/2,128.6,yb+hb/2); arr(135.4,yb+hb/2,138.5,yb+hb/2)
box(50,6.5,44,7,'Shortcut: 1×1 conv (stride s), BN',fc='#ffffff',fs=6)
ax.plot([17.5,17.5],[yb-0.5,10],color='#333333',lw=0.8); arr(17.5,10,49.5,10)
ax.plot([94.5,132],[10,10],color='#333333',lw=0.8); arr(132,10,132,yb+hb/2-3.4)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'fig1_architecture.png'), dpi=300); fig.savefig(os.path.join(OUT, 'fig1_architecture.pdf'))
