"""Fig. 2 (reliability diagrams) and Fig. 3 (macro-F1 under corruption), from the saved results. CPU only.

    python figures/paper_figures.py
"""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
RUNS = os.path.join(RES, 'runs'); ROB = os.path.join(RES, 'robustness'); OUT = os.path.join(HERE, 'output'); os.makedirs(OUT, exist_ok=True)
M=['CBAM','CoordAtt','SimAM','FcaNet']; S=[42,43,44]; CORR=['noise','blur','low contrast','darken','pixelate']
STY={'CBAM':('#0072B2','o','-'),'CoordAtt':('#E69F00','s','--'),'SimAM':('#009E73','^','-.'),'FcaNet':('#CC79A7','D',':')}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7,'axes.linewidth':0.6})
# Fig. 3 in the paper: robustness curve
R={(ds,m,s):json.load(open(f'{ROB}/{ds}__{m}__{s}.json')) for ds in ('derma_c','organ_a') for m in M for s in S}
fig,axes=plt.subplots(1,2,figsize=(16.5/2.54,5.6/2.54),constrained_layout=True)
for a,(ds,t) in zip(axes,(('derma_c','DermaMNIST-C'),('organ_a','OrganAMNIST'))):
    for i,m in enumerate(M):
        c=np.array([[R[ds,m,s]['clean']['Macro-F1']]+[np.mean([R[ds,m,s][k][l]['Macro-F1'] for k in CORR]) for l in range(3)] for s in S])
        col,mk,ls=STY[m]; x=np.arange(4)+(i-1.5)*0.05
        a.errorbar(x,c.mean(0),yerr=c.std(0,ddof=1),color=col,marker=mk,ls=ls,ms=3.2,lw=1,capsize=2,elinewidth=0.7,label=m)
    a.set_xticks(range(4),['clean','mild','medium','strong']); a.set_title(t,fontsize=7.5); a.grid(alpha=0.25,lw=0.5)
    a.set_xlabel('Corruption strength (mean of 5 corruption types)')
axes[0].set_ylabel('Macro-F1 (mean ± SD, 3 seeds)'); axes[0].legend(fontsize=6.5,frameon=False)
fig.savefig(os.path.join(OUT, 'fig3_robustness.png'),dpi=300,bbox_inches='tight',pad_inches=0.04)
# Fig. 2 in the paper: reliability diagrams
fig,axes=plt.subplots(1,3,figsize=(16.5/2.54,6.0/2.54),constrained_layout=True)
bins=np.linspace(0,1,11)
for a,(ds,key,t) in zip(axes,(('derma_c','test','DermaMNIST-C'),('derma_c','external','DermaMNIST-E (external)'),('organ_a','test','OrganAMNIST'))):
    a.plot([0,1],[0,1],color='#777777',lw=0.8,ls=(0,(4,2)),label='perfect calibration')
    for m in M:
        conf,ok=[],[]
        for s in S:
            z=np.load(f'{RUNS}/{ds}__{m}__{s}.npz'); p=z[key]; conf.append(p.max(1)); ok.append(p.argmax(1)==z[key+'_y'])
        conf,ok=np.concatenate(conf),np.concatenate(ok); b=np.minimum(np.digitize(conf,bins)-1,9)
        pts=[(conf[b==j].mean(),ok[b==j].mean()) for j in range(10) if (b==j).sum()>=20]
        col,mk,ls=STY[m]; a.plot(*zip(*pts),color=col,marker=mk,ls=ls,ms=2.8,lw=1,label=m)
    a.set_xlim(0.1,1.0); a.set_ylim(0.1,1.0); a.set_title(t,fontsize=7.5); a.set_xlabel('Mean confidence'); a.grid(alpha=0.25,lw=0.5); a.set_aspect('equal')
axes[0].set_ylabel('Accuracy'); h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncol=5,fontsize=6.5,frameon=False)
fig.savefig(os.path.join(OUT, 'fig2_reliability.png'),dpi=300,bbox_inches='tight',pad_inches=0.04)
