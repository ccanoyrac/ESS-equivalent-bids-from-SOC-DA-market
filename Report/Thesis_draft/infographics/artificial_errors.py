import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Sans','font.weight':'bold','mathtext.fontset':'cm'})
BLUE='#2F3EEA'; NAVY='#030F4F'; INK='#1A1A1A'; GREY='#EDEEF2'; ORA='#E8742A'; MUT='#6B6F80'
W,H=13.33,6.0
fig=plt.figure(figsize=(W,H),dpi=200)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
n=5; gap=0.42; x0=0.15; bw=(W-2*x0-(n-1)*gap)/n; by=0.35; bh=5.45
titles=['Real prices','Pick a setting','Draw the errors','Add them','Use them']
subs=['world A prices of today\nand tomorrow (48 h)','error size and shape','most hours small,\na few hours large','forecast = price + error','like any forecast']
for i in range(n):
    x=x0+i*(bw+gap)
    ax.add_patch(FancyBboxPatch((x,by),bw,bh,boxstyle='round,pad=0,rounding_size=0.18',fc=GREY,ec='none'))
    ax.add_patch(Circle((x+0.38,by+bh-0.4),0.24,fc=BLUE,ec='none'))
    ax.text(x+0.38,by+bh-0.4,str(i+1),color='white',ha='center',va='center',fontsize=15)
    ax.text(x+0.75,by+bh-0.4,titles[i],color=NAVY,ha='left',va='center',fontsize=13.5)
    ax.text(x+0.2,by+bh-0.82,subs[i],color=BLUE,ha='left',va='top',fontsize=11,linespacing=1.3)
    if i<n-1:
        ax.add_patch(FancyArrowPatch((x+bw+0.05,by+bh/2),(x+bw+gap-0.05,by+bh/2),arrowstyle='simple,head_width=10,head_length=9,tail_width=4',color=BLUE,mutation_scale=1.6))
def inset(i,y0,h):
    x=x0+i*(bw+gap)
    X0,Y0=fig.transFigure.inverted().transform(ax.transData.transform((x+0.32,y0)))
    X1,Y1=fig.transFigure.inverted().transform(ax.transData.transform((x+bw-0.12,y0+h)))
    a=fig.add_axes([X0,Y0,X1-X0,Y1-Y0]); a.set_facecolor('white')
    for s in a.spines.values(): s.set_color('#C9CBD6')
    a.tick_params(labelsize=8,colors=MUT,length=2)
    return a
# illustrative 48 h of prices
h=np.arange(48)
lam=np.tile([38,36,35,35,36,40,48,58,52,42,30,12,0,0,8,30,45,60,65,62,55,48,42,39],2).astype(float)
lam[24:]+=np.array([2,2,1,1,2,3,4,3,-2,-6,-10,-12,0,0,-8,-6,0,2,4,3,2,1,1,1])
lam=np.clip(lam,0,None)
# panel 1
a=inset(0,1.0,2.6); a.step(h,lam,where='mid',color=NAVY,lw=1.6); a.axvline(23.5,color=MUT,lw=0.8,ls=':')
a.set_xticks([0,24,47]); a.set_xticklabels(['0 h','24 h','48 h']); a.set_ylim(-5,80); a.set_ylabel('EUR/MWh',fontsize=8,color=MUT)
ax.text(x0+0.2,0.62,r'$\lambda^{*}_{h}$: perfect foresight',color=INK,fontsize=11.5,va='center')
# panel 2: settings table
x=x0+1*(bw+gap)
ax.text(x+0.2,3.95,'size',color=INK,fontsize=12); ax.text(x+0.85,3.95,'= MAE',color=BLUE,fontsize=12)
ax.text(x+0.2,3.55,'shape',color=INK,fontsize=12); ax.text(x+0.85,3.55,'= RMSE / MAE',color=BLUE,fontsize=12)
rows=[('setting','MAE','RMSE'),('none','0','0'),('small','3','3.75'),('large','10','12.5'),('few large','3','12')]
for j,(a1,b1,c1) in enumerate(rows):
    yy=3.0-j*0.42; col=MUT if j==0 else INK; fs=10 if j==0 else 11.5
    ax.text(x+0.2,yy,a1,color=col,fontsize=fs); ax.text(x+1.3,yy,b1,color=col,fontsize=fs,ha='right'); ax.text(x+2.15,yy,c1,color=col,fontsize=fs,ha='right')
    if j==0: ax.plot([x+0.2,x+bw-0.2],[yy-0.12]*2,color='#C9CBD6',lw=0.8)
ax.text(x+0.2,0.62,'EUR/MWh · normal: ×1.25',color=MUT,fontsize=9.5,va='center')
# panel 3: the three error types
SM,LG,FL='#2F3EEA','#F07167','#E8742A'
rng=np.random.default_rng(3)
k=np.sqrt(2/np.pi)
e_sm=rng.normal(0,3/k,48); e_lg=rng.normal(0,10/k,48)
p,s,L=0.05,0.42,53.6
big=np.zeros(48,bool); big[[19,33]]=True
e_fl=rng.normal(0,s,48); e_fl[big]=np.array([1,-1])*L
x=x0+2*(bw+gap)
for j,(ee,col,lab) in enumerate([(e_sm,SM,'small'),(e_lg,LG,'large'),(e_fl,FL,'few large')]):
    a=inset(2,3.15-j*0.82,0.68); a.bar(h,ee,color=col,width=0.8); a.axhline(0,color=MUT,lw=0.5)
    a.set_ylim(-60,60); a.set_yticks([]); a.set_xticks([])
    a.text(0.02,0.92,lab,transform=a.transAxes,fontsize=9,color=col,va='top',fontweight='bold')
ax.text(x+0.2,1.32,'small',color=SM,fontsize=11,va='center'); ax.text(x+0.66,1.32,',',color=INK,fontsize=11,va='center'); ax.text(x+0.76,1.32,'large',color=LG,fontsize=11,va='center'); ax.text(x+1.24,1.32,': normal',color=INK,fontsize=11,va='center')
ax.text(x+0.2,0.98,'few large: $\\pm L$ in a share $p$',color=FL,fontsize=11,va='center')
ax.text(x+0.2,0.62,'all set by MAE and RMSE',color=INK,fontsize=11,va='center')
# panel 4
a=inset(3,1.35,2.25); a.step(h,lam,where='mid',color=NAVY,lw=1.6,label=r'$\lambda^*$')
for ee,col in [(e_sm,SM),(e_lg,LG),(e_fl,FL)]:
    a.step(h,lam+ee,where='mid',color=col,lw=1.0,ls='--')
a.set_xticks([0,24,47]); a.set_xticklabels(['0 h','24 h','48 h']); a.set_ylim(-70,130); a.legend(fontsize=9,frameon=False,loc='upper left')
x=x0+3*(bw+gap)
ax.text(x+0.15,0.92,r'$\hat\lambda_{e,h}=\lambda^{*}_{h}+\eta_{h}+\eta_{e,h}$',color=INK,fontsize=13.5,va='center')
ax.text(x+0.2,0.55,r'$\eta$',color=BLUE,fontsize=12,va='center'); ax.text(x+0.42,0.55,'shared',color=INK,fontsize=10.5,va='center')
ax.text(x+1.15,0.55,r'$\eta_e$',color=BLUE,fontsize=12,va='center'); ax.text(x+1.47,0.55,'own',color=INK,fontsize=10.5,va='center')
# panel 5: text
x=x0+4*(bw+gap)
items=[('end value $w\'$','fixed'),('hourly bids','world B'),('shared + own error','$\\eta$ and $\\eta_e$'),('gap to the','global optimum')]
for j,(t1,t2) in enumerate(items):
    yy=3.95-j*0.85
    ax.add_patch(Circle((x+0.3,yy-0.12),0.07,fc=BLUE,ec='none'))
    ax.text(x+0.5,yy,t1,color=INK,fontsize=12.5,va='center'); ax.text(x+0.5,yy-0.33,t2,color=BLUE,fontsize=11,va='center')
fig.savefig('artificial_errors.png',dpi=200,facecolor='white')
