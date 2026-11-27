import sys; sys.argv=['x']
exec(open('errfig.py').read().split('# ---------------- pies, Tracks 2 and 3')[0])
import matplotlib.patches as mp
BG="#F6F4EF"; INK="#15202E"; INK2="#4A5262"
plt.rcParams.update({"text.color":INK,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"figure.facecolor":BG,"axes.facecolor":BG,"savefig.facecolor":BG})
EN=["Loops","Wrong language: source","Wrong language: English","Wrong language: other","Latin-script terms (no label)","LID unsure (other)","Low relevance (judge)"]
MAP=dict(zip(CATS,EN))
fig,axes=plt.subplots(1,2,figsize=(6.2,2.95))
nums={}
for ax,(m,short) in zip(axes,MODELS):
    its=items(m,"t2"); loss={MAP[k]:v for k,v in breakdown(its).items()}
    bp=pairs(m,"t2"); lost=1-np.mean([v["lss"] for v in bp.values()])
    vals=[loss.get(c,0) for c in EN]; tot=sum(vals); nums[short]={c:round(100*v/tot) for c,v in zip(EN,vals)}
    keep=[(c,v,col) for c,v,col in zip(EN,vals,PAL) if v>0]
    w,_=ax.pie([v for _,v,_ in keep],colors=[c for *_,c in keep],startangle=90,counterclock=False,wedgeprops={"linewidth":1.5,"edgecolor":BG,"width":0.42})
    for wedge,(c,v,_) in zip(w,keep):
        s=v/tot
        if s<0.04: continue
        a=np.deg2rad((wedge.theta1+wedge.theta2)/2)
        ax.text(1.17*np.cos(a),1.17*np.sin(a),f"{100*s:.0f}%",ha="center",va="center",fontsize=8.5,color=INK)
    ax.text(0,0.08,short,ha="center",va="center",fontsize=9,fontweight="bold",color=INK)
    ax.text(0,-0.14,f"LSS {1-lost:.3f}",ha="center",va="center",fontsize=8.5,color=INK2)
fig.legend(handles=[mp.Patch(color=c,label=l) for l,c in zip(EN,PAL)],loc="lower center",ncol=3,frameon=False,fontsize=7.6)
fig.tight_layout(rect=(0,0.17,1,1))
fig.savefig("pie_t2_en.png",dpi=200); plt.close(fig)
print(nums)
# heatmap
RAMP=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#f7fafe","#cde2fb","#86b6ef","#3987e5","#1c5cab","#0d366b"])
HIGH=["ar","de","en","es","fr","ja","zh","ru","hi","ko"]; LOW=["cs","el","fa","vi","uk","mt","no","sw","th","tr"]
fig,axes=plt.subplots(1,2,figsize=(6.6,3.25),gridspec_kw={"wspace":0.3})
for ax,(m,short) in zip(axes,MODELS):
    bp=pairs(m,"t2"); tot=sum(1-v["lss"] for v in bp.values())
    M=np.full((10,10),np.nan)
    for v in bp.values(): M[HIGH.index(v["source"]),LOW.index(v["target"])]=100*(1-v["lss"])/tot
    vmax=np.nanmax(M); im=ax.imshow(M,cmap=RAMP,vmin=0,vmax=vmax,aspect="auto")
    for i in range(10):
        for j in range(10):
            ax.text(j,i,f"{M[i,j]:.1f}",ha="center",va="center",fontsize=6,color="white" if M[i,j]>0.55*vmax else INK)
    ax.set_xticks(range(10)); ax.set_xticklabels(LOW,fontsize=7.5); ax.set_yticks(range(10)); ax.set_yticklabels(HIGH,fontsize=7.5)
    ax.xaxis.tick_top(); ax.set_xlabel("target",fontsize=8); ax.xaxis.set_label_position("top"); ax.set_ylabel("source",fontsize=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{short} · {100*tot/len(bp):.1f}% lost per pair on average",fontsize=9,color=INK,pad=34)
    cb=fig.colorbar(im,ax=ax,fraction=0.045,pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7,length=0)
    cb.set_label("share of the track’s total error, %",fontsize=7.5,color=INK2)
    col=M.sum(0); print(short,"by target %",dict(zip(LOW,np.round(col,1))))
fig.savefig("pairs_t2_en.png",dpi=200,bbox_inches="tight",pad_inches=0.08); plt.close(fig)
