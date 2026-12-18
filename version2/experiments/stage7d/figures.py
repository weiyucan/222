"""Stage 7D.1 plots. Source data are the exported measurements, never ground truth."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .summarize import records, read

INK="#143148"
TEAL="#008376"
BLUE="#3164AC"
ORANGE="#D6762A"
RED="#C34D4D"
MUTED="#63778D"
COLORS=dict(A="#9AAFC0",B="#517392",C="#A590BB",D=BLUE,E=TEAL,E12=ORANGE)
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#BFCED8","axes.labelcolor":INK,"text.color":INK,
    "xtick.color":INK,"ytick.color":MUTED,"xtick.major.size":0,"ytick.major.size":0,
    "axes.axisbelow":True,"axes.unicode_minus":False,"legend.frameon":False})


def canvas(n,title,sub):
    fig,axes=plt.subplots(1,n,figsize=(12,6.4),squeeze=False)
    fig.subplots_adjust(top=.76,bottom=.17,left=.08,right=.96,wspace=.2)
    fig.text(.055,.90,title,fontsize=20,weight="bold")
    fig.text(.055,.83,sub,fontsize=11,color=MUTED)
    return fig,axes[0]


def save(fig,folder,name,caption):
    fig.text(.055,.042,caption,fontsize=10,color=MUTED)
    fig.savefig(folder/(name+".png"),dpi=170)
    plt.close(fig)


def network(bench,out,k):
    old=read(bench/k/"heldout.json")
    detail=read(out/"replay"/k/"E.json")
    def passing(rows):
        return {tuple(sorted(r["pair"])) for r in rows if r["passed"]}
    return passing(old),passing(detail["attempts"]),detail


def layout(groups,edges):
    nodes=sum(groups,[])
    idx={k:i for i,k in enumerate(nodes)}
    adj=np.zeros((len(nodes),len(nodes)))
    for a,b in sorted(edges):
        adj[idx[a],idx[b]]=adj[idx[b],idx[a]]=1
    xy=np.random.default_rng(41).normal(size=(len(nodes),2))
    for t in range(350):
        delta=xy[:,None]-xy[None,:]
        r=np.maximum(np.linalg.norm(delta,axis=2),.02)
        force=(delta*(.1/r**2-adj*r/.38)[:,:,None]).sum(1)-xy*.35
        xy+=force/np.maximum(.1,np.linalg.norm(force,axis=1))[:,None]*(.08*(1-t/350))
    return dict(zip(nodes,xy))


def draw(ax,pos,old,new,state,weak=False):
    bridges=set(map(tuple,state["bridges"]))
    for pair in sorted(old|new):
        a,b=pair
        color=ORANGE if weak and pair in bridges else TEAL if pair in new else "#BDCBD7"
        ax.plot(*np.array([pos[a],pos[b]]).T,color=color,lw=2.3 if color!="#BDCBD7" else 1.1,zorder=1)
    for node,point in pos.items():
        iso=node in state["isolated"]
        cut=weak and node in state["articulation_points"]
        ax.scatter(*point,s=90 if iso or cut else 57,color=RED if iso else INK,
                   edgecolors=ORANGE if cut else "white",lw=2 if cut else .9,zorder=3)
        if iso:
            ax.annotate(node[:6],point,xytext=(0,9),textcoords="offset points",ha="center",color=RED,fontsize=9)
    ax.margins(.13)
    ax.axis("off")


def plots(bench,out):
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    data={(r["group"],r["method"]):r for r in records(out/"strategy_summary.csv")}
    groups=["S06","S07","S08","S11"]
    def values(method,metric):
        return np.array([float(data[g,method][metric]) for g in groups])
    fig,axes=canvas(2,"S06  |  两个通过分量重新连通","同一组 32 张原片、同一相机解、同一节点位置。绿色为新增通过边。")
    old,new,d=network(bench,out,"06")
    pos=layout(d["before"]["passing"]["components"],old|new)
    for ax,phase,label in zip(axes,["before","after"],["基础验证","在线策略回放"]):
        state=d[phase]["passing"]
        draw(ax,pos,old,new if phase=="after" else set(),state)
        ax.set_title(f'{label}     {state["edges"]} 边  /  {state["component_count"]} 分量',fontsize=13)
    save(fig,folder,"01_connectivity","节点布局仅表示图拓扑，与相机的三维位置无关。新增验证没有改变拼接图。")
    for metric,methods,name,title,sub in [
        ("largest_after",["A","B","C","D","E"],"02_largest","最大通过分量覆盖率","分母为该组全部注册帧，保留没有通过边的相机。"),
        ("new_passed",["B","C","D","E12","E"],"03_edges","新增通过边数","D 只按重叠率排序。E 允许提前停止，E12 在无目标时按分数补足预算。")]:
        fig,(ax,)=canvas(1,title,sub)
        x=np.arange(4)
        factor=100 if metric=="largest_after" else 1
        for j,m in enumerate(methods):
            y=values(m,metric)*factor
            err=values(m,metric+"_sd")*factor if m=="C" else None
            bars=ax.bar(x+(j-2)*.164,y,.146,color=COLORS[m],label=m,yerr=err,
                        error_kw={"capsize":3,"elinewidth":1,"ecolor":INK})
            for i,bar in enumerate(bars):
                val=y[i]
                ax.text(bar.get_x()+bar.get_width()/2,val+(err[i] if err is not None else 0)+.018*factor,
                        f"{val:g}" if val==int(val) else f"{val:.1f}",ha="center",va="bottom",fontsize=9)
        ax.set_xticks(x,groups)
        ax.set_ylim(0,115 if factor==100 else 12)
        ax.set_ylabel("注册帧占比（%）" if factor==100 else "通过边（条）")
        ax.grid(axis="y",color="#E1E9EE")
        ax.legend(loc="lower right",bbox_to_anchor=(1,1.0),ncol=5)
        save(fig,folder,name,"A 基础验证    B 历史跨分量    C 随机五种子，误差线为样本标准差    D 重叠率    E 自适应    E12 等预算扩展")
    fig,(ax,)=canvas(1,"每组的验证成本与新增证据","四组场景等权平均。横轴为额外墙钟时间，气泡面积对应平均尝试数。")
    for m in ["B","C","D","E12","E"]:
        x=values(m,"wall_s").mean()
        y=values(m,"new_passed").mean()
        ax.scatter(x,y,s=values(m,"attempts").mean()*36,c=COLORS[m],alpha=.9)
        ax.annotate(f"{m}   {x:.2f} s  /  {y:.2f} 边",(x,y),xytext=(16,0),textcoords="offset points",va="center")
    ax.set_ylim(1,8.5)
    ax.set_xlim(3.15,5.05)
    ax.set_xlabel("平均墙钟时间（秒）")
    ax.set_ylabel("平均新增通过边（条）")
    ax.grid(color="#E1E9EE")
    save(fig,folder,"04_cost","B 使用历史计时。C 先按种子取均值。单机单轮结果，不推断总体速度差异。")
    rotation=records(out/"rotation_negative_controls.csv")
    fig,axes=canvas(3,"单相机扰动  |  固定候选与重新调度","S06 的 PTO 0 号相机。每轴仅有 3 条基准通过边与该相机相连，折线连接离散试验点。")
    for ax,axis in zip(axes,["yaw","pitch","roll"]):
        for kind,policy,col,style,marker in [("local","fixed",BLUE,"-","o"),("local","adaptive",TEAL,"--","x"),
                                             ("global","adaptive",ORANGE,":","s")]:
            rows=[r for r in rotation if (r["kind"],r["axis"],r["policy"])==(kind,axis,policy)]
            k="detection_rate" if kind=="local" else "false_reject_rate"
            ax.plot(range(len(rows)),[100*float(r[k]) for r in rows],ls=style,color=col,marker=marker,
                    markersize=9 if policy=="fixed" else 6,markerfacecolor="white",lw=2)
            ax.set_xticks(range(len(rows)),[r["degrees"]+"°" for r in rows])
        ax.set_ylim(-8,110)
        ax.set_title(axis,weight="bold")
        ax.grid(axis="y",color="#E1E9EE")
    axes[0].set_ylabel("边级比例（%）")
    save(fig,folder,"05_rotation","蓝圈 固定候选检出率    绿叉 自适应检出率（两曲线重合）    橙方块 全局一致旋转的共同边误拒率    横轴等距列出测试档位")
    fig,axes=canvas(2,"剩余薄弱连接  |  补充验证后的通过图","橙线表示桥，橙圈表示关节点，红点标注孤立照片的 SHA-256 前缀。绿线为新增非桥边。")
    for ax,k in zip(axes,["08","11"]):
        old,new,d=network(bench,out,k)
        state=d["after"]["passing"]
        pos=layout(state["components"],old|new)
        draw(ax,pos,old,new,state,True)
        ax.set_title(f'S{k}     {len(state["bridges"])} 桥  /  {len(state["isolated"])} 孤立帧')
    save(fig,folder,"06_weak_links","桥边减少与通过边增加衡量不同性质。单条新连接也可能成为新的桥。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bench",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    plots(args.bench,args.out)
