"""Recreate all PNG and vector PDF figures from saved CSVs. No models required."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


COLORS = {"BAC-PPO": "#006c68", "A2C": "#315eae", "DQN": "#bb5419",
          "BatchAwareGreedy": "#765893", "PPO-Gate": "#a33152"}
MARKERS = {"BAC-PPO":"o", "A2C":"s", "DQN":"^", "BatchAwareGreedy":"D", "PPO-Gate":"v"}
PROFILES = ("U3","H5","H6")
RATES = (240,260,280,300)
LEARNED = ("BAC-PPO","A2C","DQN")
INK = "#172f46"


def decorate(ax):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b7c7d1")
    ax.grid(axis="y", color="#dee6ea", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=9, colors=INK)


def line(ax, x, y, name):
    ax.plot(x, y, color=COLORS[name], marker=MARKERS[name], label=name,
            markersize=5, markeredgecolor="white", markeredgewidth=.6,
            linewidth=2.4 if name=="BAC-PPO" else 1.7,
            zorder=4 if name=="BAC-PPO" else 3)


def export(out, fig, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def scale_latency(axes, values):
    if values.max() > 4 * values.min():
        for ax in axes:
            ax.set_yscale("log")
            lo,hi = values.min()*.85,values.max()*1.18
            ticks = [v * 10.**k for k in range(-1,7) for v in (1,2,5) if lo <= v*10.**k <= hi]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos:f"{v:,.0f}"))
            ax.set_ylim(lo, hi)
            ax.minorticks_off()
        return " · log scale"
    return ""


def main_figure(out, perf):
    main = perf[perf.algorithm!="PPO-Gate"]
    fig, axes = plt.subplots(3,3,figsize=(12,8.7),sharey="row")
    fig.subplots_adjust(hspace=.37,wspace=.12,top=.85,bottom=.09)
    for i, (feature, factor, unit) in enumerate([("slo_goodput",1,"SLO goodput\n(requests/s)"),
            ("mean_e2e",1000,"Mean delay\n(ms)"), ("p99_e2e",1000,"P99 delay\n(ms)")]):
        for j, profile in enumerate(PROFILES):
            ax = axes[i,j]
            for name in (*LEARNED,"BatchAwareGreedy"):
                group = main[(main.profile==profile) & (main.algorithm==name)].sort_values("rate")
                line(ax, group.rate, factor*group[feature], name)
            ax.set_xticks(RATES)
            if i == 0:
                ax.set_title(["U3   /   Uniform 2×","H5   /   Crossed","H6   /   Reverse crossed"][j],
                             color=INK,loc="left",fontsize=12,fontweight="bold",pad=12)
            if i==2:
                ax.set_xlabel("Arrival rate (requests/s)",color=INK,labelpad=7)
            decorate(ax)
        suffix = scale_latency(axes[i],main[feature]*factor) if i else ""
        axes[i,0].set_ylabel(unit+suffix,labelpad=9,color=INK)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=4, loc="upper center",
               bbox_to_anchor=(.51,.974),frameon=False)
    fig.suptitle("Dynamic training and testing   /   Ungated policies",x=.125,ha="left",y=1.01,
                 fontsize=16,fontweight="bold",color=INK)
    export(out,fig,"main_performance")


def paired_figure(out, diff, replicas):
    """Overlay training replica estimates on paired two-axis bootstrap intervals."""
    fig, axes = plt.subplots(1,3,figsize=(12,5.6))
    fig.subplots_adjust(wspace=.15)
    grid = [(p,r) for p in PROFILES for r in RATES]
    y = np.array([14 - i - (i//4)*.65 for i in range(12)])
    raw = replicas.set_index(["profile","rate","algorithm","replica"]).slo_goodput
    effects = diff[(diff.metric=="slo_goodput") & (diff.left=="BAC-PPO")]
    for j,(ax,baseline) in enumerate(zip(axes,("BatchAwareGreedy","DQN","A2C"))):
        decorate(ax)
        ax.set_yticks(y, [f"{p}    {r}" for p,r in grid] if j==0 else [])
        ax.set_ylim(y[-1]-.7,y[0]+.7)
        ax.set_title(f"BAC-PPO − {baseline}",fontsize=11,color=INK,fontweight="bold",pad=10)
        ax.axvline(0,lw=1,ls="--",color="#60758b")
        ax.set_xlabel("Difference in requests/s",color=INK,labelpad=9)
        data = effects[effects.right==baseline].set_index(["profile","rate"])
        for (profile,rate),pos in zip(grid,y):
            v = data.loc[profile,rate]
            color = "#006c68" if v.lower95>0 else ("#ad461d" if v.upper95<0 else "#526678")
            ax.plot([v.lower95,v.upper95],[pos,pos],color=color,lw=1.6)
            ax.scatter(v.difference,pos,color=color,s=24,zorder=3)
            for rep,marker,shade in [(1,"o","#954850"),(2,"s","#654f99"),(3,"^","#255c97")]:
                r = 0 if baseline=="BatchAwareGreedy" else rep
                delta = raw.loc[profile,rate,"BAC-PPO",rep] - raw.loc[profile,rate,baseline,r]
                ax.scatter(delta,pos-.25,facecolors="none",edgecolors=shade,s=16,marker=marker,
                           label=f"Replica {rep}" if pos==y[0] else None)
        ax.set_xlim(-60,275)
        ax.set_xticks([-50,0,50,100,150,200,250])
    fig.suptitle("SLO goodput   /   Paired means and 95% intervals", x=.125,ha="left",y=1.02,
                 fontsize=15,fontweight="bold",color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.92,1.033),
               ncol=3,frameon=False,fontsize=9,handletextpad=.1,columnspacing=.8)
    export(out,fig,"paired_goodput")


def gate_figure(out, diff, perf):
    gate = diff[diff.left=="PPO-Gate"]
    grid = [(p,r) for p in PROFILES for r in RATES]
    y = np.array([14 - i - (i//4)*.65 for i in range(12)])
    fig, axes = plt.subplots(1,4,figsize=(13,5.7),gridspec_kw={"width_ratios":[1,1.2,1.2,1.15]})
    fig.subplots_adjust(wspace=.18)
    for i,ax in enumerate(axes):
        ax.set_ylim(y[-1]-.65,y[0]+.7)
        ax.set_yticks(y, [f"{p}   {r}" for p,r in grid] if i==0 else [])
        decorate(ax)
        if i==3:
            data = perf[perf.algorithm=="PPO-Gate"].set_index(["profile","rate"]).loc[grid]
            ax.barh(y+.15,data.gate_rate*100,height=.28,color="#c0cbd2",label="Triggered")
            ax.barh(y-.15,data.action_change_rate*100,height=.28,color="#345c87",label="Changed")
            ax.set_title("Gate use (%)",color=INK,fontsize=11,fontweight="bold")
            ax.legend(loc="upper center",bbox_to_anchor=(.5,-.08),frameon=False,ncol=2,fontsize=8)
            continue
        metric, factor, name = [("max_queue_depth",1,"Queue peak (tasks)"),
                                ("slo_goodput",1,"Goodput (requests/s)"),
                                ("p99_e2e",1000,"P99 (ms)")][i]
        series = gate[gate.metric==metric].set_index(["profile","rate"])
        ax.set_title(name,color=INK,fontsize=11,fontweight="bold")
        ax.axvline(0,color="#677989",lw=1,ls="--")
        for key,pos in zip(grid,y):
            v = series.loc[key]
            lo,mean,hi = factor*np.array([v.lower95,v.difference,v.upper95])
            better = lo>0 if i==1 else hi<0
            color = "#6b7883" if lo<=0<=hi else ("#006c68" if better else "#b3481b")
            ax.plot([lo,hi],[pos,pos],color=color,lw=1.6)
            ax.scatter(mean,pos,s=25,color=color,zorder=3)
    fig.suptitle("Gate on minus gate off   /   Paired means and 95% intervals",
                 x=.125,ha="left",y=1.02,fontsize=15,fontweight="bold",color=INK)
    fig.text(.125,.005,"Teal: improvement     Orange: deterioration     Grey: interval includes zero",
             color=INK,fontsize=9)
    export(out,fig,"gate_comparison")


def learning_figure(out):
    train = pd.read_csv(out/"training_summary.csv")
    val = pd.read_csv(out/"validation_summary.csv")
    fig,axes = plt.subplots(1,3,figsize=(12.8,3.6),gridspec_kw={"width_ratios":[1.6,1,1]})
    fig.subplots_adjust(wspace=.26,top=.78)
    for name in LEARNED:
        frame = train[train.algorithm==name]
        means = frame.groupby(((frame.rollout-1)//6+1)*6).reward.mean()
        line(axes[0],means.index,means,name)
        for i,key in enumerate(("slo_goodput","p99_e2e"),1):
            block = val[val.algorithm==name].groupby("horizon")[key].mean()
            line(axes[i],block.index,block*(1 if i==1 else 1000), name)
    suffix = scale_latency([axes[2]],1000*val.groupby(["algorithm","horizon"]).p99_e2e.mean())
    for i,ax in enumerate(axes):
        decorate(ax)
        ax.set_title(["Training return per rollout","Validation goodput (requests/s)",
                      "Validation P99 (ms)"+suffix][i],fontsize=11,color=INK,fontweight="bold",pad=9)
        ax.set_xticks([6,24,48,72,96,120,144] if i==0 else [48,96,144])
        ax.set_xlabel("Rollouts",color=INK,labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",
               bbox_to_anchor=(.5,1.04),frameon=False)
    export(out,fig,"training_validation")


def plot_all(out):
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    perf = pd.read_csv(out/"performance_summary.csv")
    main_figure(out,perf)
    diff = pd.read_csv(out/"paired_summary.csv")
    paired_figure(out,diff,pd.read_csv(out/"replica_summary.csv"))
    gate_figure(out,diff,perf)
    learning_figure(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/dynamic_batch_efficiency_comparison"))
    plot_all(parser.parse_args().output)
