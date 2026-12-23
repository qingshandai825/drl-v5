from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
o=Path(__file__).parent
d=pd.read_csv(o/'paired_summary.csv').query("metric=='slo_goodput'").set_index(['left','right','profile','rate'])
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
fig=plt.figure(figsize=(14,7.7), dpi=130)
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,21.3),ylim=(0,15.5))
ax.axis('off')
ink='#142F44'
def label(x,y,t,size=11,c=ink,bold=False,a='center'):
    ax.text(x,y,t,fontsize=size,va='center',ha=a,color=c,weight='bold' if bold else 'normal')
label(.4,14.72,'批处理收益变化后，每秒能多完成多少个按时请求？',20,ink,True,'left')
label(.4,13.91,'数值为前者减后者的有效吞吐量（请求/s）    |    列为到达率    |    绿色表示增加，橙色表示减少，灰色表示配对 95% 区间包含零',11,'#445A6B',False,'left')
names=['U1   统一 1.0 倍','U2   统一 1.5 倍','U3   统一 2.0 倍','U4   统一 2.5 倍','U5   统一 3.0 倍','H1   A100 收益高','H2   T4 收益高','H3   ResNet 收益高','H4   BERT 收益高','H5   A100–ResNet 高','H6   A100–BERT 高']
label(.4,11.98,'收益配置',11,ink,True,'left')
for j,n in enumerate(names):
    y=11.1-.82*j-(.28 if j>=5 else 0)
    label(.4,y,n,10.5,ink,False,'left')
for i,(a,b,title) in enumerate([('gate','greedy','PPO-Gate 与 Greedy'),('full','no_batch','三元 PPO 与二元 PPO'),('full','fixed','真实观测与固定观测'),('gate','full','门控开启与关闭')]):
    x0=3.55+4.37*i
    label(x0+2.07,12.8,title,12,ink,True)
    for k,rate in enumerate([240,260,280,300]):
        x=x0+.52+1.04*k
        label(x,11.98,str(rate),10.5,'#50667A',True)
        for j,n in enumerate(names):
            y=11.1-.82*j-(.28 if j>=5 else 0)
            cell=d.loc[a,b,n[:2],rate]
            bg,fg=('#067869','white') if cell.lower95>0 else (('#B5471E','white') if cell.upper95<0 else ('#EFF3F6','#415567'))
            ax.add_patch(Rectangle((x-.505,y-.39),1.01,.78,facecolor=bg))
            label(x,y,'0.00' if cell.difference==0 else f'{cell.difference:+.2f}',9.7,fg,fg=='white')
label(.4,1.68,'H1 至 H6 的高、低收益分别为 2.5 倍和 1.5 倍。H5 的另一高收益组合为 T4–BERT，H6 为 T4–ResNet。',10,'#445A6B',False,'left')
label(.4,1.04,'真实观测与固定观测均使用三元 PPO 和本地重排，关闭门控。固定组仅将全局观测中的批处理加速比设为 2 倍。',10,'#445A6B',False,'left')
label(.4,.44,'Combined 场景   /   144 轮冻结权重   /   3 个训练副本与 10 条留出轨迹   /   10,000 次配对 bootstrap，未校正多重比较',9.5,'#607889',False,'left')
fig.savefig(o/'efficiency_overview.png')
