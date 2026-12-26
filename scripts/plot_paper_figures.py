"""Draw eight paper-aligned figure groups from exported analysis data."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '论文对照八图'
DATA = OUT / 'data'
WORK = ROOT / 'work' / 'large_sampling'
PROFILES = ('migration', 'constrained')
LABELS = {'migration': 'LSTM 基础版', 'constrained': 'LSTM 增强版'}
COLORS = {'migration': '#438FC3', 'constrained': '#E8A065'}
BINS = ('1', '2', '3–10', '11–30', '31–100', '>100')
# Install a CJK font (for example Noto Sans CJK SC) for Chinese labels.
from matplotlib import font_manager
FONT = FontProperties(family=['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'])
FONT = FontProperties(fname=font_manager.findfont(FONT))
plt.rcParams.update({'font.family': FONT.get_name(), 'font.size': 10,
    'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 240, 'axes.linewidth': .8,
    'xtick.major.width': .7, 'ytick.major.width': .7})


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def finish(fig, name, caption, rect=(0, .065, 1, .92)):
    fig.text(.5, .015, caption, ha='center', va='bottom', fontsize=9, color='#555555')
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(title, loc='left', pad=12)
    ax.text(-.13, 1.035, letter, transform=ax.transAxes, fontweight='bold', fontsize=15)


def paired(ax, metric, label, states, multiplier=100):
    values = np.array([[states[p, f][metric] * multiplier for p in PROFILES] for f in range(5)])
    for f, pair in enumerate(values):
        ax.plot([0, 1], pair, color='#b8b8b8', lw=.8, zorder=1)
        for index, p in enumerate(PROFILES):
            ax.scatter(index, pair[index], s=38, c=COLORS[p], edgecolor='white', lw=.4, zorder=2)
    for i, p in enumerate(PROFILES):
        ax.plot([i-.13, i+.13], [values[:, i].mean()]*2, color='#252525', lw=2, zorder=3)
        ax.text(i, values[:, i].max() + (values.max()-values.min()+1)*.12,
                f'均值 {values[:,i].mean():.2f}', ha='center', fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=['基础版', '增强版'], xlim=(-.4, 1.4), ylabel=label)
    ax.margins(y=.25)


def weighted_sample(hist, limit=40000):
    counts = np.array(sorted(hist), dtype=float)
    weights = np.array([hist[x] for x in counts], dtype=float)
    if int(weights.sum()) <= limit:
        return np.log10(1 + np.repeat(counts, weights.astype(int)))
    rng = np.random.default_rng(20261226)
    return np.log10(1 + rng.choice(counts, size=min(limit, int(weights.sum())), p=weights/weights.sum()))


def violin(ax, arrays, colors, labels, ylim=None):
    for index, (values, color) in enumerate(zip(arrays, colors), 1):
        if len(values) > 1 and np.std(values) > 1e-10:
            parts = ax.violinplot([values], positions=[index], widths=.8, showextrema=False)
            for body in parts['bodies']:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(.45)
        ax.boxplot([values], positions=[index], widths=.22, showfliers=False,
                   patch_artist=True, boxprops={'facecolor': color, 'alpha': .6, 'linewidth': .8},
                   medianprops={'color': '#222222', 'linewidth': 1},
                   whiskerprops={'linewidth': .7}, capprops={'linewidth': .7})
    ax.set_xticks(range(1, len(labels)+1), labels)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    states = {(p, f): js(WORK / p / f'f{f}_s17' / 'state.json')['milestones'][-1]
              for p in PROFILES for f in range(5)}
    milestones = {(p, f): js(WORK / p / f'f{f}_s17' / 'state.json')['milestones']
                  for p in PROFILES for f in range(5)}
    totals = js(ROOT / '结果汇总' / '结果与完整性检查.json')['totals']
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={'width_ratios': [1.45, 1.1, 1]})
    x = np.arange(5)
    for pi, p in enumerate(PROFILES):
        rates = [states[p, f]['recall_micro']*100 for f in range(5)]
        bars = axs[0].bar(x+(pi-.5)*.36, rates, width=.34, color=COLORS[p], label=LABELS[p])
        axs[0].bar_label(bars, labels=[f"{states[p,f]['hits']}/{states[p,f]['targets']}" for f in range(5)], fontsize=8, padding=3 if pi==0 else 13)
    panel(axs[0], 'a', '各折留出硫醇生成覆盖率')
    axs[0].set(xticks=x, xticklabels=[str(f) for f in range(5)], xlabel='测试折', ylabel='生成覆盖率（%）', ylim=(0, 82))
    axs[0].legend(frameon=False, fontsize=9)
    paired(axs[1], 'recall_macro', '按化学族宏平均（%）', states)
    panel(axs[1], 'b', '逐折化学族召回')
    for i, p in enumerate(PROFILES):
        rate = totals[p]['recall_micro']*100
        axs[2].barh(i, 100, color='#e4e4e4', height=.45)
        axs[2].barh(i, rate, color=COLORS[p], height=.45)
        axs[2].text(rate/2, i, f"{totals[p]['hits']}/387\n{rate:.2f}%", ha='center', va='center', fontsize=10)
    axs[2].set(yticks=[0,1], yticklabels=['基础版','增强版'], xlim=(0,100), xlabel='全部留出目标（%）')
    axs[2].invert_yaxis()
    panel(axs[2], 'c', '微平均：生成 / 未生成')
    fig.suptitle('01  留出硫醇的生成覆盖率', fontsize=16)
    finish(fig, '01_留出生成覆盖率', '参考 DeepMet Fig. 3f；5 折、单训练种子、每折每版 100 万次。连接结构去重；黑横线为五折均值。')

    topk = read('topk_1_to_30.csv')
    fig, axs = plt.subplots(1, 2, figsize=(10,4.5), gridspec_kw={'width_ratios':[.9,1.6]})
    for pi, p in enumerate(PROFILES):
        vals = [100*float(next(r['accuracy'] for r in topk if r['profile']==p and int(r['fold'])==f and int(r['k'])==1)) for f in range(5)]
        top1rows=[r for r in topk if r['profile']==p and int(r['k'])==1]
        pooled=100*sum(int(r['hits']) for r in top1rows)/sum(int(r['targets']) for r in top1rows)
        axs[0].bar(pi, pooled, color=COLORS[p], width=.55)
        axs[0].scatter(np.full(5,pi)+np.linspace(-.1,.1,5), vals, color='#222222', s=18)
        axs[0].text(pi, max(vals)+2, f'{pooled:.2f}%', ha='center')
        y = []
        for k in range(1,31):
            rows = [r for r in topk if r['profile']==p and int(r['k'])==k]
            y.append(100*sum(int(r['hits']) for r in rows)/387)
        axs[1].step(range(1,31), y, where='post', color=COLORS[p], lw=2, label=LABELS[p])
    panel(axs[0], 'a', 'Top-1 准确率')
    axs[0].set(xticks=[0,1],xticklabels=['基础版','增强版'],ylabel='全部留出目标中命中（%）',ylim=(0,40))
    panel(axs[1], 'b', 'Top-k 准确率：k = 1–30')
    axs[1].set(xscale='log',xlim=(1,30),ylim=(0,100),ylabel='全部留出目标中命中（%）',xlabel='k')
    axs[1].set_xticks([1,3,10,30],['1','3','10','30'])
    axs[1].legend(frameon=False)
    fig.suptitle('02  留出条件下的精确质量检索',fontsize=16)
    finish(fig,'02_严格留出Topk曲线','参考 DeepMet Fig. 3b、3d；±10 ppm，按生成频次排序；387 个目标全部计入分母，未插入参考答案。')

    hist_rows = read('frequency_histograms.csv')
    hist = {}
    for p in PROFILES:
        for cls in ('heldout','background','generated_nontraining'):
            counter = {}
            for row in hist_rows:
                if row['profile']==p and row['class']==cls:
                    key = int(row['count'])
                    counter[key] = counter.get(key,0)+int(row['n_structures'])
            hist[p,cls] = counter
    rocs = js(DATA/'roc.json')
    fig, axs = plt.subplots(2,2,figsize=(11,8.2))
    for pi,p in enumerate(PROFILES):
        arrays = [weighted_sample(hist[p,'background']), weighted_sample(hist[p,'heldout'])]
        violin(axs[0,pi],arrays,['#bdbdbd',COLORS[p]],['其他生成结构','留出硫醇'])
        panel(axs[0,pi],chr(97+pi),LABELS[p]+'：生成频率分布')
        axs[0,pi].set_ylabel('log10（生成次数 + 1）')
        axs[0,pi].text(.03,.95,f"留出目标 n=387；未生成={hist[p,'heldout'].get(0,0)}",transform=axs[0,pi].transAxes,va='top',fontsize=9)
    auc_summary = []
    for ci,(mode,title) in enumerate([('all_targets','全部留出目标（含未生成）'),('generated_targets_only','仅已生成留出目标（条件结果）')]):
        ax=axs[1,ci]
        for p in PROFILES:
            subset = [r[mode] for r in rocs if r['profile']==p]
            grid=np.linspace(0,1,1001)
            interpolated=[]
            for row in subset:
                ax.plot(row['fpr'],row['tpr'],color=COLORS[p],alpha=.18,lw=.8)
                interpolated.append(np.interp(grid,row['fpr'],row['tpr']))
            aucs=[r['auc'] for r in subset]
            ax.plot(grid,np.mean(interpolated,axis=0),color=COLORS[p],lw=2,
                    label=f"{LABELS[p]} AUC={np.mean(aucs):.3f}")
            auc_summary.append({'profile':p,'mode':mode,'mean_fold_auc':float(np.mean(aucs)),
                                'sd_fold_auc':float(np.std(aucs,ddof=1)), 'fold_aucs':aucs})
        ax.plot([0,1],[0,1],':',c='#777777',lw=.8)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='背景被判为留出目标的比例',ylabel='留出目标召回率')
        panel(ax,chr(99+ci),title)
        ax.legend(frameon=False,fontsize=9,loc='lower right')
    (DATA/'auc_summary.json').write_text(json.dumps(auc_summary,ensure_ascii=False,indent=2),encoding='utf-8')
    fig.suptitle('03  生成频率能否优先识别留出硫醇',fontsize=16)
    finish(fig,'03_频率分布与ROC','参考 DeepMet Fig. 2g / ROC 分析；背景为未标注生成结构，并非已验证的阴性。\n浅线：各折 ROC；粗线：五折平均 ROC；AUC 为逐折 AUC 均值。跨折重复结构按各折分别计数。')

    fig,axs=plt.subplots(1,2,figsize=(10,4.3))
    for i,p in enumerate(PROFILES):
        counter=hist[p,'generated_nontraining']
        xs=sorted(counter)
        axs[i].scatter(xs,[counter[x] for x in xs],s=7,color=COLORS[p],alpha=.8,rasterized=True)
        axs[i].set(xscale='log',yscale='log',xlabel='某结构的生成次数',ylabel='具有该频次的结构记录数')
        panel(axs[i],chr(97+i),LABELS[p])
    fig.suptitle('03 补充图  生成频率的长尾分布',fontsize=16)
    finish(fig,'03b_生成频率长尾分布','仿 DeepMet Fig. 2b；排除对应折训练结构，按结构×折计数。\n同结构跨折可重复出现；该图不是跨折去重后的数据库规模。')

    fig,axs=plt.subplots(1,4,figsize=(14,4.3))
    metrics=[('parse_rate','解析率（%）',100),('free_sh_rate','游离硫醇 / 有效SMILES（%）',100),
             ('n_unique','有效且唯一结构数（万）',1e-4),('n_free_sh','有效硫醇生成次数（万）',1e-4)]
    for i,(key,label,multi) in enumerate(metrics):
        paired(axs[i],key,label,states,multi)
        panel(axs[i],chr(97+i),['解析有效性','目标官能团','结构多样性','有效产出'][i])
    fig.suptitle('04  相同采样预算下的生成质量与多样性',fontsize=16)
    finish(fig,'04_生成质量多样性配对图','参考 DeepMet Fig. 2c–f 的对照思路；每条灰线连接同一折，n=5 对；黑横线为均值。每折 100 万次，非 15 组。')

    space=read('chemical_space.csv')
    def draw_space(ax,fold,known_on_top):
        rows=[r for r in space if int(r['fold'])==fold]
        groups=['migration','constrained','train','test'] if known_on_top else ['train','test','migration','constrained']
        styles={'train':('#333333','o',10,.6),'test':('#c53d3d','^',24,.9),
                'migration':(COLORS['migration'],'o',6,.35),'constrained':(COLORS['constrained'],'o',6,.35)}
        for g in groups:
            rr=[r for r in rows if r['group']==g]
            col,marker,size,alpha=styles[g]
            ax.scatter([float(r['x']) for r in rr],[float(r['y']) for r in rr],s=size,c=col,marker=marker,alpha=alpha,
                       linewidths=0,rasterized=True,label={'train':'训练硫醇','test':'留出硫醇',**LABELS}[g])
        ax.set(xticks=[],yticks=[],xlabel='t-SNE 1',ylabel='t-SNE 2')
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    draw_space(axs[0],0,True);draw_space(axs[1],0,False)
    panel(axs[0],'a','第 0 折：已知硫醇显示在上层')
    panel(axs[1],'b','第 0 折：生成结构显示在上层')
    axs[1].legend(frameon=False,fontsize=9,loc='upper right',markerscale=2)
    fig.suptitle('05  生成结构与已知硫醇的化学空间',fontsize=16)
    finish(fig,'05_化学空间叠图','仿 DeepMet Fig. 1b 的双层叠图；Morgan(r=3,1024 bit) → PCA50 → t-SNE。\n每版均匀抽取至多1000个非已知唯一结构；与论文 CDDD/UMAP 方法不同，二维远近不能证明新颖性。')
    fig,axs=plt.subplots(2,5,figsize=(17,7))
    for fold in range(5):
        draw_space(axs[0,fold],fold,True);draw_space(axs[1,fold],fold,False)
        axs[0,fold].set_title(f'第 {fold} 折')
    fig.suptitle('05 补充图  五折化学空间：上排已知结构优先，下排生成结构优先',fontsize=15)
    finish(fig,'05b_五折化学空间','每列独立投影，列间坐标不可直接比较。黑色=训练，红色三角=留出，蓝色=基础版，橙色=增强版。')

    sim=read('nearest_neighbor_samples.csv')
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    bincolors=['#b7c7db','#8ab5bd','#80a992','#c8b483','#d59bad','#b49dc8']
    trend=[]
    for pi,p in enumerate(PROFILES):
        arrays=[np.array([float(r['nearest_train_tc']) for r in sim if r['profile']==p and r['bin']==b]) for b in BINS]
        violin(axs[pi],arrays,bincolors,BINS,ylim=(0,1.05))
        panel(axs[pi],chr(97+pi),LABELS[p])
        axs[pi].set(xlabel='生成频次分组',ylabel='与该折训练集的最近邻 Tanimoto')
        for b,arr in zip(BINS,arrays):
            trend.append({'profile':p,'bin':b,'n_sampled':len(arr),'median':float(np.median(arr)), 'mean':float(np.mean(arr))})
    (DATA/'similarity_summary.json').write_text(json.dumps(trend,ensure_ascii=False,indent=2),encoding='utf-8')
    fig.suptitle('06  生成频次与训练集最近邻相似度',fontsize=16)
    finish(fig,'06_频率与最近邻相似度','仿 DeepMet Fig. 2c；Morgan 半径3、1024位；先剔除该折训练结构。\n每折每版每频组最多均匀抽样1200个唯一结构；箱体为四分位数，中线为中位数。')

    fig,axs=plt.subplots(1,3,figsize=(14,4.6))
    ns=[r['n_sampled'] for r in milestones['migration',0]]
    for p in PROFILES:
        unique=[];micro=[];macro=[]
        for i in range(len(ns)):
            rows=[milestones[p,f][i] for f in range(5)]
            unique.append(np.mean([r['n_unique'] for r in rows])/10000)
            micro.append(100*sum(r['hits'] for r in rows)/387)
            macro.append(100*np.mean([r['recall_macro'] for r in rows]))
        for ax,vals in zip(axs,[unique,micro,macro]):
            ax.plot(ns,vals,'o-',color=COLORS[p],label=LABELS[p],lw=1.7,ms=4)
            ax.set_xscale('log');ax.set_xticks([8000,50000,200000,1000000],['8千','5万','20万','100万'])
            ax.set_xlabel('每折每版累计采样次数')
    for i,(title,y) in enumerate([('唯一有效结构数量','五折平均唯一结构数（万）'),('留出结构微平均','召回率（%）'),('化学族宏平均','召回率（%）')]):
        panel(axs[i],chr(97+i),title);axs[i].set_ylabel(y);axs[i].legend(frameon=False,fontsize=9)
    fig.suptitle('07  采样预算与覆盖率',fontsize=16)
    finish(fig,'07_采样预算与覆盖率','6 个累计节点来自同一采样运行：8千、5万、10万、20万、50万、100万次。唯一结构数按折去重，未跨折求和。')

    query=js(DATA/'query_example.json')
    fig=plt.figure(figsize=(16,10.5))
    gs=fig.add_gridspec(4,4,width_ratios=[1.15,1,1,1],hspace=.62,wspace=.33,
                        top=.88,bottom=.09,left=.06,right=.98)
    for pi,p in enumerate(PROFILES):
        q=query['profiles'][p]
        ax=fig.add_subplot(gs[pi*2:pi*2+2,0])
        top=q['candidates'][:15]
        ranks=[r['rank'] for r in top]
        percent=[r['fraction']*100 for r in top]
        for r,v in zip(top,percent):
            c='#b63d3d' if r['is_target'] else COLORS[p]
            ax.hlines(r['rank'],0,v,color=c,lw=1.4)
            ax.plot(v,r['rank'],'o',color=c,ms=4)
        ax.set(yticks=ranks,ylim=(15.7,.3),xlabel='窗口内生成频次占比（%）',ylabel='候选排名')
        if pi==0:
            ax.set_xlabel('')
        panel(ax,chr(97+pi),f"{LABELS[p]}\n{q['candidate_count']} 个唯一候选；正确结构第 {q['target_rank']} 名")
        for j,r in enumerate(q['candidates'][:6]):
            image_ax=fig.add_subplot(gs[pi*2+j//3,j%3+1])
            image_ax.imshow(plt.imread(OUT/'structure_images'/f'{p}_rank{r["rank"]}.png'))
            image_ax.axis('off')
            name='；正确结构' if r['is_target'] else ''
            image_ax.set_title(f"第 {r['rank']} 名{name}\n{r['count']} 次（{r['fraction']*100:.1f}%）",fontsize=10,
                               color='#b63d3d' if r['is_target'] else '#222222')
    fig.suptitle(f"08  质量查询实例：同型半胱氨酸（{query['thiol_id']}）\n理论中性质量 {query['mass']:.6f} Da ±10 ppm｜留出折 {query['fold']}",fontsize=15,y=.98)
    fig.text(.5,.022,'仿 DeepMet Fig. 3c；红色为正确留出结构；展示前15名频次及前6名结构。\n此例按化合物身份选取，仅用于演示；不是实验质谱峰，也不代表总体命中率。',ha='center',fontsize=10,color='#555555')
    fig.savefig(OUT/'08_质量查询结构排序实例.png',bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'08_质量查询结构排序实例.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print('EIGHT FIGURE GROUPS COMPLETE',flush=True)


if __name__=='__main__':
    main()
