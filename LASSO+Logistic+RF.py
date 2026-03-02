# 注：为保护研究核心知识产权与创新方法，已隐去模型训练等核心执行语句。仅保留分析框架。方法可复现性不受影响
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import (confusion_matrix, cohen_kappa_score,
                              roc_auc_score, roc_curve)
from statsmodels.miscmodels.ordinal_model import OrderedModel
import scipy.stats as stats
import warnings
warnings.filterwarnings('ignore')
matplotlib.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['SimSun', 'STSong', 'Times New Roman', 'DejaVu Serif'],
    'axes.unicode_minus': False,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.linewidth':    1.0,
    'xtick.labelsize':   11,
    'ytick.labelsize':   11,
    'legend.framealpha': 0.92,
    'legend.edgecolor':  '#CCCCCC',
    'legend.fontsize':   11,
})
fp_tnr  = FontProperties(family='Times New Roman', size=11)
fp_tnrB = FontProperties(family='Times New Roman', size=11, weight='bold')
fp_tnrS = FontProperties(family='Times New Roman', size=10)          # small
fp_tnrL = FontProperties(family='Times New Roman', size=13)
fp_tnrLB= FontProperties(family='Times New Roman', size=13, weight='bold')
fp_sun  = FontProperties(family='SimSun', size=11)
fp_sunB = FontProperties(family='SimSun', size=11, weight='bold')
fp_sunL = FontProperties(family='SimSun', size=13)
fp_sunLB= FontProperties(family='SimSun', size=13, weight='bold')
C = {
    'c1':   '#0D3B6E',
    'c2':   '#1A6496',
    'c3':   '#3498DB',
    'c4':   '#85C1E9',
    'c5':   '#D6EAF8',
    'gray': '#7F8C8D',
    'lgray':'#BDC3C7',
    'dark': '#2C3E50',
    'white':'#FFFFFF',
}
PAL3 = [C['c4'], C['c2'], C['c1']]
SAVE_DPI  = 800
OUT_DIR   = r'C:\Users\18176\Desktop\程序\Q2'
DATA_PATH = r'C:\Users\18176\Desktop\程序\数据.xlsx'
def savefig(name, fig=None):
    f = fig or plt.gcf()
    f.savefig(f'{OUT_DIR}\\{name}', dpi=SAVE_DPI,
              bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(f)
    print(f'  {name}')
def sig_mark(p):
    if p < 0.01: return '***'
    elif p < 0.05:  return '**'
    elif p < 0.1:  return '*'
    else:           return 'ns'
def set_tick_fonts(ax, fp_x=None, fp_y=None):
    if fp_x:
        for lbl in ax.get_xticklabels():
            lbl.set_fontproperties(fp_x)
    if fp_y:
        for lbl in ax.get_yticklabels():
            lbl.set_fontproperties(fp_y)
df = pd.read_excel(DATA_PATH)
print(f"{'='*60}")
print(f"data：{df.shape[0]} 行 × {df.shape[1]} 列")
print(f"Group 分布：{df['Group'].value_counts().to_dict()}")
df['Q22.4']  = 6 - df['Q22.4']
q22_items    = ['Q22.1','Q22.2','Q22.3','Q22.4','Q22.5']
print(f"\nthree type（Q33={q33:.1f}, Q67={q67:.1f}）：")
cat_names = ['low','zhong','max']
for k in range(3):
    nk = (Y==k).sum()
    print(f"  {cat_names[k]}({k})：{nk} 人 ({nk/len(Y)*100:.1f}%)")
var_labels = {
    'Q21.1': '课程实用性与职业匹配','Q21.2': '课程趣味性与更新',
    'Q21.3': '课程难度适配性',       'Q21.4': '场地环境与设施',
    'Q21.5': '课时长度与频率',       'Q21.6': '师资专业水平',
    'Q21.7': '师资课后答疑',         'Q21.8': '结业证书认可度',
    'Q21.9': '积分激励措施',         'Q21.10':'线上预约系统',
    'Q21.11':'学员线上社群',         'Q21.12':'课程反馈渠道',
    'Q21.13':'社交氛围',             'Q21.14':'宣传推广力度',
    'Q21.15':'对反馈响应速度',       'Q21.16':'品牌口碑',
    'Q21.17':'线上学习资源',
    'Q2':'性别','Q3':'年龄段','Q5':'晚间可支配时间',
    'Q6':'月均收入','Q7':'受教育程度',
}
q21_cols     = [f'Q21.{i}' for i in range(1,18)]
ordinal_demo = ['Q2','Q3','Q5','Q6','Q7']
nominal_demo = ['Q4','Q8','Q9','Q10']

df_dummy = pd.get_dummies(df[nominal_demo].astype(str),
                           prefix=nominal_demo, drop_first=True)
_Q4  = {'2':'职业-企业','3':'职业-事业单位','4':'职业-创业','5':'职业-其他'}
_Q8  = {'2':'婚姻-已婚','3':'婚姻-其他'}
_Q9  = {'2':'区域-仓山','3':'区域-闽侯','4':'区域-台江'}
_Q10 = {'2':'场所-社区中心','3':'场所-商圈','4':'场所-高校',
         '5':'场所-文化场馆','6':'场所-线上平台'}
_MAP = {'Q4':_Q4,'Q8':_Q8,'Q9':_Q9,'Q10':_Q10}
dummy_labels = {}
for col in df_dummy.columns:
    pre, val = col.rsplit('_', 1)
    dummy_labels[col] = _MAP.get(pre, {}).get(val, col)
all_labels = {**var_labels, **dummy_labels}
demo_proc = pd.concat([df[ordinal_demo].reset_index(drop=True),
                        df_dummy.reset_index(drop=True)], axis=1)
demo_names = demo_proc.columns.tolist()

df[q21_cols] = df[q21_cols].fillna(df[q21_cols].median())
demo_proc    = demo_proc.fillna(demo_proc.median())
fig, ax = plt.subplots(figsize=(5.5, 4.2))
counts = [(Y==k).sum() for k in range(3)]
bars = ax.bar(cat_names, counts, color=PAL3,
              edgecolor=C['white'], linewidth=0.8, width=0.5)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
            f'{cnt}\n({cnt/len(Y)*100:.1f}%)',
            ha='center', va='bottom', fontsize=12, fontweight='bold',
            fontfamily='Times New Roman', color=C['dark'])
ax.set_ylabel('pinshu', fontsize=13, fontproperties=fp_sunLB)
ax.set_ylim(0, max(counts)*1.30)
ax.set_title('type fenbu', fontsize=14, fontweight='bold', pad=10)
ax.tick_params(axis='both', labelsize=12)
set_tick_fonts(ax, fp_x=fp_sunLB, fp_y=fp_tnrL)
plt.tight_layout()
savefig('Fig0_fenbu.png')
X_q21_raw    = df[q21_cols].values
scaler_q21   = StandardScaler()
X_q21_scaled = scaler_q21.fit_transform(X_q21_raw)
Y_cont       = df['Y_score'].values
print(f"well α = {lasso.alpha_:.5f}")
print(f"jinlai：{len(selected_names)} 个，0：{len(zero_vars)} 个")
for v, c in selected_q21_s.items():
    print(f"  {v:8s}  {var_labels.get(v,''):15s}  β={c:+.4f}")
fig, ax = plt.subplots(figsize=(9.5, max(5.5, len(selected_q21_s)*0.58+1.5)))
bar_colors = [C['c1'] if v > 0 else C['c4'] for v in selected_q21_s.values]
y_labels   = [var_labels.get(v, v) for v in selected_q21_s.index]
bars = ax.barh(range(len(selected_q21_s)), selected_q21_s.values,
               color=bar_colors, edgecolor=C['white'], linewidth=0.5, height=0.6)
ax.set_yticks(range(len(selected_q21_s)))
ax.set_yticklabels(y_labels)
set_tick_fonts(ax, fp_x=fp_tnrLB, fp_y=fp_sunLB)
ax.axvline(0, color=C['dark'], linewidth=0.8, linestyle='--', alpha=0.7)
ax.set_xlabel('LASSO xishu', fontsize=13, fontproperties=fp_sunLB)
ax.set_title('LASSO 结果',
             fontsize=14, fontweight='bold', pad=10)
for bar, val in zip(bars, selected_q21_s.values):
    offset = 0.005 if val >= 0 else -0.005
    ax.text(val+offset, bar.get_y()+bar.get_height()/2,
            f'{val:+.3f}', va='center',
            ha='left' if val >= 0 else 'right',
            fontsize=12, fontweight='bold', fontfamily='Times New Roman')
p1 = mpatches.Patch(color=C['c1'], label='正向')
p2 = mpatches.Patch(color=C['c4'], label='负向')
ax.legend(handles=[p1,p2], loc='upper right', fontsize=12,
          prop=FontProperties(family='SimSun', size=12))
plt.tight_layout()
savefig('Fig1_LASSO.png')
scaler_fin   = StandardScaler()
X_fin_scaled = pd.DataFrame(scaler_fin.fit_transform(X_final), columns=final_names)
Y_cat     = pd.Categorical(Y, categories=[0,1,2], ordered=True)
n_pred   = len(final_names)
params   = ord_res.params
coef     = params[:n_pred]
thr      = params[n_pred:]
ci       = ord_res.conf_int()
ci_coef  = ci.iloc[:n_pred]
pval     = ord_res.pvalues[:n_pred]
OR       = np.exp(coef)
OR_lo    = np.exp(ci_coef.iloc[:,0])
OR_hi    = np.exp(ci_coef.iloc[:,1])
ord_df = pd.DataFrame({
    '变量':        final_names,
    '含义':        [all_labels.get(v,v) for v in final_names],
    'β':           coef.values.round(4),
    'SE':          ord_res.bse[:n_pred].values.round(4),
    'Z':           ord_res.tvalues[:n_pred].values.round(3),
    'P值':         pval.values.round(4),
    'OR':          OR.values.round(4),
    'OR_下(95%)':  OR_lo.values.round(4),
    'OR_上(95%)':  OR_hi.values.round(4),
    'xianzhu':      [sig_mark(p) for p in pval.values]
}).sort_values('β', ascending=False)

llf        = ord_res.llf
probs_null = np.bincount(Y, minlength=3)/len(Y)
llnull     = np.sum(np.log(probs_null[Y]+1e-15))
mcfadden   = 1 - llf/llnull
n          = len(Y)
cox_snell  = 1 - np.exp((2/n)*(llnull-llf))
nag        = cox_snell/(1-np.exp((2/n)*llnull))
lr_stat    = -2*(llnull-llf)
lr_df_val  = n_pred
lr_p       = stats.chi2.sf(lr_stat, df=lr_df_val)
y_proba  = np.asarray(ord_res.predict())
y_pred   = np.argmax(y_proba, axis=1)
Y_bin    = label_binarize(Y, classes=[0,1,2])
try:
    auc_mac = roc_auc_score(Y_bin, y_proba, average='macro')
except:
    auc_mac = np.nan
print(f"  llf = {llf:.4f}  |  llnull ≈ {llnull:.4f}")
print(f"  McFadden R²   = {mcfadden:.4f}")
print(f"  Cox-Snell R²  = {cox_snell:.4f}")
print(f"  Nagelkerke R² = {nag:.4f}")
print(f"  LR 卡方 = {lr_stat:.3f}（df={lr_df_val}, p={lr_p:.4f}）")
print(f"  AIC = {ord_res.aic:.3f}  |  BIC = {ord_res.bic:.3f}")
print(f"  准确率 = {accuracy:.4f}  |  jiaquanKappa = {kappa:.4f}")
print(f"  Macro AUC (OvR) = {auc_mac:.4f}")
print(f"\n  阈值：{dict(zip(thr.index, thr.values.round(4)))}")
q21_res = ord_df[ord_df['变量'].isin(selected_names)].copy()
q21_res = q21_res.sort_values('β', ascending=True)

fig, ax = plt.subplots(figsize=(12, max(5.5, len(q21_res)*0.65+2.2)))
y_pos = np.arange(len(q21_res))
pt_c  = [C['c1'] if p < 0.05 else C['c4'] for p in q21_res['P']]
ax.errorbar(q21_res['OR'], y_pos,
            xerr=[q21_res['OR']-q21_res['OR_下(95%)'],
                  q21_res['OR_上(95%)']-q21_res['OR']],
            fmt='none', ecolor=C['lgray'], elinewidth=2.0, capsize=6, zorder=2)
ax.scatter(q21_res['OR'], y_pos, c=pt_c, s=90, zorder=3)
ax.axvline(1.0, color=C['dark'], linewidth=1.1, linestyle='--', alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(q21_res['含义'].tolist())
set_tick_fonts(ax, fp_x=fp_tnrLB, fp_y=fp_sunLB)
ax.set_xlabel('OR 值（95% CI）', fontsize=13, fontproperties=fp_sunLB)
ax.set_title('有序 Logistic 结果', fontsize=14, fontweight='bold', pad=10)
ax.figure.canvas.draw()
xlim_r = ax.get_xlim()[1]
col_x  = [xlim_r*1.04, xlim_r*1.40, xlim_r*1.62]
for txt, cx in zip(['OR', '95% CI', 'Sig.'], col_x):
    ax.text(cx, len(q21_res)+0.40, txt, ha='left', va='center',
            fontsize=13, fontweight='bold', fontfamily='Times New Roman',
            color=C['dark'])
for i, (_, row) in enumerate(q21_res.iterrows()):
    sig_p = row['P值'] < 0.05
    tc    = C['c1'] if sig_p else C['gray']
    fw    = 'bold' if sig_p else 'normal'
    ax.text(col_x[0], i, f"{row['OR']:.3f}",
            ha='left', va='center', fontsize=12, fontweight=fw,
            fontfamily='Times New Roman', color=tc)
    ax.text(col_x[1], i,
            f"[{row['OR_下(95%)']: .3f}, {row['OR_上(95%)']: .3f}]",
            ha='left', va='center', fontsize=12, fontweight=fw,
            fontfamily='Times New Roman', color=C['dark'])
    ax.text(col_x[2], i, row['xianzhu'],
            ha='left', va='center', fontsize=13, fontweight='bold',
            fontfamily='Times New Roman',
            color=C['c1'] if sig_p else C['gray'])
ax.set_xlim(ax.get_xlim()[0], xlim_r*1.92)
p_sig = mpatches.Patch(color=C['c1'], label='p < 0.05')
p_ns  = mpatches.Patch(color=C['c4'], label='p ≥ 0.05')
ax.legend(handles=[p_sig, p_ns], loc='lower left', fontsize=12,
          prop=FontProperties(family='Times New Roman', size=12))
plt.tight_layout()
savefig('Fig2_OR.png')
cm     = confusion_matrix(Y, y_pred)
cm_pct = cm/cm.sum(axis=1, keepdims=True)*100
fig, ax = plt.subplots(figsize=(6.2, 5.2))
cmap_b  = sns.light_palette(C['c2'], as_cmap=True)
sns.heatmap(cm, annot=False, cmap=cmap_b, ax=ax,
            xticklabels=cat_names, yticklabels=cat_names,
            linewidths=0.8, linecolor='white', cbar=True)
set_tick_fonts(ax, fp_x=fp_sunLB, fp_y=fp_sunLB)
for i in range(3):
    for j in range(3):
        txt_c = 'white' if cm_pct[i,j] > 55 else C['dark']
        ax.text(j+0.5, i+0.5,
                f'{cm[i,j]}\n({cm_pct[i,j]:.1f}%)',
                ha='center', va='center', fontsize=13, fontweight='bold',
                fontfamily='Times New Roman', color=txt_c)
ax.set_xlabel('预测', fontsize=14, fontproperties=fp_sunLB)
ax.set_ylabel('真实', fontsize=14, fontproperties=fp_sunLB)
ax.set_title(f'hunxiaojuzhen  准确率={accuracy:.3f}  加权Kappa={kappa:.3f}',
             fontsize=13, fontweight='bold', pad=10)
plt.tight_layout()
savefig('Fig3_矩阵.png')
roc_lw = [C['c4'], C['c2'], C['c1']]
fig, ax = plt.subplots(figsize=(6, 5.6))
aucs = []
for i in range(3):
    fpr, tpr, _ = roc_curve(Y_bin[:,i], y_proba[:,i])
    auc_i = roc_auc_score(Y_bin[:,i], y_proba[:,i])
    aucs.append(auc_i)
    ax.plot(fpr, tpr, color=roc_lw[i], lw=2.2,
            label=f'{cat_names[i]}  AUC={auc_i:.3f}')
ax.plot([0,1],[0,1],'--', color=C['lgray'], lw=1.0)
ax.fill_between([0,1],[0,1], alpha=0.04, color=C['gray'])
ax.set_xlabel('False Positive Rate', fontsize=13, fontfamily='Times New Roman')
ax.set_ylabel('True Positive Rate', fontsize=13, fontfamily='Times New Roman')
ax.set_title(f'ROC Curves (OvR)  Macro AUC={auc_mac:.3f}',
             fontsize=14, fontweight='bold', pad=10,
             fontfamily='Times New Roman')
ax.tick_params(labelsize=12)
set_tick_fonts(ax, fp_x=fp_tnrL, fp_y=fp_tnrL)
ax.legend(loc='lower right', fontsize=12,
          prop=FontProperties(family='Times New Roman', size=12))
plt.tight_layout()
savefig('Fig4_ROC.png')
eval_names  = ['McFadden\nR²','Cox-Snell\nR²','Nagelkerke\nR²',
               'Macro\nAUC','准确率','加权\nKappa']
eval_vals   = [mcfadden, cox_snell, nag, auc_mac, accuracy, kappa]
eval_colors = [C['c5'], C['c4'], C['c4'], C['c2'], C['c2'], C['c1']]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.0),
                          gridspec_kw={'width_ratios':[3, 1.2]})
ax = axes[0]
bars = ax.bar(eval_names, eval_vals, color=eval_colors,
              edgecolor=C['white'], linewidth=0.8, width=0.55)
for bar, val in zip(bars, eval_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.013,
            f'{val:.3f}', ha='center', va='bottom',
            fontsize=13, fontweight='bold', fontfamily='Times New Roman')
ax.set_ylim(0, 1.28)
ax.set_ylabel('值', fontsize=13, fontproperties=fp_sunLB)
ax.set_title('评估指标', fontsize=14, fontweight='bold', pad=10)
ax.axhline(0.5, color=C['gray'], lw=0.8, ls=':', alpha=0.7)
ax.tick_params(labelsize=11)
set_tick_fonts(ax, fp_x=fp_tnrL, fp_y=fp_tnrL)
ax2 = axes[1]
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis('off')
bg = FancyBboxPatch((0.04, 0.03), 0.92, 0.94,
                    boxstyle='round,pad=0.02',
                    facecolor=C['c5'], edgecolor=C['c3'], lw=1.2,
                    transform=ax2.transAxes, zorder=0)
ax2.add_patch(bg)
card_lines = [
    ('模型',                         True,  0.92, True),
    (f'样本：{n}',                     False, 0.82, True),
    (f'自变：{n_pred}',                False, 0.74, True),
    (f'AIC：{ord_res.aic:.2f}',          False, 0.64, False),
    (f'BIC：{ord_res.bic:.2f}',          False, 0.56, False),
    (f'LR \u03c7\u00b2：{lr_stat:.2f}',  False, 0.46, False),
    (f'df：{lr_df_val}',                 False, 0.38, False),
    (f'p 值：{lr_p:.4f}',                False, 0.30, False),
    (f'阈值 0|1：{thr.values[0]:.3f}',   False, 0.20, True),
    (f'阈值 1|2：{thr.values[1]:.3f}',   False, 0.12, True),
]
for txt, bold, ypos, use_cn in card_lines:
    fp_use = (fp_sunLB if bold else fp_sunL) if use_cn else \
             (fp_tnrLB if bold else fp_tnrL)
    color  = C['c1'] if bold else C['dark']
    ax2.text(0.12, ypos, txt, transform=ax2.transAxes,
             fontproperties=fp_use, va='center', ha='left', color=color)
for yline in [0.88, 0.70, 0.42, 0.26]:
    ax2.plot([0.06, 0.94], [yline, yline], color=C['c3'], lw=0.8,
             transform=ax2.transAxes)
plt.tight_layout()
savefig('Fig5_模型评估.png')
X_all = pd.concat([df[q21_cols].reset_index(drop=True),
                   demo_proc.reset_index(drop=True)], axis=1)
all_col_names = X_all.columns.tolist()
X_all_sc = pd.DataFrame(StandardScaler().fit_transform(X_all),
                         columns=all_col_names)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                             max_features='sqrt', random_state=42, n_jobs=-1)
rf.fit(X_all_sc, Y)
rf_cv = cross_val_score(rf, X_all_sc, Y,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42),
                         scoring='roc_auc_ovr_weighted').mean()
print(f" AUC (OvR-weighted) = {rf_cv:.4f}")
imp     = pd.Series(rf.feature_importances_, index=all_col_names)
imp     = imp.sort_values(ascending=False)
top_n   = min(15, len(imp))
top_imp = imp.head(top_n)
print("\n特征重要性 Top 15：")
for r, (v, val) in enumerate(top_imp.items(), 1):
    lb = all_labels.get(v, v)
    mk = '✓LASSO' if v in selected_names else ''
    print(f"  {r:2d}. {v:10s} {lb:20s}  {val:.4f}  {mk}")
top_lbs = [all_labels.get(v, v) for v in top_imp.index]
rf_cols = [C['c1'] if v in selected_names else C['c4'] for v in top_imp.index]
fig, ax = plt.subplots(figsize=(10.5, max(6, top_n*0.58+1.5)))
bars = ax.barh(range(top_n), top_imp.values[::-1],
               color=rf_cols[::-1], edgecolor=C['white'],
               linewidth=0.5, height=0.6)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_lbs[::-1])
set_tick_fonts(ax, fp_x=fp_tnrLB, fp_y=fp_sunLB)
ax.set_xlabel('重要性（Gini）', fontsize=13, fontproperties=fp_sunLB)
ax.set_title(f'特征重要性（Top {top_n}）',
             fontsize=14, fontweight='bold', pad=10)
for bar, val in zip(bars, top_imp.values[::-1]):
    ax.text(val+0.0010, bar.get_y()+bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=12, fontweight='bold',
            fontfamily='Times New Roman')
p1 = mpatches.Patch(color=C['c1'], label='LASSO 同步入选')
p2 = mpatches.Patch(color=C['c4'], label='仅随机森林入选')
ax.legend(handles=[p1,p2], fontsize=12,
          prop=FontProperties(family='SimSun', size=12))
plt.tight_layout()
savefig('Fig6_随机森林.png')
lasso_set = set(selected_names) & set(q21_cols)
rf_top10  = set(imp.head(10).index) & set(q21_cols)
ord_sig   = set(ord_df[(ord_df['变量'].isin(q21_cols)) &
                        (ord_df['P值'] < 0.05)]['变量'].tolist())
mentioned = sorted(lasso_set | rf_top10 | ord_sig)

rows = []
for var in mentioned:
    hit  = sum([var in lasso_set, var in ord_sig, var in rf_top10])
    cval = selected_q21_s.get(var, np.nan)
    rows.append({
        '变量': var, '含义': var_labels.get(var, var),
        'LASSO': 1 if var in lasso_set else 0,
        '有序Logistic(p<0.05)': 1 if var in ord_sig else 0,
        'RF Top10': 1 if var in rf_top10 else 0,
        '方法一致数': hit,
        '方向': '正' if (not np.isnan(cval) and cval > 0) else '负'
    })
cmp_df = pd.DataFrame(rows).sort_values('方法一致数', ascending=False)
print(cmp_df.to_string(index=False))
m_lbs  = cmp_df['含义'].tolist()
matrix = cmp_df[['LASSO','有序Logistic(p<0.05)','RF Top10']].values.astype(float)
fig, ax = plt.subplots(figsize=(6.2, max(4.5, len(m_lbs)*0.50+1.8)))
cmap_b2 = sns.light_palette(C['c1'], as_cmap=True)
sns.heatmap(matrix, annot=True, fmt='.0f', cmap=cmap_b2,
            xticklabels=['LASSO\n入选','有序Logistic\n显著','RF\nTop10'],
            yticklabels=m_lbs, linewidths=0.6, linecolor='white',
            cbar=False, ax=ax, vmin=0, vmax=1,
            annot_kws={'size':13, 'weight':'bold',
                       'fontfamily':'Times New Roman'})
ax.set_title('交叉比对', fontsize=13, fontweight='bold', pad=10)
set_tick_fonts(ax, fp_x=fp_sunLB, fp_y=fp_sunLB)
plt.tight_layout()
savefig('Fig7_热力图.png')
sig_q21 = ord_df[(ord_df['变量'].isin(selected_names)) &
                  (ord_df['P值'] < 0.05)]['变量'].tolist()
if sig_q21:
    print(f"\n绘制 {len(sig_q21)} 个显著变量边际效应...")
    ncols = min(3, len(sig_q21))
    nrows = (len(sig_q21)+ncols-1)//ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols*4.2, nrows*3.6))
    if len(sig_q21) == 1: axes = np.array([[axes]])
    elif nrows == 1:      axes = axes.reshape(1,-1)
    base_mean = X_fin_scaled.mean().to_numpy()
    x_std_rng = np.linspace(-2.5, 2.5, 80)
    for idx, var in enumerate(sig_q21):
        r_i, c_i = idx//ncols, idx%ncols
        ax = axes[r_i][c_i]
        v_idx = final_names.index(var)
        X_sw  = np.tile(base_mean, (80,1))
        X_sw[:,v_idx] = x_std_rng
        p_sw  = np.asarray(ord_res.predict(pd.DataFrame(X_sw, columns=final_names)))
        v_mean = scaler_fin.mean_[v_idx]
        v_std  = scaler_fin.scale_[v_idx]
        x_orig = np.clip(x_std_rng*v_std+v_mean, 1, 5)
        ax.fill_between(x_orig, p_sw[:,0], alpha=0.25, color=C['c4'])
        ax.fill_between(x_orig, p_sw[:,1], alpha=0.25, color=C['c2'])
        ax.fill_between(x_orig, p_sw[:,2], alpha=0.30, color=C['c1'])
        ax.plot(x_orig, p_sw[:,0], color=C['c4'], lw=1.8, ls='--')
        ax.plot(x_orig, p_sw[:,1], color=C['c2'], lw=1.8, ls='-.')
        ax.plot(x_orig, p_sw[:,2], color=C['c1'], lw=2.2)
        ax.set_title(var_labels.get(var, var),
                     fontsize=11, fontweight='bold', pad=6,
                     fontproperties=fp_sunLB)
        ax.set_xlabel('评分（1–5）', fontsize=11, fontproperties=fp_sunL)
        ax.set_ylabel('预测概率', fontsize=11, fontproperties=fp_sunL)
        ax.set_ylim(0, 1); ax.set_xlim(1, 5)
        ax.tick_params(labelsize=10)
        set_tick_fonts(ax, fp_x=fp_tnr, fp_y=fp_tnr)
    for idx in range(len(sig_q21), nrows*ncols):
        axes[idx//ncols][idx%ncols].set_visible(False)
    h = [mpatches.Patch(color=C['c4'], label='P(低)'),
         mpatches.Patch(color=C['c2'], label='P(中)'),
         mpatches.Patch(color=C['c1'], label='P(高)')]
    fig.legend(handles=h, loc='lower center', ncol=3, fontsize=12,
               bbox_to_anchor=(0.5,-0.03),
               prop=FontProperties(family='SimSun', size=12))
    fig.suptitle('显著变量边际效应',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    savefig('Fig8_边际效应.png')
else:
    print("  无显")
fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=False)
for i in range(3):
    ax = axes[i]
    data_grp = [y_proba[Y==k, i] for k in range(3)]
    bp = ax.boxplot(data_grp, patch_artist=True,
                    medianprops=dict(color=C['dark'], lw=2),
                    boxprops=dict(linewidth=1.0),
                    whiskerprops=dict(lw=1.0),
                    capprops=dict(lw=1.0),
                    flierprops=dict(marker='o', markersize=3.5,
                                   markerfacecolor=C['lgray'],
                                   markeredgecolor='none'))
    for patch, col in zip(bp['boxes'], PAL3):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(cat_names)
    set_tick_fonts(ax, fp_x=fp_sunLB, fp_y=fp_tnrL)
    ax.set_ylabel(f'P({cat_names[i]})', fontsize=12,
                  fontproperties=fp_sunLB)
    ax.set_title(f'预测概率分布：{cat_names[i]}',
                 fontsize=12, fontweight='bold', pad=6)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=11)
fig.suptitle('按真实分组预测概率',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
savefig('Fig9_预测概率.png')
out_xlsx = f'{OUT_DIR}\\因素识别.xlsx'
with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
    ord_df.to_excel(writer, sheet_name='有序Logistic', index=False)
    pd.DataFrame({'变量': imp.index,
                  '含义': [all_labels.get(v,v) for v in imp.index],
                  '重要性': imp.values
                  }).to_excel(writer, sheet_name='随机森林特征重要性', index=False)
    cmp_df.to_excel(writer, sheet_name='交叉比对', index=False)
    pd.DataFrame({
        '指标': ['McFadden R²','Cox-Snell R²','Nagelkerke R²',
                 'Macro AUC','准确率','加权Kappa',
                 'LR卡方','LR df','LR p值','AIC','BIC','llf','llnull'],
        '值':   [mcfadden, cox_snell, nag, auc_mac, accuracy, kappa,
                 lr_stat, lr_df_val, lr_p,
                 ord_res.aic, ord_res.bic, llf, llnull]
    }).to_excel(writer, sheet_name='模型评估', index=False)
    pd.DataFrame({'阈值': thr.index.tolist(),
                  '估计值':   thr.values.tolist()
                  }).to_excel(writer, sheet_name='阈值', index=False)