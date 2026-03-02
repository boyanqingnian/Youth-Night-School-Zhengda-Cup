# 注：为保护研究核心知识产权与创新方法，已隐去模型训练、SHAP 解释、阈值挖掘、策略生成等核心执行语句
# 仅保留分析框架。方法可复现性不受影响
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mticker
from adjustText import adjust_text

import xgboost as xgb
import shap

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.utils.class_weight import compute_sample_weight

import os

matplotlib.rcParams['axes.unicode_minus'] = False

def set_font():
    import platform
    zh = ('SimSun' if platform.system() == 'Windows'
          else ('Songti SC' if platform.system() == 'Darwin' else 'DejaVu Sans'))
    rcParams['font.family']     = ['Times New Roman', zh, 'DejaVu Sans']
    rcParams['font.size']       = 13
    rcParams['axes.titlesize']  = 15
    rcParams['axes.labelsize']  = 13
    rcParams['xtick.labelsize'] = 12
    rcParams['ytick.labelsize'] = 12
    rcParams['legend.fontsize'] = 11
    rcParams['axes.titleweight'] = 'bold'
    rcParams['axes.labelweight'] = 'bold'
    rcParams['figure.dpi']      = 100

set_font()
DPI = 1000

CLUSTER_COLORS = ['#1B4F72', '#117A65', '#6C3483']
PART_COLOR     = '#2E86C1'
NOPART_COLOR   = '#E67E22'

Q21_LABELS = {
    'Q21.1':'课程实用性',  'Q21.2':'趣味性/更新', 'Q21.3':'难度适配',
    'Q21.4':'场地设施',    'Q21.5':'课时安排',     'Q21.6':'师资专业',
    'Q21.7':'师资答疑',    'Q21.8':'结业证书',     'Q21.9':'积分激励',
    'Q21.10':'线上预约',   'Q21.11':'学员社群',    'Q21.12':'反馈渠道',
    'Q21.13':'社交氛围',   'Q21.14':'宣传推广',    'Q21.15':'响应速度',
    'Q21.16':'品牌口碑',   'Q21.17':'线上资源',
}

Q20_LABELS = {
    'Q20.1':'课程内容匹配', 'Q20.2':'时间灵活性',   'Q20.3':'地点可达性',
    'Q20.4':'收费合理性',   'Q20.5':'主办方公信力',  'Q20.6':'课程口碑',
    'Q20.7':'师资背景',     'Q20.8':'试听机会',      'Q20.9':'班级人数',
}

DEMO_LABELS = {
    'Group':'参与状态', 'Q2':'性别',    'Q3':'年龄',
    'Q4':'职业',        'Q5':'晚间时间','Q6':'月均收入',
    'Q7':'教育程度',    'Q8':'婚姻',    'Q9':'行政区域',
    'Q10':'场所偏好',
}

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

def parse_shap_values(raw_shap):
    if isinstance(raw_shap, np.ndarray):
        if raw_shap.ndim == 3:                        # (n, feat, class)
            return [raw_shap[:, :, k] for k in range(raw_shap.shape[2])]
        elif raw_shap.ndim == 2:
            return [raw_shap]
    elif isinstance(raw_shap, list):
        return raw_shap
    raise ValueError(f"无法解析type={type(raw_shap)}")

def get_shap_class(res_c, class_idx=2):
    sv_list = parse_shap_values(res_c['shap_values_raw'])
    return sv_list[class_idx] if class_idx < len(sv_list) else sv_list[-1]
def get_top_q21(res_c, feature_cols, n=4):
    sv_list  = parse_shap_values(res_c['shap_values_raw'])
    q21_cols = [c for c in feature_cols if c.startswith('Q21.')]
    mean_abs = np.mean([np.abs(sv) for sv in sv_list], axis=0).mean(axis=0)
    col_imp  = pd.Series(mean_abs, index=feature_cols)
    return col_imp[q21_cols].sort_values(ascending=False).index[:n].tolist()

def fig_save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  → 已保存: {name}")

def _auto_cluster(df, k=3):
    q21_cols  = [c for c in df.columns if c.startswith('Q21.')]
    demo_cols = [c for c in ['Q2','Q3','Q4','Q5','Q6','Q7','Q8'] if c in df.columns]
    X = df[q21_cols + demo_cols].fillna(
        df[q21_cols + demo_cols].median(numeric_only=True))
    X_scaled = StandardScaler().fit_transform(X)
    df['Cluster'] = KMeans(n_clusters=k, random_state=42,
                           n_init=20).fit_predict(X_scaled) + 1
    print(f"[聚类] KMeans k={k}")
    print(df['Cluster'].value_counts().sort_index().to_string())
    return df

def load_and_preprocess(filepath):
    df = pd.read_excel(filepath)
    print(f"原始: {df.shape}")
    df['Q22.4_rev'] = 6 - df['Q22.4']
    print(f"Y_score: Q1/3={q33:.1f}, Q2/3={q67:.1f}")
    print(f"分布:\n{df['Y_class'].value_counts().sort_index().to_string()}\n")
    q21_cols = [c for c in df.columns if c.startswith('Q21.')]
    for col in q21_cols:
        df[col] = df.groupby('Group')[col].transform(
            lambda x: x.fillna(x.median()))
    q20_cols = [c for c in df.columns if c.startswith('Q20.')]
    for col in q20_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in ['Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9','Q10']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    cands = ['Cluster','cluster','CLUSTER','聚类','群体','cluster_label']
    found = next((c for c in cands if c in df.columns), None)
    if found is None:
        print("未找到Cluster")
        df = _auto_cluster(df)
    elif found != 'Cluster':
        df = df.rename(columns={found: 'Cluster'})
    df['Cluster'] = df['Cluster'].astype(int)
    if df['Cluster'].min() == 0:
        df['Cluster'] += 1
    print(f"行列: {df.shape}")
    print(f"Cluster:\n{df['Cluster'].value_counts().sort_index().to_string()}\n")
    return df, q33, q67

def build_feature_matrix(df):
    q21_cols  = [c for c in df.columns if c.startswith('Q21.')]
    demo_cols = [c for c in ['Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9','Q10']
                 if c in df.columns]
    feature_cols = q21_cols + ['Group'] + demo_cols
    all_labels = {}
    all_labels.update(Q21_LABELS)
    all_labels.update(DEMO_LABELS)
    return feature_cols, all_labels

def train_xgb_per_cluster(df, feature_cols):
    results  = {}
    clusters = sorted(df['Cluster'].unique())

    for c in clusters:
        sub = df[df['Cluster'] == c].copy().reset_index(drop=True)
        X   = sub[feature_cols].values.astype(float)
        y   = sub['Y_class'].values
        sw  = compute_sample_weight('balanced', y)
        if isinstance(shap_raw, np.ndarray):
            print(f"  [SHAP] ndarray shape={shap_raw.shape}")
        else:
            print(f"  [SHAP] list len={len(shap_raw)}, "
                  f"each={np.array(shap_raw[0]).shape}")

        results[c] = dict(model=model, explainer=explainer,
                          X=X, y=y, sub=sub,
                          shap_values_raw=shap_raw,
                          cv_f1=cv_scores, n=len(sub),
                          feature_cols=feature_cols)
        print(f"[群体{c}] n={len(sub)}, "
              f"CV F1={cv_scores.mean():.3f}±{cv_scores.std():.3f}")

    return results, clusters

def plot_feature_importance_comparison(results, clusters, feature_cols, all_labels):
    q21_cols   = [c for c in feature_cols if c.startswith('Q21.')]
    imp_matrix = np.zeros((len(q21_cols), len(clusters)))

    for ci, c in enumerate(clusters):
        sv_list  = parse_shap_values(results[c]['shap_values_raw'])
        mean_abs = np.mean([np.abs(sv) for sv in sv_list], axis=0).mean(axis=0)
        for qi, col in enumerate(q21_cols):
            imp_matrix[qi, ci] = mean_abs[feature_cols.index(col)]
        s = imp_matrix[:, ci].sum()
        if s > 0:
            imp_matrix[:, ci] /= s

    cmap = LinearSegmentedColormap.from_list(
        'cold', ['#EBF5FB','#2E86C1','#1B4F72'], N=256)
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(imp_matrix, aspect='auto', cmap=cmap)

    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels([f'群体{c}' for c in clusters], fontsize=11)
    ax.set_yticks(range(len(q21_cols)))
    ax.set_yticklabels([all_labels.get(col, col) for col in q21_cols], fontsize=9)

    for qi in range(len(q21_cols)):
        for ci in range(len(clusters)):
            v = imp_matrix[qi, ci]
            ax.text(ci, qi, f'{v:.3f}', ha='center', va='center',
                    fontsize=11, fontweight='bold', color='white' if v > 0.08 else '#1B4F72')

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label('归一化平均|SHAP|', fontsize=9)
    ax.set_title('图1  SHAP重要性热力图\n'
                 '（值越大越强）',
                 fontsize=12, pad=12)
    ax.set_xlabel('青年群体分类', fontsize=11)
    ax.set_ylabel('影响因素（Q21系列）', fontsize=11)
    for y in np.arange(0.5, len(q21_cols), 1):
        ax.axhline(y, color='white', linewidth=0.4)
    fig.tight_layout()
    fig_save(fig, '图1_特征重要性热力图.png')
def plot_shap_beeswarm_per_cluster(results, clusters, feature_cols, all_labels):
    q21_cols = [c for c in feature_cols if c.startswith('Q21.')]
    idx_q21  = [feature_cols.index(col) for col in q21_cols]

    for c in clusters:
        sv_high    = get_shap_class(results[c], class_idx=2)
        X_mat      = results[c]['X']
        sv_q21     = sv_high[:, idx_q21]
        X_q21      = X_mat[:, idx_q21]
        feat_names = [all_labels.get(col, col) for col in q21_cols]

        exp = shap.Explanation(values=sv_q21, data=X_q21,
                               feature_names=feat_names)
        fig, ax = plt.subplots(figsize=(9, 6))
        shap.plots.beeswarm(exp, max_display=17, color_bar=True,
                            show=False, plot_size=None)
        ax.set_title(f'图2-群体{c}  SHAP蜂群图\n'
                     f'越高',
                     fontsize=11, pad=10)
        ax.axvline(0, color='#888', linewidth=0.8, linestyle='--')
        fig.tight_layout()
        fig_save(fig, f'图2_群体{c}_SHAP蜂群图.png')

def plot_dependence_threshold(results, clusters, feature_cols, all_labels):
    cluster_top4 = {}

    for c in clusters:
        top4    = get_top_q21(results[c], feature_cols, n=4)
        cluster_top4[c] = top4

        sv_high = get_shap_class(results[c], class_idx=2)
        X_mat   = results[c]['X']
        cc      = CLUSTER_COLORS[list(clusters).index(c)]

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes = axes.flatten()

        for ai, col in enumerate(top4):
            ax    = axes[ai]
            fi    = feature_cols.index(col)
            fvals = X_mat[:, fi]
            svals = sv_high[:, fi]

            sc = ax.scatter(
                fvals + np.random.normal(0, 0.05, len(fvals)),
                svals, c=fvals, cmap='Blues',
                s=15, alpha=0.55, edgecolors='none')

            thr, delta, centers, means = bin_shap_threshold(svals, fvals)
            if centers:
                ax.plot(centers, means, 'o-', color=cc,
                        linewidth=2, markersize=6, zorder=5, label='分箱均值')

            ax.axvline(thr, color='#C0392B', linewidth=1.8,
                       linestyle='--', zorder=6)

            ymin, ymax = ax.get_ylim()
            label_x = thr - 0.55
            label_y = ymax * 0.8
            if label_x < ax.get_xlim()[0] + 0.2:
                label_x = thr + 0.08
            ax.text(label_x, label_y,
                            f'阈值={thr:.1f}\n▲SHAP={delta:.3f}',
                            fontsize=11, fontweight='bold', color='#C0392B',
                    ha='left' if label_x > thr else 'right',
                    va='top',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='#FDEDEC', alpha=0.88,
                              edgecolor='#C0392B', linewidth=0.8),
                    zorder=10)

            ax.axhline(0, color='#AAAAAA', linewidth=0.7, linestyle=':')
            ax.set_xlabel(f'{all_labels.get(col,col)} (评分1–5)', fontsize=10)
            ax.set_ylabel('SHAP值', fontsize=9)
            ax.set_title(all_labels.get(col, col), fontsize=11, pad=5)
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.legend(fontsize=8, loc='lower right')
            plt.colorbar(sc, ax=ax, fraction=0.04,
                         pad=0.02).set_label('特征值', fontsize=8)

        fig.suptitle(
            f'图3-群体{c}  Top4因素SHAP依赖图\n'
            f'显著提升',
            fontsize=12, y=1.01)
        fig.tight_layout()
        fig_save(fig, f'图3_群体{c}_依赖图阈值挖掘.png')

    return cluster_top4
def plot_threshold_radar(cluster_top4, results, clusters, feature_cols, all_labels):
    all_vars = []
    for c in clusters:
        for v in cluster_top4[c]:
            if v not in all_vars:
                all_vars.append(v)

    thresholds = {}
    for c in clusters:
        sv_high = get_shap_class(results[c], class_idx=2)
        X_mat   = results[c]['X']
        thresholds[c] = {}
        for col in all_vars:
            fi = feature_cols.index(col)
            thr, *_ = bin_shap_threshold(sv_high[:, fi], X_mat[:, fi])
            thresholds[c][col] = thr

    N      = len(all_vars)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i, c in enumerate(clusters):
        vals = [thresholds[c].get(v, 3.0) for v in all_vars]
        vals += vals[:1]
        ax.plot(angles, vals, 'o-', linewidth=2,
                color=CLUSTER_COLORS[i], label=f'群体{c}', markersize=6)
        ax.fill(angles, vals, alpha=0.12, color=CLUSTER_COLORS[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([all_labels.get(v, v) for v in all_vars], fontsize=10)
    ax.set_yticks([1,2,3,4,5])
    ax.set_yticklabels(['1','2','3','4','5'], fontsize=8)
    ax.set_ylim(0, 5.5)
    ax.set_title('图4  三群体关键因素意愿激活阈值雷达图\n'
                 '激活',
                 fontsize=12, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.28, 1.12), fontsize=10)
    ax.grid(color='#AAAAAA', linestyle='--', linewidth=0.5)
    fig.tight_layout()
    fig_save(fig, '图4_三群体阈值雷达图.png')
def _safe_annotate(ax, x_arr, y_arr, labels, color='#1B4F72'):
    x_arr = np.asarray(x_arr, float)
    y_arr = np.asarray(y_arr, float)
    xmid = np.median(x_arr)
    ymid = np.median(y_arr)
    xr = x_arr.ptp() or 1.0
    yr = y_arr.ptp() or 1.0
    texts = []
    for x, y, lbl in zip(x_arr, y_arr, labels):
        ox = xr * 0.12 * (1 if x <= xmid else -1)
        oy = yr * 0.12 * (1 if y <= ymid else -1)
        t = ax.text(
            x + ox, y + oy, lbl,
            fontsize=10, color=color,
            ha=('left' if ox > 0 else 'right'),
            va=('bottom' if oy > 0 else 'top'),
            bbox=dict(boxstyle='round,pad=0.15',
                      fc='white', alpha=0.82, ec='none'),
            zorder=10
        )
        texts.append(t)
    from adjustText import adjust_text
    adjust_text(
        texts, ax=ax,
        x=x_arr, y=y_arr,
        expand_text=(1.3, 1.5),
        expand_points=(1.4, 1.6),
        force_text=(0.5, 0.8),
        force_points=(0.3, 0.5),
        arrowprops=dict(arrowstyle='-', color='#CCCCCC', lw=0.6),
        lim=500,
        only_move={'points': 'xy', 'texts': 'xy'}
    )
def plot_strategy_bubble(results, clusters, feature_cols, all_labels, df):

    q21_cols = [c for c in feature_cols if c.startswith('Q21.')]
    q20_cols = sorted([c for c in df.columns if c.startswith('Q20.')])
    idx_q21  = [feature_cols.index(col) for col in q21_cols]

    for c in clusters:
        sv_high = get_shap_class(results[c], class_idx=2)
        X_mat   = results[c]['X']
        sub     = results[c]['sub']
        cc      = CLUSTER_COLORS[list(clusters).index(c)]

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        ax = axes[0]
        part_mask = (sub['Group'].values == 1)

        if part_mask.sum() >= 5:
            shap_m  = np.abs(sv_high[part_mask][:, idx_q21]).mean(axis=0)
            score_m = X_mat[part_mask][:, idx_q21].mean(axis=0)
            pot     = (5 - score_m) * shap_m
            pot_n   = pot / (pot.max() + 1e-9)
            bubble  = 80 + pot_n * 720
            vlabels = [all_labels.get(col, col) for col in q21_cols]

            sc = ax.scatter(score_m, shap_m,
                            s=bubble, c=pot, cmap='Blues',
                            alpha=0.80, edgecolors='#1B4F72',
                            linewidth=0.8, zorder=3)

            _safe_annotate(ax, score_m, shap_m, vlabels, color='#1B4F72')

            mx, my = score_m.mean(), shap_m.mean()
            ax.axvline(mx, color='#888', lw=1.0, ls='--', alpha=0.5)
            ax.axhline(my, color='#888', lw=1.0, ls='--', alpha=0.5)

            xlim = ax.get_xlim(); ylim = ax.get_ylim()
            pad_x = (xlim[1] - xlim[0]) * 0.05
            pad_y = (ylim[1] - ylim[0]) * 0.05
            ax.text(xlim[0]+pad_x, ylim[1]-pad_y,
                    '优先攻坚\n高影响·低现状',
                    fontsize=8, color='#C0392B', va='top',
                    bbox=dict(boxstyle='round', fc='#FDEDEC', alpha=0.7))
            ax.text(mx+(xlim[1]-mx)*0.3, ylim[1]-pad_y,
                    '巩固优势\n高影响·高现状',
                    fontsize=8, color='#117A65', va='top',
                    bbox=dict(boxstyle='round', fc='#E9F7EF', alpha=0.7))

            plt.colorbar(sc, ax=ax, fraction=0.04,
                         pad=0.02).set_label('改善潜力', fontsize=8)
            ax.set_xlabel('当前评分均值（1–5）', fontsize=10)
            ax.set_ylabel('平均|SHAP', fontsize=10)
            ax.set_title(f'参与者  n={part_mask.sum()}\n'
                         f'SHAP重要性',
                         fontsize=11, color='#1B4F72')
        else:
            ax.text(0.5, 0.5, f'样本不足 n={part_mask.sum()}',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('参与者', fontsize=11)

        ax = axes[1]
        nopart_mask = (sub['Group'].values == 2)

        if nopart_mask.sum() >= 5 and len(q20_cols) > 0:
            sub_nopart  = sub[nopart_mask].reset_index(drop=True)

            q20_avail   = [col for col in q20_cols if col in sub_nopart.columns]
            score_q20   = np.array([sub_nopart[col].mean() for col in q20_avail])

            pot_q20     = score_q20 * (5 - score_q20)
            pot_q20_n   = pot_q20 / (pot_q20.max() + 1e-9)

            bubble_q20  = 80 + pot_q20_n * 720
            vlabels_q20 = [Q20_LABELS.get(col, col) for col in q20_avail]

            importance_q20 = score_q20 / 5.0

            sc2 = ax.scatter(score_q20, importance_q20,
                             s=bubble_q20, c=pot_q20, cmap='Oranges',
                             alpha=0.80,
                             edgecolors=NOPART_COLOR,
                             linewidth=0.8, zorder=3)

            _safe_annotate(ax, score_q20, importance_q20,
                           vlabels_q20, color='#784212')

            mx2, my2 = score_q20.mean(), importance_q20.mean()
            ax.axvline(mx2, color='#888', lw=1.0, ls='--', alpha=0.5)
            ax.axhline(my2, color='#888', lw=1.0, ls='--', alpha=0.5)

            xlim2 = ax.get_xlim(); ylim2 = ax.get_ylim()
            pad_x2 = (xlim2[1]-xlim2[0])*0.05
            pad_y2 = (ylim2[1]-ylim2[0])*0.05
            ax.text(xlim2[0]+pad_x2, ylim2[1]-pad_y2,
                    '重点突破\n高重视·低满足',
                    fontsize=8, color='#C0392B', va='top',
                    bbox=dict(boxstyle='round', fc='#FDEDEC', alpha=0.7))
            ax.text(mx2+(xlim2[1]-mx2)*0.3, ylim2[1]-pad_y2,
                    '维持优势\n高重视·高满足',
                    fontsize=8, color='#117A65', va='top',
                    bbox=dict(boxstyle='round', fc='#E9F7EF', alpha=0.7))

            plt.colorbar(sc2, ax=ax, fraction=0.04,
                         pad=0.02).set_label('供给缺口潜力', fontsize=8)
            ax.set_xlabel('Q重视程度均值）', fontsize=10)
            ax.set_ylabel('重要性（', fontsize=10)
            ax.set_title(f'未参与者  n={nopart_mask.sum()}\n'
                         f'大小',
                         fontsize=11, color='#784212')
        else:
            msg = (f'未参与者样本不足 n={nopart_mask.sum()}'
                   if nopart_mask.sum() < 5
                   else '数据中无Q20列')
            ax.text(0.5, 0.5, msg, ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title('【转化策略】未参与者', fontsize=11)

        fig.suptitle(
            f'图5-群体{c} 气泡图\n'
            f'左：参与者留存  '
            f'右：未参与者转化',
            fontsize=12, y=1.02, fontweight='bold')
        fig.tight_layout()
        fig_save(fig, f'图5_群体{c}_策略气泡图.png')

def plot_group_willingness_stacked(results, clusters):
    colors_w = ['#AED6F1','#2E86C1','#1B4F72']
    labels_w = ['低意愿','中意愿','高意愿']

    fig, axes = plt.subplots(1, len(clusters), figsize=(13, 5), sharey=True)
    if len(clusters) == 1:
        axes = [axes]

    for ax, c in zip(axes, clusters):
        sub = results[c]['sub']
        for gi, (gv, gn) in enumerate([(1,'参与者'),(2,'未参与者')]):
            m = sub['Group'] == gv
            if m.sum() == 0: continue
            cnts = (sub.loc[m,'Y_class']
                    .value_counts(normalize=True)
                    .reindex([0,1,2], fill_value=0))
            bot = 0
            for wv, wl, wc in zip([0,1,2], labels_w, colors_w):
                ax.bar(gi, cnts[wv], bottom=bot, color=wc,
                       edgecolor='white', linewidth=0.8, width=0.6)
                if cnts[wv] > 0.05:
                    ax.text(gi, bot + cnts[wv] / 2, f'{cnts[wv]:.1%}',
                            ha='center', va='center',
                            fontsize=12, color='white', fontweight='bold')
                bot += cnts[wv]
        ax.set_xticks([0,1])
        ax.set_xticklabels(['参与者','未参与者'], fontsize=10)
        ax.set_title(f'群体{c}  (n={len(sub)})', fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    axes[0].set_ylabel('意愿等级占比', fontsize=11)
    fig.legend(
        handles=[mpatches.Patch(color=c, label=l)
                 for c, l in zip(colors_w, labels_w)],
        loc='upper right', bbox_to_anchor=(1.02, 0.95), fontsize=9)
    fig.suptitle('图6  三意愿分布', fontsize=12)
    fig.tight_layout()
    fig_save(fig, '堆积图.png')

def plot_summary_dashboard(cluster_top4, results, clusters, feature_cols, all_labels):
    fig = plt.figure(figsize=(15, 12))
    outer = GridSpec(len(clusters), 1, figure=fig, hspace=0.5)

    for ci, c in enumerate(clusters):
        sv_high = get_shap_class(results[c], class_idx=2)
        X_mat   = results[c]['X']
        top3    = cluster_top4[c][:3]
        inner   = outer[ci].subgridspec(1, 3, wspace=0.38)
        cc      = CLUSTER_COLORS[ci]

        for fi, col in enumerate(top3):
            ax  = fig.add_subplot(inner[fi])
            idx = feature_cols.index(col)
            thr, *_ = bin_shap_threshold(sv_high[:, idx], X_mat[:, idx])
            cur = X_mat[:, idx].mean()
            gap = max(0, thr - cur)

            ax.barh(0, 5, height=0.35, color='#D5D8DC', alpha=0.3, zorder=0)
            ax.barh(0, cur, height=0.35, color=cc, alpha=0.85)
            ax.axvline(thr, color='#C0392B', linewidth=2.5,
                       linestyle='-', zorder=5)
            ax.text(thr, 0.26, f'阈值{thr:.1f}',
                    ha='center', va='bottom', fontsize=8,
                    color='#C0392B', fontweight='bold')
            ax.text(max(0.6, cur - 0.05), -0.26,
                    f'均值{cur:.2f}', ha='right', va='top',
                    fontsize=8, color=cc, fontweight='bold')
            if gap > 0.05:
                ax.annotate('', xy=(thr, 0), xytext=(cur, 0),
                            arrowprops=dict(arrowstyle='->',
                                            color='#C0392B', lw=1.5,
                                            connectionstyle='arc3,rad=0.35'))
                ax.text((cur+thr)/2, 0.46, f'需↑{gap:.2f}',
                        ha='center', fontsize=7.5, color='#C0392B')

            ax.set_xlim(0.5, 5.5)
            ax.set_ylim(-0.55, 0.75)
            ax.set_yticks([])
            ax.set_xticks([1,2,3,4,5])
            ax.set_xlabel('评分（1–5）', fontsize=9)
            ax.set_title(f'【群体{c}】{all_labels.get(col,col)}',
                         fontsize=10, pad=4, color=cc)
            for sp in ['top','right','left']:
                ax.spines[sp].set_visible(False)

    fig.suptitle('表盘\n'
                 '幅度',
                 fontsize=13, y=1.01, fontweight='bold')
    fig_save(fig, '仪表盘.png')

def export_strategy_table(cluster_top4, results, clusters,
                          feature_cols, all_labels, df):
    rows = []
    q20_cols = sorted([c for c in df.columns if c.startswith('Q20.')])

    for c in clusters:
        sv_high = get_shap_class(results[c], class_idx=2)
        X_mat   = results[c]['X']
        sub     = results[c]['sub']

        part_mask = (sub['Group'].values == 1)
        for col in cluster_top4[c]:
            fi = feature_cols.index(col)
            thr, delta, *_ = bin_shap_threshold(sv_high[:, fi], X_mat[:, fi])
            if part_mask.sum() == 0: continue
            cur = X_mat[part_mask, fi].mean()
            gap = max(0, thr - cur)
            rows.append({
                '群体': f'群体{c}', '策略类型': '留存策略',
                '数据来源': 'Q21 SHAP',
                '关键因素': all_labels.get(col, col), '变量编号': col,
                '当前评分': round(cur, 2),
                '激活阈值': round(thr, 1),
                '距阈值差距': round(gap, 2),
                'SHAP跃升幅度': round(delta, 3),
                '优先级': ('优先' if gap < 0.5
                           else ('次优' if gap < 1.0 else '长期')),
            })

        nopart_mask = (sub['Group'].values == 2)
        if nopart_mask.sum() > 0 and len(q20_cols) > 0:
            sub_np = sub[nopart_mask]
            for col in q20_cols:
                if col not in sub_np.columns: continue
                cur_q20 = sub_np[col].mean()
                gap_q20 = 5 - cur_q20   # 离满分距离
                rows.append({
                    '群体': f'群体{c}', '策略类型': '转化策略',
                    '数据来源': 'Q20 决策门槛',
                    '关键因素': Q20_LABELS.get(col, col), '变量编号': col,
                    '当前评分': round(cur_q20, 2),
                    '激活阈值': '-', '距阈值差距': round(gap_q20, 2),
                    'SHAP跃升幅度': '-',
                    '优先级': ('优先' if cur_q20 >= 4.0
                               else ('次优' if cur_q20 >= 3.0 else '参考')),
                })

    df_out = pd.DataFrame(rows)
    path   = os.path.join(OUTPUT_DIR, '汇总表.xlsx')
    with pd.ExcelWriter(path, engine='openpyxl') as w:
        df_out.to_excel(w, sheet_name='总表', index=False)
        for c in clusters:
            sub_t = df_out[df_out['群体'] == f'群体{c}']
            sub_t.to_excel(w, sheet_name=f'群体{c}', index=False)
        # 额外：Q20转化策略汇总
        q20_t = df_out[df_out['来源'] == '决策门槛']
        if not q20_t.empty:
            q20_t.to_excel(w, sheet_name='汇总', index=False)
    print(f"  → 已保存: 阈汇总表.xlsx")
    return df_out

if __name__ == '__main__':
    main()