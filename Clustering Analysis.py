# 注：为保护研究核心知识产权与创新方法，已隐去模型训练等核心执行语句。仅保留分析框架。方法可复现性不受影响
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')
matplotlib.rcParams['font.family'] = ['SimSun', 'STSong', 'serif']
matplotlib.rcParams['axes.unicode_minus'] = False
EN_FONT = fm.FontProperties(family='Times New Roman', size=10)
EN_FONT_SM = fm.FontProperties(family='Times New Roman', size=9)
CLUSTER_COLORS = ['#1B4F8A', '#2E86C1', '#5DADE2', '#A9CCE3', '#D6EAF8']
HEATMAP_CMAP   = 'Blues'
BAR_CMAP       = 'Blues_r'
LINE_COLOR     = '#1B4F8A'
DPI = 800
file_path = r'C:\Users\18176\Desktop\程序\数据.xlsx'
df = pd.read_excel(file_path)
print("=" * 60)
print(f"shuju：{df.shape[0]} 行 × {df.shape[1]} 列")
print(f"Group 分布：\n{df['Group'].value_counts().sort_index()}")
print("=" * 60)
df['Q22.4'] = 6 - df['Q22.4']
num_cols = (
    ['Q5', 'Q6', 'Q7'] +
    [f'Q21.{i}' for i in range(1, 18)] +
    ['Q22.1', 'Q22.2', 'Q22.3', 'Q22.4', 'Q22.5']
)
cat_cols = ['Q2', 'Q3', 'Q4', 'Q8', 'Q9', 'Q10']
num_cols = [c for c in num_cols if c in df.columns]
cat_cols = [c for c in cat_cols if c in df.columns]
all_cols  = num_cols + cat_cols
print(f"\nshuzhixing ({len(num_cols)}): {num_cols}")
print(f"fenleixing ({len(cat_cols)}): {cat_cols}")
missing = df[all_cols].isnull().sum()
if missing.sum() > 0:
    print(f"\n loss：\n{missing[missing > 0]}")
    for c in num_cols:
        df[c].fillna(df[c].median(), inplace=True)
    for c in cat_cols:
        df[c].fillna(df[c].mode()[0], inplace=True)
    print("loss ok")
else:
    print("no loss")
X = df[all_cols].copy()
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])
for c in cat_cols:
    X[c] = X[c].astype(str)
print(f"\njuzhen：{X_array.shape}，fenlei：{cat_indices}")
print("\njisuan K = 2~6 ...")
k_range = range(2, 7)
costs   = []
for k in k_range:
    kp = KPrototypes(n_clusters=k, init='Cao', n_init=5, random_state=42, verbose=0)
    kp.fit(X_array, categorical=cat_indices)
    costs.append(kp.cost_)
    print(f"  K={k}，Cost={kp.cost_:.2f}")
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(list(k_range), costs, 'o-', color=LINE_COLOR, linewidth=1.8, markersize=7,
        markerfacecolor='white', markeredgewidth=1.8)
ax.set_xlabel('K', fontproperties=EN_FONT)
ax.set_ylabel('Cost', fontproperties=EN_FONT)
ax.set_title('肘部法：well best K ', fontsize=11, fontfamily='SimSun')
ax.set_xticks(list(k_range))
ax.tick_params(labelsize=9)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontproperties(EN_FONT_SM)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.4, color='#AAAAAA')
plt.tight_layout()
plt.savefig(r'C:\Users\18176\Desktop\程序\zoubutu.png', dpi=DPI, bbox_inches='tight')
plt.show()
K_BEST = 3
print(f"\nzhengshijulei K={K_BEST} ...")
print("each people：")
for k, n in df['Cluster'].value_counts().sort_index().items():
    print(f"  qunti {k}：{n} 人（{n/len(df)*100:.1f}%）")
X_raw = df[all_cols].copy()
for c in cat_cols:
    X_raw[c] = X_raw[c].astype(float)
X_raw['Cluster'] = df['Cluster']

attitude_cols = [f'Q21.{i}' for i in range(1, 18)] + \
                ['Q22.1', 'Q22.2', 'Q22.3', 'Q22.4', 'Q22.5']
attitude_labels = [
    '课程实用性', '趣味更新', '难度适配', '场地设施', '课时频率',
    '师资专业', '课后答疑', '结业证书', '积分激励', '预约系统',
    '线上社群', '反馈渠道', '社交氛围', '宣传推广', '响应速度',
    '品牌口碑', '线上资源',
    '续报意愿', '推荐意愿', '长期坚持', '进阶课程*', '线下交流'
]
cluster_mean = X_raw.groupby('Cluster')[attitude_cols].mean()
fig, ax = plt.subplots(figsize=(13, 4))
sns.heatmap(
    cluster_mean,
    annot=True, fmt='.2f', cmap=HEATMAP_CMAP,
    vmin=1, vmax=5,
    xticklabels=attitude_labels,
    yticklabels=[f'qunti {i}' for i in cluster_mean.index],
    ax=ax, linewidths=0.4, linecolor='white',
    annot_kws={'size': 8, 'family': 'Times New Roman'}
)
ax.set_title(f'each x junzhi', fontsize=11, fontfamily='SimSun')
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8,
                   fontfamily='SimSun')
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9, fontfamily='SimSun')
plt.tight_layout()
plt.savefig(r'C:\Users\18176\Desktop\程序\热力图.png', dpi=DPI, bbox_inches='tight')
plt.show()
print("well")
demo_info = {
    'Q2':  {1: '男', 2: '女'},
    'Q3':  {1: '18-22岁', 2: '23-28岁', 3: '29-35岁'},
    'Q4':  {1: '在校生', 2: '企业员工', 3: '事业单位', 4: '创业', 5: '其他'},
    'Q5':  {1: '≤1h', 2: '1-2h', 3: '>2h'},
    'Q6':  {1: '≤2k', 2: '2-4k', 3: '4-6k', 4: '6-8k', 5: '>8k'},
    'Q7':  {1: '高中及以下', 2: '专科', 3: '本科', 4: '硕士+'},
    'Q8':  {1: '单身', 2: '已婚', 3: '其他'},
    'Q9':  {1: '鼓楼区', 2: '仓山区', 3: '闽侯县', 4: '永泰县'},
    'Q10': {1: '青少年宫', 2: '社区中心', 3: '商圈', 4: '高校', 5: '图书馆', 6: '线上'}
}
blue_shades = ['#1B4F8A', '#2E86C1', '#5DADE2', '#A9CCE3', '#D6EAF8', '#EBF5FB']
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
axes = axes.flatten()
for idx, (col, label_map) in enumerate(demo_info.items()):
    ax = axes[idx]
    data = df.groupby(['Cluster', col]).size().unstack(fill_value=0)
    data = data.rename(columns=label_map)
    data_pct = data.div(data.sum(axis=1), axis=0) * 100
    n_cats = data_pct.shape[1]
    colors_used = blue_shades[:n_cats]
    data_pct.plot(kind='bar', ax=ax, color=colors_used, width=0.65,
                  edgecolor='white', linewidth=0.5)
    col_num = col.replace('Q', '')
    ax.set_title(f'Q{col_num}', fontsize=10, fontfamily='Times New Roman', fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('占比 (%)', fontsize=8, fontfamily='SimSun')
    ax.set_xticklabels([f'G{i}' for i in data_pct.index], rotation=0, fontsize=9,
                       fontfamily='Times New Roman')
    ax.legend(fontsize=7, loc='upper right', framealpha=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.35, color='#AAAAAA')
    for label in ax.get_yticklabels():
        label.set_fontproperties(EN_FONT_SM)

plt.suptitle('人口统计特征', fontsize=13, fontfamily='SimSun', fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(r'C:\Users\18176\Desktop\程序\人口统计分布.png', dpi=DPI, bbox_inches='tight')
plt.show()
print("people well")
X_num_scaled = scaler.transform(df[num_cols])
pca          = PCA(n_components=2, random_state=42)
pca_coords   = pca.fit_transform(X_num_scaled)

fig, ax = plt.subplots(figsize=(6, 5))
for k in range(1, K_BEST + 1):
    mask = df['Cluster'] == k
    ax.scatter(
        pca_coords[mask, 0], pca_coords[mask, 1],
        c=CLUSTER_COLORS[k-1], label=f'G{k} (n={mask.sum()})',
        alpha=0.75, s=50, edgecolors='white', linewidths=0.4
    )
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
              fontproperties=EN_FONT)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)',
              fontproperties=EN_FONT)
ax.set_title(f' PCA 投影', fontsize=11, fontfamily='SimSun')
ax.legend(prop=EN_FONT_SM, framealpha=0.7)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.35, color='#AAAAAA')
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontproperties(EN_FONT_SM)
plt.tight_layout()
plt.savefig(r'C:\Users\18176\Desktop\程序\PCA.png', dpi=DPI, bbox_inches='tight')
plt.show()
print("PCA well")
group_dist = (df.groupby('Cluster')['Group']
              .value_counts(normalize=True).unstack().fillna(0) * 100).round(1)
group_dist.columns = ['Group1-参与过(%)', 'Group2-未参与(%)']
profile_num = X_raw.groupby('Cluster')[num_cols].mean().round(2).T
profile_num.columns = [f'群体{i}' for i in profile_num.columns]
print("\n" + "=" * 60)
print("【Group 】")
print(group_dist.to_string())
print("\n【avarage】")
print(cluster_mean.T.to_string())
print("=" * 60)
output_path = r'C:\Users\18176\Desktop\程序\聚类结果.xlsx'
with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='juleibiaoqian', index=False)
    cluster_mean.T.to_excel(writer, sheet_name='x average')
    group_dist.to_excel(writer, sheet_name='Group')
    profile_num.to_excel(writer, sheet_name='shuzhijunzhi')