# 注：为保护研究核心知识产权，已隐去SEM模型定义、模型拟合、参数估计等核心执行语句
# 仅保留分析框架,方法可复现性不受影响
import pandas as pd
import numpy as np
from semopy import Model
from semopy.stats import calc_stats
import warnings
warnings.filterwarnings('ignore')
print(" SEM")
file_path = r'C:\Users\18176\Desktop\程序\调研数据.xlsx'
df_raw = pd.read_excel(file_path)
print(f" data：{df_raw.shape[0]} 行 × {df_raw.shape[1]} 列")
df_raw['Q22.4'] = 6 - df_raw['Q22.4']
print(" well")
lv_items = {
    'CQ':  ['Q21.1', 'Q21.2', 'Q21.3'],
    'TQ':  ['Q21.6', 'Q21.7'],
    'OS':  ['Q21.4', 'Q21.5'],
    'PV':  ['Q21.8', 'Q21.9'],
    'SI':  ['Q21.11', 'Q21.13', 'Q21.14'],
    'CPI': ['Q22.1', 'Q22.2', 'Q22.3', 'Q22.4', 'Q22.5'],
}
indicators = [item for items in lv_items.values() for item in items]
latent_vars = set(lv_items.keys())
obs_vars    = set(indicators)
data = df_raw[indicators].dropna()
n = len(data)
print(f" 有效样本：{n} \观测变量：{len(indicators)} 个")
data_z    = (data - data.mean()) / data.std()
composite = pd.DataFrame({lv: data[items].mean(axis=1) for lv, items in lv_items.items()})
composite_z = (composite - composite.mean()) / composite.std()
desc = data.describe().T[['mean','std','min','max']]
desc.columns = ['均值','标准差','最小值','最大值']
print(desc.round(3).to_string())
print("\nSEM 设定\n")
print(model_spec)
print("MLW ")
print("\指标")
try:
    st_dict = {col.lower(): float(st[col].values[0]) for col in st.columns
               if st[col].values[0] is not None}
except Exception:
    st_dict = {}

def _get(d, *keys):
    for k in keys:
        for dk in d:
            if k in dk:
                v = d[dk]
                if not (isinstance(v, float) and np.isnan(v)):
                    return float(v)
    return np.nan
chi2_model = _get(st_dict, 'chi2','chisq','cmin','statistic')
df_model   = _get(st_dict, 'dof','df','degree')
rmsea_val  = _get(st_dict, 'rmsea')
p_val      = _get(st_dict, 'pvalue','p_value')
cmin_df    = chi2_model / df_model if not np.isnan(chi2_model) and df_model > 0 else np.nan
R = data_z.corr().values
p_vars = R.shape[0]
det_R  = max(np.linalg.det(R), 1e-300)
chi2_null = -(n - 1 - (2*p_vars + 5)/6) * np.log(det_R)
df_null   = p_vars * (p_vars - 1) / 2

if not np.isnan(chi2_model) and chi2_null > 0 and df_model > 0:
    IFI = (chi2_null - chi2_model) / (chi2_null - df_null) if (chi2_null - df_null) != 0 else np.nan
    TLI = ((chi2_null/df_null) - (chi2_model/df_model)) / ((chi2_null/df_null) - 1)
    cfi_n = max((chi2_null - df_null) - (chi2_model - df_model), 0)
    CFI = cfi_n / max(chi2_null - df_null, 1e-12)
else:
    IFI = TLI = CFI = np.nan
try:
    Sigma = model.calc_sigma()[0]
    _obs_order_gfi = model.vars['observed']
    S = data_z[_obs_order_gfi].cov().values
    Sigma_inv = np.linalg.pinv(Sigma)
    A   = Sigma_inv @ S
    A_I = A - np.eye(A.shape[0])
    GFI  = float(1 - np.trace(A_I @ A_I) / np.trace(A @ A))
    AGFI = 1 - (p_vars*(p_vars+1)/(2*max(df_model,1))) * (1 - GFI)
except Exception:
    GFI = AGFI = np.nan

if np.isnan(rmsea_val):
    rmsea_val = np.sqrt(max((chi2_model-df_model)/(df_model*(n-1)),0)) \
                if not np.isnan(chi2_model) and df_model>0 else np.nan
print("-" * 70)
print(f"  {'指标':<14}{'数值':>9}  {'参考标准':<36}{'评价'}")
print(f"  {'-'*66}")
criteria_list = [
    ("CMIN/DF", cmin_df,   2,    3,    True,  "≤2 良好，≤3 可接受"),
    ("GFI",     GFI,       0.95, 0.90, False, "≥0.95 良好，≥0.90 可接受"),
    ("AGFI",    AGFI,      0.90, 0.85, False, "≥0.90 良好，≥0.85 可接受"),
    ("RMSEA",   rmsea_val, 0.05, 0.08, True,  "≤0.05 良好，≤0.08 可接受"),
    ("IFI",     IFI,       0.95, 0.90, False, "≥0.95 良好，≥0.90 可接受"),
    ("TLI",     TLI,       0.95, 0.90, False, "≥0.95 良好，≥0.90 可接受"),
    ("CFI",     CFI,       0.95, 0.90, False, "≥0.95 良好，≥0.90 可接受"),
]
for (name, val, lo_good, lo_ok, upper, crit) in criteria_list:
    if np.isnan(val):
        s, mark = "N/A"
    else:
        s = f"{val:.4f}"
        mark = ("良好" if (val<=lo_good if upper else val>=lo_good)
                else ("接受" if (val<=lo_ok if upper else val>=lo_ok)
                      else "较差"))
    print(f"  {name:<14}{s:>9}  {crit:<36}{mark}")
print(f"\n  χ²={chi2_model:.3f}  df={df_model:.0f}  p={'N/A' if (p_val is None or np.isnan(p_val)) else f'{p_val:.4f}'}")
lv_cname = {'CQ':'课程质量','TQ':'师资质量','OS':'运营服务',
            'PV':'感知价值','SI':'社会认同','CPI':'持续参与意愿'}
for col in ['Estimate','z-value','p-value']:
    if col in params.columns:
        params[col] = pd.to_numeric(params[col], errors='coerce')
if 'Std. Err' in params.columns:
    params['Std. Err'] = pd.to_numeric(params['Std. Err'], errors='coerce')
def is_loading(row):
    return (str(row.get('lval','')) in obs_vars and
            str(row.get('rval','')) in latent_vars and
            str(row.get('op','')) == '~')

def is_structural(row):
    return (str(row.get('lval','')) in latent_vars and
            str(row.get('rval','')) in latent_vars and
            str(row.get('op','')) == '~')

loadings   = params[params.apply(is_loading,    axis=1)].copy()
structural = params[params.apply(is_structural, axis=1)].copy()

def sig_star(p):
    if pd.isna(p): return 'fix'
    if p < 0.001:  return '***'
    if p < 0.01:   return '**'
    if p < 0.05:   return '*'
    return 'n.s.'

def fmt(v, spec='.3f'):
    return f"{v:{spec}}" if not (v is None or (isinstance(v,float) and np.isnan(v))) else '  —  '
try:
    _Sigma = model.calc_sigma()[0]
    _obs_order = list(model.vars['observed'])        # 用 semopy 顺序，与 Sigma 对齐
    _sigma_diag = {v: _Sigma[i,i] for i,v in enumerate(_obs_order)}
except Exception:
    _sigma_diag = {}

lv_ref_item = {lv: items[0] for lv, items in lv_items.items()}

lv_var_model = {}
for _, row in params.iterrows():
    lv = str(row.get('lval',''))
    op = str(row.get('op',''))
    rv = str(row.get('rval',''))
    if op == '~~' and lv == rv and lv in latent_vars:
        v = row['Estimate']
        if not pd.isna(v):
            lv_var_model[lv] = float(v)

def get_lv_var(lv):
    model_v = lv_var_model.get(lv, 0.0)
    if model_v > 0.01:
        return model_v
    ref_item = lv_ref_item.get(lv)
    if ref_item and ref_item in _sigma_diag:
        theta = np.nan
        for _, row in params.iterrows():
            if (str(row.get('lval',''))==ref_item and
                str(row.get('rval',''))==ref_item and
                str(row.get('op',''))=='~~'):
                theta = float(row['Estimate']) if not pd.isna(row['Estimate']) else np.nan
                break
        sigma_ref = _sigma_diag[ref_item]
        if not np.isnan(theta):
            lv_v = sigma_ref - theta
            return max(lv_v, 0.01)
        return sigma_ref
    return float(composite_z[lv].var())

lv_order = ['CQ','TQ','OS','PV','SI','CPI']
loadings['_ord'] = loadings['rval'].map({v:i for i,v in enumerate(lv_order)})
loadings = loadings.sort_values(['_ord','lval'])

print(f"  {'潜变量':<10}{'观测变量':<10}{'β(非标)':>10}{'Std.Err':>9}{'z值':>10}{'p值':>10}  显著性")
print(f"  {'-'*65}")
cur = None
for _, row in loadings.iterrows():
    lv=row['rval']; rv=row['lval']
    b=row['Estimate']; se=row.get('Std. Err',np.nan)
    z=row.get('z-value',np.nan); p=row.get('p-value',np.nan)
    if lv != cur:
        cur = lv
        print(f"\n  [{lv_cname.get(lv,lv)}]")
    print(f"  {'':<10}{rv:<10}{fmt(b):>10}{fmt(se):>9}{fmt(z):>10}{fmt(p,'.4f'):>10}  {sig_star(p)}")

print(f"  {'潜变量':<10}{'观测变量':<10}{'λ_std':>10}  {'来源':^20}  评价")
print(f"  {'-'*62}")
cur = None
std_load_data = []
for _, row in loadings.iterrows():
    lv=row['rval']; rv=row['lval']
    b=row['Estimate']
    lv_v   = get_lv_var(lv)
    sd_ind = data_z[rv].std()
    std_load = b * np.sqrt(lv_v) / sd_ind if (lv_v > 0 and sd_ind > 0) else np.nan
    src = ("残差方差" if lv_var_model.get(lv,0)>0.01
           else "总方差")

    if lv != cur:
        cur = lv
        print(f"\n  [{lv_cname.get(lv,lv)}]  潜变量方差={lv_v:.4f}（{src}）")
    quality = ("良好" if not np.isnan(std_load) and abs(std_load)>0.7
               else ("可接受" if not np.isnan(std_load) and abs(std_load)>0.5
                     else ("偏低" if not np.isnan(std_load) else "—")))
    print(f"  {'':<10}{rv:<10}{fmt(std_load):>10}  {'':<20}  {quality}")
    std_load_data.append({'潜变量':lv_cname.get(lv,lv),'观测变量':rv,
                          '标准化载荷':std_load,'来源':src,'评价':quality})
print(f"  {'路径':<40}{'β':>8}{'Std.Err':>9}{'z值':>10}{'p值':>10}  显著性")
print(f"  {'-'*70}")
for _, row in structural.iterrows():
    lv=row['lval']; rv=row['rval']
    b=row['Estimate']; se=row.get('Std. Err',np.nan)
    z=row.get('z-value',np.nan); p=row.get('p-value',np.nan)
    path = f"{lv_cname.get(rv,rv)} → {lv_cname.get(lv,lv)}"
    print(f"  {path:<40}{fmt(b):>8}{fmt(se):>9}{fmt(z):>10}{fmt(p,'.4f'):>10}  {sig_star(p)}")

def get_coef(df_p, from_lv, to_lv):
    mask = df_p.apply(lambda r: str(r.get('rval',''))==from_lv and
                                str(r.get('lval',''))==to_lv and
                                str(r.get('op',''))=='~', axis=1)
    sub = df_p[mask]
    if len(sub) == 0: return np.nan, np.nan
    row = sub.iloc[0]
    b   = float(row['Estimate'])
    z   = row.get('z-value', np.nan)
    z   = float(z) if not pd.isna(z) else np.nan
    se  = abs(b/z) if (not np.isnan(z) and z!=0) else np.nan
    return b, se

mediation_paths = [
    ('CQ','PV','CPI'), ('CQ','SI','CPI'), ('TQ','PV','CPI'),
    ('OS','PV','CPI'), ('OS','SI','CPI'),
]

B = 5000
np.random.seed(42)
Xmat_all = composite_z.values
col_idx  = {v:i for i,v in enumerate(composite_z.columns)}

mediation_results = []
for (X, M, Y) in mediation_paths:
    xi=col_idx[X]; mi=col_idx[M]; yi=col_idx[Y]
    bs = []

    if len(bs) > 100:
        indirect=float(np.mean(bs)); ci_lo=float(np.percentile(bs,2.5)); ci_hi=float(np.percentile(bs,97.5))
    else:
        indirect=ci_lo=ci_hi=np.nan

    sig = (" 显著" if not np.isnan(ci_lo) and (ci_lo>0 or ci_hi<0)
           else ("不显著" if not np.isnan(ci_lo) else "无法计算"))

    path_str = f"{lv_cname[X]} → {lv_cname[M]} → {lv_cname[Y]}"
    print(f"  {path_str:<44}{fmt(indirect):>10}{fmt(ci_lo):>10}{fmt(ci_hi):>10}  {sig}")
    mediation_results.append({'中介路径':path_str,'间接效应':indirect,
                               'CI_2.5%':ci_lo,'CI_97.5%':ci_hi,'显著性':sig})

print(f"  {'变量':<12}{'直接效应':>12}{'间接效应(a×b)':>16}{'总效应':>12}")
print(f"  {'-'*54}")
for xv in ['CQ','TQ','OS']:
    direct,_ = get_coef(params,xv,'CPI')
    direct   = direct if not np.isnan(direct) else 0.0
    ind_sum  = 0.0
    for (X,M,Y) in mediation_paths:
        if X==xv:
            a,_ = get_coef(params,X,M); b,_ = get_coef(params,M,'CPI')
            if not (np.isnan(a) or np.isnan(b)):
                ind_sum += a*b
    print(f"  {lv_cname[xv]:<12}{direct:>12.4f}{ind_sum:>16.4f}{direct+ind_sum:>12.4f}")

out_path = r'C:\Users\18176\Desktop\程序\SEM分析.xlsx'
print(f"\n【11】输出至：{out_path}")

fit_df = pd.DataFrame({
    '指标': ['CMIN/DF','GFI','AGFI','RMSEA','IFI','TLI','CFI','χ²','df','p值'],
    '数值': [cmin_df,GFI,AGFI,rmsea_val,IFI,TLI,CFI,chi2_model,df_model,p_val],
    '标准': ['≤2良好,≤3可接受','≥0.95良好','≥0.90良好','≤0.05良好',
                '≥0.95良好','≥0.95良好','≥0.95良好','—','—','—']
})

load_exp = (loadings[['rval','lval','Estimate','Std. Err','z-value','p-value']]
            .rename(columns={'rval':'潜变量','lval':'观测变量','Estimate':'β(非标)',
                             'Std. Err':'Std.Err','z-value':'z值','p-value':'p值'})
            if len(loadings)>0 else pd.DataFrame())

std_load_df = pd.DataFrame(std_load_data)

struct_exp = (structural[['lval','rval','Estimate','Std. Err','z-value','p-value']]
              .rename(columns={'lval':'结果变量','rval':'预测变量','Estimate':'β',
                               'Std. Err':'Std.Err','z-value':'z值','p-value':'p值'})
              if len(structural)>0 else pd.DataFrame())

med_df = pd.DataFrame(mediation_results)
with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
    fit_df.to_excel(writer,      sheet_name='适配指标',        index=False)
    load_exp.to_excel(writer,    sheet_name='因子载荷', index=False)
    std_load_df.to_excel(writer, sheet_name='因子载荷',   index=False)
    struct_exp.to_excel(writer,  sheet_name='系数',       index=False)
    med_df.to_excel(writer,      sheet_name='Bootstrap',  index=False)
    params.to_excel(writer,      sheet_name='参数',           index=False)