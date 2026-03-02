# 注：为保护研究核心知识产权与创新方法，已隐去模型训练等核心执行语句
# 仅保留分析框架，方法可复现性不受影响
import os, warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpe
import matplotlib.gridspec as gridspec
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from shapely.geometry import Point, box
from scipy.stats import gaussian_kde
import pulp

warnings.filterwarnings("ignore")

rcParams['font.family']        = 'serif'
rcParams['font.serif']         = ['Times New Roman', 'SimSun']
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset']   = 'stix'

def _fix_tick_font(ax, size=10):
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily('Times New Roman')
        lbl.set_fontsize(size)

COLD_CMAP = LinearSegmentedColormap.from_list(
    'cold', ['#f0f7ff','#c6dbef','#6baed6','#2171b5','#08306b'], N=256)
GAP_CMAP  = LinearSegmentedColormap.from_list(
    'gap',  ['#fff5eb','#fdd49e','#fc8d59','#e34a33','#b30000'], N=256)
DPI = 800

MAP_COLORS = {
    'sea':         '#bdd5e5',
    'water':       '#9bbdd4',
    'water_edge':  '#6898b8',
    'land':        '#f2ede5',
    'dist_border': '#9a8a7a',
    'highway':     '#d4b07a',
    'arterial':    '#dcc898',
    'secondary':   '#e4d8b8',
    'grid_major':  '#ddd5c8',
    'grid_minor':  '#eae4da',
    'label_water': '#3a6888',
    'label_dist':  '#6a5848',
    'university':  '#dce6c8',
}

BASE     = r"C:\Users\18176\Desktop\最后一问"
KDE_DIR  = os.path.join(BASE, "输入")
MCLP_DIR = os.path.join(BASE, "候选址")
OUT_DIR  = os.path.join(BASE, "输出")
os.makedirs(OUT_DIR, exist_ok=True)
BBOX     = dict(min_lon=119.05, max_lon=119.55, min_lat=25.82, max_lat=26.22)
GRID_DEG = 0.009
RADIUS   = 0.018
K_LIST   = [3, 5, 8]

KDE_MAP  = {"公司企业":"公司企业","科教文化服务":"科教文化","商务住宅":"商务住宅"}
MCLP_MAP = {
    "大型商圈等共享空间":         "商圈共享",
    "高校内公共空间":             "高校场地",
    "交通设施服务":               "交通设施",
    "社区服务中心、党群服务中心": "社区党群",
    "图书馆、博物馆等文化场馆":   "文化场馆",
    "已有夜校点位":               "已有夜校",
}

def _river_polygon(center_line, half_width):
    pts = np.array(center_line, dtype=float)
    n   = len(pts)
    left, right = [], []
    for i in range(n):
        if   i == 0:   dv = pts[1]  - pts[0]
        elif i == n-1: dv = pts[-1] - pts[-2]
        else:          dv = pts[i+1]- pts[i-1]
        L  = np.hypot(*dv) + 1e-12
        nx, ny = -dv[1]/L, dv[0]/L
        left.append( (pts[i,0] + nx*half_width, pts[i,1] + ny*half_width))
        right.append((pts[i,0] - nx*half_width, pts[i,1] - ny*half_width))
    poly = left + list(reversed(right))
    xs, ys = zip(*poly)
    return list(xs), list(ys)

_MINJIANG_CL = [
    (119.03,26.097),(119.07,26.099),(119.10,26.101),(119.14,26.100),
    (119.175,26.097),(119.21,26.093),(119.245,26.088),(119.268,26.082),
    (119.290,26.072),(119.312,26.058),(119.338,26.045),(119.362,26.033),
    (119.392,26.019),(119.425,26.007),(119.460,25.994),(119.495,25.981),
    (119.530,25.970),(119.560,25.962),
]
_WULONG_CL = [
    (119.03,26.026),(119.07,26.023),(119.11,26.018),(119.15,26.012),
    (119.19,26.005),(119.225,25.997),(119.260,25.988),(119.295,25.979),
    (119.330,25.972),(119.365,25.966),(119.400,25.961),
]
_JINAN_CL = [
    (119.322,26.158),(119.320,26.145),(119.319,26.130),(119.318,26.115),
    (119.317,26.100),(119.318,26.085),(119.319,26.075),(119.321,26.068),
]
_DAZHANG_CL = [
    (119.09,25.905),(119.12,25.918),(119.15,25.930),
    (119.18,25.940),(119.21,25.948),(119.24,25.955),
]

RIVERS = [
    (_river_polygon(_MINJIANG_CL, 0.009), '闽  江', 119.295, 26.072, -5),
    (_river_polygon(_WULONG_CL,   0.006), '乌龙江', 119.262, 25.993, -3),
    (_river_polygon(_JINAN_CL,    0.0020), '',      0,       0,       0),
    (_river_polygon(_DAZHANG_CL,  0.0025), '',      0,       0,       0),
]

_SEA_XS = [119.50, 119.62, 119.62, 119.52, 119.50, 119.50]
_SEA_YS = [25.82,  25.82,  26.22,  26.22,  26.10,  25.82]

_UNIV_XS = [119.145,119.195,119.218,119.222,119.215,119.195,
             119.168,119.148,119.138,119.140,119.145]
_UNIV_YS = [26.072, 26.075, 26.065, 26.040, 26.018, 26.005,
             26.002, 26.010, 26.030, 26.055, 26.072]

DISTRICTS = [
    dict(name='鼓楼区',
         xs=[119.248,119.268,119.295,119.318,119.332,119.335,119.330,119.328,
             119.318,119.300,119.280,119.260,119.248,119.245,119.248,119.248],
         ys=[26.128,26.130,26.128,26.125,26.118,26.105,26.090,26.075,
             26.065,26.058,26.055,26.058,26.068,26.085,26.110,26.128],
         color='#e4ddd4', lx=119.292, ly=26.093),
    dict(name='台江区',
         xs=[119.280,119.300,119.328,119.355,119.368,119.370,119.362,119.340,
             119.315,119.290,119.275,119.272,119.280],
         ys=[26.058,26.058,26.075,26.070,26.058,26.042,26.028,26.020,
             26.018,26.020,26.028,26.042,26.058],
         color='#ddd8d0', lx=119.322, ly=26.040),
    dict(name='仓山区',
         xs=[119.230,119.275,119.315,119.360,119.395,119.410,119.415,119.408,
             119.390,119.360,119.320,119.280,119.245,119.218,119.205,119.205,
             119.215,119.225,119.230],
         ys=[26.050,26.055,26.048,26.042,26.038,26.022,26.005,25.985,
             25.965,25.945,25.930,25.925,25.928,25.940,25.960,25.985,
             26.010,26.032,26.050],
         color='#e8e4d8', lx=119.308, ly=25.978),
    dict(name='晋安区',
         xs=[119.332,119.355,119.385,119.415,119.448,119.478,119.498,119.505,
             119.498,119.482,119.458,119.430,119.405,119.380,119.368,119.355,
             119.335,119.335,119.332],
         ys=[26.118,26.125,26.132,26.138,26.142,26.135,26.118,26.095,
             26.075,26.058,26.048,26.042,26.040,26.042,26.058,26.070,
             26.082,26.105,26.118],
         color='#dce0d4', lx=119.415, ly=26.092),
    dict(name='马尾区',
         xs=[119.430,119.458,119.492,119.518,119.538,119.548,119.542,119.525,
             119.498,119.465,119.432,119.408,119.395,119.398,119.408,119.415,
             119.422,119.430],
         ys=[26.042,26.048,26.055,26.048,26.032,26.012,25.990,25.970,
             25.952,25.940,25.938,25.945,25.962,25.985,26.005,26.022,
             26.035,26.042],
         color='#d8dce2', lx=119.472, ly=25.990),
    dict(name='闽侯\n城关',
         xs=[119.100,119.135,119.165,119.195,119.220,119.245,119.248,119.245,
             119.230,119.215,119.205,119.195,119.178,119.155,119.125,119.100,
             119.082,119.078,119.082,119.090,119.095,119.100],
         ys=[26.115,26.120,26.118,26.112,26.105,26.095,26.068,26.050,
             26.032,26.010,25.985,25.962,25.945,25.935,25.930,25.935,
             25.955,25.978,26.010,26.045,26.080,26.115],
         color='#e0e4d8', lx=119.168, ly=26.032),
]

ROADS = {
    'highway': [
        [(119.10,26.18),(119.18,26.185),(119.28,26.182),(119.38,26.172),
         (119.48,26.150),(119.52,26.10),(119.52,25.98),(119.50,25.90)],
        [(119.05,26.10),(119.12,26.09),(119.18,26.08),
         (119.24,26.07),(119.30,26.06)],
        [(119.345,26.22),(119.342,26.15),(119.335,26.08),
         (119.328,26.02),(119.328,25.82)],
    ],
    'arterial': [
        [(119.265,26.118),(119.290,26.122),(119.318,26.118),(119.332,26.102),
         (119.335,26.082),(119.325,26.062),(119.305,26.052),(119.280,26.048),
         (119.260,26.052),(119.248,26.068),(119.245,26.090),(119.252,26.108),
         (119.265,26.118)],
        [(119.28,26.045),(119.35,26.042),(119.42,26.038),(119.50,26.035)],
        [(119.26,26.072),(119.30,26.070),(119.34,26.068),(119.38,26.065)],
        [(119.26,26.095),(119.30,26.092),(119.335,26.088)],
        [(119.302,26.120),(119.303,26.100),(119.303,26.078),
         (119.305,26.055),(119.308,26.030),(119.310,26.010)],
        [(119.245,26.082),(119.260,26.080),(119.282,26.078),(119.300,26.078)],
    ],
    'secondary': [
        [(119.270,26.105),(119.295,26.102),(119.318,26.098)],
        [(119.300,26.090),(119.320,26.088),(119.342,26.085)],
        [(119.322,26.140),(119.322,26.120),(119.322,26.098),(119.323,26.078)],
        [(119.275,26.032),(119.300,26.028),(119.325,26.025),(119.350,26.025)],
        [(119.248,26.095),(119.255,26.085),(119.260,26.072)],
    ],
}

def draw_geo_background(ax, show_district_label=True,
                         show_roads=True, show_univ_town=True):

    ax.set_facecolor(MAP_COLORS['land'])
    ax.fill(_SEA_XS, _SEA_YS,
            color=MAP_COLORS['sea'], zorder=1, alpha=0.92)
    ax.plot(_SEA_XS, _SEA_YS,
            color=MAP_COLORS['water_edge'], lw=0.5, zorder=2, alpha=0.5)
    for lo in np.arange(119.00, 119.65, 0.05):
        ax.axvline(lo, color=MAP_COLORS['grid_minor'],
                   lw=0.25, alpha=0.55, zorder=0)
    for la in np.arange(25.75, 26.30, 0.05):
        ax.axhline(la, color=MAP_COLORS['grid_minor'],
                   lw=0.25, alpha=0.55, zorder=0)
    for lo in np.arange(119.00, 119.65, 0.10):
        ax.axvline(lo, color=MAP_COLORS['grid_major'],
                   lw=0.5, alpha=0.42, zorder=0)
    for la in np.arange(25.80, 26.30, 0.10):
        ax.axhline(la, color=MAP_COLORS['grid_major'],
                   lw=0.5, alpha=0.42, zorder=0)

    for d in DISTRICTS:
        xs, ys = d['xs'], d['ys']
        ax.fill([x+0.0015 for x in xs], [y-0.0015 for y in ys],
                color='#a89888', alpha=0.12, zorder=2)
        ax.fill(xs, ys, color=d['color'], alpha=0.88, zorder=3)
        ax.plot(xs + [xs[0]], ys + [ys[0]],
                color=MAP_COLORS['dist_border'], lw=0.9,
                linestyle='-', alpha=0.72, zorder=4)

    if show_univ_town:
        ax.fill(_UNIV_XS, _UNIV_YS,
                color=MAP_COLORS['university'], alpha=0.75, zorder=4)
        ax.plot(_UNIV_XS + [_UNIV_XS[0]], _UNIV_YS + [_UNIV_YS[0]],
                color='#8aaa6a', lw=0.7, ls='--', zorder=4)
        ax.text(119.182, 26.038, '大  学  城',
                ha='center', va='center',
                fontsize=7, fontfamily='SimSun',
                color='#587a42', alpha=0.80, zorder=5, fontstyle='italic')

    for (rxs, rys), rname, lx, ly, rot in RIVERS:
        ax.fill(rxs, rys,
                color=MAP_COLORS['water'], alpha=0.88, zorder=6)
        ax.plot(list(rxs) + [rxs[0]], list(rys) + [rys[0]],
                color=MAP_COLORS['water_edge'], lw=0.45,
                alpha=0.62, zorder=6)
    for cl, lw, alpha in [(_MINJIANG_CL, 1.1, 0.30),
                           (_WULONG_CL,  0.7, 0.25)]:
        ax.plot([c[0]+0.001  for c in cl],
                [c[1]+0.0005 for c in cl],
                color='#ffffff', lw=lw, alpha=alpha,
                zorder=7, solid_capstyle='round')
    for (rxs, rys), rname, lx, ly, rot in RIVERS:
        if rname and BBOX['min_lon'] < lx < BBOX['max_lon']:
            ax.text(lx, ly, rname,
                    ha='center', va='center',
                    fontsize=8, fontfamily='SimSun',
                    color=MAP_COLORS['label_water'],
                    alpha=0.85, zorder=8,
                    fontstyle='italic', rotation=rot)
    if BBOX['max_lon'] > 119.52:
        ax.text(119.535, 26.03, '台湾\n海峡',
                ha='center', va='center',
                fontsize=7.5, fontfamily='SimSun',
                color=MAP_COLORS['label_water'],
                alpha=0.78, zorder=8,
                fontstyle='italic', linespacing=1.5)

    if show_roads:
        road_cfg = {
            'highway':   (MAP_COLORS['highway'],   2.2, 0.85, 3.8, 0.28),
            'arterial':  (MAP_COLORS['arterial'],  1.3, 0.80, 2.3, 0.20),
            'secondary': (MAP_COLORS['secondary'], 0.7, 0.65, 1.3, 0.14),
        }
        for rtype, segs in ROADS.items():
            col, lw, al, olw, oal = road_cfg[rtype]
            for seg in segs:
                xs_r = [p[0] for p in seg]
                ys_r = [p[1] for p in seg]
                ax.plot(xs_r, ys_r, color='#b09878', lw=olw, alpha=oal,
                        zorder=8, solid_capstyle='round')

                ax.plot(xs_r, ys_r, color=col, lw=lw, alpha=al,
                        zorder=9, solid_capstyle='round',
                        solid_joinstyle='round')
    if show_district_label:
        for d in DISTRICTS:
            lx, ly = d['lx'], d['ly']
            if (BBOX['min_lon'] < lx < BBOX['max_lon'] and
                    BBOX['min_lat'] < ly < BBOX['max_lat']):
                ax.text(lx+0.002, ly-0.002, d['name'],
                        ha='center', va='center',
                        fontsize=8.5, fontfamily='SimSun',
                        color='#c0b0a0', alpha=0.40, zorder=9)
                ax.text(lx, ly, d['name'],
                        ha='center', va='center',
                        fontsize=8.5, fontfamily='SimSun',
                        color=MAP_COLORS['label_dist'],
                        alpha=0.90, zorder=10,
                        fontweight='semibold')
def _style_geo_ax(ax, title, fontsize_title=13,
                   fontsize_label=13, fontsize_tick=10.5):
    ax.set_xlim(BBOX['min_lon']-0.015, BBOX['max_lon']+0.015)
    ax.set_ylim(BBOX['min_lat']-0.015, BBOX['max_lat']+0.015)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, p: f"{v:.2f}°"))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, p: f"{v:.2f}°"))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    _fix_tick_font(ax, fontsize_tick)
    ax.set_xlabel('经度  Longitude', fontsize=fontsize_label,
                   labelpad=6, fontfamily='SimSun', fontweight='semibold')
    ax.set_ylabel('纬度  Latitude', fontsize=fontsize_label,
                   labelpad=6, fontfamily='SimSun', fontweight='semibold')
    ax.set_title(title, fontsize=fontsize_title, pad=10,
                 fontfamily='SimSun', fontweight='semibold')
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)
        sp.set_color('#9a8a7a')
def _add_scalebar(ax, lon0=119.082, lat0=25.843, length_deg=0.05):
    for i, col in enumerate(['#2a2a2a', '#ffffff', '#2a2a2a']):
        rect = mpatches.FancyBboxPatch(
            (lon0 + i*length_deg/3, lat0-0.003), length_deg/3, 0.004,
            boxstyle='square,pad=0',
            facecolor=col, edgecolor='#2a2a2a',
            linewidth=0.5, zorder=15)
        ax.add_patch(rect)
    for offs, txt in [(0, '0'), (length_deg/2, '2.5'), (length_deg, '5 km')]:
        ax.text(lon0+offs, lat0-0.008, txt,
                ha='center', va='top', fontsize=8,
                fontfamily='Times New Roman',
                color='#1a1a1a', zorder=15)
def _add_north(ax, x=0.955, y=0.952):
    circ = mpatches.Circle((x, y-0.028), 0.042,
                            transform=ax.transAxes,
                            facecolor='white', edgecolor='#888878',
                            lw=0.8, zorder=20, alpha=0.88)
    ax.add_patch(circ)
    ax.annotate('', xy=(x, y+0.005), xytext=(x, y-0.058),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>', color='#1a1a1a',
                                lw=1.5, mutation_scale=12), zorder=21)
    ax.text(x, y+0.018, 'N', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=10,
            fontfamily='Times New Roman', fontweight='bold',
            color='#1a1a1a', zorder=21)
def _make_colorbar(fig, ax, cmap, vmin, vmax, label_text,
                   shrink=0.80, pad=0.025):
    sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin, vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.030, pad=pad, shrink=shrink)
    cb.set_label(label_text, fontsize=11.5, fontfamily='SimSun',
                  labelpad=7, fontweight='semibold')
    cb.ax.tick_params(labelsize=9.5)
    for lbl in cb.ax.get_yticklabels():
        lbl.set_fontfamily('Times New Roman')
    cb.outline.set_linewidth(0.6)
    return cb
def read_folder(folder, name_map):
    frames = []
    for fname, label in name_map.items():
        for ext in [".xlsx", ".xls"]:
            fp = os.path.join(folder, fname+ext)
            if os.path.exists(fp): break
        else:
            print(f"  未找到：{fname}"); continue
        df = pd.read_excel(fp, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        if 'wgs84_x' in df.columns:
            df['lon'] = pd.to_numeric(df['wgs84_x'], errors='coerce')
            df['lat'] = pd.to_numeric(df['wgs84_y'], errors='coerce')
        else:
            df['lon'] = pd.to_numeric(df.get('gcj02_x', np.nan), errors='coerce')
            df['lat'] = pd.to_numeric(df.get('gcj02_y', np.nan), errors='coerce')
        df = df.dropna(subset=['lon', 'lat'])
        df['poi_label'] = label
        frames.append(df)
        print(f"   {fname}：{len(df):,} 条")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
def make_grid(bbox, deg):
    lons = np.arange(bbox['min_lon'], bbox['max_lon'], deg)
    lats = np.arange(bbox['min_lat'], bbox['max_lat'], deg)
    cells, gids, clons, clats = [], [], [], []
    for i, lo in enumerate(lons):
        for j, la in enumerate(lats):
            cells.append(box(lo, la, lo+deg, la+deg))
            gids.append(f"G{i:03d}_{j:03d}")
            clons.append(round(lo+deg/2, 6))
            clats.append(round(la+deg/2, 6))
    gdf = gpd.GeoDataFrame({'grid_id': gids, 'c_lon': clons, 'c_lat': clats},
                            geometry=cells, crs='EPSG:4326')
    print(f"  网格总数：{len(gdf):,}")
    return gdf

def grid_count(grid_gdf, poi_df):
    pts = gpd.GeoDataFrame(poi_df,
          geometry=[Point(r.lon, r.lat) for _, r in poi_df.iterrows()],
          crs='EPSG:4326')
    joined = gpd.sjoin(pts, grid_gdf[['grid_id', 'geometry']],
                       how='left', predicate='within')
    result['是否有夜校'] = (result.get('已有夜校', 0) > 0).astype(int)
    kde_c  = [c for c in result.columns if c in list(KDE_MAP.values())]
    mclp_c = [c for c in result.columns
               if c in list(MCLP_MAP.values()) and c != '已有夜校']
    result['需求合计'] = result[kde_c].sum(axis=1)  if kde_c  else 0
    result['场地合计'] = result[mclp_c].sum(axis=1) if mclp_c else 0
    fixed = ['grid_id', 'c_lon', 'c_lat', '是否有夜校', '需求合计', '场地合计']
    other = [c for c in result.columns if c not in fixed]
    return result[fixed+other]

def run_kde(poi_df, grid_gdf):
    sub = poi_df[m]
    kde = gaussian_kde(np.vstack([sub['lon'].values, sub['lat'].values]))
    cx, cy = grid_gdf['c_lon'].values, grid_gdf['c_lat'].values
    Dg = kde(np.vstack([cx, cy]))
    return Dg

def plot_fig1(grid_result, out_path):
    vals = grid_result['需求合计'].values
    vals = vals[vals > 0]
    p99  = np.percentile(vals, 99)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=100,
                              facecolor='white')
    configs = [
        (vals,          True,  '（a）全量分布'),
        (vals[vals<=p99], False, f'（b）截断至 P99 = {p99:.0f} 的主体分布'),
    ]
    for ax, (data, use_log, title) in zip(axes, configs):
        ax.set_facecolor('#f4f8fc')
        n, bins, patches_list = ax.hist(data, bins=50, edgecolor='white',
                                         linewidth=0.5, zorder=3)
        norm = Normalize(bins[0], bins[-1])
        for patch, left in zip(patches_list, bins[:-1]):
            patch.set_facecolor(COLD_CMAP(norm(left + (bins[1]-bins[0])*0.5)))
            patch.set_alpha(0.92)
        med, mn = np.median(data), np.mean(data)
        ax.axvline(med, color='#c0392b', ls='--', lw=1.9, zorder=4,
                   label=f'中位数  {med:.0f}')
        ax.axvline(mn,  color='#e67e22', ls='-.', lw=1.9, zorder=4,
                   label=f'均值  {mn:.0f}')
        if use_log:
            ax.set_yscale('log')
            ax.set_ylabel('网格数量', fontsize=13,
                           fontfamily='SimSun', fontweight='semibold')
        else:
            ax.set_ylabel('网格数量', fontsize=13,
                           fontfamily='SimSun', fontweight='semibold')
        ax.set_xlabel('需求 POI 数量（个）', fontsize=13,
                       fontfamily='SimSun', fontweight='semibold')
        ax.set_title(title, fontsize=12, fontfamily='SimSun',
                     fontweight='semibold', pad=8)
        leg = ax.legend(fontsize=10.5, framealpha=0.92, edgecolor='#ccc')
        for t in leg.get_texts(): t.set_fontfamily('SimSun')
        ax.grid(axis='y', ls='--', alpha=0.4, zorder=0)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
        _fix_tick_font(ax, 10.5)

    fig.suptitle('分布特征', fontsize=14,
                 fontfamily='SimSun', fontweight='semibold', y=1.02)
    plt.tight_layout(w_pad=3.5)
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Fig1 已保存")
def plot_fig2(grid_gdf, Dg, supply_pts, out_path):
    fig, ax = plt.subplots(figsize=(11.5, 10), dpi=100, facecolor='white')
    draw_geo_background(ax, show_district_label=True)

    order = np.argsort(Dg)
    s = np.clip(7 + Dg**0.65 * 52, 5, 62)
    ax.scatter(grid_gdf['c_lon'].values[order],
               grid_gdf['c_lat'].values[order],
               c=Dg[order], cmap=COLD_CMAP, s=s[order],
               alpha=0.88, norm=Normalize(0, 1), zorder=10, linewidths=0)

    if not supply_pts.empty:
        ax.scatter(supply_pts['lon'], supply_pts['lat'],
                   marker='*', s=250, c='#c0392b', zorder=13,
                   edgecolors='white', linewidths=0.7, label='现有夜校点位')
        leg = ax.legend(fontsize=11, loc='lower right',
                        framealpha=0.92, edgecolor='#aaa',
                        facecolor='#faf6f0')
        leg.get_texts()[0].set_fontfamily('SimSun')
        leg.get_texts()[0].set_fontsize(11)

    _make_colorbar(fig, ax, COLD_CMAP, 0, 1, '需求密度  $D_g$')
    _style_geo_ax(ax, '核密度分布',
                   fontsize_title=13, fontsize_label=13, fontsize_tick=10.5)
    _add_scalebar(ax)
    _add_north(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()

def plot_fig3(grid_gdf, Dg, covered_mask, supply_pts, out_path):
    fig, ax = plt.subplots(figsize=(11.5, 10), dpi=100, facecolor='white')
    draw_geo_background(ax, show_district_label=True)

    idx_cov = np.where( covered_mask)[0]
    idx_gap = np.where(~covered_mask)[0]

    if len(idx_cov):
        ax.scatter(grid_gdf['c_lon'].values[idx_cov],
                   grid_gdf['c_lat'].values[idx_cov],
                   c='#b0c8df', s=8, alpha=0.38, zorder=10,
                   linewidths=0, label='已覆盖')

    sc_obj = None
    if len(idx_gap):
        dg_gap = Dg[idx_gap]
        thr  = np.percentile(dg_gap, 35)
        lo_i = idx_gap[dg_gap < thr]
        hi_i = idx_gap[dg_gap >= thr]
        if len(lo_i):
            ax.scatter(grid_gdf['c_lon'].values[lo_i],
                       grid_gdf['c_lat'].values[lo_i],
                       c='#fddcb5', s=5, alpha=0.28, zorder=10, linewidths=0)
        if len(hi_i):
            s_hi   = np.clip(9 + Dg[hi_i]**0.6 * 50, 7, 60)
            sc_obj = ax.scatter(grid_gdf['c_lon'].values[hi_i],
                                grid_gdf['c_lat'].values[hi_i],
                                c=Dg[hi_i], cmap=GAP_CMAP, s=s_hi,
                                alpha=0.92, zorder=11,
                                norm=Normalize(thr, max(Dg[hi_i].max(), thr+0.01)),
                                linewidths=0, label='供需缺口')
    if sc_obj is not None:
        cb = fig.colorbar(sc_obj, ax=ax, fraction=0.030, pad=0.025, shrink=0.80)
        cb.set_label('需求密度  $D_g$', fontsize=11.5,
                      fontfamily='SimSun', labelpad=7, fontweight='semibold')
        cb.ax.tick_params(labelsize=9.5)
        for lbl in cb.ax.get_yticklabels():
            lbl.set_fontfamily('Times New Roman')
        cb.outline.set_linewidth(0.6)

    if not supply_pts.empty:
        ax.scatter(supply_pts['lon'], supply_pts['lat'],
                   marker='*', s=250, c='#1a4f7a', zorder=14,
                   edgecolors='white', linewidths=0.7, label='现有')

    leg = ax.legend(fontsize=10.5, loc='lower right',
                    framealpha=0.92, edgecolor='#aaa',
                    facecolor='#faf6f0')
    for t in leg.get_texts():
        t.set_fontfamily('SimSun'); t.set_fontsize(10.5)

    _style_geo_ax(ax, '缺口识别',
                   fontsize_title=13, fontsize_label=13, fontsize_tick=10.5)
    _add_scalebar(ax)
    _add_north(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
def plot_fig4(grid_gdf, Dg, covered_mask, new_locs_dict, supply_pts, out_path):
    k_colors = {3: '#d94701', 5: '#54278f', 8: '#006d2c'}
    k_edges  = {3: '#fdbe85', 5: '#bcbddc', 8: '#74c476'}

    fig = plt.figure(figsize=(25, 9.5), dpi=100, facecolor='white')
    gs  = gridspec.GridSpec(1, 4, figure=fig,
                             width_ratios=[1, 1, 1, 0.042], wspace=0.2)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax  =  fig.add_subplot(gs[0, 3])

    order = np.argsort(Dg)
    s_bg  = np.clip(4 + Dg**0.8 * 18, 3, 24)

    for ax, K in zip(axes, K_LIST):
        draw_geo_background(ax, show_district_label=False)

        ax.scatter(grid_gdf['c_lon'].values[order],
                   grid_gdf['c_lat'].values[order],
                   c=Dg[order], cmap=COLD_CMAP, s=s_bg[order],
                   alpha=0.75, norm=Normalize(0, 1), zorder=10, linewidths=0)

        if not supply_pts.empty:
            ax.scatter(supply_pts['lon'], supply_pts['lat'],
                       marker='*', s=100, c='#c0392b', zorder=12,
                       edgecolors='white', linewidths=0.5)

        idxs = new_locs_dict.get(K, [])
        if idxs:
            nlons = [grid_gdf['c_lon'].iloc[i] for i in idxs]
            nlats = [grid_gdf['c_lat'].iloc[i] for i in idxs]
            ax.scatter(nlons, nlats, marker='D', s=190,
                       c=k_colors[K], zorder=13,
                       edgecolors=k_edges[K], linewidths=1.3)
            for rank, (lo, la) in enumerate(zip(nlons, nlats), 1):
                ax.annotate(f'S{rank}', (lo, la),
                            fontsize=9, fontfamily='Times New Roman',
                            fontweight='bold', color=k_colors[K],
                            xytext=(6, 5), textcoords='offset points',
                            zorder=14,
                            path_effects=[mpe.withStroke(
                                linewidth=2.5, foreground='white')])

        h1 = ax.scatter([], [], marker='*', s=100, c='#c0392b',
                        edgecolors='white', lw=0.5, label='现有夜校')
        h2 = ax.scatter([], [], marker='D', s=90, c=k_colors[K],
                        edgecolors=k_edges[K], lw=1, label=f'推荐新增（K={K}）')
        leg = ax.legend(handles=[h1, h2], fontsize=9, loc='lower right',
                        framealpha=0.92, edgecolor='#aaa',
                        facecolor='#faf6f0')
        for t in leg.get_texts():
            t.set_fontfamily('SimSun'); t.set_fontsize(9)

        _style_geo_ax(ax, f'情景  K = {K}',
                       fontsize_title=12, fontsize_label=11, fontsize_tick=9.5)
        _add_north(ax, x=0.955, y=0.952)

    sm = ScalarMappable(cmap=COLD_CMAP, norm=Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('需求密度  $D_g$', fontsize=12,
                  fontfamily='SimSun', labelpad=9, fontweight='semibold')
    cb.ax.tick_params(labelsize=10)
    for lbl in cb.ax.get_yticklabels():
        lbl.set_fontfamily('Times New Roman')
    cb.outline.set_linewidth(0.6)

    fig.suptitle('MCLP',
                 fontsize=14.5, fontfamily='SimSun',
                 fontweight='semibold', y=1.01)
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
def plot_fig5(coverage_dict, out_path):
    before = coverage_dict['before']
    afters = [coverage_dict[k] for k in K_LIST]
    gains  = [a - before for a in afters]

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=100, facecolor='white')
    ax.set_facecolor('#f4f8fc')
    bar_cols = ['#6baed6', '#2171b5', '#08306b']
    x = np.arange(len(K_LIST))
    bars = ax.bar(x, afters, color=bar_cols, width=0.52,
                  edgecolor='white', linewidth=1.3, zorder=3)

    ax.axhline(y=before, color='#c0392b', ls='--', lw=2.0, zorder=4,
               label=f'现有覆盖率  {before:.1%}')

    for bar, after in zip(bars, afters):
        ax.text(bar.get_x()+bar.get_width()/2, after*0.50,
                f'{after:.1%}', ha='center', va='center',
                fontsize=15, fontfamily='Times New Roman',
                fontweight='bold', color='white', zorder=5)
    for bar, after, gain in zip(bars, afters, gains):
        ax.text(bar.get_x()+bar.get_width()/2, after+0.006,
                f'+{gain:.1%}', ha='center', va='bottom',
                fontsize=14, fontfamily='Times New Roman',
                fontweight='bold', color='#08306b', zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f'K = {k}' for k in K_LIST],
                       fontsize=13, fontfamily='Times New Roman',
                       fontweight='semibold')
    ax.yaxis.set_major_formatter(
        mticker.PercentFormatter(xmax=1, decimals=1))
    _fix_tick_font(ax, 11.5)
    ax.set_ylim(0, min(1.02, max(afters)*1.17))
    ax.set_xlabel('新增数量', fontsize=13.5, fontfamily='SimSun',
                  fontweight='semibold', labelpad=7)
    ax.set_ylabel('覆盖率', fontsize=13.5, fontfamily='SimSun',
                  fontweight='semibold', labelpad=7)
    ax.set_title('提升对比', fontsize=14,
                 fontfamily='SimSun', fontweight='semibold', pad=11)
    leg = ax.legend(fontsize=11.5, framealpha=0.92, edgecolor='#aaa',
                    loc='upper left')
    leg.get_texts()[0].set_fontfamily('SimSun')
    ax.grid(axis='y', ls='--', alpha=0.42, zorder=0)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    ax.spines['left'].set_linewidth(0.7)
    ax.spines['bottom'].set_linewidth(0.7)

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
def solve_mclp(grid_gdf, Dg, covered_mask, candidate_mask, K, radius):
    di = np.where(~covered_mask)[0]
    ci = np.where(candidate_mask)[0]
    if not len(ci): return []
    cx, cy = grid_gdf['c_lon'].values, grid_gdf['c_lat'].values
    cover = {}
    for i in di:
        r = ci[np.sqrt((cx[i]-cx[ci])**2 + (cy[i]-cy[ci])**2) <= radius]
        if len(r): cover[i] = r.tolist()
    prob = pulp.LpProblem(f"MCLP_{K}", pulp.LpMaximize)
    xv = {j: pulp.LpVariable(f"x{j}", cat='Binary') for j in ci}
    yv = {i: pulp.LpVariable(f"y{i}", cat='Binary') for i in di}
    prob += pulp.lpSum(Dg[i]*yv[i] for i in di)
    gr = grid_result.copy()
    gr['Dg'] = Dg
    gr['已被'] = covered_mask.astype(int)
    with pd.ExcelWriter(os.path.join(out_dir, "0统计表.xlsx"),
                        engine='openpyxl') as w:
        gr.to_excel(w, index=False, sheet_name='统计')
    rows = []
    for K in K_LIST:
        for rank, idx in enumerate(new_locs_dict.get(K, []), 1):
            rows.append({'情景K': K, '推荐编号': f'S{rank}',
                '网格ID':   gr['grid_id'].iloc[idx],
                '质心经度': round(gr['c_lon'].iloc[idx], 6),
                '质心纬度': round(gr['c_lat'].iloc[idx], 6),
                '需求密度Dg':  round(Dg[idx], 4),
                '合计POI': int(gr['场地合计'].iloc[idx]),
                'POI': int(gr['需求合计'].iloc[idx])})
    if rows:
        pd.DataFrame(rows).to_excel(
            os.path.join(out_dir, "选址结果.xlsx"), index=False)
    cov_rows = [{'情景': '现有基准', 'K': 0,
                 '覆盖率': f"{coverage_dict['before']:.2%}", '提升': '—'}]
    for K in K_LIST:
        cov_rows.append({'情景': f'新增K={K}', 'K': K,
            '覆盖率': f"{coverage_dict[K]:.2%}",
            '提升':   f"+{coverage_dict[K]-coverage_dict['before']:.2%}"})
    if not supply_pts.empty:
        supply_pts.to_excel(
            os.path.join(out_dir, "现有点位.xlsx"), index=False)
def main():
    print("=" * 62)
    print("  选址")
    print("=" * 62)
    kde_df = read_folder(KDE_DIR, KDE_MAP)
    mclp_df = read_folder(MCLP_DIR, MCLP_MAP)
    if kde_df.empty or mclp_df.empty:
        print("败"); return
    supply_pts = mclp_df[mclp_df['poi_label'] == '已有夜校'].copy()
    print(f"  现有夜校：{len(supply_pts)} 个")
    print("\n统计")
    all_poi   = pd.concat([kde_df, mclp_df], ignore_index=True)
    grid_gdf  = make_grid(BBOX, GRID_DEG)
    grid_full = grid_count(grid_gdf, all_poi)
    grid_eff  = grid_full[grid_full['需求合计'] > 0].reset_index(drop=True)
    print(f"  有效网格：{len(grid_eff):,}")
    print("\n KDE")
    Dg = run_kde(kde_df, grid_eff)
    cx, cy = grid_eff['c_lon'].values, grid_eff['c_lat'].values
    covered = np.zeros(len(grid_eff), dtype=bool)
    for _, sp in supply_pts.iterrows():
        covered |= (np.sqrt((cx-sp['lon'])**2 + (cy-sp['lat'])**2) <= RADIUS)
    base_cov = Dg[covered].sum() / Dg.sum()
    print(f"  覆盖率：{base_cov:.1%}")
    print("\n选址")
    vc   = [c for c in grid_eff.columns
            if c in list(MCLP_MAP.values()) and c != '已有']
    vs   = (grid_eff[vc].sum(axis=1) if vc
            else pd.Series(1, index=grid_eff.index))
    cand = (vs >= max(1, vs[vs > 0].median() * 0.3)).values
    new_locs, cov_dict = {}, {'before': base_cov}
    plot_fig1(grid_eff,
              os.path.join(OUT_DIR, "Fig1.png"))
    plot_fig2(grid_eff, Dg, supply_pts,
              os.path.join(OUT_DIR, "Fig2.png"))
    plot_fig3(grid_eff, Dg, covered, supply_pts,
              os.path.join(OUT_DIR, "Fig3.png"))
    plot_fig4(grid_eff, Dg, covered, new_locs, supply_pts,
              os.path.join(OUT_DIR, "Fig4.png"))
    plot_fig5(cov_dict,
              os.path.join(OUT_DIR, "Fig5.png"))
    export_excel(grid_eff, Dg, covered,
                 new_locs, cov_dict, supply_pts, OUT_DIR)
if __name__ == '__main__':
    main()