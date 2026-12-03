"""
低空飞行智能数据分析系统
整合机器学习课程四个实验：油耗回归、风险分级、轨迹分群、设备故障诊断
运行：streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import Birch, DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    silhouette_score,
    calinski_harabasz_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

DATA = Path(__file__).parent / "data"

COLORS = px.colors.qualitative.Set2
PLOT_TEMPLATE = "plotly_white"

st.set_page_config(page_title="低空飞行智能分析系统", page_icon="🛩️", layout="wide")

CSS = """
<style>
:root{
  --ink:#0f172a; --muted:#64748b; --line:#e3e9f1;
  --brand:#0f766e; --brand-soft:#ccfbf1;
}
html, body, [class*="css"]{ font-family:"Inter","PingFang SC","Microsoft YaHei",sans-serif; }
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 520px at 8% -8%, #e7f6f3 0%, rgba(231,246,243,0) 62%),
    radial-gradient(760px 460px at 96% 0%, #eceafe 0%, rgba(236,234,254,0) 58%),
    #f8fafc;
}
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:2.4rem; padding-bottom:3rem; max-width:1240px; }

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0f766e 0%,#0d5f59 58%,#0a3f3c 100%);
  border-right:none;
}
[data-testid="stSidebar"] *{ color:#e8fffb !important; }
[data-testid="stSidebar"] hr{ border-color:rgba(255,255,255,.18) !important; }
[data-testid="stSidebar"] [role="radiogroup"] label{
  padding:8px 12px; border-radius:12px; transition:background .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{ background:rgba(255,255,255,.10); }
[data-testid="stSidebar"] [role="radiogroup"] [aria-checked="true"] + div,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){
  background:rgba(255,255,255,.18); font-weight:600;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{ opacity:.75; }

/* ---------- 页面头 ---------- */
.hero{
  position:relative; overflow:hidden;
  background:linear-gradient(120deg,#ffffff 0%,#f4fdfb 55%,#f2f4ff 100%);
  border:1px solid var(--line); border-radius:20px;
  padding:24px 28px 22px; margin-bottom:20px;
  box-shadow:0 18px 40px -32px rgba(15,23,42,.55);
}
.hero:after{
  content:""; position:absolute; right:-40px; top:-60px; width:220px; height:220px;
  background:radial-gradient(closest-side, rgba(15,118,110,.16), rgba(15,118,110,0));
  border-radius:50%;
}
.hero .chip{
  display:inline-block; font-size:.68rem; letter-spacing:.16em; text-transform:uppercase;
  color:var(--brand); background:var(--brand-soft); padding:4px 11px; border-radius:999px;
  font-weight:600;
}
.hero h1{ font-size:1.9rem; line-height:1.25; margin:.5rem 0 .45rem; color:var(--ink);
  font-weight:700; letter-spacing:.3px; }
.hero p{ margin:0; color:var(--muted); font-size:.96rem; max-width:820px; }

/* ---------- 指标与容器 ---------- */
[data-testid="stMetric"]{
  background:#fff; border:1px solid var(--line); border-radius:16px;
  padding:16px 18px; box-shadow:0 12px 26px -24px rgba(15,23,42,.6);
}
[data-testid="stMetricLabel"]{ color:var(--muted); font-weight:500; }
[data-testid="stMetricValue"]{ color:var(--brand); font-weight:700; font-size:1.7rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div{
  border-radius:18px !important; border-color:var(--line) !important;
  background:#fff; box-shadow:0 14px 30px -28px rgba(15,23,42,.55);
  transition:transform .18s ease, box-shadow .18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"] > div:hover{
  transform:translateY(-2px); box-shadow:0 20px 36px -26px rgba(15,23,42,.6);
}

/* ---------- 标签页 ---------- */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"]{ gap:8px; }
.stTabs [data-testid="stTab"]{
  border-radius:999px !important; padding:7px 16px !important;
  background:#ffffff !important; border:1px solid var(--line) !important;
  transition:all .18s ease; cursor:pointer;
}
.stTabs [data-testid="stTab"]:hover{ border-color:#5eead4 !important; }
.stTabs [data-testid="stTab"][aria-selected="true"]{
  background:var(--brand-soft) !important; border-color:#5eead4 !important;
}
.stTabs [data-testid="stTab"][aria-selected="true"] p{
  color:#0b5f59 !important; font-weight:600;
}
.stTabs .react-aria-SelectionIndicator{ display:none !important; }

/* ---------- 杂项 ---------- */
h2, h3{ color:var(--ink); letter-spacing:.3px; }
.stButton button, .stDownloadButton button{ border-radius:11px; font-weight:600; }
.stAlert{ border-radius:14px; }
[data-testid="stDataFrame"]{ border-radius:14px; overflow:hidden; border:1px solid var(--line); }
[data-testid="stPlotlyChart"]{
  background:#fff; border:1px solid var(--line); border-radius:16px; padding:10px 8px;
  box-shadow:0 12px 26px -26px rgba(15,23,42,.6);
}

/* ================= TECH LAYER ================= */
html, body{ background:#f2f6fb; }
[data-testid="stAppViewContainer"]{
  background-color:#f4f7fb;
  background-image:
    radial-gradient(900px 520px at 8% -12%, rgba(14,116,144,.12), transparent 62%),
    radial-gradient(820px 480px at 100% -6%, rgba(79,70,229,.12), transparent 58%),
    linear-gradient(rgba(148,163,184,.10) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148,163,184,.10) 1px, transparent 1px);
  background-size: auto, auto, 100% 34px, 34px 100%;
}
[data-testid="stSidebar"]{
  background:
    radial-gradient(320px 220px at 50% 0%, rgba(34,211,238,.20), transparent 72%),
    linear-gradient(180deg,#07131f 0%,#0a1d2d 56%,#050f19 100%);
  border-right:1px solid rgba(34,211,238,.20);
  box-shadow:inset -1px 0 0 rgba(34,211,238,.10);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [role="radiogroup"] [aria-checked="true"] + div{
  background:rgba(34,211,238,.14); box-shadow:inset 3px 0 0 #22d3ee;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{ box-shadow:inset 3px 0 0 rgba(34,211,238,.45); }
[data-testid="stSidebar"] h1{ letter-spacing:.06em; }

/* hero → 深海军蓝 + 网格 + 青光 */
.hero{
  background-image:
    linear-gradient(rgba(56,189,248,.07) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56,189,248,.07) 1px, transparent 1px),
    radial-gradient(620px 240px at 88% -30%, rgba(34,211,238,.32), transparent 70%),
    linear-gradient(120deg,#0a1626 0%,#0c2133 56%,#0b2b3f 100%);
  background-size: 100% 26px, 26px 100%, auto, auto;
  border:1px solid rgba(56,189,248,.35);
  box-shadow:0 0 0 1px rgba(56,189,248,.05),
             0 26px 50px -32px rgba(8,47,73,.95),
             inset 0 1px 0 rgba(255,255,255,.05);
}
.hero:after{
  background:radial-gradient(closest-side, rgba(34,211,238,.45), rgba(34,211,238,0));
}
.hero h1{ color:#e9f7ff; text-shadow:0 0 24px rgba(34,211,238,.25); }
.hero p{ color:#9db4c7; }
.hero .chip{
  color:#5eead4; background:rgba(34,211,238,.08);
  border:1px solid rgba(34,211,238,.50);
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  letter-spacing:.22em; box-shadow:inset 0 0 14px rgba(34,211,238,.18);
}

/* HUD 状态条 */
.hud{ display:flex; flex-wrap:wrap; gap:8px; margin:-4px 0 18px; }
.hud .item{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:.71rem; letter-spacing:.06em; color:#0b5f59;
  background:rgba(15,118,110,.06); border:1px solid rgba(15,118,110,.20);
  padding:5px 10px; border-radius:8px;
}
.hud .item b{ color:#0a3a38; font-weight:700; }
.hud .dot{ display:inline-block; width:6px; height:6px; border-radius:50%;
  background:#22c55e; box-shadow:0 0 9px #22c55e; margin-right:7px; vertical-align:middle; }

/* 指标卡 */
[data-testid="stMetric"]{
  position:relative; overflow:hidden;
  background:linear-gradient(180deg,#ffffff,#f6fbfd);
  border:1px solid #d9e6f0; border-radius:12px;
  box-shadow:0 12px 26px -24px rgba(8,47,73,.9);
}
[data-testid="stMetric"]:before{
  content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
  background:linear-gradient(180deg,#22d3ee,#0f766e);
}
[data-testid="stMetricValue"]{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  color:#0e7490; letter-spacing:.5px;
}
[data-testid="stMetricLabel"]{ letter-spacing:.06em; font-size:.74rem; }

/* 章节标题 */
h2{ font-size:1.22rem !important; padding-left:12px; border-left:3px solid #22d3ee; }
h3{ font-size:1.05rem !important; padding-left:0; }

/* 侧栏信息卡 */
.sidepanel{
  background:rgba(255,255,255,.05); border:1px solid rgba(34,211,238,.20);
  border-radius:12px; padding:12px 14px; margin:6px 0 12px;
}
.sidepanel .k{ font-family:ui-monospace,Menlo,monospace; font-size:.66rem;
  letter-spacing:.20em; color:#5eead4 !important; margin-bottom:8px; }
.sidepanel .row{ display:flex; justify-content:space-between; font-size:.78rem;
  color:#bcd7e6 !important; padding:2px 0; }
.sidepanel .row b{ color:#eaf6ff !important; font-family:ui-monospace,Menlo,monospace; }

/* 标签页发光 */
.stTabs [data-testid="stTab"][aria-selected="true"]{
  box-shadow:0 0 0 1px rgba(34,211,238,.45), 0 0 18px rgba(34,211,238,.20);
}

</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def chart(fig, show_legend: bool = True, height: int | None = None):
    """统一图表外观：透明底 + 横向图例，避免窄列把图例文字挤折行。"""
    has_title = bool(getattr(fig.layout.title, "text", None))
    layout = dict(
        template=PLOT_TEMPLATE,
        font=dict(size=12),
        margin=dict(t=104 if has_title else 44, b=36, l=14, r=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if show_legend and fig.layout.showlegend is not False:
        layout["legend"] = dict(orientation="h", yanchor="bottom", y=1.0,
                                xanchor="left", x=0, font=dict(size=11),
                                title=dict(text=""))
    if height:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#eef2f7", zerolinecolor="#eef2f7")
    fig.update_yaxes(gridcolor="#eef2f7", zerolinecolor="#eef2f7")
    st.plotly_chart(fig, width="stretch")


def hud(items: list[tuple[str, str]]) -> None:
    """页面顶部的 HUD 状态条：等宽字体 + 绿色在线点。"""
    cells = "".join(
        f'<span class="item"><span class="dot"></span>{k} <b>{v}</b></span>' for k, v in items
    )
    st.markdown(f'<div class="hud">{cells}</div>', unsafe_allow_html=True)


def hero(icon: str, title: str, subtitle: str, chip: str) -> None:
    st.markdown(
        f'<div class="hero"><span class="chip">{chip}</span>'
        f"<h1>{icon} {title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------- 数据
@st.cache_data(show_spinner=False)
def load_fuel() -> pd.DataFrame:
    return pd.read_csv(DATA / "01_fuel.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_risk() -> pd.DataFrame:
    return pd.read_csv(DATA / "02_risk.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_track() -> pd.DataFrame:
    return pd.read_csv(DATA / "03_track.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_fault() -> pd.DataFrame:
    return pd.read_csv(DATA / "04_fault.csv", encoding="utf-8-sig")


# ----------------------------------------------------------------------------- 实验一：油耗回归
FUEL_NUM = ["飞行距离_km", "载重_kg", "风速_m_s", "气温_℃"]
FUEL_CAT = ["机型", "天气", "飞行阶段"]


@st.cache_resource(show_spinner=False)
def build_fuel():
    df = load_fuel().copy()
    for c in FUEL_NUM:
        df[c] = df[c].fillna(df[c].median())
    for c in FUEL_CAT:
        df[c] = df[c].fillna(df[c].mode()[0])

    X = df[FUEL_NUM + FUEL_CAT]
    y = df["油耗_L"]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), FUEL_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FUEL_CAT),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "线性回归": LinearRegression(),
        "岭回归 Ridge": Ridge(alpha=1.0),
        "KNN 回归": KNeighborsRegressor(n_neighbors=7),
        "决策树": DecisionTreeRegressor(max_depth=8, random_state=42),
        "随机森林": RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("model", m)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "模型": name,
                "R²": r2_score(y_test, pred),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            }
        )
        fitted[name] = pipe
    best_name = max(rows, key=lambda r: r["R²"])["模型"]
    best = fitted[best_name]
    pred_best = best.predict(X_test)

    cv = cross_val_score(
        Pipeline([("pre", pre), ("model", LinearRegression())]), X, y, cv=5, scoring="r2"
    )
    lin = Pipeline([("pre", pre), ("model", LinearRegression())]).fit(X_train, y_train)
    feat_names = (
        FUEL_NUM
        + list(lin.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(FUEL_CAT))
    )
    coef = pd.DataFrame({"特征": feat_names, "系数": lin.named_steps["model"].coef_})

    lc_sizes, lc_train, lc_val = learning_curve(
        Pipeline([("pre", pre), ("model", LinearRegression())]), X, y,
        cv=4, scoring="r2", train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1,
    )
    return {
        "df": df,
        "metrics": pd.DataFrame(rows),
        "best_name": best_name,
        "best_model": best,
        "y_test": y_test,
        "pred": pred_best,
        "cv": cv,
        "coef": coef,
        "feature_names": feat_names,
        "lc": (lc_sizes, lc_train.mean(axis=1), lc_val.mean(axis=1)),
    }


def page_fuel():
    hero("✈️", "通航飞机油耗预测", "依据飞行距离、载重、气象与机型参数预测油耗，服务航线规划与成本核算。",
         "线性回归 · Regression")

    r = build_fuel()
    df, metrics = r["df"], r["metrics"]
    hud([("SAMPLES", f"{len(df):,}"), ("FEATURES", f"{df.shape[1] - 1}"),
         ("BEST R²", f"{metrics['R²'].max():.4f}"), ("CV-5", f"{r['cv'].mean():.4f}")])

    tab1, tab2, tab3, tab4 = st.tabs(["① 数据概览", "② 模型评估", "③ 系数与解释", "④ 在线预测"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("样本数", f"{len(df):,}")
        c2.metric("特征数", f"{df.shape[1] - 1}")
        c3.metric("平均油耗", f"{df['油耗_L'].mean():.1f} L")
        c4.metric("缺失填补", f"{int(load_fuel().isna().sum().sum())} 处")
        st.dataframe(df.head(10), width="stretch", height=280)

        left, right = st.columns(2)
        with left:
            fig = px.histogram(df, x="油耗_L", nbins=40, title="油耗分布",
                               color_discrete_sequence=[COLORS[0]], template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            fig = px.scatter(df, x="飞行距离_km", y="油耗_L", color="机型",
                             title="飞行距离 vs 油耗", opacity=0.65,
                             color_discrete_sequence=COLORS, template=PLOT_TEMPLATE)
            chart(fig)

        corr = df[FUEL_NUM + ["油耗_L"]].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        title="数值特征相关性", template=PLOT_TEMPLATE)
        chart(fig)

    with tab2:
        c1, c2, c3 = st.columns(3)
        b = metrics.loc[metrics["R²"].idxmax()]
        c1.metric("最优模型", b["模型"])
        c2.metric("测试集 R²", f"{b['R²']:.4f}")
        c3.metric("测试集 RMSE", f"{b['RMSE']:.1f} L")
        st.dataframe(metrics.style.format({"R²": "{:.4f}", "MAE": "{:.2f}", "RMSE": "{:.2f}"}),
                     width="stretch")

        fig = px.bar(metrics, x="模型", y="R²", text="R²", title="各回归模型 R² 对比",
                     color="R²", color_continuous_scale="Teal", template=PLOT_TEMPLATE)
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        chart(fig, show_legend=False)

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r["y_test"], y=r["pred"], mode="markers",
                                     marker=dict(size=6, opacity=0.6, color=COLORS[1]),
                                     name="样本"))
            lim = [r["y_test"].min(), r["y_test"].max()]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash",
                                    color="crimson"), name="理想线"))
            fig.update_layout(title=f"预测值 vs 真实值（{r['best_name']}）",
                              xaxis_title="真实油耗 L", yaxis_title="预测油耗 L",
                              template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            cv = r["cv"]
            fig = go.Figure(go.Bar(x=[f"第{i+1}折" for i in range(len(cv))], y=cv,
                                   marker_color=COLORS[2], text=[f"{v:.4f}" for v in cv],
                                   textposition="outside"))
            fig.update_layout(title=f"5 折交叉验证 R²（均值 {cv.mean():.4f} ± {cv.std():.4f}）",
                              yaxis_range=[min(cv.min() - 0.05, 0.5), min(1, cv.max() + 0.02)],
                              template=PLOT_TEMPLATE)
            chart(fig)

        res = r["y_test"] - r["pred"]
        left, right = st.columns(2)
        with left:
            fig = px.histogram(res, nbins=40, title="测试集残差分布（真实 − 预测）",
                               color_discrete_sequence=[COLORS[2]], template=PLOT_TEMPLATE)
            fig.update_layout(xaxis_title="残差 (L)", yaxis_title="样本数")
            chart(fig)
            st.caption(f"残差均值 {res.mean():+.2f} L，标准差 {res.std():.2f} L；"
                       "分布近似对称说明模型无明显系统性偏差。")
        with right:
            sizes, tr_s, va_s = r["lc"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sizes, y=tr_s, mode="lines+markers", name="训练集 R²"))
            fig.add_trace(go.Scatter(x=sizes, y=va_s, mode="lines+markers", name="验证集 R²"))
            fig.update_layout(title="学习曲线（线性回归）", xaxis_title="训练样本数",
                              yaxis_title="R²", template=PLOT_TEMPLATE)
            chart(fig)
            st.caption("训练与验证曲线收敛且差距小，说明当前特征量级下线性模型未明显过拟合，"
                       "增加数据带来的 R² 增益已趋缓。")

    with tab3:
        st.markdown("线性回归系数（标准化后）可直接比较影响强度，正号代表推高油耗。")
        coef = r["coef"].sort_values("系数")
        fig = px.bar(coef, x="系数", y="特征", orientation="h", title="标准化回归系数",
                     color="系数", color_continuous_scale="RdBu_r", template=PLOT_TEMPLATE)
        chart(fig)
        st.dataframe(coef.iloc[::-1].style.format({"系数": "{:+.4f}"}), width="stretch")
        st.info(
            "解读：飞行距离与载重是主推力，风速增加带来阻力上升，机型与飞行阶段的差异体现在"
            "基准油耗上。运营建议：长航程高载重任务优先选用单位油耗更低的机型，并避开大风时段。"
        )

    with tab4:
        st.markdown("输入本次飞行条件，系统调用最优模型输出油耗预测。")
        m = r["best_model"]
        c1, c2, c3 = st.columns(3)
        with c1:
            dist = st.slider("飞行距离 (km)", 30, 400, 200, 5)
            load_kg = st.slider("载重 (kg)", 100, 750, 500, 5)
        with c2:
            wind = st.slider("风速 (m/s)", 0.0, 25.0, 10.0, 0.5)
            temp = st.slider("气温 (℃)", -10.0, 38.0, 20.0, 0.5)
        with c3:
            plane = st.selectbox("机型", sorted(r["df"]["机型"].unique()))
            weather = st.selectbox("天气", sorted(r["df"]["天气"].unique()))
            phase = st.selectbox("飞行阶段", sorted(r["df"]["飞行阶段"].unique()))

        row = pd.DataFrame([{
            "飞行距离_km": dist, "载重_kg": load_kg, "风速_m_s": wind, "气温_℃": temp,
            "机型": plane, "天气": weather, "飞行阶段": phase,
        }])
        pred = float(m.predict(row)[0])
        st.metric("预测油耗", f"{pred:.1f} L",
                  delta=f"{pred - r['df']['油耗_L'].mean():+.1f} L vs 全样本均值")
        st.success(f"按 7.8 元/L 估算，本次任务燃油成本约 **{pred * 7.8:,.0f} 元**（仅供演示）。")


# ----------------------------------------------------------------------------- 实验二：风险分级
@st.cache_resource(show_spinner=False)
def build_risk():
    df = load_risk().copy()
    num = ["飞行时长_min", "飞行高度_m", "飞行速度_m_s", "剩余电量_pct",
           "风速_m_s", "能见度_km"]
    cat = ["时段", "无人机型号", "任务类型", "空域类型"]
    for c in num:
        df[c] = df[c].fillna(df[c].median())
    for c in cat:
        df[c] = df[c].fillna(df[c].mode()[0])

    X = df[num + cat]
    y = df["风险标签"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pre = ColumnTransformer(
        [("num", StandardScaler(), num),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)]
    )

    lr = Pipeline([("pre", pre), ("model", LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42))])
    lr.fit(Xtr, ytr)
    plr = lr.predict(Xte)
    prob_lr = lr.predict_proba(Xte)[:, 1]

    lgbm = None
    plg = prob_lg = None
    if HAS_LGBM:
        lgbm = Pipeline([("pre", pre), ("model", LGBMClassifier(
            n_estimators=220, learning_rate=0.08, num_leaves=31,
            subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1))])
        sw = (ytr.value_counts(normalize=True).max() / ytr.value_counts(normalize=True)).to_dict()
        w = ytr.map(sw).values
        lgbm.fit(Xtr, ytr, model__sample_weight=w)
        plg = lgbm.predict(Xte)
        prob_lg = lgbm.predict_proba(Xte)[:, 1]

    # 四分类
    yl = df["风险等级"]
    le = LabelEncoder()
    yml = le.fit_transform(yl)
    Xtr4, Xte4, ytr4, yte4 = train_test_split(X, yml, test_size=0.2, random_state=42, stratify=yml)
    clf4 = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=3000,
                                                                class_weight="balanced"))])
    clf4.fit(Xtr4, ytr4)
    p4 = clf4.predict(Xte4)

    rows = []
    for nm, p, pr in [("逻辑回归", plr, prob_lr), ("LightGBM", plg, prob_lg)]:
        if p is None:
            continue
        rows.append({
            "模型": nm,
            "准确率": accuracy_score(yte, p),
            "精确率": (p[yte == 1] == 1).mean() if (yte == 1).sum() else 0,
            "召回率": recall_score(yte, p, zero_division=0),
            "F1": f1_score(yte, p, zero_division=0),
            "AUC": roc_auc_score(yte, pr),
        })

    fpr_l, tpr_l, _ = roc_curve(yte, prob_lr)
    curves = [("逻辑回归", fpr_l, tpr_l, roc_auc_score(yte, prob_lr))]
    if prob_lg is not None:
        fpr_g, tpr_g, _ = roc_curve(yte, prob_lg)
        curves.append(("LightGBM", fpr_g, tpr_g, roc_auc_score(yte, prob_lg)))

    fi = None
    if HAS_LGBM:
        names = (num + list(lgbm.named_steps["pre"]
                            .named_transformers_["cat"].get_feature_names_out(cat)))
        imp = lgbm.named_steps["model"].feature_importances_
        fi = pd.DataFrame({"特征": names, "重要性": imp}).sort_values("重要性", ascending=False)

    return {
        "df": df, "metrics": pd.DataFrame(rows), "lr": lr, "lgbm": lgbm,
        "yte": yte, "plr": plr, "plg": plg, "prob_lr": prob_lr, "prob_lg": prob_lg,
        "curves": curves,
        "fi": fi, "clf4": clf4, "le": le, "p4": p4, "yte4": yte4,
        "cat_report4": classification_report(yte4, p4, target_names=le.classes_,
                                             output_dict=True, zero_division=0),
        "num": num, "cat": cat,
    }


def page_risk():
    hero("🛡️", "无人机飞行风险分级", "依据飞行状态、气象、设备与空域信息识别高风险架次，支撑分级管控与预警。",
         "分类 · Classification")

    r = build_risk()
    df = r["df"]
    hud([("SAMPLES", f"{len(df):,}"), ("HIGH-RISK", f"{df['风险标签'].mean() * 100:.1f}%"),
         ("BEST AUC", f"{r['metrics']['AUC'].max():.4f}"), ("MODELS", f"{len(r['metrics'])}")])
    tab1, tab2, tab3, tab4 = st.tabs(["① 标签分布", "② 二分类对比", "③ 特征重要性 / 多分类",
                                      "④ 在线风险测算"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("样本数", f"{len(df):,}")
        rate = (df["风险标签"].mean()) * 100
        c2.metric("高风险占比", f"{rate:.1f}%")
        c3.metric("不平衡比", f"1 : {(100 - rate) / max(rate, 1e-6):.1f}")
        c4.metric("特征数", f"{df.shape[1] - 2}")
        left, right = st.columns(2)
        with left:
            vc = df["风险标签"].value_counts().rename({0: "安全", 1: "高风险"}).reset_index()
            vc.columns = ["标签", "数量"]
            fig = px.pie(vc, names="标签", values="数量", hole=0.5, title="风险标签分布",
                         color_discrete_sequence=COLORS, template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            vc = df["风险等级"].value_counts().reset_index()
            vc.columns = ["等级", "数量"]
            fig = px.bar(vc, x="等级", y="数量", color="等级", title="风险等级分布",
                         color_discrete_sequence=COLORS, template=PLOT_TEMPLATE)
            chart(fig)
        fig = px.box(df, x="风险等级", y="能见度_km", color="风险等级",
                     title="各风险等级下的能见度分布", color_discrete_sequence=COLORS,
                     template=PLOT_TEMPLATE)
        chart(fig)

    with tab2:
        mt = r["metrics"]
        st.dataframe(mt.style.format({k: "{:.4f}" for k in mt.columns if k != "模型"}),
                     width="stretch")
        cols = st.columns(len(mt))
        for i, (_, row) in enumerate(mt.iterrows()):
            cols[i].metric(f"{row['模型']} · F1", f"{row['F1']:.4f}", f"AUC {row['AUC']:.4f}")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for nm, fpr, tpr, auc in r["curves"]:
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} (AUC={auc:.3f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                     line=dict(dash="dash", color="gray"), name="随机基线"))
            fig.update_layout(title="ROC 曲线对比", xaxis_title="假正率 FPR",
                              yaxis_title="真正率 TPR", template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            p = r["plr"]
            cm = confusion_matrix(r["yte"], p)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=["预测安全", "预测高风险"], y=["实际安全", "实际高风险"],
                            title="逻辑回归混淆矩阵", template=PLOT_TEMPLATE)
            chart(fig)

        st.subheader("阈值策略：召回与误报的权衡")
        yte, prob = r["yte"], r["prob_lr"]
        prec, rec, thr = precision_recall_curve(yte, prob)
        left, right = st.columns([1.1, 1])
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                                     line=dict(color="#0f766e", width=3), name="PR 曲线"))
            fig.update_layout(title="逻辑回归 PR 曲线", xaxis_title="召回率 Recall",
                              yaxis_title="精确率 Precision", template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            rows_t = []
            for t in [0.30, 0.40, 0.50, 0.60, 0.70]:
                pred_t = (prob >= t).astype(int)
                rows_t.append({
                    "阈值": t,
                    "召回率": recall_score(yte, pred_t, zero_division=0),
                    "精确率": precision_score(yte, pred_t, zero_division=0),
                    "判定高风险": int(pred_t.sum()),
                    "漏报": int(((yte == 1) & (pred_t == 0)).sum()),
                })
            tt = pd.DataFrame(rows_t)
            st.dataframe(tt.style.format({"阈值": "{:.2f}", "召回率": "{:.3f}", "精确率": "{:.3f}"}),
                         width="stretch", hide_index=True)
            st.caption("阈值越低，越不容易漏掉高风险架次，但复核量随之上升；"
                       "实际业务按可承受的复核人力在 0.4~0.5 之间取值。")

        st.info("样本不平衡下以召回率为首要指标：宁可多报高风险复核，也不漏放。"
                "两类模型均设置了类别权重平衡。")

    with tab3:
        left, right = st.columns(2)
        with left:
            if r["fi"] is not None:
                fi = r["fi"].head(12).iloc[::-1]
                fig = px.bar(fi, x="重要性", y="特征", orientation="h",
                             title="LightGBM 特征重要性 Top12", color="重要性",
                             color_continuous_scale="Viridis", template=PLOT_TEMPLATE)
                chart(fig)
                st.dataframe(r["fi"].head(10).style.format({"重要性": "{:.4f}"}),
                             width="stretch")
            else:
                st.warning("未检测到 lightgbm，跳过该模块")
        with right:
            rep = r["cat_report4"]
            cls = [c for c in rep if c not in ("accuracy", "macro avg", "weighted avg")]
            rows = [{"等级": c, "精确率": rep[c]["precision"], "召回率": rep[c]["recall"],
                     "F1": rep[c]["f1-score"]} for c in cls]
            df4 = pd.DataFrame(rows)
            fig = px.bar(df4, x="等级", y=["精确率", "召回率", "F1"], barmode="group",
                         title="四分类（风险等级）各类指标", template=PLOT_TEMPLATE,
                         color_discrete_sequence=COLORS)
            chart(fig)
            st.metric("四分类总体准确率", f"{rep['accuracy']:.4f}")

    with tab4:
        st.markdown("填写架次信息，输出高风险概率与处置建议。")
        c1, c2, c3 = st.columns(3)
        with c1:
            dur = st.slider("飞行时长 (min)", 5, 40, 20)
            hgt = st.slider("飞行高度 (m)", 20, 300, 150, 5)
            spd = st.slider("飞行速度 (m/s)", 2.0, 25.0, 10.0, 0.5)
        with c2:
            bat = st.slider("剩余电量 (%)", 10, 100, 60)
            wind = st.slider("风速 (m/s)", 0.0, 22.0, 8.0, 0.5)
            vis = st.slider("能见度 (km)", 0.5, 15.0, 8.0, 0.5)
        with c3:
            period = st.selectbox("时段", sorted(df["时段"].unique()))
            model_t = st.selectbox("无人机型号", sorted(df["无人机型号"].unique()))
            task = st.selectbox("任务类型", sorted(df["任务类型"].unique()))
            air = st.selectbox("空域类型", sorted(df["空域类型"].unique()))

        row = pd.DataFrame([{
            "飞行时长_min": dur, "飞行高度_m": hgt, "飞行速度_m_s": spd,
            "剩余电量_pct": bat, "风速_m_s": wind, "能见度_km": vis,
            "时段": period, "无人机型号": model_t, "任务类型": task, "空域类型": air,
        }])
        model_name = st.radio("使用模型", ["逻辑回归", "LightGBM"] if HAS_LGBM else ["逻辑回归"],
                              horizontal=True)
        mdl = r["lr"] if model_name == "逻辑回归" else r["lgbm"]
        prob = float(mdl.predict_proba(row)[0][1])
        lvl = r["clf4"].predict(row)[0]
        level_name = r["le"].inverse_transform([int(lvl)])[0]

        c1, c2 = st.columns([1, 1])
        c1.metric("高风险概率", f"{prob * 100:.2f}%")
        c2.metric("风险等级判定", level_name)
        if prob > 0.65:
            st.error("建议：驳回起飞申请或要求更换机组、缩减载荷并改期。")
        elif prob > 0.4:
            st.warning("建议：加强全程监控，缩短航时并预留返航电量。")
        else:
            st.success("建议：可正常放行，保持常规监管频次。")


# ----------------------------------------------------------------------------- 实验三：轨迹分群
TRACK_NUM = ["轨迹长度_km", "平均速度_m_s", "最大高度_m", "转弯次数", "悬停占比", "轨迹直线度"]


@st.cache_resource(show_spinner=False)
def build_track():
    df = load_track().copy()
    X = SimpleImputer(strategy="mean").fit_transform(df[TRACK_NUM])
    df[TRACK_NUM] = X          # 缺失值用列均值填补，展示与建模口径一致
    Xs = StandardScaler().fit_transform(X)
    return {"df": df, "X": X, "Xs": Xs}


def name_clusters(mean: pd.DataFrame) -> dict[int, str]:
    """按簇心特征给簇做业务命名：远距高速 / 短距悬停 / 低速机动 / 常规巡航。"""
    n = len(mean)
    names: dict[int, str] = {}
    left = list(mean.index)
    if n == 2:
        c_long = mean["轨迹长度_km"].idxmax()
        names[c_long] = "长航程高速型"
        names[mean.index[0] if mean.index[0] != c_long else mean.index[1]] = "短航程高悬停型"
        return names
    c_long = mean["轨迹长度_km"].idxmax()
    names[c_long] = "长距离高速巡航型"
    left.remove(c_long)
    c_hover = mean.loc[left, "悬停占比"].idxmax()
    names[c_hover] = "短距离悬停型"
    left.remove(c_hover)
    if len(left) >= 2:
        c_turn = mean.loc[left, "转弯次数"].idxmax()
        names[c_turn] = "低速机动型"
        left.remove(c_turn)
    for i, c in enumerate(left):
        names[c] = "常规巡航型" if len(left) == 1 else f"常规巡航型{i + 1}"
    return names


@st.cache_resource(show_spinner=False)
def track_kmeans(k: int):
    d = build_track()
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(d["Xs"])
    return {"km": km, "sil": silhouette_score(d["Xs"], km.labels_),
            "db": davies_bouldin_score(d["Xs"], km.labels_),
            "ch": calinski_harabasz_score(d["Xs"], km.labels_)}


@st.cache_resource(show_spinner=False)
def track_anomaly():
    d = build_track()
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42).fit(d["Xs"])
    flag = iso.predict(d["Xs"])
    score = -iso.decision_function(d["Xs"])
    return {"flag": flag, "score": score}


def page_track():
    hero("🧭", "无人机轨迹分群", "按实验 3 任务链：K=2~6 试算肘部与轮廓系数，取 K=4 建模并做业务命名，"
         "再用 PCA 观察分离度、用孤立森林筛查异常轨迹。", "聚类 · Clustering")

    d = build_track()
    df, Xs = d["df"], d["Xs"]
    hud([("SAMPLES", f"{len(df):,}"), ("FEATURES", f"{len(TRACK_NUM)}"),
         ("K RANGE", "2–6"), ("SELECTED K", "4")])

    tab1, tab2, tab3, tab4 = st.tabs(
        ["① 特征概览", "② K 值选择（2–6）", "③ K-Means 与簇命名", "④ 异常检测（选做）"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("样本数", f"{len(df):,}")
        c2.metric("特征数", f"{len(TRACK_NUM)}")
        c3.metric("缺失填补", f"{int(load_track()[TRACK_NUM].isna().sum().sum())} 处")
        c4.metric("量纲", "已 Z-score")
        st.dataframe(load_track()[TRACK_NUM].describe().T.round(2).rename(
            columns={"mean": "均值", "std": "标准差", "min": "最小值",
                     "50%": "中位数", "max": "最大值"}), width="stretch")
        st.caption("六项特征量纲差异大（长度 1~120 km、比例型 0~1），先均值填补再做 Z-score，"
                   "否则欧氏距离会被长度与高度主导。飞行时段只用于解释，不参与聚类。")
        smp = df.sample(min(600, len(df)), random_state=1)
        fig = px.scatter_matrix(smp, dimensions=TRACK_NUM, height=820,
                                title="六维特征散点矩阵（抽样 600 条）",
                                color="飞行时段", color_discrete_sequence=COLORS)
        fig.update_traces(marker=dict(size=3, opacity=0.65), diagonal_visible=False)
        fig.update_layout(template=PLOT_TEMPLATE)
        chart(fig)

    with tab2:
        ks, sse, sil = list(range(2, 7)), [], []
        for k in ks:
            km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
            sse.append(km.inertia_)
            sil.append(silhouette_score(Xs, km.labels_))
        ktab = pd.DataFrame({"K 值": ks, "SSE": sse, "轮廓系数": sil})
        st.dataframe(ktab.style.format({"SSE": "{:.2f}", "轮廓系数": "{:.4f}"}),
                     width="stretch", hide_index=True)
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ks, y=sse, mode="lines+markers",
                                     line=dict(color="#0f766e", width=2.5), name="SSE"))
            fig.update_layout(title="肘部法：SSE 随 K 变化", xaxis_title="K",
                              yaxis_title="SSE", template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            fig = go.Figure(go.Bar(x=ks, y=sil, marker_color=COLORS[0],
                                   text=[f"{v:.3f}" for v in sil], textposition="outside"))
            fig.update_layout(title="轮廓系数随 K 变化", xaxis_title="K",
                              yaxis_title="轮廓系数", template=PLOT_TEMPLATE)
            chart(fig, show_legend=False)
        st.info("K 由 2 增至 3、4 时 SSE 分别下降 1696.75、613.46，之后每次只降 310.18、210.49，"
                "拐点落在 K=4；轮廓系数则由 0.4840 递减到 0.2098。K=2 指标最高，但只分出"
                "“短途高悬停 / 长距高速”两类，常规巡航与低速机动混在一起；K=4 虽降到 0.3058，"
                "四种模式各自可解释，因此选 K=4。")

    with tab3:
        k4 = track_kmeans(4)
        lab = k4["km"].labels_
        prof = df[TRACK_NUM].copy()
        prof["簇"] = lab
        mean = prof.groupby("簇")[TRACK_NUM].mean()
        size = prof.groupby("簇").size()
        names = name_clusters(mean)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("轮廓系数", f"{k4['sil']:.4f}")
        c2.metric("DB 指数（越小越好）", f"{k4['db']:.4f}")
        c3.metric("CH 指数（越大越好）", f"{k4['ch']:.1f}")
        c4.metric("簇数", "4")

        pca = PCA(n_components=2, random_state=42).fit(Xs)
        pcs = pca.transform(Xs)
        ev = pca.explained_variance_ratio_
        fdf = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1],
                            "簇": [names[c] for c in lab], "飞行时段": df["飞行时段"]})
        fig = px.scatter(fdf, x="PC1", y="PC2", color="簇", hover_data=["飞行时段"],
                         title=f"KMeans（K=4）PCA 投影（PC1 解释 {ev[0] * 100:.1f}%，"
                               f"PC2 解释 {ev[1] * 100:.1f}%）",
                         opacity=0.75, color_discrete_sequence=COLORS, template=PLOT_TEMPLATE)
        chart(fig)
        st.caption("簇 3 在 PC1 正向远端独立成团，簇 1 居中，簇 0 与簇 2 在负向一侧交叠；"
                   "分离度主要来自远距巡航簇，重叠区是轮廓系数只有 0.3058 的原因。")

        left, right = st.columns([1, 1.15])
        with left:
            fig = px.bar(x=[names[c] for c in size.index], y=size.values, text=size.values,
                         title="各簇样本规模", labels={"x": "簇", "y": "样本数"},
                         template=PLOT_TEMPLATE)
            fig.update_traces(marker_color=COLORS[0])
            chart(fig, show_legend=False)
        with right:
            z = (mean - mean.mean()) / mean.std(ddof=0)
            fig = go.Figure()
            for c in z.index:
                fig.add_trace(go.Scatterpolar(r=z.loc[c].values, theta=TRACK_NUM,
                                              fill="toself", name=f"{names[c]}（{size[c]} 条）"))
            fig.update_layout(title="各簇特征标准化画像",
                              polar=dict(radialaxis=dict(range=[-2, 2])),
                              template=PLOT_TEMPLATE)
            chart(fig)

        show = pd.concat([size.rename("样本数"), mean], axis=1)
        show.insert(0, "业务命名", [names[c] for c in show.index])
        st.dataframe(show.style.format(precision=3), width="stretch")
        st.markdown(
            "**簇画像**：短距离悬停型平均长度约 5.5 km、悬停占比 0.47，对应定点巡检与长时间待机；"
            "常规巡航型长度与速度居中、直线度较高，是日常航拍与巡查主力；低速机动型转弯次数最多、"
            "速度偏低，常见于复杂地形绕飞；长距离高速巡航型平均长度 60 km、速度 14 m/s、直线度 0.90，"
            "对应跨区物流与长航时测绘。"
        )

        st.subheader("四种算法对比（K=4）")
        algos = {
            "KMeans": KMeans(n_clusters=4, random_state=42, n_init=10),
            "层次聚类": AgglomerativeClustering(n_clusters=4),
            "Birch": Birch(n_clusters=4),
            "GMM": GaussianMixture(n_components=4, random_state=42, covariance_type="full"),
            "DBSCAN": DBSCAN(eps=1.2, min_samples=15),
        }
        rows = []
        for nm, algo in algos.items():
            lab_i = algo.fit_predict(Xs)
            uniq = len(set(lab_i) - {-1})
            noise = int((lab_i == -1).sum())
            if uniq < 2:
                rows.append({"算法": nm, "轮廓系数": np.nan, "DB 指数": np.nan,
                             "CH 指数": np.nan, "簇数": uniq, "噪声点": noise})
                continue
            mask = lab_i != -1
            rows.append({"算法": nm,
                         "轮廓系数": silhouette_score(Xs[mask], lab_i[mask]),
                         "DB 指数": davies_bouldin_score(Xs[mask], lab_i[mask]),
                         "CH 指数": calinski_harabasz_score(Xs[mask], lab_i[mask]),
                         "簇数": uniq, "噪声点": noise})
        mt = pd.DataFrame(rows)
        st.dataframe(mt.style.format({"轮廓系数": "{:.4f}", "DB 指数": "{:.4f}",
                                      "CH 指数": "{:.1f}"}, na_rep="—"),
                     width="stretch", hide_index=True)
        st.caption("GMM 轮廓系数最高（0.3611），适合边界重叠的分布；KMeans 的 DB 指数最低（1.3575）、"
                   "CH 最高（2303.4），簇内紧凑与簇间分离最稳。DBSCAN 在 eps=1.2、min_samples=15 下"
                   "只形成 1 个有效簇与 8 个噪声点，无法参与多簇比较，仅作参照。")

    with tab4:
        an = track_anomaly()
        flag, score = an["flag"], an["score"]
        dfx = df.copy()
        dfx["异常标记"] = np.where(flag == -1, "异常", "正常")
        dfx["异常得分"] = score
        n_an = int((flag == -1).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("异常轨迹", f"{n_an} 条", f"占比 {n_an / len(dfx) * 100:.1f}%")
        c2.metric("异常平均长度", f"{dfx.loc[flag == -1, '轨迹长度_km'].mean():.1f} km")
        c3.metric("异常平均高度", f"{dfx.loc[flag == -1, '最大高度_m'].mean():.0f} m")

        left, right = st.columns(2)
        with left:
            fig = px.scatter(dfx, x="轨迹长度_km", y="最大高度_m", color="异常标记",
                             title="轨迹长度 vs 最大高度（孤立森林标记）",
                             color_discrete_map={"正常": "#cbd5e1", "异常": "#ef4444"},
                             opacity=0.75, template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            f2 = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "标记": dfx["异常标记"]})
            fig = px.scatter(f2, x="PC1", y="PC2", color="标记",
                             title="PCA 投影上的异常点",
                             color_discrete_map={"正常": "#cbd5e1", "异常": "#ef4444"},
                             opacity=0.75, template=PLOT_TEMPLATE)
            chart(fig)

        st.dataframe(
            dfx.loc[flag == -1].sort_values("异常得分", ascending=False)
            [["轨迹长度_km", "平均速度_m_s", "最大高度_m", "转弯次数", "悬停占比",
              "轨迹直线度", "异常得分"]].head(12).style.format(precision=2),
            width="stretch",
        )
        st.markdown(
            "**异常模式解读**：近 120 km 且高速的多为偏航、跨区作业；接近 400 m 而悬停占比很低，"
            "提示违规升空；直线度接近 1 但速度、转弯异常，多为丢包或轨迹拼接错误；短距高悬停更像"
            "长时间待机或信号丢失。孤立森林按隔离路径长度打分，可先筛异常再聚类，避免极端轨迹"
            "把簇心拉偏。"
        )
        st.caption("参数：n_estimators=200、contamination=0.02；得分越高越异常。")


# ----------------------------------------------------------------------------- 实验四：故障诊断
@st.cache_resource(show_spinner=False)
def build_fault():
    df = load_fault().copy()
    num = ["电机温度_℃", "振动幅度_mm_s", "电池电压_V", "信号强度_dBm", "GPS精度_m"]
    cat = ["巡检环境", "机龄"]
    for c in num:
        df[c] = df[c].fillna(df[c].median())
    for c in cat:
        df[c] = df[c].fillna(df[c].mode()[0])

    X = df[num + cat]
    y = df["故障类型"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False), cat)])
    nb = Pipeline([("pre", pre), ("model", GaussianNB())]).fit(Xtr, ytr)
    pnb = nb.predict(Xte)

    svm = Pipeline([("pre", pre), ("model", SVC(kernel="rbf", C=1.0, gamma="scale",
                                                probability=True))]).fit(Xtr, ytr)
    psv = svm.predict(Xte)

    grid = GridSearchCV(
        Pipeline([("pre", pre), ("model", SVC(kernel="rbf", probability=True))]),
        {"model__C": [1, 10, 100], "model__gamma": ["scale", 0.01, 0.05]},
        cv=3, scoring="accuracy", n_jobs=-1,
    )
    grid.fit(Xtr, ytr)
    pbest = grid.predict(Xte)

    rows = [
        {"模型": "朴素贝叶斯", "准确率": accuracy_score(yte, pnb),
         "宏平均 F1": f1_score(yte, pnb, average="macro")},
        {"模型": "SVM(RBF)", "准确率": accuracy_score(yte, psv),
         "宏平均 F1": f1_score(yte, psv, average="macro")},
        {"模型": "SVM(网格调优)", "准确率": accuracy_score(yte, pbest),
         "宏平均 F1": f1_score(yte, pbest, average="macro")},
    ]
    return {
        "df": df, "num": num, "cat": cat, "y": y, "yte": yte,
        "metrics": pd.DataFrame(rows), "best": grid.best_estimator_,
        "best_params": grid.best_params_, "pnb": pnb, "psv": psv, "pbest": pbest,
        "cn": sorted(y.unique()),
        "rep_nb": classification_report(yte, pnb, output_dict=True, zero_division=0),
        "rep_best": classification_report(yte, pbest, output_dict=True, zero_division=0),
    }


def page_fault():
    hero("🔧", "巡检设备故障诊断", "依据机载传感器读数判别五类故障，对比朴素贝叶斯与调优 SVM，支撑维修决策。",
         "多分类 · Diagnosis")

    r = build_fault()
    df = r["df"]
    hud([("SAMPLES", f"{len(df):,}"), ("CLASSES", f"{len(r['cn'])}"),
         ("BEST ACC", f"{r['metrics']['准确率'].max():.4f}"),
         ("GRID", f"C={r['best_params'].get('model__C')}")])
    tab1, tab2, tab3 = st.tabs(["① 故障分布与特征差异", "② 模型对比", "③ 在线诊断"])

    with tab1:
        c1, c2 = st.columns([1, 1])
        with c1:
            vc = df["故障类型"].value_counts().reset_index()
            vc.columns = ["故障类型", "样本数"]
            fig = px.bar(vc, x="故障类型", y="样本数", color="故障类型", text="样本数",
                         title="五类故障样本分布", color_discrete_sequence=COLORS,
                         template=PLOT_TEMPLATE)
            fig.update_traces(textposition="outside")
            chart(fig)
        with c2:
            fig = px.box(df, x="故障类型", y="电机温度_℃", color="故障类型",
                         title="电机温度在各故障类型下的分布",
                         color_discrete_sequence=COLORS, template=PLOT_TEMPLATE)
            chart(fig)
        st.dataframe(df.groupby("故障类型")[r["num"]].mean().style.format(precision=2),
                     width="stretch")
        st.caption("特征均值差异明显：电机过热温度偏高、电池异常电压偏低、信号丢失信号强度弱、"
                   "GPS 漂移精度误差大，为分类提供了可分的空间。")

    with tab2:
        mt = r["metrics"]
        st.dataframe(mt.style.format({"准确率": "{:.4f}", "宏平均 F1": "{:.4f}"}),
                     width="stretch")
        p = r["best_params"]
        st.info(f"网格搜索最优参数：C = {p.get('model__C')}，gamma = {p.get('model__gamma')}")
        left, right = st.columns(2)
        with left:
            cm = confusion_matrix(r["yte"], r["pnb"], labels=r["cn"])
            fig = px.imshow(cm, x=r["cn"], y=r["cn"], text_auto=True,
                            color_continuous_scale="Oranges", title="朴素贝叶斯混淆矩阵",
                            template=PLOT_TEMPLATE)
            chart(fig)
        with right:
            cm2 = confusion_matrix(r["yte"], r["pbest"], labels=r["cn"])
            fig = px.imshow(cm2, x=r["cn"], y=r["cn"], text_auto=True,
                            color_continuous_scale="Greens", title="调优 SVM 混淆矩阵",
                            template=PLOT_TEMPLATE)
            chart(fig)

        fig = px.bar(mt, x="模型", y=["准确率", "宏平均 F1"], barmode="group",
                     title="模型性能对比", color_discrete_sequence=COLORS,
                     template=PLOT_TEMPLATE)
        chart(fig)

        rb = r["rep_best"]
        cls2 = [c for c in r["cn"]]
        cmp = pd.DataFrame([
            {"故障类型": c,
             "朴素贝叶斯 召回": r["rep_nb"][c]["recall"],
             "调优 SVM 召回": rb[c]["recall"],
             "调优 SVM F1": rb[c]["f1-score"],
             "测试样本": int(r["rep_nb"][c]["support"])}
            for c in cls2
        ])
        fig = px.bar(cmp, x="故障类型", y=["朴素贝叶斯 召回", "调优 SVM 召回"], barmode="group",
                     title="各类召回率：朴素贝叶斯 vs 调优 SVM",
                     color_discrete_sequence=["#94a3b8", "#0f766e"], template=PLOT_TEMPLATE)
        chart(fig)
        st.dataframe(cmp.style.format({"朴素贝叶斯 召回": "{:.3f}", "调优 SVM 召回": "{:.3f}",
                                       "调优 SVM F1": "{:.3f}"}), width="stretch", hide_index=True)

        st.warning("GPS 漂移类样本少、特征与其他类重叠度高，两类模型召回都偏低；"
                   "改进方向：过采样、增加差分/GPS 时序特征、代价敏感学习。")

    with tab3:
        st.markdown("输入实时传感器读数，给出故障判定与维修建议。")
        c1, c2, c3 = st.columns(3)
        with c1:
            t = st.slider("电机温度 (℃)", 25.0, 110.0, 65.0, 0.5)
            vib = st.slider("振动幅度 (mm/s)", 0.1, 3.0, 1.0, 0.01)
        with c2:
            volt = st.slider("电池电压 (V)", 18.0, 25.5, 22.0, 0.1)
            sig = st.slider("信号强度 (dBm)", -95.0, -40.0, -65.0, 1.0)
        with c3:
            gps = st.slider("GPS 精度 (m)", 0.3, 8.0, 1.5, 0.1)
            env = st.selectbox("巡检环境", sorted(df["巡检环境"].unique()))
            age = st.selectbox("机龄", sorted(df["机龄"].unique()))

        row = pd.DataFrame([{
            "电机温度_℃": t, "振动幅度_mm_s": vib, "电池电压_V": volt,
            "信号强度_dBm": sig, "GPS精度_m": gps, "巡检环境": env, "机龄": age,
        }])
        mdl_name = st.radio("诊断模型", ["调优 SVM", "朴素贝叶斯"], horizontal=True)
        mdl = r["best"] if mdl_name == "调优 SVM" else None
        if mdl is not None:
            pred = mdl.predict(row)[0]
            proba = mdl.predict_proba(row)[0]
            classes = mdl.named_steps["model"].classes_
        else:
            nb = build_fault_nb()
            pred = nb.predict(row)[0]
            proba = nb.predict_proba(row)[0]
            classes = nb.named_steps["model"].classes_

        conf = float(max(proba))
        c1, c2 = st.columns(2)
        c1.metric("诊断结果", str(pred), f"置信度 {conf * 100:.1f}%")
        c2.metric("模型", mdl_name)
        pr = pd.DataFrame({"故障类型": classes, "概率": proba}).sort_values("概率", ascending=False)
        fig = px.bar(pr, x="故障类型", y="概率", color="概率", color_continuous_scale="Reds",
                     title="各类概率分布", template=PLOT_TEMPLATE)
        chart(fig)
        advice = {
            "正常": "状态正常，按常规周期巡检。",
            "电机过热": "检查散热与轴承润滑，必要时降载运行。",
            "电池异常": "核查电芯一致性，安排电池更换并做充放电标定。",
            "信号丢失": "检查图传天线与频段干扰，调整飞行高度与站址。",
            "GPS漂移": "等待星历收敛，检查天线屏蔽与磁罗盘校准。",
        }
        st.info(f"维修建议：{advice.get(str(pred), '请交由专业工程师复核。')}")


@st.cache_resource(show_spinner=False)
def build_fault_nb():
    df = load_fault().copy()
    num = ["电机温度_℃", "振动幅度_mm_s", "电池电压_V", "信号强度_dBm", "GPS精度_m"]
    cat = ["巡检环境", "机龄"]
    for c in num:
        df[c] = df[c].fillna(df[c].median())
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False), cat)])
    Xtr, _, ytr, _ = train_test_split(df[num + cat], df["故障类型"], test_size=0.2,
                                     random_state=42, stratify=df["故障类型"])
    return Pipeline([("pre", pre), ("model", GaussianNB())]).fit(Xtr, ytr)


# ----------------------------------------------------------------------------- 总览
def page_home():
    st.markdown(
        '<div class="hero"><span class="chip">Overview · 总览</span>'
        "<h1>🛩️ 低空飞行智能数据分析系统</h1>"
        "<p>数据读取 → 预处理 → 建模 → 评估 → 在线预测 五步贯通，四个业务场景共用一套数据管线与可视化风格。</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    hud([("MODULES", "4"), ("SAMPLES", "10,700"), ("ALGORITHMS", "15+"),
         ("STATUS", "ONLINE")])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("油耗回归样本", "3,000")
    c2.metric("风险分级样本", "4,000")
    c3.metric("轨迹分群样本", "2,500")
    c4.metric("故障诊断样本", "1,200")

    st.subheader("模块一览")
    cards = [
        ("✈️ 油耗预测", "多元线性回归 + 5 折交叉验证，系数解释油耗影响因素",
         "线性回归 / Ridge / KNN / 决策树 / 随机森林", "🎯 R² 与在线油耗测算"),
        ("🛡️ 风险分级", "类别不平衡处理，逻辑回归与 LightGBM 对比，二分类 + 四分类",
         "LogisticRegression / LightGBM", "🛡️ 召回率优先的监管策略"),
        ("🧭 轨迹分群", "K=2~6 试算肘部与轮廓系数，取 K=4 分四类并业务命名",
         "KMeans / 层次 / Birch / GMM / DBSCAN + 孤立森林", "🧭 簇画像与异常轨迹筛查"),
        ("🔧 故障诊断", "五类故障识别，网格搜索调优 RBF-SVM 对比朴素贝叶斯",
         "GaussianNB / SVC(C, gamma)", "🔧 传感器阈值与维修建议"),
    ]
    for i in range(0, 4, 2):
        cols = st.columns(2)
        for j, (t, d, algo, out) in enumerate(cards[i:i + 2]):
            with cols[j]:
                with st.container(border=True):
                    st.markdown(f"### {t}")
                    st.write(d)
                    st.caption(f"算法：{algo}")
                    st.caption(f"产出：{out}")

    st.subheader("系统能力")
    caps = [
        ("统一数据管线", "四份数据同一套清洗规则：缺失填补、独热编码、标准化、8:2 分层划分，"
                     "换场景不改流程。"),
        ("多模型横向对比", "每个任务都保留基线模型与树模型/核方法对照，指标同表输出，避免只看单一分数。"),
        ("在线推理与解释", "训练好的管线直接承接滑块输入，输出预测值、概率、分档结论与可读的业务建议。"),
    ]
    cols = st.columns(3)
    for col, (t, d) in zip(cols, caps):
        with col:
            with st.container(border=True):
                st.markdown(f"### {t}")
                st.write(d)

    st.subheader("系统数据流")
    fig = go.Figure()
    nodes = ["原始数据", "缺失值/异常处理", "独热编码 + 标准化", "模型训练", "评估与可视化",
             "在线预测"]
    for i, n in enumerate(nodes):
        fig.add_trace(go.Scatter(x=[i], y=[0], mode="markers+text", text=[n],
                                 textposition=["bottom center"],
                                 marker=dict(size=46, color=COLORS[i % len(COLORS)],
                                             line=dict(width=1, color="white")),
                                 showlegend=False))
    for i in range(len(nodes) - 1):
        fig.add_annotation(x=i + 0.5, y=0, ax=i + 0.42, ay=0, xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=3,
                           arrowcolor="#94a3b8", arrowsize=1.4)
    fig.update_layout(height=220, xaxis=dict(visible=False, range=[-0.6, len(nodes) - 0.4]),
                      yaxis=dict(visible=False, range=[-0.6, 0.6]),
                      margin=dict(l=20, r=20, t=30, b=40), template=PLOT_TEMPLATE,
                      plot_bgcolor="white")
    chart(fig)

    st.subheader("模块对比")
    cmp = pd.DataFrame([
        {"模块": "油耗预测", "任务类型": "回归", "核心算法": "线性回归族", "关键指标": "R²、MAE、RMSE"},
        {"模块": "风险分级", "任务类型": "二分类 + 多分类", "核心算法": "逻辑回归、LightGBM",
         "关键指标": "精确率、召回率、F1、AUC"},
        {"模块": "轨迹分群", "任务类型": "无监督聚类", "核心算法": "KMeans 等五种",
         "关键指标": "轮廓系数、DB 指数、CH 指数"},
        {"模块": "故障诊断", "任务类型": "多分类", "核心算法": "GaussianNB、RBF-SVM",
         "关键指标": "准确率、宏平均 F1"},
    ])
    st.dataframe(cmp, width="stretch", hide_index=True)

    st.subheader("指标口径")
    kpi = pd.DataFrame([
        {"指标": "R²", "含义": "模型解释的方差比例，越接近 1 越好", "用于": "油耗回归"},
        {"指标": "MAE / RMSE", "含义": "平均绝对误差 / 均方根误差，单位与目标一致", "用于": "油耗回归"},
        {"指标": "召回率 Recall", "含义": "真实高风险中被成功识别的比例", "用于": "风险分级"},
        {"指标": "AUC", "含义": "正负样本排序能力，对阈值不敏感", "用于": "风险分级"},
        {"指标": "轮廓系数", "含义": "簇内紧密度与簇间分离度的综合，越接近 1 越好", "用于": "轨迹分群"},
        {"指标": "宏平均 F1", "含义": "各类 F1 的算术平均，小类表现同样计入", "用于": "故障诊断"},
    ])
    st.dataframe(kpi, width="stretch", hide_index=True)

    with st.expander("运行环境与技术栈"):
        st.markdown(
            "Python 3.12 · Streamlit 1.68 · pandas 2.2 · scikit-learn 1.4 · "
            "LightGBM 4.7 · Plotly 7.2 · NumPy 1.26 · pyarrow 14（兼容锁版）。"
            "全部为开源/免费组件，无付费模型与图床依赖；数据与模型均在本地运行，不上传外部服务。"
        )


# ----------------------------------------------------------------------------- 入口
def main():
    inject_css()
    st.sidebar.title("🛩️ 导航")
    st.sidebar.caption("低空飞行智能分析系统")
    page = st.sidebar.radio(
        "选择模块",
        ["总览", "油耗预测", "风险分级", "轨迹分群", "故障诊断"],
    )
    st.sidebar.divider()
    data_rows = ""
    for name, path in [("01 通航油耗", "01_fuel.csv"), ("02 飞行风险", "02_risk.csv"),
                       ("03 轨迹数据", "03_track.csv"), ("04 故障诊断", "04_fault.csv")]:
        ok = (DATA / path).exists()
        data_rows += (f'<div class="row"><span>{name}</span>'
                      f'<b>{"OK" if ok else "MISS"}</b></div>')
    st.sidebar.markdown(
        '<div class="sidepanel"><div class="k">DATA LINK</div>' + data_rows + "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        '<div class="sidepanel"><div class="k">SYSTEM</div>'
        '<div class="row"><span>模块</span><b>4</b></div>'
        '<div class="row"><span>样本</span><b>10,700</b></div>'
        '<div class="row"><span>引擎</span><b>sklearn</b></div>'
        '<div class="row"><span>版本</span><b>v1.2</b></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Streamlit · scikit-learn · LightGBM")

    if page == "总览":
        page_home()
    elif page == "油耗预测":
        page_fuel()
    elif page == "风险分级":
        page_risk()
    elif page == "轨迹分群":
        page_track()
    else:
        page_fault()


main()
