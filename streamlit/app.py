"""
Multi-Store Sales Forecasting Dashboard
Streamlit + FastAPI + XGBoost + Prophet + ARIMA + Ensemble
"""
import time
import random as rnd
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st

st.set_page_config(
    page_title="SalesForecast AI", page_icon="📈",
    layout="wide", initial_sidebar_state="expanded",
)

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from utils.api import (upload_dataset, list_datasets, get_dataset, delete_dataset,
                        create_forecast, list_forecasts, get_forecast,
                        get_forecast_status, delete_forecast, get_overview, health_check)
from utils.charts import (forecast_chart, multi_store_chart, metrics_radar,
                           feature_importance_chart, backtest_chart,
                           sales_trend_chart, decomposition_chart)

# ── CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Plus Jakarta Sans',sans-serif!important;}
.stApp{background:#020617;color:#e2e8f0;}
.metric-card{background:#131c30;border:1px solid rgba(30,58,95,.4);border-radius:14px;
  padding:18px 20px;text-align:center;border-top:3px solid;}
.mc-blue{border-top-color:#0ea5e9;} .mc-green{border-top-color:#10b981;}
.mc-violet{border-top-color:#8b5cf6;} .mc-amber{border-top-color:#f59e0b;}
.mc-rose{border-top-color:#f43f5e;}
.metric-label{font-size:10px;font-weight:700;color:#94a3b8;text-transform:uppercase;
  letter-spacing:.07em;margin-bottom:8px;}
.metric-value{font-size:28px;font-weight:800;color:#e2e8f0;line-height:1;margin-bottom:4px;}
.metric-sub{font-size:11px;color:#64748b;}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;}
.badge-completed,.badge-ready{background:rgba(16,185,129,.15);color:#34d399;border:1px solid rgba(16,185,129,.3);}
.badge-training,.badge-processing{background:rgba(245,158,11,.15);color:#fbbf24;border:1px solid rgba(245,158,11,.3);}
.badge-pending{background:rgba(100,116,139,.2);color:#94a3b8;border:1px solid rgba(100,116,139,.3);}
.badge-failed,.badge-error{background:rgba(244,63,94,.15);color:#fb7185;border:1px solid rgba(244,63,94,.3);}
.section-title{font-size:20px;font-weight:800;color:#e2e8f0;letter-spacing:-.02em;margin-bottom:4px;}
.section-sub{font-size:13px;color:#64748b;margin-bottom:20px;}
div.stButton>button{background:#10b981;color:#022c22;border:none;font-weight:700;
  border-radius:10px;transition:all .15s;}
div.stButton>button:hover{background:#059669;}
</style>
""", unsafe_allow_html=True)

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e2e8f0", family="Plus Jakarta Sans"),
    xaxis=dict(gridcolor="rgba(255,255,255,.06)", showgrid=True),
    yaxis=dict(gridcolor="rgba(255,255,255,.06)", showgrid=True),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10,r=10,t=40,b=10),
    hovermode="x unified",
)


def _generate_sample_csv() -> str:
    rows = []
    stores   = ["Store_A","Store_B","Store_C"]
    products = ["Electronics","Clothing","Food","Sports"]
    base_date = pd.Timestamp("2023-01-01")
    for day in range(365):
        date = base_date + pd.Timedelta(days=day)
        for store in stores:
            for product in products:
                rnd.seed(hash((day,store,product)) % 2**31)
                sales = round(
                    rnd.uniform(500,2000) *
                    (1.0 + 0.3 * {"Mon":0,"Tue":.1,"Wed":.05,"Thu":.1,"Fri":.4,"Sat":.8,"Sun":.6}
                     .get(date.strftime("%a"),0)) *
                    (1.0 + 0.5*(date.month in [11,12])), 2
                )
                rows.append({"date":str(date.date()),"store_id":store,"product":product,"sales":sales})
    return pd.DataFrame(rows).to_csv(index=False)


# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:12px 0 10px;border-bottom:1px solid rgba(30,58,95,.5);margin-bottom:14px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:34px;height:34px;border-radius:9px;
                background:linear-gradient(135deg,#10b981,#0ea5e9);
                display:flex;align-items:center;justify-content:center;font-size:17px;">📈</div>
            <div>
                <div style="font-weight:800;font-size:14px;color:#e2e8f0;">SalesForecast<span style="color:#10b981;">AI</span></div>
                <div style="font-size:10px;color:#475569;">Multi-Store System</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    api_ok = health_check()
    color  = "#34d399" if api_ok else "#f87171"
    st.markdown(f'<div style="font-size:12px;color:{color};margin-bottom:14px;">● API {"Connected" if api_ok else "Offline — start backend"}</div>', unsafe_allow_html=True)

    page = st.radio("Navigate", ["🏠 Overview","📁 Data Upload","🤖 Train Forecast","📊 Forecast Results","📈 Analytics"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;color:#475569;line-height:1.9;">
        <b style="color:#64748b;">Algorithms</b><br>
        ⚡ XGBoost · 🔮 Prophet<br>
        📉 ARIMA · 🌀 SARIMA · 🏆 Ensemble<br><br>
        <b style="color:#64748b;">Features</b><br>
        Multi-step forecasting<br>
        Store-level predictions<br>
        Calendar + lag features<br>
        Confidence intervals<br>
        Model comparison
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<div class="section-title">📈 Multi-Store Sales Forecasting</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Upload retail data → Train ML models → Multi-step predictions per store</div>', unsafe_allow_html=True)

    if not api_ok:
        st.error("⚠️ Backend API offline. Run: `cd backend && uvicorn app.main:app --reload --port 8000`")
        st.stop()

    try: ov = get_overview()
    except: ov = {}

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, (label,val,cls,sub) in zip([c1,c2,c3,c4,c5],[
        ("Datasets",         ov.get("total_datasets",0),       "mc-blue",   "uploaded"),
        ("Completed Jobs",   ov.get("completed_forecasts",0),  "mc-green",  "trained models"),
        ("Queued",           ov.get("pending_jobs",0),         "mc-amber",  "pending/training"),
        ("Best MAPE",        f"{round(ov.get('best_mape',0) or 0,1)}%" if ov.get('best_mape') else "—","mc-violet","lowest error"),
        ("ML Algorithms",    4,                                "mc-rose",   "XGB/Prophet/ARIMA/Ensemble"),
    ]):
        with col:
            st.markdown(f'<div class="metric-card {cls}"><div class="metric-label">{label}</div>'
                        f'<div class="metric-value">{val}</div><div class="metric-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🔄 Workflow")
    for col, (icon,title,desc) in zip(st.columns(5),[
        ("1️⃣","Upload CSV",  "Multi-store sales data with date + store + sales columns"),
        ("2️⃣","Auto-Process","Auto-detect columns, compute stats, extract store list"),
        ("3️⃣","Train Model", "XGBoost / Prophet / ARIMA / SARIMA / Ensemble"),
        ("4️⃣","View Forecast","Per-store predictions with confidence bands + backtest"),
        ("5️⃣","Export",      "Download predictions CSV or view in dashboard"),
    ]):
        with col:
            st.markdown(f'<div style="background:#131c30;border:1px solid rgba(30,58,95,.4);border-radius:12px;padding:14px;text-align:center;">'
                        f'<div style="font-size:22px;margin-bottom:5px;">{icon}</div>'
                        f'<div style="font-weight:700;font-size:12px;color:#e2e8f0;margin-bottom:3px;">{title}</div>'
                        f'<div style="font-size:10px;color:#64748b;">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🕐 Recent Jobs")
    try:
        jobs = list_forecasts()[:8]
        if jobs:
            st.dataframe(pd.DataFrame([{
                "ID":j["id"],"Name":j["name"],"Algorithm":j["algorithm"].upper(),
                "Status":j["status"],"Horizon":f"{j.get('horizon_days','?')}d",
                "Time(s)":j.get("training_time_s","—"),
            } for j in jobs]), use_container_width=True, hide_index=True)
        else:
            st.info("No forecast jobs yet — go to **Train Forecast** to start.")
    except: pass


# ═══════════════════════════════════════════════════════
# PAGE: DATA UPLOAD
# ═══════════════════════════════════════════════════════
elif page == "📁 Data Upload":
    st.markdown('<div class="section-title">📁 Upload Sales Data</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">CSV or Excel with date, store_id, product, sales columns</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["⬆️ Upload", "📋 Manage"])

    with tab1:
        with st.expander("📌 Expected Format"):
            st.markdown("""
| date | store_id | product | sales |
|------|----------|---------|-------|
| 2023-01-01 | Store_A | Electronics | 1250.50 |
| 2023-01-01 | Store_B | Clothing | 820.00 |
            """)
        st.download_button("📥 Download Sample CSV (3 stores · 365 days · 4 products)",
                           data=_generate_sample_csv(),
                           file_name="sample_sales_data.csv", mime="text/csv")
        st.markdown("---")
        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv","xlsx","xls"])
        name     = st.text_input("Dataset name (optional)")
        if uploaded and st.button("⬆️ Upload & Process", use_container_width=True):
            with st.spinner("Uploading..."):
                try:
                    res = upload_dataset(uploaded.read(), uploaded.name, name)
                    st.success(f"✅ Uploaded! Dataset ID: {res['id']} — processing in background")
                    time.sleep(1.5); st.rerun()
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    with tab2:
        if st.button("🔄 Refresh List"): st.rerun()
        try: datasets = list_datasets()
        except: datasets = []
        if not datasets:
            st.info("No datasets yet.")
        for d in datasets:
            status_cls = {"ready":"badge-ready","processing":"badge-processing","error":"badge-error"}.get(d["status"],"badge-pending")
            with st.expander(f"{d['name']}  —  {d['total_rows']:,} rows"):
                try:
                    full = get_dataset(d["id"])
                    c1,c2 = st.columns(2)
                    with c1:
                        dr = full.get("date_range") or {}
                        st.markdown(f"""
**Status:** `{full['status']}`  
**Rows:** {full['total_rows']:,}  
**Date:** {dr.get('start','?')} → {dr.get('end','?')} ({dr.get('days','?')} days)  
**Stores:** {len(full.get('stores') or [])}  
**Products:** {(full.get('stats') or {}).get('total_products','?')}
                        """)
                    with c2:
                        cm = full.get("column_map") or {}
                        st.markdown("**Column Mapping:**")
                        for role,col in cm.items():
                            st.markdown(f"- `{role}` → **{col}**")
                    ss = (full.get("stats") or {}).get("sales_stats",{})
                    if ss:
                        m1,m2,m3,m4 = st.columns(4)
                        m1.metric("Total",  f"${ss.get('total',0):,.0f}")
                        m2.metric("Daily Avg",f"${ss.get('mean',0):,.1f}")
                        m3.metric("Peak",   f"${ss.get('max',0):,.0f}")
                        m4.metric("Std Dev",f"${ss.get('std',0):,.1f}")
                    if st.button(f"🗑️ Delete", key=f"del_{d['id']}"):
                        delete_dataset(d["id"]); st.success("Deleted"); st.rerun()
                except Exception as e:
                    st.error(str(e))


# ═══════════════════════════════════════════════════════
# PAGE: TRAIN FORECAST
# ═══════════════════════════════════════════════════════
elif page == "🤖 Train Forecast":
    st.markdown('<div class="section-title">🤖 Train Forecast Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Configure algorithm, stores, horizon and launch background training</div>', unsafe_allow_html=True)

    try: datasets = [d for d in list_datasets() if d["status"]=="ready"]
    except: datasets = []

    if not datasets:
        st.warning("No ready datasets. Upload one first."); st.stop()

    col_cfg, col_res = st.columns([1,2])

    with col_cfg:
        st.markdown("#### ⚙️ Config")
        ds_opt = {f"{d['name']} ({d['total_rows']:,} rows)": d["id"] for d in datasets}
        ds_name= st.selectbox("Dataset", list(ds_opt.keys()))
        did    = ds_opt[ds_name]

        algo = st.selectbox("Algorithm", ["xgboost","prophet","arima","sarima","ensemble"],
            format_func=lambda x: {"xgboost":"⚡ XGBoost","prophet":"🔮 Prophet",
                "arima":"📉 ARIMA","sarima":"🌀 SARIMA","ensemble":"🏆 Ensemble"}[x])

        try:
            full_ds = get_dataset(did)
            stores  = full_ds.get("stores") or []
        except: stores = []

        freq    = st.selectbox("Frequency", ["D","W","ME"],
                               format_func=lambda x:{"D":"Daily","W":"Weekly","ME":"Monthly"}[x])
        horizon = st.slider("Horizon (days)", 7, 180, 30)
        job_name= st.text_input("Job name", placeholder=f"{algo} forecast {horizon}d")

        sel_stores = []
        if stores:
            sel_stores = st.multiselect(f"Stores ({len(stores)} available)", stores,
                                         default=stores[:min(3,len(stores))])

        with st.expander("🔧 Hyperparameters"):
            if algo == "xgboost":
                hp = {"n_estimators":st.slider("n_estimators",100,1000,500,50),
                      "learning_rate":st.slider("learning_rate",0.01,0.3,0.05,0.01),
                      "max_depth":st.slider("max_depth",3,10,6)}
            elif algo == "prophet":
                hp = {"changepoint_prior_scale":st.slider("changepoint_prior_scale",0.001,0.5,0.05,0.005),
                      "seasonality_mode":st.selectbox("seasonality_mode",["multiplicative","additive"])}
            elif algo in ("arima","sarima"):
                p,d,q = st.slider("p",0,5,2),st.slider("d",0,2,1),st.slider("q",0,5,2)
                hp = {"order":[p,d,q]}
                if algo=="sarima":
                    sp,sd,sq = st.slider("P",0,3,1),st.slider("D (seas.)",0,2,1),st.slider("Q (seas.)",0,3,1)
                    ss_val = st.selectbox("Seasonal period",[7,12,52])
                    hp["seasonal_order"]=[sp,sd,sq,ss_val]
            else:
                hp = {}

        launch = st.button("🚀 Launch Training", use_container_width=True)

    with col_res:
        st.markdown("#### 📊 Status")
        if launch:
            payload = {"dataset_id":did,"algorithm":algo,
                       "store_ids":sel_stores or None,"horizon_days":horizon,"freq":freq,
                       "hyperparams":hp or None,"name":job_name or None}
            with st.spinner("Launching..."):
                try:
                    res = create_forecast(payload)
                    st.session_state["last_job"] = res["job_id"]
                    st.success(f"✅ Job #{res['job_id']} queued!")
                except Exception as e:
                    st.error(f"Failed: {e}")

        if "last_job" in st.session_state:
            jid = st.session_state["last_job"]
            bar = st.progress(0, "Training...")
            status_ph = st.empty()
            for pct in range(1,101):
                try: s = get_forecast_status(jid); status = s["status"]
                except: break
                bar.progress(pct, f"Status: {status}")
                status_ph.info(f"**Job #{jid}** — `{status}`" +
                    (" ✅ Done! Go to Forecast Results →" if status=="completed" else "") +
                    (f" ❌ {s.get('error_msg','')}" if status=="failed" else ""))
                if status in ("completed","failed"): bar.progress(100); break
                time.sleep(2)
            if st.session_state.get("last_status") == "completed":
                st.balloons()

        st.markdown("#### 📋 All Jobs")
        try:
            jobs = list_forecasts()[:10]
            for j in jobs:
                cls = {"completed":"badge-completed","training":"badge-training",
                       "pending":"badge-pending","failed":"badge-failed"}.get(j["status"],"badge-pending")
                st.markdown(f'<div style="background:#131c30;border:1px solid rgba(30,58,95,.4);'
                            f'border-radius:9px;padding:10px 14px;margin-bottom:6px;'
                            f'display:flex;justify-content:space-between;align-items:center;">'
                            f'<div><span style="font-weight:700;color:#e2e8f0;">{j["name"]}</span><br>'
                            f'<span style="font-size:11px;color:#94a3b8;">{j["algorithm"].upper()} · {j.get("horizon_days","?")}d</span></div>'
                            f'<span class="badge {cls}">{j["status"]}</span></div>', unsafe_allow_html=True)
        except: pass


# ═══════════════════════════════════════════════════════
# PAGE: FORECAST RESULTS
# ═══════════════════════════════════════════════════════
elif page == "📊 Forecast Results":
    st.markdown('<div class="section-title">📊 Forecast Results</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Visualize forecasts, backtests, feature importances, and multi-store comparisons</div>', unsafe_allow_html=True)

    try: jobs = [j for j in list_forecasts() if j["status"]=="completed"]
    except: jobs = []

    if not jobs:
        st.info("No completed jobs yet. Train a model first."); st.stop()

    job_opts = {f"#{j['id']} — {j['name']} ({j['algorithm'].upper()})": j["id"] for j in jobs}
    sel_job  = st.selectbox("Select Job", list(job_opts.keys()))
    jid      = job_opts[sel_job]

    try: job = get_forecast(jid)
    except Exception as e: st.error(f"Could not load: {e}"); st.stop()

    results = job.get("results") or {}
    metrics = job.get("metrics") or {}
    fi      = job.get("feature_importance") or []
    algo    = job.get("algorithm","")
    keys    = list(results.keys())

    # Metrics row
    agg = metrics.get("aggregate",{})
    if agg:
        for col,(label,val,cls) in zip(st.columns(5),[
            ("MAE",   f"{agg.get('MAE','—')}",      "mc-blue"),
            ("RMSE",  f"{agg.get('RMSE','—')}",     "mc-violet"),
            ("MAPE",  f"{agg.get('MAPE','—')}%",    "mc-amber"),
            ("SMAPE", f"{agg.get('SMAPE','—')}%",   "mc-rose"),
            ("R²",    f"{agg.get('R2','—')}",        "mc-green"),
        ]):
            with col:
                st.markdown(f'<div class="metric-card {cls}"><div class="metric-label">{label}</div>'
                            f'<div class="metric-value" style="font-size:20px;">{val}</div></div>', unsafe_allow_html=True)
    st.markdown("---")

    if not keys: st.warning("No results."); st.stop()

    tab_fc, tab_bt, tab_fi, tab_multi, tab_cmp = st.tabs(
        ["📈 Forecast","🔁 Backtest","🌟 Feature Importance","🏪 Multi-Store","📊 Comparison"])

    with tab_fc:
        sel_k = st.selectbox("Store/Product", keys, key="fc_k")
        res   = results[sel_k]
        if "error" in res:
            st.error(res["error"])
        else:
            fc = pd.DataFrame(res.get("forecast",[]))
            bt = pd.DataFrame(res.get("backtest",[]))
            if not fc.empty:
                fc["ds"] = pd.to_datetime(fc["ds"])
                act = bt.rename(columns={"y_true":"y"}) if not bt.empty else pd.DataFrame(columns=["ds","y"])
                if not act.empty: act["ds"] = pd.to_datetime(act["ds"])
                st.plotly_chart(forecast_chart(act, fc, f"Forecast — {sel_k}", algo), use_container_width=True)
                c1,c2,c3 = st.columns(3)
                c1.metric("Total Forecast",    f"{fc['yhat'].sum():,.0f}")
                c2.metric("Daily Average",     f"{fc['yhat'].mean():,.1f}")
                c3.metric("Peak Day",          f"{fc['yhat'].max():,.0f}")
                st.download_button("📥 Download CSV", fc.to_csv(index=False),
                                   f"forecast_{jid}_{sel_k}.csv","text/csv")

    with tab_bt:
        sel_k = st.selectbox("Store/Product", keys, key="bt_k")
        res   = results[sel_k]
        bt    = pd.DataFrame(res.get("backtest",[]))
        if not bt.empty:
            bt["ds"] = pd.to_datetime(bt["ds"])
            st.plotly_chart(backtest_chart(bt, f"Backtest — {sel_k}"), use_container_width=True)
            bt["err"] = bt["y_pred"] - bt["y_true"]
            c1,c2 = st.columns(2)
            c1.metric("Mean Error (Bias)", f"{bt['err'].mean():+.2f}")
            c2.metric("Error Std",         f"{bt['err'].std():.2f}")
            try:
                hist_fig = ff.create_distplot([bt["err"].tolist()],["Error"],
                               bin_size=max(1,(bt["err"].max()-bt["err"].min())/30))
                hist_fig.update_layout(**LAYOUT, height=200)
                st.plotly_chart(hist_fig, use_container_width=True)
            except: pass
        else:
            st.info("No backtest data.")

    with tab_fi:
        if fi:
            st.plotly_chart(feature_importance_chart(fi), use_container_width=True)
            st.dataframe(pd.DataFrame(fi).head(20), use_container_width=True, hide_index=True)
        else:
            st.info("Feature importance not available for this algorithm.")

    with tab_multi:
        store_fc = {}
        for k,v in results.items():
            fc_data = v.get("forecast",[])
            if fc_data:
                df_fc = pd.DataFrame(fc_data)
                df_fc["ds"] = pd.to_datetime(df_fc["ds"])
                store_fc[k] = df_fc
        if store_fc:
            st.plotly_chart(multi_store_chart(store_fc,"Multi-Store Forecast"), use_container_width=True)
            summary = []
            for k,v in results.items():
                fc_data = v.get("forecast",[])
                if fc_data:
                    preds = [r["yhat"] for r in fc_data]
                    m     = v.get("metrics",{})
                    summary.append({"Store":k,"Total":round(sum(preds),1),
                                    "Avg/Day":round(sum(preds)/len(preds),1),
                                    "MAPE%":m.get("MAPE","—"),"R²":m.get("R2","—")})
            st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

    with tab_cmp:
        per_store = metrics.get("per_store",{})
        if per_store:
            df_cmp = pd.DataFrame([{"Store":k,**v} for k,v in per_store.items()])
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)
            if len(per_store) <= 6:
                st.plotly_chart(metrics_radar(per_store,"Per-Store Performance"), use_container_width=True)
        if algo == "ensemble":
            for k in keys[:1]:
                sub = results[k].get("sub_models",{})
                wts = results[k].get("weights",{})
                if sub:
                    fig = go.Figure()
                    colors = {"xgboost":"#f59e0b","prophet":"#8b5cf6","arima":"#f43f5e"}
                    for an, fc_data in sub.items():
                        df_s = pd.DataFrame(fc_data)
                        df_s["ds"] = pd.to_datetime(df_s["ds"])
                        fig.add_trace(go.Scatter(x=df_s["ds"],y=df_s["yhat"],
                            name=f"{an} (w={wts.get(an,0):.2f})",
                            line=dict(color=colors.get(an,"#fff"),width=2,dash="dash")))
                    ens = pd.DataFrame(results[k].get("forecast",[]))
                    ens["ds"] = pd.to_datetime(ens["ds"])
                    fig.add_trace(go.Scatter(x=ens["ds"],y=ens["yhat"],name="Ensemble",
                                             line=dict(color="#10b981",width=3)))
                    fig.update_layout(**LAYOUT, title=dict(text="Ensemble Sub-Models",font=dict(size=16)))
                    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ═══════════════════════════════════════════════════════
elif page == "📈 Analytics":
    st.markdown('<div class="section-title">📈 Sales Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Historical trends, seasonality decomposition, and store comparisons</div>', unsafe_allow_html=True)

    try: datasets = [d for d in list_datasets() if d["status"]=="ready"]
    except: datasets = []

    if not datasets: st.info("No ready datasets."); st.stop()

    ds_opts = {f"{d['name']} ({d['total_rows']:,} rows)": d["id"] for d in datasets}
    sel_n   = st.selectbox("Dataset", list(ds_opts.keys()))
    did     = ds_opts[sel_n]

    try:
        full    = get_dataset(did)
        filepath= full.get("filepath","")
        col_map = full.get("column_map") or {}

        # Load data via backend service
        be_path = os.path.join(os.path.dirname(__file__),"..","backend")
        sys.path.insert(0, be_path)
        os.chdir(be_path)

        from app.services.data_service import load_file, prepare_timeseries
        df_raw  = load_file(filepath)
        stores  = full.get("stores") or [None]

        c1,c2 = st.columns(2)
        with c1: sel_store = st.selectbox("Store", ["ALL"]+stores)
        with c2: freq_a = st.selectbox("Aggregation",["D","W","ME"],
                                        format_func=lambda x:{"D":"Daily","W":"Weekly","ME":"Monthly"}[x])

        ts = prepare_timeseries(df_raw, col_map,
                                None if sel_store=="ALL" else sel_store, None, freq_a)
        ts["ds"] = pd.to_datetime(ts["ds"])

        # Trend chart
        st.plotly_chart(sales_trend_chart(ts, f"Sales Trend — {sel_store}"), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(decomposition_chart(ts), use_container_width=True)
        with col2:
            ts["month"] = ts["ds"].dt.month
            mon_avg = ts.groupby("month")["y"].mean().reset_index()
            mon_avg.columns = ["Month","Avg Sales"]
            fig = px.bar(mon_avg, x="Month", y="Avg Sales",
                          color="Avg Sales", color_continuous_scale=[[0,"#1e3a5f"],[1,"#10b981"]])
            fig.update_layout(**LAYOUT, title=dict(text="Monthly Seasonality",font=dict(size=16)),
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        # Day-of-week heatmap
        ts["dow"] = ts["ds"].dt.day_name()
        ts["week"] = ts["ds"].dt.isocalendar().week.astype(int)
        dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        dow_avg = ts.groupby("dow")["y"].mean().reindex(dow_order).reset_index()
        dow_avg.columns = ["Day","Avg Sales"]
        fig2 = px.bar(dow_avg, x="Day", y="Avg Sales",
                       color="Avg Sales", color_continuous_scale=[[0,"#1e3a5f"],[1,"#f59e0b"]])
        fig2.update_layout(**LAYOUT, title=dict(text="Day-of-Week Pattern",font=dict(size=16)),
                           coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

        # Summary stats
        st.markdown("#### 📋 Statistics")
        ss = (full.get("stats") or {}).get("sales_stats",{})
        if ss:
            st.dataframe(pd.DataFrame([ss]).T.reset_index().rename(columns={"index":"Metric",0:"Value"}),
                         use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Analytics error: {e}")
        st.info("Tip: Make sure the backend is running and the filepath is accessible.")
