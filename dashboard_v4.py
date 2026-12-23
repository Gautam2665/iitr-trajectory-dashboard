import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

st.set_page_config(page_title="Phase 2/3 Multi-Route — Causal Validation Suite", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE3_CSV = os.path.join(BASE_DIR, "phase3_stacked_predictions.csv")
PHASE2_CSV = os.path.join(BASE_DIR, "step3_loor_predictions.csv")
DATA_CSV = PHASE3_CSV if os.path.exists(PHASE3_CSV) else PHASE2_CSV
MODEL_B_JSON = os.path.join(BASE_DIR, "model_b_causal_multiroute.json")

FEAT_B = [
    "rel_route_pos", "time_of_day_min", "sin_tod", "cos_tod", "dow",
    "hist_time_s", "hist_iqr_s", "hist_sample_count",
    "has_bus_stop", "dist_to_next_stop_m",
    "has_prev_bus", "prev_bus_bin_time_s",
    "entry_time_s", "entry_speed_kmph", "dist_from_entry_m",
    "entry_accel_mps2", "entry_speed_trend", "upstream_congestion_ratio", "probe_age_s",
    "has_traffic_signal", "is_flyover", "has_roundabout", "road_class",
]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_CSV)
    df["route_id"] = df["route_id"].astype(str)
    df["cross_timestamp"] = pd.to_datetime(df["cross_timestamp"])
    # Conformalized Quantile Calibration (CQR) for Phase 2 Model C
    s_c = np.maximum(df["pred_model_c_p10"] - df["true_time_s"], df["true_time_s"] - df["pred_model_c_p90"])
    q_c = float(np.quantile(s_c, 0.80))
    df["pred_model_c_p10_cal"] = np.clip(df["pred_model_c_p10"] - q_c, 5.5, 180.0)
    df["pred_model_c_p90_cal"] = np.clip(df["pred_model_c_p90"] + q_c, 5.5, 180.0)
    # CQR for Phase 3 Stacked (if present)
    if "stack_p10" in df.columns and "stack_p90" in df.columns:
        s_st = np.maximum(df["stack_p10"] - df["true_time_s"], df["true_time_s"] - df["stack_p90"])
        q_st = float(np.quantile(s_st, 0.80))
        df["stack_p10_cal"] = np.clip(df["stack_p10"] - q_st, 5.5, 180.0)
        df["stack_p90_cal"] = np.clip(df["stack_p90"] + q_st, 5.5, 180.0)
    return df


@st.cache_data
def load_feature_importance():
    if not os.path.exists(MODEL_B_JSON):
        return None
    m = xgb.XGBRegressor()
    m.load_model(MODEL_B_JSON)
    return pd.Series(m.feature_importances_, index=FEAT_B).sort_values(ascending=True)


df = load_data()
has_p3 = "dl_pred_s" in df.columns and "stack_p50" in df.columns

st.title("Phase 2 / 3 Multi-Route — Causal Validation Suite")
st.caption("16 Unseen Held-Out Routes | 4,934 Causal Gaps (56,455 Bins) | Comparing Hist Prior, XGBoost v3/v4, Model C (LGBM P50), Phase 3 Bi-GRU & Stacked")

# ===========================================================================
# GLOBAL SIDEBAR CONTROLS
# ===========================================================================
st.sidebar.header("Global Controls")
all_routes = sorted(df["route_id"].unique(), key=lambda x: int(x) if x.isdigit() else 9999)
route_choice = st.sidebar.selectbox("Select Held-Out Route (or All)", ["ALL (16 Routes)"] + all_routes)
route_df = df if route_choice.startswith("ALL") else df[df["route_id"] == route_choice]

use_cqr = st.sidebar.checkbox("Apply Conformal P10–P90 Calibration (80%)", value=True)
band_choices = ["Phase 2 Model C"] + (["Phase 3 Stacked"] if has_p3 else [])
band_src = st.sidebar.radio("Uncertainty Band Source:", band_choices)

if band_src == "Phase 3 Stacked" and has_p3:
    p10_col = "stack_p10_cal" if use_cqr else "stack_p10"
    p90_col = "stack_p90_cal" if use_cqr else "stack_p90"
    band_label = "Phase 3 Stacked P10–P90"
else:
    p10_col = "pred_model_c_p10_cal" if use_cqr else "pred_model_c_p10"
    p90_col = "pred_model_c_p90_cal" if use_cqr else "pred_model_c_p90"
    band_label = "Model C P10–P90"

show_model_b = st.sidebar.checkbox("Show Model B (XGBoost v4)", value=True)
show_p3 = st.sidebar.checkbox("Show Phase 3 Bi-GRU / Stacked", value=has_p3, disabled=not has_p3)

# ===========================================================================
# TOP KPI STRIP (ALL KEY MODELS)
# ===========================================================================
ov_base_mae = float(mean_absolute_error(route_df["true_time_s"], route_df["pred_baseline"]))
ov_c_mae = float(mean_absolute_error(route_df["true_time_s"], route_df["pred_model_c_p50"]))
ov_dl_mae = float(mean_absolute_error(route_df["true_time_s"], route_df["dl_pred_s"])) if has_p3 else np.nan
ov_st_mae = float(mean_absolute_error(route_df["true_time_s"], route_df["stack_p50"])) if has_p3 else np.nan
probe_pct = 100.0 * float(route_df["has_prev_bus"].mean())
cov_pct = 100.0 * float(((route_df["true_time_s"] >= route_df[p10_col]) & (route_df["true_time_s"] <= route_df[p90_col])).mean())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Model C (P50) MAE ★", f"{ov_c_mae:.3f} s", f"{((ov_c_mae - ov_base_mae)/ov_base_mae)*100:+.1f}% vs Hist", delta_color="inverse")
k2.metric("Phase 3 Bi-GRU MAE", f"{ov_dl_mae:.3f} s" if has_p3 else "—", f"{((ov_dl_mae - ov_base_mae)/ov_base_mae)*100:+.1f}% vs Hist" if has_p3 else "", delta_color="inverse")
k3.metric("Phase 3 Stacked MAE", f"{ov_st_mae:.3f} s" if has_p3 else "—", f"{((ov_st_mae - ov_base_mae)/ov_base_mae)*100:+.1f}% vs Hist" if has_p3 else "", delta_color="inverse")
k4.metric(f"{band_src} Coverage", f"{cov_pct:.1f}%", "Target: 80.0%")
k5.metric("Cross-Route Probe %", f"{probe_pct:.1f}%", f"{len(route_df):,} bins | {route_df['gap_id'].nunique():,} gaps")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Overview & Slices",
    "2. Time of Day (±15m)",
    "3. Why It Works (Probes & Tails)",
    "4. Gap Inspector + Map",
    "5. Phase 4 Live TomTom (21–22 Dec)",
])

# ===========================================================================
# TAB 1: OVERVIEW & SLICES
# ===========================================================================
with tab1:
    # Full 6-Model Summary Table
    st.subheader(f"All Models Summary — {route_choice}")
    summary_specs = [
        ("Baseline 0 (Hist Prior ±15m)", "pred_baseline"),
        ("Model A (Causal XGB v3)", "pred_model_a"),
        ("Model B (Causal XGB v4 + OSM)", "pred_model_b"),
        ("Model C (LGBM Quantile P50) ★", "pred_model_c_p50"),
    ]
    if has_p3:
        summary_specs += [
            ("Phase 3 Bi-GRU (Standalone)", "dl_pred_s"),
            ("Phase 3 Stacked (Bi-GRU → LGBM P50)", "stack_p50"),
        ]
    sum_rows = []
    for lbl, col in summary_specs:
        b_mae = float(mean_absolute_error(route_df["true_time_s"], route_df[col]))
        b_rmse = float(root_mean_squared_error(route_df["true_time_s"], route_df[col]))
        ts_mae = float(mean_absolute_error(route_df.groupby("gap_id")["true_time_s"].cumsum(), route_df.groupby("gap_id")[col].cumsum()))
        s_mae = float(mean_absolute_error(360.0 / route_df["true_time_s"], 360.0 / route_df[col]))
        sum_rows.append({
            "Model": lbl,
            "100m Bin MAE (s)": round(b_mae, 3),
            "Delta vs Hist": f"{((b_mae - ov_base_mae)/ov_base_mae)*100:+.2f}%",
            "100m Bin RMSE (s)": round(b_rmse, 3),
            "Boundary TS MAE (s)": round(ts_mae, 3),
            "Speed MAE (km/h)": round(s_mae, 3),
        })
    st.dataframe(pd.DataFrame(sum_rows), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        slices = [
            ("All Bins", route_df),
            ("Traffic Signals", route_df[route_df["has_traffic_signal"] == 1]),
            ("Flyovers", route_df[route_df["is_flyover"] == 1]),
            ("Roundabouts", route_df[route_df["has_roundabout"] == 1]),
            ("GTFS Bus Stops", route_df[route_df["has_bus_stop"] == 1]),
            ("Probe = 1 (Matched)", route_df[route_df["has_prev_bus"] == 1]),
            ("Probe = 0 (Unmatched)", route_df[route_df["has_prev_bus"] == 0]),
        ]
        s_names, b_maes, c_maes, mb_maes, dl_maes, st_maes, pct_gains = [], [], [], [], [], [], []
        for s_name, sdf in slices:
            if len(sdf) == 0:
                continue
            m0 = float(mean_absolute_error(sdf["true_time_s"], sdf["pred_baseline"]))
            mc = float(mean_absolute_error(sdf["true_time_s"], sdf["pred_model_c_p50"]))
            mb = float(mean_absolute_error(sdf["true_time_s"], sdf["pred_model_b"]))
            s_names.append(f"{s_name} (n={len(sdf):,})")
            b_maes.append(m0)
            mb_maes.append(mb)
            c_maes.append(mc)
            if has_p3:
                dl_maes.append(float(mean_absolute_error(sdf["true_time_s"], sdf["dl_pred_s"])))
                st_maes.append(float(mean_absolute_error(sdf["true_time_s"], sdf["stack_p50"])))
            pct_gains.append(f"{mc:.2f}s ({(mc - m0)/m0*100:+.1f}%)")

        fig_sl = go.Figure()
        fig_sl.add_trace(go.Bar(y=s_names, x=b_maes, name="Baseline 0 (Hist)", orientation="h", marker_color="#94A3B8"))
        if show_model_b:
            fig_sl.add_trace(go.Bar(y=s_names, x=mb_maes, name="Model B (XGB v4)", orientation="h", marker_color="#3B82F6"))
        if show_p3:
            fig_sl.add_trace(go.Bar(y=s_names, x=dl_maes, name="Phase 3 Bi-GRU", orientation="h", marker_color="#A855F7"))
            fig_sl.add_trace(go.Bar(y=s_names, x=st_maes, name="Phase 3 Stacked", orientation="h", marker_color="#F59E0B"))
        fig_sl.add_trace(go.Bar(y=s_names, x=c_maes, name="Model C (LGBM P50)", orientation="h", marker_color="#10B981", text=pct_gains, textposition="outside"))
        fig_sl.update_layout(
            title="Slice Win/Loss: 100m Bin MAE (s) — Lower is Better",
            barmode="group", xaxis_title="Bin MAE (s)", height=470,
            margin=dict(l=10, r=60, t=45, b=30), yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig_sl, use_container_width=True)

    with c_right:
        cal_rows = []
        for rid in all_routes:
            rdf = df[df["route_id"] == rid]
            cov = 100.0 * float(((rdf["true_time_s"] >= rdf[p10_col]) & (rdf["true_time_s"] <= rdf[p90_col])).mean())
            cal_rows.append({"route": f"Route {rid} (n={len(rdf):,})", "cov": cov})
        cal_df = pd.DataFrame(cal_rows).sort_values("cov", ascending=True)

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Bar(
            y=cal_df["route"], x=cal_df["cov"], orientation="h",
            marker_color=["#10B981" if v >= 74 else "#F59E0B" for v in cal_df["cov"]],
            text=[f"{v:.1f}%" for v in cal_df["cov"]], textposition="outside",
            name=band_label,
        ))
        fig_cal.add_vline(x=80.0, line_dash="dash", line_color="#FFD700", annotation_text="Target 80%")
        fig_cal.update_layout(
            title=f"{band_label} Coverage Across All 16 Held-Out Routes",
            xaxis_title="Coverage (%)", xaxis_range=[0, 105], height=470,
            margin=dict(l=10, r=40, t=45, b=30)
        )
        st.plotly_chart(fig_cal, use_container_width=True)

# ===========================================================================
# TAB 2: TIME OF DAY (±15M) + SPATIO-TEMPORAL HEATMAP
# ===========================================================================
with tab2:
    z1, z2, z3 = st.columns([1.4, 1.2, 1.2])
    with z1:
        peak_zoom = st.radio("Quick Zoom:", ["Full Day (06:00–22:00)", "Morning Peak (07:30–10:30)", "Evening Peak (17:00–20:30)"], horizontal=True)
    with z2:
        tod_metric = st.radio("Y-Axis Metric:", ["Speed (km/h)", "100m Bin Time (s)"], horizontal=True)
    with z3:
        tod_slice = st.selectbox("Slice Filter:", ["All Bins", "Traffic Signals", "Flyovers", "GTFS Bus Stops"])

    tdf = route_df.copy()
    if tod_slice == "Traffic Signals":
        tdf = tdf[tdf["has_traffic_signal"] == 1]
    elif tod_slice == "Flyovers":
        tdf = tdf[tdf["is_flyover"] == 1]
    elif tod_slice == "GTFS Bus Stops":
        tdf = tdf[tdf["has_bus_stop"] == 1]

    if peak_zoom.startswith("Morning"):
        m_min, m_max = 7 * 60 + 30, 10 * 60 + 30
    elif peak_zoom.startswith("Evening"):
        m_min, m_max = 17 * 60, 20 * 60 + 30
    else:
        m_min, m_max = 6 * 60, 22 * 60

    tdf["tod_5m"] = (tdf["time_of_day_min"] // 5) * 5
    tdf = tdf[(tdf["tod_5m"] >= m_min) & (tdf["tod_5m"] <= m_max)]
    tdf["err_hist"] = np.abs(tdf["true_time_s"] - tdf["pred_baseline"])
    tdf["err_c"] = np.abs(tdf["true_time_s"] - tdf["pred_model_c_p50"])
    if has_p3:
        tdf["err_dl"] = np.abs(tdf["true_time_s"] - tdf["dl_pred_s"])
        tdf["err_st"] = np.abs(tdf["true_time_s"] - tdf["stack_p50"])

    if len(tdf) > 0:
        agg_dict = dict(
            act=("true_time_s", "median"),
            hist=("hist_time_s", "median"),
            p50=("pred_model_c_p50", "median"),
            mae_h=("err_hist", "mean"),
            mae_c=("err_c", "mean"),
            n=("true_time_s", "size"),
        )
        if has_p3:
            agg_dict["dl"] = ("dl_pred_s", "median")
            agg_dict["st"] = ("stack_p50", "median")
            agg_dict["mae_dl"] = ("err_dl", "mean")
            agg_dict["mae_st"] = ("err_st", "mean")

        agg = tdf.groupby("tod_5m").agg(**agg_dict).reset_index().sort_values("tod_5m")
        agg["hhmm"] = agg["tod_5m"].apply(lambda m: f"{int(m // 60):02d}:{int(m % 60):02d}")

        def conv(s):
            return 360.0 / s if tod_metric == "Speed (km/h)" else s

        tc1, tc2 = st.columns(2)
        with tc1:
            fig_tod = go.Figure()
            fig_tod.add_trace(go.Bar(x=agg["hhmm"], y=agg["n"], name="Sample Count (n)", yaxis="y2", marker_color="rgba(148,163,184,0.20)"))
            fig_tod.add_trace(go.Scatter(x=agg["hhmm"], y=conv(agg["hist"]), mode="lines", name="Hist Prior (±15m)", line=dict(color="#9aa0a6", dash="dash", width=2)))
            fig_tod.add_trace(go.Scatter(x=agg["hhmm"], y=conv(agg["act"]), mode="lines+markers", name="Actual Median", line=dict(color="#FFD700", width=2.5), marker=dict(size=4), customdata=agg["n"], hovertemplate="%{x}<br>Actual: %{y:.2f}<br>n=%{customdata}<extra></extra>"))
            fig_tod.add_trace(go.Scatter(x=agg["hhmm"], y=conv(agg["p50"]), mode="lines", name="Model C (P50)", line=dict(color="#10B981", width=2.2)))
            if show_p3:
                fig_tod.add_trace(go.Scatter(x=agg["hhmm"], y=conv(agg["dl"]), mode="lines", name="Phase 3 Bi-GRU", line=dict(color="#A855F7", dash="dashdot", width=1.8)))
                fig_tod.add_trace(go.Scatter(x=agg["hhmm"], y=conv(agg["st"]), mode="lines", name="Phase 3 Stacked", line=dict(color="#F59E0B", width=1.8)))
            fig_tod.update_layout(
                title=f"{tod_metric} & Bucket Count (n) by Time of Day",
                xaxis_title="Time (IST)", yaxis_title=tod_metric,
                yaxis2=dict(title="Count (n)", overlaying="y", side="right", showgrid=False),
                height=370, margin=dict(t=40, b=30)
            )
            st.plotly_chart(fig_tod, use_container_width=True)

        with tc2:
            fig_mae = go.Figure()
            fig_mae.add_trace(go.Scatter(x=agg["hhmm"], y=agg["mae_h"], mode="lines", name="Baseline 0 MAE", line=dict(color="#9aa0a6", dash="dash", width=2)))
            fig_mae.add_trace(go.Scatter(
                x=agg["hhmm"], y=agg["mae_c"], mode="lines", name="Model C (P50) MAE",
                line=dict(color="#10B981", width=2.5), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.14)"
            ))
            if show_p3:
                fig_mae.add_trace(go.Scatter(x=agg["hhmm"], y=agg["mae_dl"], mode="lines", name="Phase 3 Bi-GRU MAE", line=dict(color="#A855F7", dash="dashdot", width=1.8)))
                fig_mae.add_trace(go.Scatter(x=agg["hhmm"], y=agg["mae_st"], mode="lines", name="Phase 3 Stacked MAE", line=dict(color="#F59E0B", width=1.8)))
            fig_mae.update_layout(title="Bin MAE (s) by Time of Day (Lower = Better)", xaxis_title="Time (IST)", yaxis_title="Bin MAE (s)", height=370, margin=dict(t=40, b=30))
            st.plotly_chart(fig_mae, use_container_width=True)

        if route_choice.startswith("ALL"):
            st.info("Select a specific route in the sidebar to view its Chainage (km) × Time-of-Day Spatio-Temporal Speed Heatmap.")
        else:
            hm_opts = {"Model C (P50)": "pred_model_c_p50"}
            if has_p3:
                hm_opts["Phase 3 Bi-GRU"] = "dl_pred_s"
                hm_opts["Phase 3 Stacked"] = "stack_p50"
            hm_choice = st.selectbox("Compare Actual Heatmap Against:", list(hm_opts.keys()))

            hdf = tdf.copy()
            hdf["tod_15m"] = (hdf["time_of_day_min"] // 15) * 15
            hdf["hhmm15"] = hdf["tod_15m"].apply(lambda m: f"{int(m // 60):02d}:{int(m % 60):02d}")
            hdf["km_bin"] = (hdf["bin_start_m"] // 500) * 0.5
            hdf["v_act"] = 360.0 / hdf["true_time_s"]
            hdf["v_pred"] = 360.0 / hdf[hm_opts[hm_choice]]

            piv_a = hdf.pivot_table(index="hhmm15", columns="km_bin", values="v_act", aggfunc="median")
            piv_p = hdf.pivot_table(index="hhmm15", columns="km_bin", values="v_pred", aggfunc="median")

            hc1, hc2 = st.columns(2)
            with hc1:
                st.plotly_chart(go.Figure(data=go.Heatmap(
                    z=piv_a.values, x=[f"{c:.1f}" for c in piv_a.columns], y=piv_a.index,
                    colorscale="RdYlGn", zmin=5, zmax=40, colorbar=dict(title="km/h")
                )).update_layout(title=f"Route {route_choice} — Actual Speed Heatmap", xaxis_title="Chainage (km)", yaxis_title="Time (IST)", height=360), use_container_width=True)
            with hc2:
                st.plotly_chart(go.Figure(data=go.Heatmap(
                    z=piv_p.values, x=[f"{c:.1f}" for c in piv_p.columns], y=piv_p.index,
                    colorscale="RdYlGn", zmin=5, zmax=40, colorbar=dict(title="km/h")
                )).update_layout(title=f"Route {route_choice} — {hm_choice} Heatmap", xaxis_title="Chainage (km)", yaxis_title="Time (IST)", height=360), use_container_width=True)

# ===========================================================================
# TAB 3: WHY IT WORKS (PROBES, RESIDUAL TAILS & UNCERTAINTY)
# ===========================================================================
with tab3:
    w1, w2 = st.columns(2)
    with w1:
        fig_res = go.Figure()
        fig_res.add_trace(go.Histogram(x=np.clip((route_df["pred_baseline"] - route_df["true_time_s"]).to_numpy(), -40, 40), nbinsx=60, name="Baseline 0", opacity=0.35, marker_color="#94A3B8", histnorm="percent"))
        if show_model_b:
            fig_res.add_trace(go.Histogram(x=np.clip((route_df["pred_model_b"] - route_df["true_time_s"]).to_numpy(), -40, 40), nbinsx=60, name="Model B (L2 XGB)", opacity=0.35, marker_color="#3B82F6", histnorm="percent"))
        fig_res.add_trace(go.Histogram(x=np.clip((route_df["pred_model_c_p50"] - route_df["true_time_s"]).to_numpy(), -40, 40), nbinsx=60, name="Model C (P50)", opacity=0.45, marker_color="#10B981", histnorm="percent"))
        if show_p3:
            fig_res.add_trace(go.Histogram(x=np.clip((route_df["dl_pred_s"] - route_df["true_time_s"]).to_numpy(), -40, 40), nbinsx=60, name="Phase 3 Bi-GRU", opacity=0.35, marker_color="#A855F7", histnorm="percent"))
            fig_res.add_trace(go.Histogram(x=np.clip((route_df["stack_p50"] - route_df["true_time_s"]).to_numpy(), -40, 40), nbinsx=60, name="Phase 3 Stacked", opacity=0.35, marker_color="#F59E0B", histnorm="percent"))
        fig_res.add_vline(x=0, line_dash="dash", line_color="#FFD700")
        fig_res.update_layout(title="Residual Error (Predicted − Actual s): L1/P50 vs. L2 & Bi-GRU", barmode="overlay", xaxis_title="Error (s)", yaxis_title="% of Bins", height=370, margin=dict(t=45, b=30))
        st.plotly_chart(fig_res, use_container_width=True)

    with w2:
        bins_age = [0, 180, 360, 600, 900, 1200, 2000]
        labels_age = ["1–3 min", "3–6 min", "6–10 min", "10–15 min", "15–20 min", "No Probe"]
        padf = route_df.copy()
        padf["age_bucket"] = pd.cut(padf["probe_age_s"], bins=bins_age, labels=labels_age, include_lowest=True)
        padf["err_c"] = np.abs(padf["true_time_s"] - padf["pred_model_c_p50"])
        padf["err_h"] = np.abs(padf["true_time_s"] - padf["pred_baseline"])
        p_agg_dict = dict(mae_c=("err_c", "mean"), mae_h=("err_h", "mean"))
        if has_p3:
            padf["err_dl"] = np.abs(padf["true_time_s"] - padf["dl_pred_s"])
            padf["err_st"] = np.abs(padf["true_time_s"] - padf["stack_p50"])
            p_agg_dict["mae_dl"] = ("err_dl", "mean")
            p_agg_dict["mae_st"] = ("err_st", "mean")
        p_agg = padf.groupby("age_bucket", observed=False).agg(**p_agg_dict).reset_index()

        fig_age = go.Figure()
        fig_age.add_trace(go.Scatter(x=p_agg["age_bucket"].astype(str), y=p_agg["mae_h"], mode="lines+markers", name="Hist Prior MAE", line=dict(color="#94A3B8", dash="dash")))
        fig_age.add_trace(go.Scatter(x=p_agg["age_bucket"].astype(str), y=p_agg["mae_c"], mode="lines+markers", name="Model C MAE", line=dict(color="#10B981", width=2.5)))
        if show_p3:
            fig_age.add_trace(go.Scatter(x=p_agg["age_bucket"].astype(str), y=p_agg["mae_dl"], mode="lines+markers", name="Phase 3 Bi-GRU MAE", line=dict(color="#A855F7", dash="dashdot")))
            fig_age.add_trace(go.Scatter(x=p_agg["age_bucket"].astype(str), y=p_agg["mae_st"], mode="lines+markers", name="Phase 3 Stacked MAE", line=dict(color="#F59E0B")))
        fig_age.update_layout(title="Probe Age Decay Curve: Fresh Cross-Route Probes vs. Stale", xaxis_title="Probe Age Bucket", yaxis_title="Bin MAE (s)", height=370, margin=dict(t=45, b=30))
        st.plotly_chart(fig_age, use_container_width=True)

    w3, w4 = st.columns(2)
    with w3:
        udf = route_df.copy()
        udf["spread_s"] = udf[p90_col] - udf[p10_col]
        udf["abs_err"] = np.abs(udf["true_time_s"] - (udf["stack_p50"] if (band_src == "Phase 3 Stacked" and has_p3) else udf["pred_model_c_p50"]))
        u_agg = udf.groupby("dist_from_entry_m")[["spread_s", "abs_err"]].mean().reset_index()

        fig_bw = go.Figure()
        fig_bw.add_trace(go.Scatter(x=u_agg["dist_from_entry_m"], y=u_agg["spread_s"], mode="lines+markers", name=f"Mean {band_label} Spread (s)", line=dict(color="#10B981", width=2.5)))
        fig_bw.add_trace(go.Scatter(x=u_agg["dist_from_entry_m"], y=u_agg["abs_err"], mode="lines+markers", name="Actual |Error| (s)", line=dict(color="#FFD700", width=2)))
        fig_bw.update_layout(title=f"Uncertainty Spread ({band_label}) vs. Blackout Distance", xaxis_title="Distance From P_start (m)", yaxis_title="Seconds", height=360, margin=dict(t=45, b=30))
        st.plotly_chart(fig_bw, use_container_width=True)

    with w4:
        imp = load_feature_importance()
        if imp is not None:
            top_imp = imp.tail(12)
            fig_imp = go.Figure(go.Bar(y=top_imp.index, x=top_imp.values, orientation="h", marker_color="#3B82F6"))
            fig_imp.update_layout(title="Top 12 Feature Importances (Multi-Route Model B)", xaxis_title="Importance", height=360, margin=dict(t=45, b=30))
            st.plotly_chart(fig_imp, use_container_width=True)

# ===========================================================================
# TAB 4: SINGLE-GAP INSPECTOR + PYDECK MAP
# ===========================================================================
with tab4:
    only_osm = st.sidebar.checkbox("Only Signal / Flyover Gaps", value=False)

    gap_meta = (
        route_df.groupby("gap_id")
        .agg(
            route_id=("route_id", "first"),
            bins=("bin_start_m", "count"),
            start_m=("bin_start_m", "min"),
            signals=("has_traffic_signal", "sum"),
            flyovers=("is_flyover", "sum"),
            probes=("has_prev_bus", "sum"),
            base_mae=("pred_baseline", lambda x: mean_absolute_error(route_df.loc[x.index, "true_time_s"], x)),
            c_mae=("pred_model_c_p50", lambda x: mean_absolute_error(route_df.loc[x.index, "true_time_s"], x)),
        )
        .reset_index()
    )
    gap_meta["c_gain_s"] = gap_meta["base_mae"] - gap_meta["c_mae"]
    cand_gaps = gap_meta[(gap_meta["signals"] > 0) | (gap_meta["flyovers"] > 0)] if only_osm else gap_meta
    if len(cand_gaps) == 0:
        cand_gaps = gap_meta
    cand_gaps = cand_gaps.sort_values("c_gain_s", ascending=False).head(300)

    gap_labels = {
        int(r["gap_id"]): (
            f"Route {r['route_id']} | Gap #{int(r['gap_id'])} | {int(r['start_m'])}m (+{int(r['bins']*100)}m) "
            f"| Sig:{int(r['signals'])} Fly:{int(r['flyovers'])} Prb:{int(r['probes'])} | Gain:{r['c_gain_s']:+.2f}s"
        )
        for _, r in cand_gaps.iterrows()
    }
    selected_gid = st.sidebar.selectbox("Select Held-Out Gap (Top 300 by Gain)", list(gap_labels.keys()), format_func=lambda k: gap_labels[k])

    g = route_df[route_df["gap_id"] == selected_gid].sort_values("bin_start_m").copy()
    g["cum_true"] = g["true_time_s"].cumsum()
    g["cum_base"] = g["pred_baseline"].cumsum()
    g["cum_b"] = g["pred_model_b"].cumsum()
    g["cum_c_p50"] = g["pred_model_c_p50"].cumsum()
    g["cum_c_p10"] = g[p10_col].cumsum()
    g["cum_c_p90"] = g[p90_col].cumsum()

    g["v_true"] = np.round(360.0 / g["true_time_s"], 2)
    g["v_base"] = np.round(360.0 / g["pred_baseline"], 2)
    g["v_b"] = np.round(360.0 / g["pred_model_b"], 2)
    g["v_c_p50"] = np.round(360.0 / g["pred_model_c_p50"], 2)
    g["v_dl"] = np.round(360.0 / g["dl_pred_s"], 2) if has_p3 else np.nan
    g["v_st"] = np.round(360.0 / g["stack_p50"], 2) if has_p3 else np.nan
    g["v_c_low"] = np.round(360.0 / g[p90_col], 2)
    g["v_c_high"] = np.round(360.0 / g[p10_col], 2)

    col_ts, col_sp = st.columns(2)
    with col_ts:
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_c_p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_c_p10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.20)", name=band_label))
        fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_true"], mode="lines+markers", name="Actual", line=dict(color="#FFD700", width=3)))
        fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_base"], mode="lines", name="Hist Prior", line=dict(color="#94A3B8", dash="dash")))
        fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_c_p50"], mode="lines+markers", name="Model C (P50)", line=dict(color="#10B981", width=2.5)))
        if show_model_b:
            fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["cum_b"], mode="lines", name="Model B (XGB v4)", line=dict(color="#3B82F6", dash="dot")))
        if show_p3:
            fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["dl_pred_s"].cumsum(), mode="lines", name="Phase 3 Bi-GRU", line=dict(color="#A855F7", dash="dashdot", width=2)))
            fig_ts.add_trace(go.Scatter(x=g["bin_start_m"], y=g["stack_p50"].cumsum(), mode="lines", name="Phase 3 Stacked", line=dict(color="#F59E0B", width=2)))
        fig_ts.update_layout(title="Time–Space Rollout (Cumulative Seconds)", xaxis_title="Chainage (m)", yaxis_title="Elapsed Time (s)", height=380, margin=dict(t=40, b=30))
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_sp:
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_c_high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_c_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.20)", name=band_label))
        fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_true"], mode="lines+markers", name="Actual", line=dict(color="#FFD700", width=3)))
        fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_base"], mode="lines", name="Hist Prior", line=dict(color="#94A3B8", dash="dash")))
        fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_c_p50"], mode="lines+markers", name="Model C (P50)", line=dict(color="#10B981", width=2.5)))
        if show_model_b:
            fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_b"], mode="lines", name="Model B (XGB v4)", line=dict(color="#3B82F6", dash="dot")))
        if show_p3:
            fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_dl"], mode="lines", name="Phase 3 Bi-GRU", line=dict(color="#A855F7", dash="dashdot", width=2)))
            fig_sp.add_trace(go.Scatter(x=g["bin_start_m"], y=g["v_st"], mode="lines", name="Phase 3 Stacked", line=dict(color="#F59E0B", width=2)))
        sig_g = g[g["has_traffic_signal"] == 1]
        if len(sig_g) > 0:
            fig_sp.add_trace(go.Scatter(x=sig_g["bin_start_m"], y=sig_g["v_c_p50"], mode="markers", name="OSM Signal", marker=dict(symbol="diamond", size=11, color="#EF4444")))
        fly_g = g[g["is_flyover"] == 1]
        if len(fly_g) > 0:
            fig_sp.add_trace(go.Scatter(x=fly_g["bin_start_m"], y=fly_g["v_c_p50"], mode="markers", name="OSM Flyover", marker=dict(symbol="star", size=11, color="#A855F7")))
        stop_g = g[g["has_bus_stop"] == 1]
        if len(stop_g) > 0:
            fig_sp.add_trace(go.Scatter(x=stop_g["bin_start_m"], y=stop_g["v_c_p50"], mode="markers", name="GTFS Stop", marker=dict(symbol="triangle-up", size=11, color="#F59E0B")))
        fig_sp.update_layout(title="Speed Profile (km/h) with Signals, Flyovers & Stops", xaxis_title="Chainage (m)", yaxis_title="Speed (km/h)", height=380, margin=dict(t=40, b=30))
        st.plotly_chart(fig_sp, use_container_width=True)

    map_df = g.dropna(subset=["snapped_lat", "snapped_lon"]).copy()
    if len(map_df) > 0:
        map_df["color_r"] = np.where(map_df["v_c_p50"] < 15, 239, np.where(map_df["v_c_p50"] < 28, 245, 16))
        map_df["color_g"] = np.where(map_df["v_c_p50"] < 15, 68, np.where(map_df["v_c_p50"] < 28, 158, 185))
        map_df["color_b"] = np.where(map_df["v_c_p50"] < 15, 68, np.where(map_df["v_c_p50"] < 28, 11, 129))
        path_coords = map_df[["snapped_lon", "snapped_lat"]].values.tolist()

        layers = [
            pdk.Layer("PathLayer", data=[{"path": path_coords}], get_path="path", get_color=[59, 130, 246], width_min_pixels=4),
            pdk.Layer(
                "ScatterplotLayer",
                data=map_df,
                get_position=["snapped_lon", "snapped_lat"],
                get_fill_color=["color_r", "color_g", "color_b", 220],
                get_radius=28,
                pickable=True,
            ),
        ]
        view_state = pdk.ViewState(
            latitude=float(map_df["snapped_lat"].mean()),
            longitude=float(map_df["snapped_lon"].mean()),
            zoom=13.5,
            pitch=30,
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=view_state,
                tooltip={
                    "text": "Route {route_id} | Bin: {bin_start_m}m\nActual: {v_true} km/h\nModel C: {v_c_p50} | Bi-GRU: {v_dl} | Stacked: {v_st}\nSignal: {has_traffic_signal} | Flyover: {is_flyover} | Stop: {has_bus_stop} | Probe: {has_prev_bus}"
                },
            )
        )

# ===========================================================================
# TAB 5: PHASE 4 LIVE TOMTOM + > 1 KM BLACKOUT RECONSTRUCTION (2026-12-21/22)
# ===========================================================================
with tab5:
    st.subheader("Phase 4 Live Proof-of-Concept — TomTom Flow + Incidents + Live DTC Pings (2026-12-21/22)")
    st.caption("Demonstrates how live TomTom road speed & incident feeds rescue sudden jams and low-sample (>1 km) GPS blackouts where sister buses are absent.")

    PAIRED_TOMTOM_CSV = os.path.join(BASE_DIR, "tomtom", "data", "paired_phase4_2026-12-21_22.csv")
    if not os.path.exists(PAIRED_TOMTOM_CSV):
        st.warning(f"Paired TomTom CSV not found at {PAIRED_TOMTOM_CSV}")
    else:
        tt = pd.read_csv(PAIRED_TOMTOM_CSV)
        tt["timestamp_ist"] = pd.to_datetime(tt["timestamp_ist"])
        tt["route_id"] = tt["route_id"].astype(str)

        fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.2])
        with fc1:
            tt_win = st.radio("Window:", ["ALL", "evening_peak", "morning_peak"], horizontal=True, key="tt_win")
        with fc2:
            tt_routes = sorted(tt["route_id"].unique(), key=lambda x: int(x) if x.isdigit() else 9999)
            tt_rt = st.selectbox("Live Route:", ["ALL"] + tt_routes, key="tt_rt")
        with fc3:
            gate_ratio = st.slider("TomTom Gate Threshold (ratio < X)", 0.50, 1.00, 0.75, 0.05, key="tt_gate")

        ttf = tt.copy()
        if tt_win != "ALL":
            ttf = ttf[ttf["window"] == tt_win]
        if tt_rt != "ALL":
            ttf = ttf[ttf["route_id"] == tt_rt]

        ttf_valid = ttf[(ttf["speed_kmph"] > 0) & (ttf["speed_kmph"] <= 65)].dropna(subset=["tomtom_current_speed_kmph"]).copy()

        # Detect real > 1 km blackouts in live DTC pings (same trip_id, haversine > 1000m, dt > 60s)
        def haversine_m(lat1, lon1, lat2, lon2):
            R = 6371000.0
            p1, p2 = np.radians(lat1), np.radians(lat2)
            dp = np.radians(lat2 - lat1)
            dl = np.radians(lon2 - lon1)
            a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
            return 2 * R * np.arcsin(np.clip(np.sqrt(a), 0, 1))

        gap_rows = []
        for (rt_id, tr_id, win_name), g_tr in ttf.sort_values("timestamp_ist").groupby(["route_id", "trip_id", "window"]):
            if len(g_tr) < 2:
                continue
            la, lo = g_tr["latitude"].to_numpy(), g_tr["longitude"].to_numpy()
            ts_s = (g_tr["timestamp_ist"].astype("int64") / 1e9).to_numpy()
            spd = g_tr["speed_kmph"].to_numpy()
            tt_spd = g_tr["tomtom_current_speed_kmph"].to_numpy()
            tt_rat = g_tr["tomtom_congestion_ratio"].to_numpy()
            tt_ff = g_tr["tomtom_free_flow_kmph"].to_numpy()
            inc = g_tr["active_incidents"].fillna(0).to_numpy()

            for i in range(len(g_tr) - 1):
                dist_m = float(haversine_m(la[i], lo[i], la[i + 1], lo[i + 1]))
                dt_s = float(ts_s[i + 1] - ts_s[i])
                if 1000.0 <= dist_m <= 8000.0 and dt_s >= 60.0 and (dist_m / dt_s * 3.6) <= 65.0:
                    # Without TomTom: baseline uses entry speed (or free-flow if entry was 0/stopped)
                    base_v = float(spd[i]) if spd[i] >= 5.0 else (float(tt_ff[i]) if not np.isnan(tt_ff[i]) else 25.0)
                    est_no_tt = (dist_m / (base_v / 3.6))
                    # With Gated TomTom: trigger TomTom speed when ratio < gate_ratio OR active incidents > 0
                    use_tt = (not np.isnan(tt_rat[i])) and (tt_rat[i] < gate_ratio or inc[i] > 0) and (not np.isnan(tt_spd[i])) and tt_spd[i] > 2.0
                    if use_tt:
                        # Blend 70% live TomTom + 30% base when congested
                        adj_v = 0.70 * float(tt_spd[i]) + 0.30 * base_v
                        est_tt = (dist_m / (adj_v / 3.6))
                    else:
                        est_tt = est_no_tt
                    gap_rows.append({
                        "route_id": rt_id,
                        "trip_id": tr_id,
                        "window": win_name,
                        "start_time": g_tr["timestamp_ist"].iloc[i],
                        "dist_m": round(dist_m, 0),
                        "actual_s": round(dt_s, 1),
                        "actual_kmph": round(dist_m / dt_s * 3.6, 1),
                        "no_tomtom_s": round(est_no_tt, 1),
                        "with_tomtom_s": round(est_tt, 1),
                        "err_no_tt": round(abs(est_no_tt - dt_s), 1),
                        "err_tt": round(abs(est_tt - dt_s), 1),
                        "tt_ratio": round(float(tt_rat[i]), 3) if not np.isnan(tt_rat[i]) else np.nan,
                        "tt_speed": round(float(tt_spd[i]), 1) if not np.isnan(tt_spd[i]) else np.nan,
                        "incidents": int(inc[i]),
                        "gate_fired": bool(use_tt),
                        "lat1": float(la[i]), "lon1": float(lo[i]),
                        "lat2": float(la[i + 1]), "lon2": float(lo[i + 1]),
                    })

        gdf = pd.DataFrame(gap_rows)

        # KPI Strip
        tk1, tk2, tk3, tk4, tk5 = st.columns(5)
        tk1.metric("Paired Live Pings", f"{len(ttf_valid):,}", f"{len(ttf):,} total DTC")
        med_conf = float(ttf_valid["tomtom_confidence"].median()) if len(ttf_valid) else np.nan
        tk2.metric("Median TomTom Conf", f"{med_conf:.3f}" if not np.isnan(med_conf) else "—", "1.0 = max quality")
        max_inc = int(ttf_valid["active_incidents"].max()) if len(ttf_valid) else 0
        tk3.metric("Max Active Incidents", f"{max_inc}", f"{int((ttf_valid['jams'].fillna(0) > 0).sum())} pings w/ jam")
        tk4.metric(">1 km Live Blackouts", f"{len(gdf)}", f"{int(gdf['gate_fired'].sum()) if len(gdf) else 0} TomTom-gated")
        if len(gdf) > 0 and gdf["gate_fired"].any():
            gf = gdf[gdf["gate_fired"]]
            gain_pct = (gf["err_tt"].mean() - gf["err_no_tt"].mean()) / max(1.0, gf["err_no_tt"].mean()) * 100.0
            tk5.metric("Gated Gap MAE Gain", f"{gf['err_tt'].mean():.1f} s", f"{gain_pct:+.1f}% vs no TomTom", delta_color="inverse")
        else:
            tk5.metric("Gated Gap MAE Gain", "—", "Adjust filter/gate")

        tc_l, tc_r = st.columns(2)
        with tc_l:
            if len(ttf_valid) > 0:
                flow_files = [
                    os.path.join(BASE_DIR, "tomtom", "data", "flow", fn)
                    for fn in ("2026-12-21.csv", "2026-12-22.csv")
                    if os.path.exists(os.path.join(BASE_DIR, "tomtom", "data", "flow", fn))
                ]
                sp_c1, sp_c2 = st.columns([1.3, 1.0])
                with sp_c1:
                    radius_m = st.slider("Spatial Filter Near TomTom Point (m, 0 = Off)", 0, 2000, 1000, 250, key="tt_rad")
                t_plot = ttf_valid.sort_values("timestamp_ist").copy()
                if radius_m > 0 and flow_files:
                    fpts = pd.concat([pd.read_csv(fp, usecols=["point_id", "route_id", "lat", "lon"]) for fp in flow_files]).drop_duplicates("point_id")
                    fpts["route_id"] = fpts["route_id"].astype(str)
                    if tt_rt != "ALL":
                        fpts = fpts[fpts["route_id"] == tt_rt]
                    with sp_c2:
                        pt_choice = st.selectbox("Anchor Point:", ["ALL route pts"] + fpts["point_id"].tolist(), key="tt_pt")
                    if pt_choice != "ALL route pts":
                        fpts = fpts[fpts["point_id"] == pt_choice]
                    if len(fpts) > 0:
                        d_min = np.full(len(t_plot), np.inf)
                        for _, pr in fpts.iterrows():
                            d_cur = haversine_m(t_plot["latitude"].to_numpy(), t_plot["longitude"].to_numpy(), float(pr["lat"]), float(pr["lon"]))
                            d_min = np.minimum(d_min, d_cur)
                        t_plot["dist_to_tt_m"] = d_min
                        t_plot = t_plot[t_plot["dist_to_tt_m"] <= radius_m].copy()

                if len(t_plot) > 0:
                    t_plot["bucket"] = t_plot["timestamp_ist"].dt.floor("5min")
                    agg_live = t_plot.groupby("bucket", as_index=False).agg(
                        dtc_med=("speed_kmph", "median"),
                        tt_speed=("tomtom_current_speed_kmph", "median"),
                        tt_ff=("tomtom_free_flow_kmph", "median"),
                        n=("speed_kmph", "size"),
                    )
                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(
                        x=t_plot["timestamp_ist"], y=t_plot["speed_kmph"],
                        mode="markers", name="Nearby DTC Pings",
                        marker=dict(color="#FFD700", size=5, opacity=0.25),
                    ))
                    fig_live.add_trace(go.Scatter(
                        x=agg_live["bucket"], y=agg_live["dtc_med"],
                        mode="lines+markers", name="DTC 5-min Median Speed",
                        line=dict(color="#FFD700", width=3), marker=dict(size=5),
                        customdata=agg_live["n"],
                        hovertemplate="%{x}<br>DTC 5m Med: %{y:.1f} km/h<br>n=%{customdata}<extra></extra>",
                    ))
                    fig_live.add_trace(go.Scatter(
                        x=agg_live["bucket"], y=agg_live["tt_speed"],
                        mode="lines+markers", name="TomTom Live Road Speed",
                        line=dict(color="#10B981", width=2.5), marker=dict(size=4),
                    ))
                    fig_live.add_trace(go.Scatter(
                        x=agg_live["bucket"], y=agg_live["tt_ff"],
                        mode="lines", name="TomTom Free-Flow",
                        line=dict(color="#94A3B8", dash="dash"),
                    ))
                    title_lbl = f"DTC vs. TomTom (n={len(t_plot)} pings, ≤{radius_m}m)" if radius_m > 0 else f"DTC 5-min Median vs. TomTom (All Route, n={len(t_plot)})"
                    fig_live.update_layout(title=title_lbl, xaxis_title="Timestamp (IST)", yaxis_title="Speed (km/h)", height=380, margin=dict(t=40, b=30))
                    st.plotly_chart(fig_live, use_container_width=True)
                else:
                    st.info(f"No live DTC pings found within {radius_m} m of the selected TomTom point(s). Try increasing the radius slider.")

        with tc_r:
            if len(gdf) > 0:
                top_g = gdf.sort_values("err_no_tt", ascending=False).head(10).copy()
                top_g["label"] = top_g.apply(lambda r: f"R{r['route_id']} {int(r['dist_m'])}m @ {str(r['start_time'])[11:16]}", axis=1)
                fig_g = go.Figure()
                fig_g.add_trace(go.Bar(x=top_g["label"], y=top_g["actual_s"], name="Actual Gap (s)", marker_color="#FFD700"))
                fig_g.add_trace(go.Bar(x=top_g["label"], y=top_g["no_tomtom_s"], name="No TomTom (s)", marker_color="#94A3B8"))
                fig_g.add_trace(go.Bar(x=top_g["label"], y=top_g["with_tomtom_s"], name="Gated + TomTom (s)", marker_color="#10B981"))
                fig_g.update_layout(title="Top 10 Live >1 km Blackouts: Actual vs. No-TomTom vs. Gated TomTom", barmode="group", yaxis_title="Gap Duration (s)", height=380, margin=dict(t=40, b=30))
                st.plotly_chart(fig_g, use_container_width=True)
            else:
                st.info("No >1 km consecutive-ping blackouts in this route/window slice.")

        # Map of Live > 1 km Blackouts + Worst Jam Table
        if len(gdf) > 0:
            st.markdown("**Detected Live `> 1 km` Blackout Segments & TomTom Gating Table**")
            st.dataframe(
                gdf[["window", "route_id", "trip_id", "start_time", "dist_m", "actual_s", "no_tomtom_s", "with_tomtom_s", "tt_ratio", "tt_speed", "incidents", "gate_fired"]]
                .sort_values("actual_s", ascending=False).head(25),
                use_container_width=True, hide_index=True,
            )
            paths = [{"path": [[r["lon1"], r["lat1"]], [r["lon2"], r["lat2"]]], "color": [16, 185, 129] if r["gate_fired"] else [148, 163, 184], "info": f"R{r['route_id']} | {int(r['dist_m'])}m | Act:{r['actual_s']}s vs TT:{r['with_tomtom_s']}s"} for _, r in gdf.iterrows()]
            st.pydeck_chart(
                pdk.Deck(
                    layers=[pdk.Layer("PathLayer", data=paths, get_path="path", get_color="color", width_min_pixels=5, pickable=True)],
                    initial_view_state=pdk.ViewState(latitude=float(gdf["lat1"].mean()), longitude=float(gdf["lon1"].mean()), zoom=11.5),
                    tooltip={"text": "{info}"},
                )
            )
        elif len(ttf_valid) > 0:
            st.dataframe(
                ttf_valid[["timestamp_ist", "window", "route_id", "speed_kmph", "tomtom_current_speed_kmph", "tomtom_congestion_ratio", "active_incidents"]]
                .sort_values("speed_kmph").head(20),
                use_container_width=True, hide_index=True,
            )
