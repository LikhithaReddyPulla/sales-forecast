"""Plotly chart helpers for the Streamlit dashboard."""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Dict, Optional

# ── Color palette ────────────────────────────────────────────────────────
C = {
    "actual":   "#06b6d4",
    "forecast": "#10b981",
    "upper":    "#a7f3d0",
    "lower":    "#a7f3d0",
    "xgb":      "#f59e0b",
    "prophet":  "#8b5cf6",
    "arima":    "#f43f5e",
    "ensemble": "#10b981",
    "bg":       "rgba(0,0,0,0)",
    "grid":     "rgba(255,255,255,0.06)",
    "text":     "#e2e8f0",
    "muted":    "#94a3b8",
}

LAYOUT = dict(
    paper_bgcolor=C["bg"], plot_bgcolor=C["bg"],
    font=dict(color=C["text"], family="Plus Jakarta Sans, sans-serif"),
    xaxis=dict(gridcolor=C["grid"], showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=C["grid"], showgrid=True, zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
    margin=dict(l=10, r=10, t=40, b=10),
    hovermode="x unified",
)


def forecast_chart(
    actual_df:   pd.DataFrame,   # ds, y
    forecast_df: pd.DataFrame,   # ds, yhat [, yhat_lower, yhat_upper]
    title:       str = "Sales Forecast",
    algorithm:   str = "xgboost",
) -> go.Figure:
    fig = go.Figure()

    # Actual
    fig.add_trace(go.Scatter(
        x=actual_df["ds"], y=actual_df["y"],
        name="Actual Sales", line=dict(color=C["actual"], width=2),
        mode="lines", opacity=0.9,
    ))

    # Confidence band
    if "yhat_upper" in forecast_df.columns and "yhat_lower" in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
            y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
            fill="toself", fillcolor="rgba(16,185,129,0.12)",
            line=dict(width=0), name="95% Confidence", showlegend=True,
        ))

    # Forecast line
    fc_color = {"xgboost":C["xgb"],"prophet":C["prophet"],"arima":C["arima"],"sarima":C["arima"]}.get(algorithm, C["ensemble"])
    fig.add_trace(go.Scatter(
        x=forecast_df["ds"], y=forecast_df["yhat"],
        name="Forecast", line=dict(color=fc_color, width=2.5, dash="dash"),
        mode="lines",
    ))

    fig.update_layout(**LAYOUT, title=dict(text=title, font=dict(size=16, color=C["text"])))
    return fig


def multi_store_chart(store_results: Dict[str, pd.DataFrame], title="Multi-Store Forecast") -> go.Figure:
    """Overlay forecasts from multiple stores."""
    fig = go.Figure()
    colors = ["#10b981","#f59e0b","#8b5cf6","#f43f5e","#06b6d4","#fb923c","#34d399","#a78bfa"]
    for i, (store_id, df) in enumerate(store_results.items()):
        c = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=df["ds"], y=df["yhat"],
            name=f"Store {store_id}",
            line=dict(color=c, width=2), mode="lines",
        ))
    fig.update_layout(**LAYOUT, title=dict(text=title, font=dict(size=16)))
    return fig


def metrics_radar(metrics_by_model: Dict[str, Dict], title="Model Comparison") -> go.Figure:
    """Radar chart comparing multiple models."""
    cats = ["MAPE","SMAPE","MAE","RMSE","R2"]
    fig = go.Figure()
    colors = [C["xgb"], C["prophet"], C["arima"], C["ensemble"]]
    for i, (name, m) in enumerate(metrics_by_model.items()):
        vals = [
            max(0, 100 - m.get("MAPE",  100)),
            max(0, 100 - m.get("SMAPE", 100)),
            max(0, 100 - min(m.get("MAE",  999)/10, 100)),
            max(0, 100 - min(m.get("RMSE", 999)/10, 100)),
            max(0,      m.get("R2",  0)   * 100),
        ]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]],
            fill="toself", name=name,
            line=dict(color=colors[i % len(colors)], width=2),
            fillcolor=f"rgba{tuple(list(bytes.fromhex(colors[i%len(colors)][1:])) + [40])}",
        ))
    fig.update_layout(
        **LAYOUT,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0,100], gridcolor=C["grid"], color=C["muted"]),
            angularaxis=dict(gridcolor=C["grid"], color=C["text"]),
        ),
        title=dict(text=title, font=dict(size=16)),
    )
    return fig


def feature_importance_chart(fi: List[Dict], top_n: int = 15) -> go.Figure:
    fi_sorted = sorted(fi, key=lambda x: x["importance"], reverse=True)[:top_n]
    df = pd.DataFrame(fi_sorted)
    fig = px.bar(
        df[::-1], x="importance", y="feature", orientation="h",
        color="importance",
        color_continuous_scale=[[0,"#1e3a5f"],[0.5,"#0ea5e9"],[1,"#10b981"]],
    )
    fig.update_layout(**LAYOUT, title=dict(text="Feature Importance", font=dict(size=16)),
                      coloraxis_showscale=False)
    fig.update_traces(marker_line_width=0)
    return fig


def backtest_chart(backtest: List[Dict], title="Backtest — Actual vs Predicted") -> go.Figure:
    df = pd.DataFrame(backtest)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["ds"], y=df["y_true"], name="Actual",
                             line=dict(color=C["actual"], width=2), mode="lines"))
    fig.add_trace(go.Scatter(x=df["ds"], y=df["y_pred"], name="Predicted",
                             line=dict(color=C["forecast"], width=2, dash="dot"), mode="lines"))
    fig.update_layout(**LAYOUT, title=dict(text=title, font=dict(size=16)))
    return fig


def sales_trend_chart(df: pd.DataFrame, title="Historical Sales Trend") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["ds"], y=df["y"],
        fill="tozeroy", fillcolor="rgba(6,182,212,0.10)",
        line=dict(color=C["actual"], width=2), name="Sales",
    ))
    fig.update_layout(**LAYOUT, title=dict(text=title, font=dict(size=16)))
    return fig


def decomposition_chart(actual_df: pd.DataFrame) -> go.Figure:
    """Show trend + seasonal decomposition using moving averages."""
    df = actual_df.copy()
    df["trend"]    = df["y"].rolling(7, center=True, min_periods=1).mean()
    df["seasonal"] = df["y"] - df["trend"]
    df["residual"] = df["y"] - df["trend"] - df["seasonal"]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=("Trend (7-day MA)", "Seasonal Component", "Residual"),
                        vertical_spacing=0.08)
    for row, (col, color, name) in enumerate(
        [("trend","#10b981","Trend"), ("seasonal","#f59e0b","Seasonal"), ("residual","#f43f5e","Residual")], 1
    ):
        fig.add_trace(go.Scatter(x=df["ds"], y=df[col], name=name,
                                  line=dict(color=color, width=1.8), mode="lines"), row=row, col=1)
    fig.update_layout(**LAYOUT, height=400,
                      title=dict(text="Time Series Decomposition", font=dict(size=16)))
    return fig
