"""README figures (Plotly) and the results table behind them. Run from the project root: python src/make_figures.py
Writes docs/img/*.png and docs/results.csv. Only the system's own outputs and scores are drawn (the scans are not shared)."""
import os, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
os.makedirs("docs/img", exist_ok=True)
INK, MUTED, ACCENT, GRID = "#1f2937", "#9ca3af", "#2563eb", "#e5e7eb"
FONT = dict(family="Inter, Segoe UI, Arial", size=15, color=INK)
def style(f, title, w, h):
    f.update_layout(template="plotly_white", font=FONT, width=w, height=h, margin=dict(l=70, r=30, t=80, b=60),
                    title=dict(text=title, x=0.02, font=dict(size=20)))
    f.update_xaxes(showgrid=False, linecolor=GRID); f.update_yaxes(gridcolor=GRID, zeroline=False)
    return f

# 1. Score by version on 1,000 unseen wells
res = pd.DataFrame([
    ("v1", "Mask + skeleton tracer", 0.3985), ("v2", "Per-pixel curve identity", 0.5493), ("v3", "Pretrained encoder, 2,750 wells", 0.6842),
    ("v3.2", "Stricter curve builder", 0.6876), ("v3.5", "Mirror averaging", 0.7129), ("v3.7", "Tuned clustering width", 0.7140)],
    columns=["version", "change", "curve_pq_unseen"])
res.to_csv("docs/results.csv", index=False)
f = go.Figure(go.Bar(x=[f"<b>{v}</b><br>{c}" for v, c in zip(res.version, res.change)], y=res.curve_pq_unseen,
                     marker_color=[MUTED] * 5 + [ACCENT], text=[f"{s:.3f}" for s in res.curve_pq_unseen], textposition="outside"))
style(f, "Curve-PQ on 1,000 unseen wells: 0.40 → 0.71 (+79%)", 1100, 480).update_yaxes(range=[0, 0.82], title="Curve-PQ (0-1)")
f.update_xaxes(tickfont=dict(size=12)); f.write_image("docs/img/progress.png", scale=2)

# 2. Builder tuning: validation vs unseen wells
bw = pd.DataFrame({"bw": [0.85, 1.0, 1.2, 1.5, 1.8], "val": [0.7318, 0.7505, 0.7678, 0.7605, 0.7504]})
unseen = pd.DataFrame({"bw": [1.2, 1.35, 1.5], "score": [0.7084, 0.7140, 0.7129]})
mp = pd.DataFrame({"mp": [800, 1150, 1500, 1800, 2200, 3000, 4500], "val": [0.7602, 0.7616, 0.7605, 0.7263, 0.6519, 0.5870, 0.3813]})
f = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=(
    "Clustering width: validation picked 1.2, unseen wells picked 1.35", "Dropping short pieces: gains up to ~1,500 px, then a cliff"))
f.add_trace(go.Scatter(x=bw.bw, y=bw.val, mode="lines+markers", name="30 validation wells", line=dict(color=MUTED, width=3), marker=dict(size=9)), 1, 1)
f.add_trace(go.Scatter(x=unseen.bw, y=unseen.score, mode="lines+markers", name="1,000 unseen wells", line=dict(color=ACCENT, width=3), marker=dict(size=11)), 1, 1)
f.add_trace(go.Scatter(x=mp.mp, y=mp.val, mode="lines+markers", name="30 validation wells", line=dict(color=MUTED, width=3), marker=dict(size=9), showlegend=False), 1, 2)
f.update_xaxes(title="clustering width (BW)", row=1, col=1); f.update_xaxes(title="minimum piece length (px)", row=1, col=2)
f.update_yaxes(title="Curve-PQ", row=1, col=1)
style(f, "Tuning the curve builder", 1200, 470).update_layout(legend=dict(orientation="h", x=0.02, y=-0.2))
f.update_annotations(font=dict(size=14, color=INK)); f.write_image("docs/img/tuning.png", scale=2)

print("ok")
