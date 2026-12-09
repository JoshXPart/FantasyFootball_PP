"""
dashboard.py -- Interactive Streamlit dashboard for the fantasy football predictions.

Reads the prediction and SHAP files created by fantasy_model.py and lets the user pick a
season, week, and projection model. Tabs: player lookup (projection, floor, ceiling, trend,
and an explanation chart), start/sit comparison, weekly rankings, model comparison, and a
season lineup replay.

Run: streamlit run dashboard.py
"""
import argparse
import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fantasy Football Predictions", layout="wide")

POSITIONS = ["QB", "RB", "WR", "TE"]

def _full_width():
    """Streamlit 1.50+ uses width='stretch'; older versions use use_container_width=True."""
    import inspect
    return {"width": "stretch"} if "width" in inspect.signature(st.altair_chart).parameters \
        else {"use_container_width": True}


FULL = _full_width()
MODEL_ORDER = ["Random Forest", "XGBoost", "Ridge", "Shrunk baseline", "Residual Ridge",
               "Residual XGBoost", "Baseline: exp. weighted", "Baseline: season avg",
               "Baseline: rolling 3", "Baseline: last week"]
BASELINE = "Baseline: season avg"
FEATURE_NAMES = {
    "last_week": "Last week's points", "season_avg": "Season average", "roll3": "Rolling 3-game avg",
    "roll5": "Rolling 5-game avg", "ewm": "Recent form (exp. weighted)", "roll_std": "Volatility",
    "games_played": "Career games", "target_share_r3": "Target share", "air_yards_share_r3": "Air yards share",
    "wopr_r3": "WOPR", "carry_share_r3": "Carry share", "targets_r3": "Targets", "carries_r3": "Carries",
    "attempts_r3": "Pass attempts", "receptions_r3": "Receptions", "opp_pts_allowed": "Opp. points allowed to position",
    "opp_pts_allowed_rel": "Opp. points allowed vs. league", "is_home": "Home game", "spread": "Point spread",
    "implied_total": "Team implied total", "total_line": "Game over/under", "rest_days": "Rest days",
    "is_dome": "Dome", "temp": "Temperature", "wind": "Wind",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR", "results"))
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args



# data

@st.cache_data(show_spinner=False)
def load_predictions(path):
    P = pd.read_csv(path)
    P["label"] = P["player_display_name"] + " (" + P["team"] + ")"
    return P


@st.cache_data(show_spinner=False)
def load_shap(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def available_seasons(results):
    out = []
    for f in sorted(os.listdir(results)) if os.path.isdir(results) else []:
        if f.startswith("predictions_") and f.endswith(".csv"):
            out.append(int(f[len("predictions_"):-4]))
    return out


def models_in(P):
    return [m for m in MODEL_ORDER if m in P.columns]


def point_metrics(P, models):
    rows = []
    for m in models:
        q = P.dropna(subset=[m])
        e = q.y - q[m]
        ss_tot = ((q.y - q.y.mean()) ** 2).sum()
        rows.append({"Model": m, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "R²": 1 - (e ** 2).sum() / ss_tot, "Games": len(q)})
    return pd.DataFrame(rows)


def lineup_sim(P, models):
    """1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX per week, chosen from all players with a prediction."""
    slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
    rows = []
    for wk, w in P.groupby("week"):
        for m in models + ["Oracle (actual points)"]:
            key = "y" if m.startswith("Oracle") else m
            ww = w.dropna(subset=[key])
            chosen, total = [], 0.0
            for pos, n in slots.items():
                top = ww[ww.position == pos].nlargest(n, key)
                chosen += list(top.index)
                total += top.y.sum()
            flex = ww[ww.position.isin(["RB", "WR", "TE"]) & ~ww.index.isin(chosen)].nlargest(1, key)
            total += flex.y.sum()
            rows.append({"week": wk, "Model": m, "Points": total})
    return pd.DataFrame(rows)



# sidebar

args = parse_args()
st.title("Fantasy Football Point Predictions")
st.caption("PPR points predicted from information available before kickoff. "
           "Floor and ceiling are the 10th and 90th percentile predictions (about 80% of games fall between them).")

def find_results(default):
    """Return the first folder that holds predictions_<season>.csv files."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in [default, "results", os.path.join(here, "results"), here,
              os.path.join(os.path.dirname(here), "results")]:
        if p and available_seasons(p):
            return p
    return default


with st.sidebar:
    st.header("Data")
    RESULTS = st.text_input("Results folder", value=find_results(args.results),
                            help="The folder that contains predictions_2025.csv, written by fantasy_model.py.")

seasons = available_seasons(RESULTS)
if not seasons:
    st.error("No `predictions_<season>.csv` files found in the results folder.")
    st.write(f"Looked in: `{os.path.abspath(RESULTS)}`")
    st.markdown(
        "1. Run `fantasy_model.py` (the full version, not an older copy). It writes a `results` folder "
        "into the folder it was run from, which in PyCharm is usually the project folder.\n"
        "2. Find `predictions_2025.csv` on your computer, then paste the full path of the folder that contains "
        "it into **Results folder** in the sidebar.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    season = st.selectbox("Season", seasons, index=seasons.index(2025) if 2025 in seasons else len(seasons) - 1)
    P = load_predictions(f"{RESULTS}/predictions_{season}.csv")
    S = load_shap(f"{RESULTS}/shap_values_{season}.csv")
    models = models_in(P)
    model = st.selectbox("Projection model", models, index=models.index("XGBoost") if "XGBoost" in models else 0,
                         help="Floor and ceiling always come from the quantile model. "
                              "Explanations always come from XGBoost.")
    weeks = sorted(int(w) for w in P.week.unique())
    week = st.select_slider("Week", options=weeks, value=weeks[-1])
    st.markdown("---")
    st.caption(f"{len(P):,} player-weeks · weeks {weeks[0]}-{weeks[-1]}")
    if season != 2025:
        st.caption("This season is still in progress and was not used for tuning.")

W = P[P.week == week].copy()
W["proj"] = W[model]
W["range"] = W.hi - W.lo

tab_player, tab_start, tab_rank, tab_models, tab_lineup, tab_about = st.tabs(
    ["Player lookup", "Start / sit", "Weekly rankings", "Model comparison", "Lineup replay", "About"])


# player lookup

with tab_player:
    c1, c2 = st.columns([1, 3])
    pos = c1.selectbox("Position", POSITIONS, key="pl_pos")
    pool = W[W.position == pos].sort_values("proj", ascending=False)
    if pool.empty:
        st.info("No players for this position and week.")
    else:
        label = c2.selectbox("Player (sorted by projection)", pool.label.tolist(), key="pl_player")
        row = pool[pool.label == label].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Projection", f"{row.proj:.1f}")
        b.metric("Floor (10th pct.)", f"{row.lo:.1f}")
        c.metric("Ceiling (90th pct.)", f"{row.hi:.1f}")
        d.metric("Actual", f"{row.y:.1f}", f"{row.y - row.proj:+.1f} vs. projection")
        opp = f"vs. {row.opponent_team}" if row.is_home == 1 else f"at {row.opponent_team}"
        st.caption(f"Week {week} {opp} · baseline (season average): {row[BASELINE]:.1f}")

        left, right = st.columns(2)
        # season trend with band
        hist = P[P.player_id == row.player_id].sort_values("week")
        base = alt.Chart(hist).encode(x=alt.X("week:O", title="Week"))
        band = base.mark_area(opacity=0.2).encode(y=alt.Y("lo:Q", title="PPR points"), y2="hi:Q")
        proj_l = base.mark_line(strokeDash=[5, 3]).encode(y="proj_:Q").transform_calculate(proj_=f"datum['{model}']")
        act_l = base.mark_line(point=True, color="#d62728").encode(y="y:Q")
        left.subheader("Season trend")
        left.altair_chart((band + proj_l + act_l).properties(height=300), **FULL)
        left.caption("Red: actual points. Dashed: projection. Shaded: floor to ceiling.")

        # SHAP drivers
        right.subheader("Why this projection (XGBoost)")
        if S is None:
            right.info("shap_values file not found. Re-run the latest fantasy_model.py to create it.")
        else:
            sv = S[(S.player_id == row.player_id) & (S.week == week)]
            if sv.empty:
                right.info("No explanation available for this row.")
            else:
                sv = sv.iloc[0]
                feats = [c for c in S.columns if c.startswith("shap_") and c != "shap_base"]
                drv = pd.DataFrame({"feature": [c[5:] for c in feats], "points": [sv[c] for c in feats]})
                drv["Driver"] = drv.feature.map(lambda f: FEATURE_NAMES.get(f, f))
                drv["value"] = drv.feature.map(lambda f: row.get(f, np.nan))
                drv = drv.reindex(drv.points.abs().sort_values(ascending=False).index).head(8)
                ch = alt.Chart(drv).mark_bar().encode(
                    y=alt.Y("Driver:N", sort=alt.EncodingSortField("points", op="sum", order="descending"), title=None),
                    x=alt.X("points:Q", title="Effect on projection (PPR points)"),
                    color=alt.condition(alt.datum.points > 0, alt.value("#2ca02c"), alt.value("#d62728")),
                    tooltip=["Driver", alt.Tooltip("points:Q", format="+.2f"), alt.Tooltip("value:Q", format=".2f")])
                right.altair_chart(ch.properties(height=300), **FULL)
                right.caption(f"Starts from the average {pos} prediction ({sv['shap_base']:.1f}); green bars push the "
                              "projection up, red bars push it down.")


# start / sit

with tab_start:
    st.write("Pick two or three players for the same week to compare projection and risk.")
    ordered = W.sort_values("proj", ascending=False)
    default = ordered.label.head(2).tolist()
    picks = st.multiselect("Players", ordered.label.tolist(), default=default, max_selections=3)
    if len(picks) < 2:
        st.info("Select at least two players.")
    else:
        cmp = W[W.label.isin(picks)].sort_values("proj", ascending=False)
        best, safest = cmp.iloc[0], cmp.sort_values("lo", ascending=False).iloc[0]
        st.success(f"Higher projection: **{best.player_display_name}** ({best.proj:.1f}). "
                   f"Higher floor: **{safest.player_display_name}** ({safest.lo:.1f}).")
        show = cmp[["player_display_name", "position", "opponent_team", "proj", "lo", "hi", "range", "y"]].rename(
            columns={"player_display_name": "Player", "position": "Pos", "opponent_team": "Opp", "proj": "Projection",
                     "lo": "Floor", "hi": "Ceiling", "range": "Spread", "y": "Actual"})
        st.dataframe(show.round(1), hide_index=True, **FULL)
        ch = alt.Chart(cmp).encode(y=alt.Y("player_display_name:N", title=None, sort=None))
        rule = ch.mark_rule(strokeWidth=6, opacity=0.35).encode(x=alt.X("lo:Q", title="PPR points"), x2="hi:Q")
        pr = ch.mark_point(filled=True, size=140, color="#1f77b4").encode(x="proj:Q", tooltip=["player_display_name", "proj", "lo", "hi"])
        ac = ch.mark_point(shape="diamond", filled=True, size=120, color="#d62728").encode(x="y:Q")
        st.altair_chart((rule + pr + ac).properties(height=40 * len(cmp) + 60), **FULL)
        st.caption("Bar: floor to ceiling. Blue dot: projection. Red diamond: actual points.")


# weekly rankings

with tab_rank:
    c1, c2 = st.columns([1, 3])
    rpos = c1.selectbox("Position", POSITIONS, key="rk_pos")
    R = W[W.position == rpos].copy()
    R["Rank"] = R.proj.rank(ascending=False, method="first").astype(int)
    R["Baseline rank"] = R[BASELINE].rank(ascending=False, method="first").astype(int)
    R["Actual rank"] = R.y.rank(ascending=False, method="first").astype(int)
    R = R.sort_values("Rank")
    top12 = R[R.Rank <= 12]
    hits = int((top12["Actual rank"] <= 12).sum())
    bhits = int((R[R["Baseline rank"] <= 12]["Actual rank"] <= 12).sum())
    c2.metric("Top-12 hits this week", f"{hits} of 12", f"{hits - bhits:+d} vs. season-average baseline")
    out = R[["Rank", "player_display_name", "team", "opponent_team", "proj", "lo", "hi", BASELINE, "y",
             "Actual rank", "Baseline rank"]].rename(columns={
        "player_display_name": "Player", "team": "Team", "opponent_team": "Opp", "proj": "Projection", "lo": "Floor",
        "hi": "Ceiling", BASELINE: "Baseline proj.", "y": "Actual"})
    st.dataframe(out.round(1).head(40), hide_index=True, **FULL)
    st.caption("Showing the top 40 by projection. The baseline is the player's season-to-date average.")


# model comparison

with tab_models:
    c1, c2 = st.columns(2)
    scope = c1.radio("Games included", ["Whole season", f"Week {week} only"], horizontal=True)
    mpos = c2.multiselect("Positions", POSITIONS, default=POSITIONS)
    D = P if scope == "Whole season" else P[P.week == week]
    D = D[D.position.isin(mpos)]
    if D.empty:
        st.info("No games selected.")
    else:
        pm = point_metrics(D, models)
        st.dataframe(pm.round(3), hide_index=True, **FULL)
        ch = alt.Chart(pm).mark_bar().encode(
            x=alt.X("RMSE:Q", scale=alt.Scale(zero=False)), y=alt.Y("Model:N", sort="x", title=None),
            color=alt.condition(alt.datum.Model == BASELINE, alt.value("#999999"), alt.value("#1f77b4")),
            tooltip=["Model", alt.Tooltip("RMSE:Q", format=".3f"), alt.Tooltip("MAE:Q", format=".3f")])
        st.altair_chart(ch.properties(height=300), **FULL)
        st.caption("Lower is better. Grey bar: season-average baseline. Differences between the top models are small; "
                   "the report tests them with a bootstrap over weeks.")
        inside = ((D.y >= D.lo) & (D.y <= D.hi)).mean()
        st.metric("Share of games inside the floor-ceiling range", f"{inside:.1%}", "target is 80%", delta_color="off")


# lineup replay

with tab_lineup:
    st.write("Replays the season with a weekly lineup of 1 QB, 2 RB, 2 WR, 1 TE and 1 flex (RB/WR/TE), "
             "picked from all players by each model's projections. The pool is idealized, so compare models "
             "against each other rather than against real leagues.")
    L = lineup_sim(P, models)
    summary = L.groupby("Model").Points.mean().sort_values(ascending=False).reset_index()
    summary.columns = ["Lineup chosen by", "Mean weekly points"]
    c1, c2 = st.columns([1, 2])
    c1.dataframe(summary.round(1), hide_index=True, **FULL)
    chosen = c2.multiselect("Show cumulative points for", [m for m in L.Model.unique()],
                            default=[m for m in ["Oracle (actual points)", "XGBoost", BASELINE] if m in L.Model.unique()])
    if chosen:
        cum = L[L.Model.isin(chosen)].sort_values("week").copy()
        cum["Cumulative points"] = cum.groupby("Model").Points.cumsum()
        ch = alt.Chart(cum).mark_line(point=True).encode(x=alt.X("week:O", title="Week"), y="Cumulative points:Q",
                                                          color="Model:N", tooltip=["Model", "week", "Cumulative points"])
        c2.altair_chart(ch.properties(height=320), **FULL)


# about

with tab_about:
    st.markdown("""
**How it works.** One model per position (QB, RB, WR, TE) predicts a player's PPR points from features that use only
games before kickoff: recent form, usage, opponent strength and game context (spread, implied total, rest, weather).
Models are trained on earlier seasons and tested on later ones, never the reverse.

**Floor and ceiling.** LightGBM quantile models predict the 10th and 90th percentiles, then a conformal adjustment
tuned on the 2024 season widens them so about 80% of games land inside.

**Explanations.** Bars on the player page are TreeSHAP values from the XGBoost model, in PPR points. They show which
inputs moved the projection up or down from the position average. If you choose another projection model, the bars still
explain XGBoost.

**Limits.** Weekly fantasy scoring is very noisy: the best models explain a bit over 40% of the variance. Injury status
is not an input, so late-breaking news is not reflected. Treat projections as one input to a decision.
""")
