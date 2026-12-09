"""
error_analysis.py -- Shows where the models make their largest errors.

Reads results/predictions_2025.csv (created by fantasy_model.py) and compares the season
average, Ridge, and Random Forest by player tier, career experience, point in the season,
and boom/bust games (actual points above the ceiling or below the floor). Also reports how
much of the total squared error comes from a small number of games.

Run: python error_analysis.py
"""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/predictions_2025.csv"
P = pd.read_csv(path)
MODELS = {"Season avg.": "Baseline: season avg", "Ridge": "Ridge", "Random Forest": "Random Forest"}
POS = ["QB", "RB", "WR", "TE"]
pd.set_option("display.width", 200, "display.max_columns", 30)

# segments (all defined from information known before the game, except boom/bust)
P["pre_rank"] = P.groupby(["week", "position"])["season_avg"].rank(ascending=False, method="first")
P["Tier"] = pd.cut(P.pre_rank, [0, 12, 24, 1e9], labels=["Top 12", "13-24", "25+"])
P["Experience"] = pd.cut(P.games_played, [-1, 16, 50, 1e9],
                         labels=["First season (<17 career games)", "Early career (17-50)", "Veteran (51+)"])
P["Season phase"] = pd.cut(P.week, [0, 6, 12, 18], labels=["Weeks 2-6", "Weeks 7-12", "Weeks 13-18"])
P["Outcome"] = np.where(P.y > P.hi, "Boom (above ceiling)",
                np.where(P.y < P.lo, "Bust (below floor)", "Inside 80% interval"))


def table(seg, by=None):
    rows = []
    for key, g in P.groupby(seg, observed=True):
        r = {seg: key, "n": len(g)}
        for name, col in MODELS.items():
            e = g.y - g[col]
            r[f"{name} MAE"] = e.abs().mean()
            r[f"{name} bias"] = e.mean()          # actual minus predicted; + = under-predicted
        r["Mean actual"] = g.y.mean()
        rows.append(r)
    return pd.DataFrame(rows)


out = {}
for seg in ["Tier", "Experience", "Season phase", "Outcome"]:
    t = table(seg)
    out[seg] = t
    t.to_csv(f"results/error_analysis_{seg.replace(' ', '_').lower()}.csv", index=False)
    print(f"\n=== By {seg} ===")
    print(t.round(3).to_string(index=False))

# tier x position MAE for Random Forest
tp = P.assign(ae=(P.y - P["Random Forest"]).abs()).pivot_table(
    index="Tier", columns="position", values="ae", aggfunc="mean", observed=True)[POS]
print("\n=== Random Forest MAE by tier and position ==="); print(tp.round(2))
tp.to_csv("results/error_analysis_tier_by_position.csv")

# share of boom/bust by position and how concentrated the squared error is
oc = P.groupby("position")["Outcome"].value_counts(normalize=True).unstack()[POS[:0] + list(P.Outcome.unique())]
print("\n=== Outcome share by position ==="); print(oc.loc[POS].round(3))
for name, col in MODELS.items():
    se = ((P.y - P[col]) ** 2).sort_values(ascending=False)
    top10 = se.iloc[: int(0.10 * len(se))].sum() / se.sum()
    print(f"{name}: top 10% of games account for {top10:.1%} of squared error")

# how much of the Random Forest error comes from boom games vs bust games
se = (P.y - P["Random Forest"]) ** 2
print("\nRandom Forest squared-error share by outcome:")
print((se.groupby(P.Outcome).sum() / se.sum()).round(3))
