"""
fantasy_model.py -- Main pipeline for the Fantasy Football Point Prediction project.

Downloads NFL weekly player stats (nflverse), builds leak-free features, and trains one
model per position (QB, RB, WR, TE) to predict weekly PPR fantasy points. Compares four
baselines against Ridge, Random Forest, XGBoost, and residual models, and creates floor and
ceiling intervals with conformal-adjusted quantile models. Trains before 2025, tunes on
2024, and tests on 2025 (plus the 2026 weeks played so far). Reports MAE/RMSE/R2, weekly
rankings, interval coverage, a lineup simulation, an ablation, and SHAP values, and saves
everything to the results/ folder for error_analysis.py and dashboard.py.

Run: python fantasy_model.py
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
POSITIONS = ["QB", "RB", "WR", "TE"]
SEED = 42


# Data ingestion

USAGE_COLS = ["target_share", "air_yards_share", "wopr", "carry_share",
              "targets", "carries", "attempts", "receptions"]


def load_raw(start, end, cache="cache"):
    os.makedirs(cache, exist_ok=True)
    path = f"{cache}/raw_{start}_{end}.parquet"
    spath = f"{cache}/sched_{start}_{end}.parquet"
    if os.path.exists(path) and os.path.exists(spath):
        return pd.read_parquet(path), pd.read_parquet(spath)
    import nflreadpy as nfl
    seasons = list(range(start, end + 1))
    stats = nfl.load_player_stats(seasons=seasons, summary_level="week").to_pandas()
    sched = nfl.load_schedules(seasons=seasons).to_pandas()
    keep = ["player_id", "player_display_name", "position", "season", "week", "season_type",
            "game_id", "team", "opponent_team", "fantasy_points_ppr", "target_share",
            "air_yards_share", "wopr", "targets", "carries", "attempts", "receptions"]
    stats = stats[keep]
    scols = ["game_id", "game_type", "home_team", "away_team", "spread_line", "total_line",
             "roof", "temp", "wind", "home_rest", "away_rest"]
    sched = sched[scols]
    stats.to_parquet(path)
    sched.to_parquet(spath)
    return stats, sched


def clean(stats):
    df = stats[(stats.season_type == "REG") & (stats.position.isin(POSITIONS))].copy()
    df = df.rename(columns={"fantasy_points_ppr": "y"})
    df = df.dropna(subset=["y", "player_id"])
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    return df



# Leak-free feature engineering (features shifted by one game)

RECENT = ["last_week", "season_avg", "roll3", "roll5", "ewm", "roll_std", "games_played"]
USAGE = [f"{c}_r3" for c in USAGE_COLS]
OPP = ["opp_pts_allowed", "opp_pts_allowed_rel"]
CONTEXT = ["is_home", "spread", "implied_total", "total_line", "rest_days", "is_dome",
           "temp", "wind"]
GROUPS = {"recent": RECENT, "usage": USAGE, "opponent": OPP, "context": CONTEXT}


def build_features(df, sched):
    """Return df with feature columns. Row (i, t) only uses games strictly before t."""
    df = df.copy()
    g = df.groupby("player_id", sort=False)
    gs = df.groupby(["player_id", "season"], sort=False)

    # --- recent performance
    df["last_week"] = g["y"].shift(1)
    df["season_avg"] = gs["y"].transform(lambda s: s.shift(1).expanding().mean())
    df["n_prior_season"] = gs.cumcount()                       # games already played this season
    df["roll3"] = g["y"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["roll5"] = g["y"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["ewm"] = g["y"].transform(lambda s: s.shift(1).ewm(span=5, adjust=False).mean())
    df["roll_std"] = g["y"].transform(lambda s: s.shift(1).rolling(8, min_periods=2).std())
    df["games_played"] = g.cumcount()

    # --- usage (3-game rolling means of lagged usage); carry share computed from team totals
    team_car = df.groupby(["game_id", "team"])["carries"].transform("sum")
    df["carry_share"] = np.where(team_car > 0, df["carries"] / team_car, 0.0)
    g = df.groupby("player_id", sort=False)
    for c in USAGE_COLS:
        df[f"{c}_r3"] = g[c].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

    # --- opponent: fantasy points the defence allowed to this position, last 8 games (lagged)
    allowed = (df.groupby(["season", "week", "opponent_team", "position"])["y"].sum()
                 .rename("allowed").reset_index().sort_values(["opponent_team", "position", "season", "week"]))
    ga = allowed.groupby(["opponent_team", "position"], sort=False)["allowed"]
    allowed["opp_pts_allowed"] = ga.transform(lambda s: s.shift(1).rolling(8, min_periods=2).mean())
    lg = allowed.groupby(["season", "week", "position"])["opp_pts_allowed"].transform("mean")
    allowed["opp_pts_allowed_rel"] = allowed["opp_pts_allowed"] - lg
    df = df.merge(allowed[["season", "week", "opponent_team", "position",
                           "opp_pts_allowed", "opp_pts_allowed_rel"]],
                  on=["season", "week", "opponent_team", "position"], how="left")

    # --- game context (pre-game information: lines, rest, roof, weather forecast)
    s = sched[sched.game_type == "REG"].copy()
    df = df.merge(s, on="game_id", how="left")
    df["is_home"] = (df["team"] == df["home_team"]).astype(float)
    spread = df["spread_line"]                                   # >0 means home team favoured
    home_imp = (df["total_line"] + spread) / 2
    away_imp = (df["total_line"] - spread) / 2
    df["spread"] = np.where(df["is_home"] == 1, -spread, spread)  # negative = this team favoured
    df["implied_total"] = np.where(df["is_home"] == 1, home_imp, away_imp)
    df["rest_days"] = np.where(df["is_home"] == 1, df["home_rest"], df["away_rest"])
    df["is_dome"] = df["roof"].isin(["dome", "closed"]).astype(float)
    df["temp"] = np.where(df["is_dome"] == 1, 70.0, df["temp"])
    df["wind"] = np.where(df["is_dome"] == 1, 0.0, df["wind"])

    # rows without any prior game in the same season (week 1, first game) have no history
    df = df[df["n_prior_season"] >= 1].reset_index(drop=True)
    return df


def leakage_test(df_raw, sched, season=2023, week=10):
    """Perturb every target from (season, week) onward; features for rows up to and
    including that week must not change."""
    base = build_features(df_raw, sched)
    pert = df_raw.copy()
    mask = (pert.season > season) | ((pert.season == season) & (pert.week >= week))
    rng = np.random.default_rng(0)
    for c in ["y"] + [u for u in USAGE_COLS if u in pert.columns]:   # carry_share is derived later
        pert[c] = pert[c].astype(float)   # integer columns cannot hold noise in newer pandas
        pert.loc[mask, c] = rng.normal(50, 20, mask.sum())
    new = build_features(pert, sched)
    feats = RECENT + USAGE + OPP
    key = ["player_id", "season", "week"]
    m = base.merge(new, on=key, suffixes=("_a", "_b"))
    m = m[(m.season < season) | ((m.season == season) & (m.week <= week))]
    bad = {}
    for f in feats:
        a, b = m[f + "_a"].to_numpy(float), m[f + "_b"].to_numpy(float)
        diff = ~(np.isclose(a, b, equal_nan=True))
        if diff.any():
            bad[f] = int(diff.sum())
    return bad, len(m)



# Models

def make_model(name, params):
    imp = SimpleImputer(strategy="median")
    if name == "ridge":
        return make_pipeline(imp, StandardScaler(), Ridge(alpha=params.get("alpha", 100.0)))
    if name == "rf":
        return make_pipeline(imp, RandomForestRegressor(
            n_estimators=params.get("n", 300), min_samples_leaf=25, max_features=0.5,
            n_jobs=-1, random_state=SEED))
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=params.get("depth", 3),
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                            reg_lambda=5.0, n_jobs=-1, random_state=SEED, verbosity=0)
    raise ValueError(name)


def shrunk_baseline(d, mu_pos, k):
    """b = n/(n+k) * season_avg + k/(n+k) * position mean   (n = games played this season)."""
    n = d["n_prior_season"].to_numpy(float)
    return n / (n + k) * d["season_avg"].to_numpy() + k / (n + k) * mu_pos


def fit_quantile(Xtr, ytr, alpha, seed=SEED):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=300, learning_rate=0.03,
                          num_leaves=8, min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=seed, verbose=-1)
    return m.fit(Xtr, ytr)


def pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))



# Tuning (validation season) and evaluation (test season)

def feats_for(groups):
    return [f for g in groups for f in GROUPS[g]]


def tune(df, val_season, groups):
    """Pick hyper-parameters per position on the validation season (train on earlier seasons)."""
    feats = feats_for(groups)
    best = {}
    for pos in POSITIONS:
        d = df[df.position == pos]
        tr, va = d[d.season < val_season], d[d.season == val_season]
        mu = tr.y.mean()
        # shrinkage strength k for the baseline
        ks = {k: np.sqrt(mean_squared_error(va.y, shrunk_baseline(va, mu, k))) for k in [0, 1, 2, 4, 8]}
        k = min(ks, key=ks.get)
        btr, bva = shrunk_baseline(tr, mu, k), shrunk_baseline(va, mu, k)
        res = {"k": k}
        scores = {a: np.sqrt(mean_squared_error(va.y, make_model("ridge", {"alpha": a}).fit(tr[feats], tr.y).predict(va[feats])))
                  for a in [1, 10, 100, 300, 1000]}
        res["alpha"] = min(scores, key=scores.get)
        scores = {dp: np.sqrt(mean_squared_error(va.y, make_model("xgb", {"depth": dp}).fit(tr[feats], tr.y).predict(va[feats])))
                  for dp in [2, 3, 4]}
        res["depth"] = min(scores, key=scores.get)
        best[pos] = res
    return best


def fit_predict_point(train, test, feats, hp, mu_pos):
    """Returns dict model_name -> predictions on test."""
    out = {}
    k = hp["k"]
    btr, bte = shrunk_baseline(train, mu_pos, k), shrunk_baseline(test, mu_pos, k)
    Xtr, Xte = train[feats], test[feats]
    out["Ridge"] = make_model("ridge", hp).fit(Xtr, train.y).predict(Xte)
    out["Random Forest"] = make_model("rf", hp).fit(Xtr, train.y).predict(Xte)
    out["XGBoost"] = make_model("xgb", hp).fit(Xtr, train.y).predict(Xte)
    out["Shrunk baseline"] = bte
    # novel: residual models around the shrunken baseline
    out["Residual Ridge"] = bte + make_model("ridge", hp).fit(Xtr, train.y - btr).predict(Xte)
    out["Residual XGBoost"] = bte + make_model("xgb", hp).fit(Xtr, train.y - btr).predict(Xte)
    return out


def calibrate_intervals(train_all, val_season, feats, hp_by_pos, nominal=0.8):
    """CQR offset per position, computed on the validation season (models trained earlier)."""
    off = {}
    for pos in POSITIONS:
        d = train_all[train_all.position == pos]
        tr, va = d[d.season < val_season], d[d.season == val_season]
        mu, k = tr.y.mean(), hp_by_pos[pos]["k"]
        btr, bva = shrunk_baseline(tr, mu, k), shrunk_baseline(va, mu, k)
        lo = bva + fit_quantile(tr[feats], tr.y - btr, 0.1).predict(va[feats])
        hi = bva + fit_quantile(tr[feats], tr.y - btr, 0.9).predict(va[feats])
        score = np.maximum(lo - va.y.to_numpy(), va.y.to_numpy() - hi)
        n = len(score)
        off[pos] = float(np.quantile(score, min(1.0, np.ceil((n + 1) * nominal) / n)))
    return off


def evaluate_season(df, test_season, groups, hp, offsets, out_dir, tag):
    feats = feats_for(groups)
    preds, shaps = [], []
    for pos in POSITIONS:
        d = df[df.position == pos]
        tr, te = d[d.season < test_season], d[d.season == test_season].copy()
        mu = tr.y.mean()
        # naive baselines
        te["Baseline: last week"] = te["last_week"]
        te["Baseline: season avg"] = te["season_avg"]
        te["Baseline: rolling 3"] = te["roll3"]
        te["Baseline: exp. weighted"] = te["ewm"]
        for name, p in fit_predict_point(tr, te, feats, hp[pos], mu).items():
            te[name] = p
        # intervals
        k = hp[pos]["k"]
        btr, bte = shrunk_baseline(tr, mu, k), shrunk_baseline(te, mu, k)
        te["lo_raw"] = bte + fit_quantile(tr[feats], tr.y - btr, 0.1).predict(te[feats])
        te["hi_raw"] = bte + fit_quantile(tr[feats], tr.y - btr, 0.9).predict(te[feats])
        te["lo"], te["hi"] = te["lo_raw"] - offsets[pos], te["hi_raw"] + offsets[pos]
        preds.append(te)
        # per-prediction explanations for the dashboard (XGBoost TreeSHAP, in PPR points)
        import xgboost as xgb
        mx = make_model("xgb", hp[pos]).fit(tr[feats], tr.y)
        con = mx.get_booster().predict(xgb.DMatrix(te[feats]), pred_contribs=True)
        sh = pd.DataFrame(con[:, :-1], columns=[f"shap_{f}" for f in feats], index=te.index)
        sh["shap_base"] = con[:, -1]
        shaps.append(pd.concat([te[["player_id", "season", "week", "position"]], sh], axis=1))
    P = pd.concat(preds).reset_index(drop=True)
    P.to_csv(f"{out_dir}/predictions_{tag}.csv", index=False)
    pd.concat(shaps).reset_index(drop=True).to_csv(f"{out_dir}/shap_values_{tag}.csv", index=False)
    return P


MODELS = ["Baseline: last week", "Baseline: season avg", "Baseline: rolling 3",
          "Baseline: exp. weighted", "Shrunk baseline", "Ridge", "Random Forest", "XGBoost",
          "Residual Ridge", "Residual XGBoost"]


def point_metrics(P):
    rows = []
    for m in MODELS:
        q = P.dropna(subset=[m])
        r = dict(Model=m, MAE=mean_absolute_error(q.y, q[m]),
                 RMSE=np.sqrt(mean_squared_error(q.y, q[m])), R2=r2_score(q.y, q[m]))
        for pos in POSITIONS:
            s = q[q.position == pos]
            r[f"R2_{pos}"] = r2_score(s.y, s[m])
            r[f"MAE_{pos}"] = mean_absolute_error(s.y, s[m])
        rows.append(r)
    return pd.DataFrame(rows)


def week_bootstrap(P, model, ref, n_boot=2000, seed=SEED):
    """Bootstrap over weeks: CI for RMSE of `model`, and paired RMSE/MAE difference vs `ref`."""
    q = P.dropna(subset=[model, ref])
    wk = q.groupby("week").apply(lambda s: pd.Series({
        "n": len(s), "sse_m": ((s.y - s[model]) ** 2).sum(), "sse_r": ((s.y - s[ref]) ** 2).sum(),
        "sae_m": (s.y - s[model]).abs().sum(), "sae_r": (s.y - s[ref]).abs().sum()}))
    rng = np.random.default_rng(seed)
    W = wk.to_numpy()
    idx = rng.integers(0, len(W), size=(n_boot, len(W)))
    S = W[idx].sum(axis=1)
    rmse_m, rmse_r = np.sqrt(S[:, 1] / S[:, 0]), np.sqrt(S[:, 2] / S[:, 0])
    mae_m, mae_r = S[:, 3] / S[:, 0], S[:, 4] / S[:, 0]
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    return dict(Model=model, RMSE_CI_low=ci(rmse_m)[0], RMSE_CI_high=ci(rmse_m)[1],
                dRMSE_vs_ref=np.mean(rmse_m - rmse_r), dRMSE_CI_low=ci(rmse_m - rmse_r)[0],
                dRMSE_CI_high=ci(rmse_m - rmse_r)[1], dMAE_vs_ref=np.mean(mae_m - mae_r),
                dMAE_CI_low=ci(mae_m - mae_r)[0], dMAE_CI_high=ci(mae_m - mae_r)[1],
                p_better_RMSE=float(np.mean(rmse_m < rmse_r)))


def ranking_metrics(P, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for m in MODELS:
        for pos in POSITIONS:
            s = P[(P.position == pos)].dropna(subset=[m])
            sp, hit = [], []
            for _, w in s.groupby("week"):
                if len(w) < 12:
                    continue
                sp.append(spearmanr(w[m], w.y).correlation)
                top_p = set(w.nlargest(12, m).index)
                top_a = set(w.nlargest(12, "y").index)
                hit.append(len(top_p & top_a) / 12)
            sp, hit = np.array(sp), np.array(hit)
            b = rng.integers(0, len(sp), size=(n_boot, len(sp)))
            rows.append(dict(Model=m, Position=pos, Spearman=np.nanmean(sp),
                             Spearman_CI_low=np.nanpercentile(np.nanmean(sp[b], 1), 2.5),
                             Spearman_CI_high=np.nanpercentile(np.nanmean(sp[b], 1), 97.5),
                             Top12_hit=hit.mean()))
    return pd.DataFrame(rows)


def interval_metrics(P):
    rows = []
    for pos in POSITIONS + ["ALL"]:
        s = P if pos == "ALL" else P[P.position == pos]
        for kind, lo, hi in [("raw quantile", "lo_raw", "hi_raw"), ("conformal-adjusted", "lo", "hi")]:
            rows.append(dict(Position=pos, Interval=kind,
                             Coverage_80=float(((s.y >= s[lo]) & (s.y <= s[hi])).mean()),
                             Mean_width=float((s[hi] - s[lo]).mean()),
                             Pinball_0_1=pinball(s.y, s[lo], 0.1), Pinball_0_9=pinball(s.y, s[hi], 0.9)))
    return pd.DataFrame(rows)


def lineup_sim(P):
    """Weekly lineup: 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX (RB/WR/TE), chosen from all players with
    a prediction. This is an idealised pool (not a real roster), so compare models relatively."""
    slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
    res = {m: [] for m in MODELS + ["Oracle (actual points)"]}
    for wk, w in P.groupby(["season", "week"]):
        for m in res:
            key = "y" if m.startswith("Oracle") else m
            ww = w.dropna(subset=[key])
            chosen, total = [], 0.0
            for pos, n in slots.items():
                top = ww[ww.position == pos].nlargest(n, key)
                chosen += list(top.index); total += top.y.sum()
            flex = ww[ww.position.isin(["RB", "WR", "TE"]) & ~ww.index.isin(chosen)].nlargest(1, key)
            total += flex.y.sum()
            res[m].append(total)
    return pd.DataFrame({"Model": list(res), "Mean_lineup_points": [np.mean(v) for v in res.values()]})


def ablation(df, test_season, val_season, hp):
    """Add feature groups one at a time (cumulative) and report test RMSE/R2 for Ridge & XGBoost."""
    steps = [("recent", ["recent"]), ("+ usage", ["recent", "usage"]),
             ("+ opponent", ["recent", "usage", "opponent"]),
             ("+ context", ["recent", "usage", "opponent", "context"])]
    rows = []
    for name, groups in steps:
        feats = feats_for(groups)
        for mname in ["ridge", "xgb"]:
            preds = []
            for pos in POSITIONS:
                d = df[df.position == pos]
                tr, te = d[d.season < test_season], d[d.season == test_season]
                p = make_model(mname, hp[pos]).fit(tr[feats], tr.y).predict(te[feats])
                preds.append(pd.DataFrame({"y": te.y.values, "p": p}))
            q = pd.concat(preds)
            rows.append(dict(Features=name, Model=mname, MAE=mean_absolute_error(q.y, q.p),
                             RMSE=np.sqrt(mean_squared_error(q.y, q.p)), R2=r2_score(q.y, q.p)))
    return pd.DataFrame(rows)


def shap_importance(df, test_season, groups, hp, out_dir):
    import xgboost as xgb
    feats = feats_for(groups)
    rows = []
    for pos in POSITIONS:
        d = df[df.position == pos]
        tr, te = d[d.season < test_season], d[d.season == test_season]
        m = make_model("xgb", hp[pos]).fit(tr[feats], tr.y)
        # XGBoost's native TreeSHAP (identical values to shap.TreeExplainer, but avoids the
        # shap/xgboost base_score parsing bug in newer xgboost releases). Last column = bias.
        contrib = m.get_booster().predict(xgb.DMatrix(te[feats]), pred_contribs=True)
        sv = contrib[:, :-1]
        imp = np.abs(sv).mean(axis=0)
        rows += [dict(Position=pos, Feature=f, MeanAbsSHAP=v) for f, v in zip(feats, imp)]
    out = pd.DataFrame(rows).sort_values(["Position", "MeanAbsSHAP"], ascending=[True, False])
    out.to_csv(f"{out_dir}/shap_importance.csv", index=False)
    return out



# Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2012)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--val-season", type=int, default=2024)
    ap.add_argument("--test-season", type=int, default=2025)
    ap.add_argument("--features", choices=["recent", "full"], default="full")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 30)

    stats, sched = load_raw(a.start, a.end)
    raw = clean(stats)
    print(f"Clean dataset: {len(raw):,} player-weeks, {raw.player_id.nunique():,} players, "
          f"seasons {raw.season.min()}-{raw.season.max()}")
    print(raw.groupby("position").y.agg(["count", "mean", "std"]).round(2))

    bad, n = leakage_test(raw, sched)
    print(f"\nLeakage test on {n:,} rows: " + ("PASSED (no feature changed)" if not bad else f"FAILED {bad}"))

    df = build_features(raw, sched)
    print(f"Modeling rows (>=1 prior game in season): {len(df):,}")
    groups = ["recent"] if a.features == "recent" else ["recent", "usage", "opponent", "context"]

    hp = tune(df, a.val_season, groups)
    print("\nTuned hyper-parameters (validation season %d):" % a.val_season, hp)
    offsets = calibrate_intervals(df, a.val_season, feats_for(groups), hp)
    print("Conformal offsets:", {k: round(v, 2) for k, v in offsets.items()})

    P = evaluate_season(df, a.test_season, groups, hp, offsets, a.out, str(a.test_season))
    pm = point_metrics(P); pm.to_csv(f"{a.out}/metrics_point.csv", index=False)
    print(f"\n=== Test season {a.test_season}: overall ({len(P):,} player-weeks) ===")
    print(pm[["Model", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))
    print("\nR2 by position"); print(pm[["Model"] + [f"R2_{p}" for p in POSITIONS]].round(3).to_string(index=False))
    print("\nMAE by position"); print(pm[["Model"] + [f"MAE_{p}" for p in POSITIONS]].round(3).to_string(index=False))

    ref = "Baseline: season avg"
    ci = pd.DataFrame([week_bootstrap(P, m, ref) for m in MODELS if m != ref])
    ci.to_csv(f"{a.out}/bootstrap_vs_season_avg.csv", index=False)
    print("\n=== Paired bootstrap over weeks vs season-average baseline (negative = better) ===")
    print(ci.round(3).to_string(index=False))

    rk = ranking_metrics(P); rk.to_csv(f"{a.out}/metrics_ranking.csv", index=False)
    print("\n=== Ranking quality (mean over weeks) ===")
    print(rk.pivot(index="Model", columns="Position", values="Spearman").loc[MODELS].round(3))
    print(rk.pivot(index="Model", columns="Position", values="Top12_hit").loc[MODELS].round(3))

    im = interval_metrics(P); im.to_csv(f"{a.out}/metrics_intervals.csv", index=False)
    print("\n=== Floor/ceiling intervals (nominal 80%) ==="); print(im.round(3).to_string(index=False))

    ls = lineup_sim(P); ls.to_csv(f"{a.out}/lineup_sim.csv", index=False)
    print("\n=== Start/sit lineup simulation (mean weekly points) ==="); print(ls.round(2).to_string(index=False))

    if not a.quick:
        ab = ablation(df, a.test_season, a.val_season, hp); ab.to_csv(f"{a.out}/ablation.csv", index=False)
        print("\n=== Ablation: cumulative feature groups ==="); print(ab.round(3).to_string(index=False))
        if a.features == "full":
            sh = shap_importance(df, a.test_season, groups, hp, a.out)
            print("\n=== Top SHAP features per position (XGBoost) ===")
            print(sh.groupby("Position").head(5).round(3).to_string(index=False))

        # supplementary: 2026 weeks played so far (train on all earlier seasons)
        if a.end > a.test_season and (df.season == a.end).any():
            P26 = evaluate_season(df, a.end, groups, hp, offsets, a.out, str(a.end))
            pm26 = point_metrics(P26); pm26.to_csv(f"{a.out}/metrics_point_{a.end}.csv", index=False)
            print(f"\n=== Supplementary: {a.end} (weeks played so far: {P26.week.max()}) ===")
            print(pm26[["Model", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
