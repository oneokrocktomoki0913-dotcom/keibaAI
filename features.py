"""
features.py - 厳格な時系列リーク防止・当日トラックバイアス自動集計・特徴量エンジニアリング
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

CLASS_LEVEL_MAP: Dict[str, float] = {
    "新馬": 1.0,
    "未勝利": 1.5,
    "1勝": 2.5,
    "2勝": 3.5,
    "3勝": 4.5,
    "OP": 5.5,
    "G3": 6.5,
    "G2": 7.5,
    "G1": 8.5,
}

# オッズ完全分離のためモデル入力から厳格に除外する列
FORBIDDEN_ODDS_COLUMNS = {
    "win_odds",
    "popularity",
    "place_odds_low",
    "place_odds_est",
    "shin_win_prob",
}

# Stage 1 基礎能力特徴量（全JRAレース共通・オッズ一切不使用）
STAGE1_BASE_FEATURES: List[str] = [
    "surface_code",
    "distance",
    "track_cond_code",
    "is_heavy_track",
    "field_size",
    "bracket_no",
    "horse_no",
    "sex_code",
    "age",
    "impost",
    "horse_weight",
    "weight_diff",
    "weight_diff_pct",
    "prev1_horse_weight",
    "prev1_weight_diff",
    "prev3_weight_mean",
    "past_best_weight",
    "weight_diff_from_best",
    "abs_weight_diff_from_best",
    "weight_rebound_score",
    "career_runs",
    "days_since_prev_race",
    "is_layoff_over_90d",
    "impost_diff_prev",
    # 過去1〜5走 成績履歴
    "prev1_finish",
    "prev2_finish",
    "prev3_finish",
    "prev4_finish",
    "prev5_finish",
    "prev1_finish_norm",
    "prev3_finish_norm_mean",
    "prev5_finish_norm_mean",
    "prev5_best_finish",
    "prev1_margin",
    "prev3_margin_mean",
    "prev5_margin_min",
    "prev1_c4_ratio",
    "prev3_c4_ratio_mean",
    "early_speed_index",
    "prev1_last3f_rank",
    "prev3_last3f_rank_mean",
    "prev1_last3f_z",
    "prev3_last3f_z_mean",
    "prev1_race_level",
    "prev3_race_level_mean",
    "prev5_race_level_max",
    # 適性実績（同距離・同場・道悪）
    "same_dist_top3_rate",
    "same_dist_runs",
    "same_venue_top3_rate",
    "same_venue_runs",
    "same_surface_top3_rate",
    "heavy_track_top3_rate",
    "heavy_track_runs",
    "heavy_aptitude_interaction",
    # 人的・血統 ベイズ平滑化 Target Encoding
    "jockey_top2_rate",
    "jockey_top3_rate",
    "jockey_vd_top2_rate",
    "jockey_vd_top3_rate",
    "jockey_heavy_top2_rate",
    "jockey_heavy_top3_rate",
    "trainer_top2_rate",
    "trainer_top3_rate",
    "trainer_vd_top2_rate",
    "trainer_vd_top3_rate",
    "trainer_heavy_top2_rate",
    "trainer_heavy_top3_rate",
    "sire_top2_rate",
    "sire_top3_rate",
    "sire_vd_top2_rate",
    "sire_vd_top3_rate",
    "sire_heavy_top2_rate",
    "sire_heavy_top3_rate",
    # 人馬コンビ過去実績 ＆ 騎手の「勝ち馬タイプ（先行vs差し・末脚）」相性特徴量
    "combo_prior_runs",
    "combo_top3_rate",
    "jockey_win_front_share",
    "jockey_win_fast3f_share",
    "jockey_horse_style_fit",
    "jockey_graded_top3_rate",
    "ability_composite_raw",
]

# レース内相対化（Zスコア＆順位）を生成する主要能力特徴量
RELATIVIZE_COLUMNS: List[str] = [
    "ability_composite_raw",
    "prev3_finish_norm_mean",
    "prev3_margin_mean",
    "prev3_last3f_z_mean",
    "prev3_race_level_mean",
    "same_dist_top3_rate",
    "same_venue_top3_rate",
    "jockey_vd_top3_rate",
    "trainer_vd_top3_rate",
    "sire_vd_top3_rate",
    "impost",
]

# Stage 2 重賞特化で追加する特徴量（Stage1出力＋重賞特有因子＋当日トラックバイアス）
STAGE2_EXTRA_FEATURES: List[str] = [
    "stage1_win_prob",
    "stage1_top3_prob",
    "z_stage1_score",
    "rank_stage1_score",
    "class_level",
    "class_change",
    "is_step_up_graded",
    "is_drop_from_g1",
    "age3_weight_allowance",
    "prev1_is_g1",
    "prev1_g1_finish_score",
    "best_g1_finish_score",
    "graded_top3_count",
    # 当日トラックバイアス特徴量
    "tb_sample_races",
    "tb_inner_top3_rate",
    "tb_outer_top3_rate",
    "tb_inner_adv",
    "tb_front_top3_rate",
    "tb_closer_top3_rate",
    "tb_front_adv",
    "tb_std_time_diff",
    "tb_bracket_fit",
    "tb_style_fit",
    "tb_time_fit",
]


def get_stage1_feature_names() -> List[str]:
    rel_cols: List[str] = []
    for col in RELATIVIZE_COLUMNS:
        rel_cols.append(f"z_{col}")
        rel_cols.append(f"rank_{col}")
    feats = STAGE1_BASE_FEATURES + rel_cols
    assert not (set(feats) & FORBIDDEN_ODDS_COLUMNS), "Odds leakage detected in Stage 1 features!"
    return feats


def get_stage2_feature_names() -> List[str]:
    feats = get_stage1_feature_names() + STAGE2_EXTRA_FEATURES
    assert not (set(feats) & FORBIDDEN_ODDS_COLUMNS), "Odds leakage detected in Stage 2 features!"
    return feats


def _distance_bucket(dist_series: pd.Series) -> pd.Series:
    return pd.cut(
        dist_series,
        bins=[0, 1400, 1800, 2200, 5000],
        labels=["SPRINT", "MILE", "INTERMEDIATE", "LONG"],
    ).astype(str)


def _bayesian_date_target_encoding(
    df: pd.DataFrame,
    group_cols: List[str],
    prior_top2: float = 0.133,
    prior_top3: float = 0.200,
    m_smooth: float = 15.0,
    prefix: str = "ent",
) -> Tuple[pd.Series, pd.Series]:
    """
    厳格に「当該レース開催日より前 (date < current_date)」の確定結果のみを用いた
    ベイズ平滑化付き連対率・複勝率 Target Encoding。同日・未来リークを完全に遮断する。
    """
    valid = df["finish_pos"].notna()
    work = df[group_cols + ["race_date"]].copy()
    work["_runs"] = valid.astype(float)
    work["_top2"] = (valid & (df["finish_pos"] <= 2)).astype(float)
    work["_top3"] = (valid & (df["finish_pos"] <= 3)).astype(float)

    daily = (
        work.groupby(group_cols + ["race_date"], as_index=False, sort=True)[
            ["_runs", "_top2", "_top3"]
        ]
        .sum()
        .sort_values(group_cols + ["race_date"])
    )

    cum = daily.groupby(group_cols)[["_runs", "_top2", "_top3"]].cumsum()
    daily["prior_runs"] = cum["_runs"] - daily["_runs"]
    daily["prior_top2"] = cum["_top2"] - daily["_top2"]
    daily["prior_top3"] = cum["_top3"] - daily["_top3"]

    daily[f"{prefix}_top2_rate"] = (daily["prior_top2"] + m_smooth * prior_top2) / (
        daily["prior_runs"] + m_smooth
    )
    daily[f"{prefix}_top3_rate"] = (daily["prior_top3"] + m_smooth * prior_top3) / (
        daily["prior_runs"] + m_smooth
    )

    merged = df[group_cols + ["race_date"]].merge(
        daily[group_cols + ["race_date", f"{prefix}_top2_rate", f"{prefix}_top3_rate"]],
        on=group_cols + ["race_date"],
        how="left",
    )
    return (
        merged[f"{prefix}_top2_rate"].fillna(prior_top2).values,
        merged[f"{prefix}_top3_rate"].fillna(prior_top3).values,
    )


def _compute_sameday_track_bias(df: pd.DataFrame) -> pd.DataFrame:
    """
    同日・同競馬場・同コース種別（芝/ダート）で「当該レース番号より前 (race_no < current_race_no)」に
    確定した先行レース結果のみを集計し、当日トラックバイアス特徴量を自動生成する。
    """
    # まず過去良馬場の基準時計 (venue, surface, distance ごとの過去日までの1着平均タイム) をリークなしで算出
    completed_good = df[
        df["finish_pos"].notna()
        & (df["finish_pos"] == 1)
        & (df["track_condition"] == "良")
        & df["finish_time"].notna()
    ][["venue", "surface", "distance", "race_date", "finish_time"]].copy()

    if not completed_good.empty:
        daily_std = (
            completed_good.groupby(["venue", "surface", "distance", "race_date"], as_index=False)
            .agg(t_sum=("finish_time", "sum"), t_cnt=("finish_time", "count"))
            .sort_values(["venue", "surface", "distance", "race_date"])
        )
        cum_std = daily_std.groupby(["venue", "surface", "distance"])[["t_sum", "t_cnt"]].cumsum()
        daily_std["prior_sum"] = cum_std["t_sum"] - daily_std["t_sum"]
        daily_std["prior_cnt"] = cum_std["t_cnt"] - daily_std["t_cnt"]
    else:
        daily_std = pd.DataFrame(
            columns=["venue", "surface", "distance", "race_date", "prior_sum", "prior_cnt"]
        )

    # レース単位テーブル構築（Python lambda を使わず完全Cythonベクトル化）
    df_tb_in = df[
        ["race_id", "race_date", "venue", "surface", "distance", "race_no", "finish_pos", "finish_time"]
    ].copy()
    df_tb_in["_has_fpos"] = df_tb_in["finish_pos"].notna()
    race_meta = (
        df_tb_in.groupby("race_id", as_index=False, sort=False)
        .agg(
            race_date=("race_date", "first"),
            venue=("venue", "first"),
            surface=("surface", "first"),
            distance=("distance", "first"),
            race_no=("race_no", "first"),
            has_result=("_has_fpos", "any"),
            win_time=("finish_time", "min"),
        )
        .sort_values(["race_date", "venue", "surface", "race_no", "race_id"])
        .reset_index(drop=True)
    )

    # 理論基準時計 (芝: 59.5秒/1000m, ダート: 61.8秒/1000m) をプライアにして過去基準時計と平滑化
    default_speed = np.where(race_meta["surface"] == "芝", 59.5, 61.8)
    prior_base_time = race_meta["distance"] / 1000.0 * default_speed

    if not daily_std.empty:
        daily_std["end_sum"] = daily_std["prior_sum"] + daily_std["t_sum"]
        daily_std["end_cnt"] = daily_std["prior_cnt"] + daily_std["t_cnt"]
        std_lookup_fast: Dict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            (str(k[0]), str(k[1]), int(k[2])): (
                g["race_date"].to_numpy(),
                g["end_sum"].to_numpy(dtype=float),
                g["end_cnt"].to_numpy(dtype=float),
            )
            for k, g in daily_std.sort_values("race_date").groupby(["venue", "surface", "distance"], sort=False)
        }
        est_std_times = np.empty(len(race_meta), dtype=float)
        for pos_i, (v_val, s_val, d_val, dt_val, theo_t) in enumerate(
            zip(
                race_meta["venue"].to_numpy(),
                race_meta["surface"].to_numpy(),
                race_meta["distance"].to_numpy(dtype=int),
                race_meta["race_date"].to_numpy(),
                prior_base_time.to_numpy(dtype=float),
            )
        ):
            entry = std_lookup_fast.get((str(v_val), str(s_val), int(d_val)))
            if entry is not None:
                idx_prev = int(np.searchsorted(entry[0], dt_val, side="left")) - 1
                if idx_prev >= 0:
                    est_std_times[pos_i] = (entry[1][idx_prev] + 2.0 * theo_t) / (entry[2][idx_prev] + 2.0)
                    continue
            est_std_times[pos_i] = theo_t
        race_meta["std_base_time"] = est_std_times
    else:
        race_meta["std_base_time"] = prior_base_time

    # 1000m換算の時計差 (実走1着時計 - 基準時計) / (distance / 1000)
    race_meta["race_time_diff_1000m"] = np.where(
        race_meta["has_result"] & race_meta["win_time"].notna(),
        (race_meta["win_time"] - race_meta["std_base_time"]) / (race_meta["distance"] / 1000.0),
        np.nan,
    )

    # 各確定レースごとの枠番別・脚質別集計（完全ベクトル化）
    valid_df = df[df["finish_pos"].notna()].copy()
    if not valid_df.empty:
        f_sz = valid_df.groupby("race_id")["horse_no"].transform("count").clip(lower=1)
        c4_r = (valid_df["corner4_pos"].fillna(f_sz * 0.5)) / f_sz
        is_in = valid_df["bracket_no"] <= 4
        is_fr = (c4_r <= 0.40) | valid_df["running_style"].isin(["逃げ", "先行"])
        is_t3 = (valid_df["finish_pos"] <= 3).astype(float)

        valid_df["inner_n"] = is_in.astype(float)
        valid_df["inner_top3"] = valid_df["inner_n"] * is_t3
        valid_df["outer_n"] = (~is_in).astype(float)
        valid_df["outer_top3"] = valid_df["outer_n"] * is_t3
        valid_df["front_n"] = is_fr.astype(float)
        valid_df["front_top3"] = valid_df["front_n"] * is_t3
        valid_df["closer_n"] = (~is_fr).astype(float)
        valid_df["closer_top3"] = valid_df["closer_n"] * is_t3

        per_race_bias = valid_df.groupby("race_id", as_index=False, sort=False)[
            [
                "inner_n",
                "inner_top3",
                "outer_n",
                "outer_top3",
                "front_n",
                "front_top3",
                "closer_n",
                "closer_top3",
            ]
        ].sum()
        race_meta = race_meta.merge(per_race_bias, on="race_id", how="left")
    else:
        for c in (
            "inner_n",
            "inner_top3",
            "outer_n",
            "outer_top3",
            "front_n",
            "front_top3",
            "closer_n",
            "closer_top3",
        ):
            race_meta[c] = 0.0

    for c in (
        "inner_n",
        "inner_top3",
        "outer_n",
        "outer_top3",
        "front_n",
        "front_top3",
        "closer_n",
        "closer_top3",
    ):
        race_meta[c] = race_meta[c].fillna(0.0)

    # 同日・同場・同芝ダ内で厳密に race_no < target_race_no の確定先行レースのみをベクトル累積集計
    done_mask = race_meta["has_result"].astype(bool)
    td_ok = done_mask & race_meta["race_time_diff_1000m"].notna()
    race_meta["_done_cnt"] = done_mask.astype(float)
    race_meta["_td_val"] = np.where(td_ok, race_meta["race_time_diff_1000m"].fillna(0.0), 0.0)
    race_meta["_td_cnt"] = td_ok.astype(float)
    for bc in ("inner_n", "inner_top3", "outer_n", "outer_top3", "front_n", "front_top3", "closer_n", "closer_top3"):
        race_meta[f"_d_{bc}"] = np.where(done_mask, race_meta[bc], 0.0)

    rno_cols = [
        "_done_cnt",
        "_d_inner_n",
        "_d_inner_top3",
        "_d_outer_n",
        "_d_outer_top3",
        "_d_front_n",
        "_d_front_top3",
        "_d_closer_n",
        "_d_closer_top3",
        "_td_val",
        "_td_cnt",
    ]
    by_rno = (
        race_meta.groupby(["race_date", "venue", "surface", "race_no"], as_index=False, sort=True)[rno_cols]
        .sum()
        .sort_values(["race_date", "venue", "surface", "race_no"])
    )
    rno_cum = by_rno.groupby(["race_date", "venue", "surface"], sort=False)[rno_cols].cumsum()
    for c_rn in rno_cols:
        by_rno[f"p_{c_rn}"] = rno_cum[c_rn] - by_rno[c_rn]

    m_b = 8.0
    n_prec_arr = by_rno["p__done_cnt"].to_numpy(dtype=float)
    has_p = n_prec_arr > 0.0
    in_r = np.where(has_p, (by_rno["p__d_inner_top3"] + m_b * 0.20) / (by_rno["p__d_inner_n"] + m_b), 0.20)
    out_r = np.where(has_p, (by_rno["p__d_outer_top3"] + m_b * 0.20) / (by_rno["p__d_outer_n"] + m_b), 0.20)
    fr_r = np.where(has_p, (by_rno["p__d_front_top3"] + m_b * 0.28) / (by_rno["p__d_front_n"] + m_b), 0.28)
    cl_r = np.where(has_p, (by_rno["p__d_closer_top3"] + m_b * 0.15) / (by_rno["p__d_closer_n"] + m_b), 0.15)
    td_c = by_rno["p__td_cnt"].to_numpy(dtype=float)
    td_m = np.where(has_p & (td_c > 0.0), by_rno["p__td_val"].to_numpy(dtype=float) / (td_c + 1.0), 0.0)

    by_rno["tb_sample_races"] = n_prec_arr
    by_rno["tb_inner_top3_rate"] = in_r
    by_rno["tb_outer_top3_rate"] = out_r
    by_rno["tb_inner_adv"] = np.where(has_p, in_r - out_r, 0.0)
    by_rno["tb_front_top3_rate"] = fr_r
    by_rno["tb_closer_top3_rate"] = cl_r
    by_rno["tb_front_adv"] = np.where(has_p, (fr_r - 0.28) - (cl_r - 0.15), 0.0)
    by_rno["tb_std_time_diff"] = td_m

    tb_out_cols = [
        "tb_sample_races",
        "tb_inner_top3_rate",
        "tb_outer_top3_rate",
        "tb_inner_adv",
        "tb_front_top3_rate",
        "tb_closer_top3_rate",
        "tb_front_adv",
        "tb_std_time_diff",
    ]
    tb_df = race_meta[["race_id", "race_date", "venue", "surface", "race_no"]].merge(
        by_rno[["race_date", "venue", "surface", "race_no"] + tb_out_cols],
        on=["race_date", "venue", "surface", "race_no"],
        how="left",
    )[["race_id"] + tb_out_cols]
    return df[["race_id"]].merge(tb_df, on="race_id", how="left")


def build_features(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame | None = None,
    sameday_preceding_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    全履歴データ（＋任意の当日先行レース結果＋予測対象出馬表）を結合し、
    一切の未来リークを排除して全特徴量を生成する。
    target_df が指定された場合は target_df に対応する特徴量行のみを返す。
    """
    frames: List[pd.DataFrame] = []
    if history_df is not None and not history_df.empty:
        h = history_df.copy()
        h["_is_target"] = False
        frames.append(h)

    if sameday_preceding_df is not None and not sameday_preceding_df.empty:
        sp = sameday_preceding_df.copy()
        sp["_is_target"] = False
        frames.append(sp)

    if target_df is not None and not target_df.empty:
        t = target_df.copy()
        t["finish_pos"] = np.nan
        t["finish_time"] = np.nan
        t["margin_sec"] = np.nan
        t["corner4_pos"] = np.nan
        t["last_3f"] = np.nan
        t["_is_target"] = True
        frames.append(t)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # 同一 (race_id, horse_no) が履歴とtarget双方にある場合は _is_target 優先（再予測時用）
    df = df.sort_values("_is_target").drop_duplicates(
        subset=["race_id", "horse_no"], keep="last"
    )

    df["race_date"] = pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d")
    df["_date_dt"] = pd.to_datetime(df["race_date"])
    df = df.sort_values(
        ["race_date", "race_no", "race_id", "_is_target", "horse_no"]
    ).reset_index(drop=True)

    # 基本エンコーディング
    df["surface_code"] = np.where(df["surface"] == "芝", 0.0, 1.0)
    cond_map = {"良": 0.0, "稍重": 1.0, "重": 2.0, "不良": 3.0}
    df["track_cond_code"] = df["track_condition"].map(cond_map).fillna(0.0)
    df["is_heavy_track"] = (df["track_cond_code"] >= 1.0).astype(float)
    sex_map = {"牡": 0.0, "牝": 1.0, "セ": 2.0}
    df["sex_code"] = df["sex"].map(sex_map).fillna(0.0)
    counted_n = df.groupby("race_id")["horse_no"].transform("count").astype(float)
    max_hno = df.groupby("race_id")["horse_no"].transform("max").fillna(14.0).astype(float)
    max_fpos = df.groupby("race_id")["finish_pos"].transform("max").fillna(14.0).astype(float)
    # 競走馬個別過去走レコード（単頭のみ収録の過去レース）でも正確な頭数スケールを保つ
    df["field_size"] = np.where(
        counted_n >= 5.0, counted_n, np.maximum(np.maximum(max_hno, max_fpos), 14.0)
    )
    df["class_level"] = df["race_class"].map(CLASS_LEVEL_MAP).fillna(2.5)
    df["dist_bucket"] = _distance_bucket(df["distance"])
    df["weight_diff_pct"] = df["weight_diff"] / df["horse_weight"].clip(lower=350.0) * 100.0

    # 各確定レース内の正規化着順・上がり3F順位・上がり3F Zスコア（過去走集計用の事前計算）
    valid_mask = df["finish_pos"].notna()
    df["_finish_norm"] = np.where(
        valid_mask,
        np.clip(1.0 - (df["finish_pos"] - 1.0) / (df["field_size"] - 1.0).clip(lower=1.0), 0.0, 1.0),
        np.nan,
    )
    df["_c4_ratio"] = np.where(
        df["corner4_pos"].notna(),
        np.clip(df["corner4_pos"] / df["field_size"].clip(lower=1.0), 0.03, 1.0),
        np.nan,
    )
    raw_l3f_rank = df.groupby("race_id")["last_3f"].rank(method="min", ascending=True)
    l3f_mean = df.groupby("race_id")["last_3f"].transform("mean")
    l3f_std = df.groupby("race_id")["last_3f"].transform("std").fillna(0.75).replace(0, 0.75)

    # 単頭のみの過去走レコード用の基準上がり3F補正
    emp_l3f_mean = np.where(
        df["surface"] == "芝",
        np.where(df["is_heavy_track"] > 0.5, 35.8, 34.7),
        np.where(df["is_heavy_track"] > 0.5, 36.9, 37.4),
    )
    eff_l3f_mean = np.where(counted_n >= 5.0, l3f_mean, emp_l3f_mean)
    eff_l3f_std = np.where(counted_n >= 5.0, l3f_std, 0.75)

    # 上がり3Fは速い(値が小さい)ほど優秀なので符号反転
    df["_last3f_good_z"] = np.where(
        df["last_3f"].notna(), -(df["last_3f"] - eff_l3f_mean) / eff_l3f_std, np.nan
    )
    est_l3f_rank = np.clip(
        np.round((df["field_size"] + 1.0) / 2.0 - df["_last3f_good_z"].fillna(0.0) * 3.2),
        1.0,
        df["field_size"],
    )
    df["_last3f_rank"] = np.where(counted_n >= 5.0, raw_l3f_rank, est_l3f_rank)
    df["_is_g1_race"] = (df["grade"] == "G1").astype(float)
    df["_g1_finish_score"] = np.where(
        valid_mask & (df["grade"] == "G1"),
        np.clip(1.0 - (df["finish_pos"] - 1.0) / 15.0, 0.0, 1.0),
        0.0,
    )
    df["_is_graded_top3"] = np.where(
        valid_mask & df["grade"].isin(["G1", "G2", "G3"]) & (df["finish_pos"] <= 3),
        1.0,
        0.0,
    )

    # 馬ごとの事前累積パフォーマンス（相手関係レベル算出用・当該レースより前のみ・完全Cythonベクトル化）
    df["_fnorm_valid"] = df["_finish_norm"].notna().astype(float)
    df["_fnorm_zero"] = df["_finish_norm"].fillna(0.0)
    g_horse = df.groupby("horse_id", sort=False)
    df["career_runs"] = g_horse["_fnorm_valid"].cumsum() - df["_fnorm_valid"]
    prior_perf_sum = g_horse["_fnorm_zero"].cumsum() - df["_fnorm_zero"]
    df["_horse_prior_rating"] = (prior_perf_sum + 2.0 * 0.45) / (df["career_runs"] + 2.0)

    # 各レースのレベル（クラス基準値 + 出走メンバーの事前レーティング平均［自身除く］）
    race_rating_sum = df.groupby("race_id")["_horse_prior_rating"].transform("sum")
    opp_rating_mean = (race_rating_sum - df["_horse_prior_rating"]) / (
        df["field_size"] - 1.0
    ).clip(lower=1.0)
    df["_this_race_level"] = df["class_level"] + 2.5 * (opp_rating_mean - 0.45)

    # --- 馬の過去1〜5走履歴特徴量 (すべて shift(1..5) で未来リーク完全遮断) ---
    for k in range(1, 6):
        df[f"prev{k}_finish"] = g_horse["finish_pos"].shift(k).fillna(8.0)
        df[f"_prev{k}_fnorm"] = g_horse["_finish_norm"].shift(k)
        df[f"_prev{k}_margin"] = g_horse["margin_sec"].shift(k)
        df[f"_prev{k}_c4r"] = g_horse["_c4_ratio"].shift(k)
        df[f"_prev{k}_l3frank"] = g_horse["_last3f_rank"].shift(k)
        df[f"_prev{k}_l3fz"] = g_horse["_last3f_good_z"].shift(k)
        df[f"_prev{k}_rlvl"] = g_horse["_this_race_level"].shift(k)

    df["prev1_finish_norm"] = df["_prev1_fnorm"].fillna(0.45)
    df["prev3_finish_norm_mean"] = (
        df[["_prev1_fnorm", "_prev2_fnorm", "_prev3_fnorm"]].mean(axis=1).fillna(0.45)
    )
    df["prev5_finish_norm_mean"] = (
        df[["_prev1_fnorm", "_prev2_fnorm", "_prev3_fnorm", "_prev4_fnorm", "_prev5_fnorm"]]
        .mean(axis=1)
        .fillna(0.45)
    )
    df["prev5_best_finish"] = (
        df[[f"prev{k}_finish" for k in range(1, 6)]].min(axis=1).fillna(8.0)
    )

    df["prev1_margin"] = df["_prev1_margin"].fillna(0.8)
    df["prev3_margin_mean"] = (
        df[["_prev1_margin", "_prev2_margin", "_prev3_margin"]].mean(axis=1).fillna(0.8)
    )
    df["prev5_margin_min"] = (
        df[[f"_prev{k}_margin" for k in range(1, 6)]].min(axis=1).fillna(0.8)
    )

    df["prev1_c4_ratio"] = df["_prev1_c4r"].fillna(0.50)
    df["prev3_c4_ratio_mean"] = (
        df[["_prev1_c4r", "_prev2_c4r", "_prev3_c4r"]].mean(axis=1).fillna(0.50)
    )
    df["early_speed_index"] = 1.0 - df["prev3_c4_ratio_mean"]

    df["prev1_last3f_rank"] = df["_prev1_l3frank"].fillna(7.5)
    df["prev3_last3f_rank_mean"] = (
        df[["_prev1_l3frank", "_prev2_l3frank", "_prev3_l3frank"]].mean(axis=1).fillna(7.5)
    )
    df["prev1_last3f_z"] = df["_prev1_l3fz"].fillna(0.0)
    df["prev3_last3f_z_mean"] = (
        df[["_prev1_l3fz", "_prev2_l3fz", "_prev3_l3fz"]].mean(axis=1).fillna(0.0)
    )

    df["prev1_race_level"] = df["_prev1_rlvl"].fillna(df["class_level"] - 0.5)
    df["prev3_race_level_mean"] = (
        df[["_prev1_rlvl", "_prev2_rlvl", "_prev3_rlvl"]]
        .mean(axis=1)
        .fillna(df["class_level"] - 0.5)
    )
    df["prev5_race_level_max"] = (
        df[[f"_prev{k}_rlvl" for k in range(1, 6)]].max(axis=1).fillna(df["class_level"] - 0.5)
    )

    # 馬ごとの過去馬体重プロファイル（前走体重・近3走平均体重・好走時ベスト馬体重からの乖離・回復度）※厳格リーク遮断
    df = df.copy()
    valid_hw = df["horse_weight"].where(df["horse_weight"] >= 350.0, np.nan)
    is_good_hw = valid_mask & (df["finish_pos"] <= 3) & valid_hw.notna()
    df["_hw_all_cnt"] = (valid_mask & valid_hw.notna()).astype(float)
    df["_hw_all_sum"] = np.where(valid_mask & valid_hw.notna(), valid_hw.fillna(0.0), 0.0)
    df["_hw_good_cnt"] = is_good_hw.astype(float)
    df["_hw_good_sum"] = np.where(is_good_hw, valid_hw.fillna(0.0), 0.0)

    g_hw = df.groupby("horse_id", sort=False)
    df["prev1_horse_weight"] = g_hw["horse_weight"].shift(1).fillna(df["horse_weight"])
    df["prev1_weight_diff"] = g_hw["weight_diff"].shift(1).fillna(0.0)
    hw_s1 = g_hw["horse_weight"].shift(1)
    hw_s2 = g_hw["horse_weight"].shift(2)
    hw_s3 = g_hw["horse_weight"].shift(3)
    df["prev3_weight_mean"] = (
        pd.concat([hw_s1, hw_s2, hw_s3], axis=1).mean(axis=1).fillna(df["horse_weight"])
    )

    prior_hw_all_cnt = g_hw["_hw_all_cnt"].cumsum() - df["_hw_all_cnt"]
    prior_hw_all_sum = g_hw["_hw_all_sum"].cumsum() - df["_hw_all_sum"]
    prior_hw_good_cnt = g_hw["_hw_good_cnt"].cumsum() - df["_hw_good_cnt"]
    prior_hw_good_sum = g_hw["_hw_good_sum"].cumsum() - df["_hw_good_sum"]

    prior_mean_hw = np.where(
        prior_hw_all_cnt > 0.0,
        prior_hw_all_sum / np.maximum(prior_hw_all_cnt, 1.0),
        df["horse_weight"],
    )
    df["past_best_weight"] = np.where(
        prior_hw_good_cnt > 0.0,
        prior_hw_good_sum / np.maximum(prior_hw_good_cnt, 1.0),
        prior_mean_hw,
    )
    df["weight_diff_from_best"] = (df["horse_weight"] - df["past_best_weight"]).clip(-40.0, 40.0)
    df["abs_weight_diff_from_best"] = np.abs(df["weight_diff_from_best"])
    # 前走減りすぎ(-6kg以下)からの適正回復(+2〜+10kg)をプラス評価、連続大幅減をマイナス評価
    df["weight_rebound_score"] = np.where(
        (df["prev1_weight_diff"] <= -6.0) & (df["weight_diff"] >= 2.0) & (df["weight_diff"] <= 12.0),
        1.0,
        np.where((df["prev1_weight_diff"] <= -4.0) & (df["weight_diff"] <= -6.0), -1.0, 0.0),
    )

    # 前走間隔・斤量差・重賞特有因子
    prev_date = g_horse["_date_dt"].shift(1)
    df["days_since_prev_race"] = (df["_date_dt"] - prev_date).dt.days.fillna(45.0).clip(lower=5.0, upper=365.0)
    df["is_layoff_over_90d"] = (df["days_since_prev_race"] >= 90.0).astype(float)

    prev_impost = g_horse["impost"].shift(1).fillna(df["impost"])
    df["impost_diff_prev"] = df["impost"] - prev_impost

    prev_class_lvl = g_horse["class_level"].shift(1).fillna(df["class_level"])
    df["class_change"] = df["class_level"] - prev_class_lvl
    df["is_step_up_graded"] = (
        (df["class_level"] >= 6.5) & (prev_class_lvl < 6.5)
    ).astype(float)
    df["is_drop_from_g1"] = (
        (df["class_level"].isin([6.5, 7.5])) & (prev_class_lvl >= 8.5)
    ).astype(float)

    # 3歳定量減量恩恵（古馬混合戦での3歳馬負担重量アドバンテージ）
    df = df.copy()
    g_horse = df.groupby("horse_id", sort=False)
    race_max_age = df.groupby("race_id")["age"].transform("max")
    race_mean_impost = df.groupby("race_id")["impost"].transform("mean")
    df["age3_weight_allowance"] = np.where(
        (df["age"] == 3) & (race_max_age >= 4),
        np.clip(race_mean_impost - df["impost"], 0.0, 5.0),
        0.0,
    )

    df["prev1_is_g1"] = g_horse["_is_g1_race"].shift(1).fillna(0.0)
    df["prev1_g1_finish_score"] = g_horse["_g1_finish_score"].shift(1).fillna(0.0)
    df["_g1_cummax_tmp"] = g_horse["_g1_finish_score"].cummax()
    df["best_g1_finish_score"] = df.groupby("horse_id", sort=False)["_g1_cummax_tmp"].shift(1).fillna(0.0)
    df["graded_top3_count"] = g_horse["_is_graded_top3"].cumsum() - df["_is_graded_top3"]

    # --- 馬の適性実績（同距離区分・同競馬場・同芝ダ・道悪）厳格shift累積（完全Cythonベクトル化） ---
    df = df.copy()
    df["_top3_ind"] = np.where(valid_mask, (df["finish_pos"] <= 3).astype(float), np.nan)
    df["_t3_valid"] = df["_top3_ind"].notna().astype(float)
    df["_t3_zero"] = df["_top3_ind"].fillna(0.0)
    g_horse = df.groupby("horse_id", sort=False)

    def _cond_horse_stat(group_keys: List[str], prior_p: float = 0.20, m_w: float = 2.5) -> Tuple[pd.Series, pd.Series]:
        g_c = df.groupby(group_keys, sort=False)
        runs = g_c["_t3_valid"].cumsum() - df["_t3_valid"]
        hits = g_c["_t3_zero"].cumsum() - df["_t3_zero"]
        rate = (hits + m_w * prior_p) / (runs + m_w)
        return rate, runs

    df["same_dist_top3_rate"], df["same_dist_runs"] = _cond_horse_stat(["horse_id", "dist_bucket"])
    df["same_venue_top3_rate"], df["same_venue_runs"] = _cond_horse_stat(["horse_id", "venue"])
    df["same_surface_top3_rate"], _ = _cond_horse_stat(["horse_id", "surface"])

    # 道悪実績（過去に出走した道悪レースのみの累積）
    df["_heavy_run_ind"] = np.where(valid_mask & (df["is_heavy_track"] > 0.5), 1.0, 0.0)
    df["_heavy_top3_ind"] = np.where(
        valid_mask & (df["is_heavy_track"] > 0.5) & (df["finish_pos"] <= 3), 1.0, 0.0
    )
    df["heavy_track_runs"] = g_horse["_heavy_run_ind"].cumsum() - df["_heavy_run_ind"]
    heavy_hits = g_horse["_heavy_top3_ind"].cumsum() - df["_heavy_top3_ind"]
    df["heavy_track_top3_rate"] = (heavy_hits + 2.5 * 0.20) / (df["heavy_track_runs"] + 2.5)
    df["heavy_aptitude_interaction"] = df["is_heavy_track"] * (
        df["heavy_track_top3_rate"] - 0.20
    )

    # --- 人的・血統 Target Encoding (ベイズ平滑化・同日以前厳格カットオフ) ---
    df = df.copy()
    te_cols: Dict[str, Any] = {}
    for ent, m_all, m_sub in (("jockey", 25.0, 12.0), ("trainer", 25.0, 12.0), ("sire", 30.0, 15.0)):
        t2, t3 = _bayesian_date_target_encoding(df, [ent], m_smooth=m_all, prefix=ent)
        te_cols[f"{ent}_top2_rate"] = t2
        te_cols[f"{ent}_top3_rate"] = t3

        vd2, vd3 = _bayesian_date_target_encoding(
            df, [ent, "venue", "surface", "dist_bucket"], m_smooth=m_sub, prefix=f"{ent}_vd"
        )
        te_cols[f"{ent}_vd_top2_rate"] = vd2
        te_cols[f"{ent}_vd_top3_rate"] = vd3

        hv2, hv3 = _bayesian_date_target_encoding(
            df, [ent, "is_heavy_track"], m_smooth=m_sub, prefix=f"{ent}_heavy"
        )
        te_cols[f"{ent}_heavy_top2_rate"] = hv2
        te_cols[f"{ent}_heavy_top3_rate"] = hv3

    df = pd.concat([df, pd.DataFrame(te_cols, index=df.index)], axis=1)

    # --- 人馬コンビ過去実績 ＆ 騎手が勝ったレースでの騎乗馬タイプ（逃げ先行 vs 差し末脚）学習特徴量 ---
    # 1. 人馬コンビ実績 (同一馬 × 同一騎手、厳密に過去走のみ)
    df["combo_top3_rate"], df["combo_prior_runs"] = _cond_horse_stat(
        ["horse_id", "jockey"], prior_p=0.22, m_w=2.0
    )

    # 2. 騎手が過去に勝利・連対したレースで「どんなタイプの馬に乗っていたか」（厳格に race_date < current_date のみ集計）
    j_style_work = df[["jockey", "race_date"]].copy()
    is_j_top2 = valid_mask & (df["finish_pos"] <= 2)
    is_front_horse = df["_c4_ratio"].fillna(0.50) <= 0.38
    is_fast3f_horse = df["_last3f_good_z"].fillna(0.0) >= 0.45
    is_graded_run = valid_mask & df["grade"].isin(["G1", "G2", "G3"])
    is_graded_t3 = is_graded_run & (df["finish_pos"] <= 3)

    j_style_work["_top2_cnt"] = is_j_top2.astype(float)
    j_style_work["_top2_front_cnt"] = (is_j_top2 & is_front_horse).astype(float)
    j_style_work["_top2_fast3f_cnt"] = (is_j_top2 & is_fast3f_horse).astype(float)
    j_style_work["_gr_runs"] = is_graded_run.astype(float)
    j_style_work["_gr_t3"] = is_graded_t3.astype(float)

    j_daily = (
        j_style_work.groupby(["jockey", "race_date"], as_index=False, sort=True)[
            ["_top2_cnt", "_top2_front_cnt", "_top2_fast3f_cnt", "_gr_runs", "_gr_t3"]
        ]
        .sum()
        .sort_values(["jockey", "race_date"])
    )
    j_cum = j_daily.groupby("jockey")[
        ["_top2_cnt", "_top2_front_cnt", "_top2_fast3f_cnt", "_gr_runs", "_gr_t3"]
    ].cumsum()
    prior_t2 = j_cum["_top2_cnt"] - j_daily["_top2_cnt"]
    prior_t2_front = j_cum["_top2_front_cnt"] - j_daily["_top2_front_cnt"]
    prior_t2_fast3f = j_cum["_top2_fast3f_cnt"] - j_daily["_top2_fast3f_cnt"]
    prior_gr_runs = j_cum["_gr_runs"] - j_daily["_gr_runs"]
    prior_gr_t3 = j_cum["_gr_t3"] - j_daily["_gr_t3"]

    j_daily["jockey_win_front_share"] = (prior_t2_front + 5.0 * 0.55) / (prior_t2 + 5.0)
    j_daily["jockey_win_fast3f_share"] = (prior_t2_fast3f + 5.0 * 0.45) / (prior_t2 + 5.0)
    j_daily["jockey_graded_top3_rate"] = (prior_gr_t3 + 8.0 * 0.20) / (prior_gr_runs + 8.0)

    j_merged = df[["jockey", "race_date"]].merge(
        j_daily[
            [
                "jockey",
                "race_date",
                "jockey_win_front_share",
                "jockey_win_fast3f_share",
                "jockey_graded_top3_rate",
            ]
        ],
        on=["jockey", "race_date"],
        how="left",
    )
    df["jockey_win_front_share"] = j_merged["jockey_win_front_share"].fillna(0.55).values
    df["jockey_win_fast3f_share"] = j_merged["jockey_win_fast3f_share"].fillna(0.45).values
    df["jockey_graded_top3_rate"] = j_merged["jockey_graded_top3_rate"].fillna(0.20).values

    # 3. 今回の馬の脚質・末脚プロファイル × 騎手の勝ち馬タイプ合致度スコア
    horse_front_pref = 1.0 - 2.0 * df["prev3_c4_ratio_mean"].clip(0.05, 0.95)
    jockey_front_tendency = 2.0 * (df["jockey_win_front_share"] - 0.55)
    horse_kick_pref = np.tanh(df["prev3_last3f_z_mean"] * 0.7)
    jockey_kick_tendency = 2.0 * (df["jockey_win_fast3f_share"] - 0.45)
    df["jockey_horse_style_fit"] = (
        horse_front_pref * jockey_front_tendency + 0.5 * horse_kick_pref * jockey_kick_tendency
    )

    # 総合基礎能力インデックス（レース内相対化の核）
    df["ability_composite_raw"] = (
        1.8 * df["prev3_finish_norm_mean"]
        - 0.35 * df["prev3_margin_mean"].clip(-0.5, 3.0)
        + 0.25 * df["prev3_last3f_z_mean"]
        + 0.22 * df["prev3_race_level_mean"]
        + 1.2 * df["jockey_vd_top3_rate"]
        + 0.35 * df["combo_top3_rate"]
        + 0.25 * df["jockey_horse_style_fit"]
        + 0.8 * df["trainer_vd_top3_rate"]
        + 0.8 * df["sire_vd_top3_rate"]
    )

    # --- 当日トラックバイアス自動集計 ---
    tb_merged = _compute_sameday_track_bias(df)
    for col in [
        "tb_sample_races",
        "tb_inner_top3_rate",
        "tb_outer_top3_rate",
        "tb_inner_adv",
        "tb_front_top3_rate",
        "tb_closer_top3_rate",
        "tb_front_adv",
        "tb_std_time_diff",
    ]:
        df[col] = tb_merged[col].values

    horse_inner_score = 1.0 - 2.0 * (df["bracket_no"] - 1.0) / 7.0
    horse_front_score = 1.0 - 2.0 * df["prev3_c4_ratio_mean"].clip(0.05, 0.95)
    df["tb_bracket_fit"] = horse_inner_score * df["tb_inner_adv"]
    df["tb_style_fit"] = horse_front_score * df["tb_front_adv"]
    df["tb_time_fit"] = df["prev3_last3f_z_mean"] * (-df["tb_std_time_diff"])

    # --- レース内相対化（Zスコアおよび順位特徴量） ---
    rel_dict: Dict[str, pd.Series] = {}
    for col in RELATIVIZE_COLUMNS:
        r_mean = df.groupby("race_id")[col].transform("mean")
        r_std = df.groupby("race_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        # 着差や斤量は小さい方が有利、それ以外は大きい方が有利
        sign = -1.0 if col in ("prev3_margin_mean", "impost") else 1.0
        z_s = sign * (df[col] - r_mean) / r_std
        rel_dict[f"z_{col}"] = z_s
        rel_dict[f"rank_{col}"] = z_s.groupby(df["race_id"]).rank(
            method="min", ascending=False
        )
    df = pd.concat([df, pd.DataFrame(rel_dict, index=df.index)], axis=1)

    if target_df is not None and not target_df.empty:
        out = df[df["_is_target"]].copy().sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    else:
        out = df[~df["_is_target"]].copy().reset_index(drop=True)

    return out


def extract_track_bias_summary(featured_target_df: pd.DataFrame) -> Dict[str, Any]:
    """UI表示用の当日トラックバイアス診断サマリを生成する。"""
    if featured_target_df.empty:
        return {}
    r = featured_target_df.iloc[0]
    n_races = int(r.get("tb_sample_races", 0))
    in_rate = float(r.get("tb_inner_top3_rate", 0.20))
    out_rate = float(r.get("tb_outer_top3_rate", 0.20))
    in_adv = float(r.get("tb_inner_adv", 0.0))
    fr_rate = float(r.get("tb_front_top3_rate", 0.28))
    cl_rate = float(r.get("tb_closer_top3_rate", 0.15))
    fr_adv = float(r.get("tb_front_adv", 0.0))
    td = float(r.get("tb_std_time_diff", 0.0))

    if n_races == 0:
        comment = "同日・同コースの先行終了レース未登録（フラット馬場前提で推論）"
    else:
        frame_txt = (
            "内枠有利" if in_adv >= 0.04 else ("外枠伸び・外有利" if in_adv <= -0.04 else "内外フラット")
        )
        style_txt = (
            "逃げ・先行残り" if fr_adv >= 0.04 else ("差し・追込台頭" if fr_adv <= -0.04 else "脚質フラット")
        )
        clock_txt = (
            f"高速馬場({td:+.2f}秒/km)"
            if td <= -0.25
            else (f"タフ・時計掛かる({td:+.2f}秒/km)" if td >= 0.25 else f"標準時計({td:+.2f}秒/km)")
        )
        comment = f"先行{n_races}R集計: 【{frame_txt}】×【{style_txt}】×【{clock_txt}】"

    return {
        "sample_races": n_races,
        "inner_top3_pct": round(in_rate * 100.0, 1),
        "outer_top3_pct": round(out_rate * 100.0, 1),
        "inner_adv_pt": round(in_adv * 100.0, 1),
        "front_top3_pct": round(fr_rate * 100.0, 1),
        "closer_top3_pct": round(cl_rate * 100.0, 1),
        "front_adv_pt": round(fr_adv * 100.0, 1),
        "std_time_diff_sec_per_km": round(td, 2),
        "diagnosis": comment,
    }
