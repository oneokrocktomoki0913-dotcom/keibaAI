"""
model.py - 2段階学習（全レース基礎×重賞特化）・確率校正・Walk-Forward時系列検証・ベイズ市場統合・外れ要因分析
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import brier_score_loss, log_loss

from ev_optimizer import (
    build_ev_and_portfolio,
    combine_model_and_market_log_odds,
    compute_consistent_probabilities_and_exotics,
    compute_shin_probabilities,
)
from features import (
    FORBIDDEN_ODDS_COLUMNS,
    build_features,
    extract_track_bias_summary,
    get_stage1_feature_names,
    get_stage2_feature_names,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "keiba_two_stage_model.pkl"

# Stage 2 サンプル重み設定（重賞 G1〜G3 および OP に高重みを配分）
GRADE_SAMPLE_WEIGHTS: Dict[str, float] = {
    "G1": 8.0,
    "G2": 6.5,
    "G3": 5.0,
    "OP": 2.5,
    "3勝": 0.7,
    "2勝": 0.5,
    "1勝": 0.3,
    "未勝利": 0.25,
    "新馬": 0.20,
}

FEATURE_JAPANESE_LABELS: Dict[str, str] = {
    "ability_composite_raw": "総合基礎能力指数",
    "z_ability_composite_raw": "総合基礎能力(レース内比較)",
    "prev1_finish_norm": "前走着順パフォーマンス",
    "prev3_finish_norm_mean": "直近3走の安定着順成績",
    "z_prev3_finish_norm_mean": "直近3走着順指数(レース内比較)",
    "prev5_finish_norm_mean": "近5走の平均着順成績",
    "prev5_best_finish": "近5走の最高着順実績",
    "prev1_margin": "前走の1着馬との着差内容",
    "prev3_margin_mean": "直近3走の平均着差(接戦度)",
    "z_prev3_margin_mean": "直近3走の着差優秀度",
    "prev5_margin_min": "近5走の最小着差パフォーマンス",
    "prev1_race_level": "前走の対戦相手レベル",
    "prev3_race_level_mean": "過去対戦相手のレースレベル",
    "z_prev3_race_level_mean": "過去対戦相手レベル(レース内比較)",
    "prev5_race_level_max": "近5走の最高格レース経験",
    "prev1_last3f_z": "前走の上がり3F末脚切れ味",
    "prev3_last3f_z_mean": "近3走の上がり3F末脚性能",
    "z_prev3_last3f_z_mean": "上がり3F末脚性能(レース内比較)",
    "prev1_last3f_rank": "前走上がり3F順位",
    "prev3_last3f_rank_mean": "近3走の平均上がり3F順位",
    "early_speed_index": "先行力・好位取りスピード",
    "prev1_c4_ratio": "前走4角通過ポジション",
    "prev3_c4_ratio_mean": "近3走の位置取り・脚質傾向",
    "same_dist_top3_rate": "同距離帯での好走実績",
    "same_dist_runs": "同距離帯の経験数",
    "same_venue_top3_rate": "当競馬場コースでの好走実績",
    "same_venue_runs": "当競馬場の出走経験",
    "same_surface_top3_rate": "芝/ダート同馬場種別の適性実績",
    "jockey_top2_rate": "騎手の通算連対率",
    "jockey_top3_rate": "騎手の通算複勝率",
    "jockey_vd_top2_rate": "騎手の当コース×距離連対率",
    "jockey_vd_top3_rate": "騎手の当コース×距離複勝率",
    "z_jockey_vd_top3_rate": "騎手コース×距離実績(レース内比較)",
    "combo_top3_rate": "人馬コンビ過去複勝率",
    "combo_prior_runs": "人馬コンビ過去騎乗経験",
    "jockey_win_front_share": "騎手の逃げ・先行馬勝鞍シェア",
    "jockey_win_fast3f_share": "騎手の速い上がり馬勝鞍シェア",
    "jockey_horse_style_fit": "馬の脚質×騎手の勝ち馬タイプ相性",
    "jockey_graded_top3_rate": "騎手の重賞レース複勝率",
    "trainer_top3_rate": "厩舎(調教師)の通算複勝率",
    "trainer_vd_top3_rate": "厩舎の当コース×距離実績",
    "z_trainer_vd_top3_rate": "調教師コース×距離複勝率",
    "sire_top3_rate": "血統(種牡馬)の通算複勝率",
    "sire_vd_top3_rate": "血統(種牡馬)のコース×距離適性",
    "z_sire_vd_top3_rate": "種牡馬コース×距離適性",
    "tb_bracket_fit": "当日内外トラックバイアス適合",
    "tb_style_fit": "当日脚質トラックバイアス適合",
    "tb_time_fit": "当日馬場時計バイアス適合",
    "age3_weight_allowance": "3歳馬の斤量減量アドバンテージ",
    "impost": "負担斤量条件",
    "z_impost": "斤量有利度(レース内比較)",
    "impost_diff_prev": "前走からの斤量増減",
    "horse_weight": "馬格(馬体重)",
    "weight_diff": "当日馬体重の増減",
    "weight_diff_pct": "馬体重変動率",
    "prev1_horse_weight": "前走時の馬体重",
    "prev1_weight_diff": "前走時の馬体重増減",
    "prev3_weight_mean": "直近3走の平均馬体重",
    "past_best_weight": "過去好走時のベスト馬体重",
    "weight_diff_from_best": "好走ベスト馬体重との差",
    "abs_weight_diff_from_best": "ベスト馬体重への近似度(仕上がり)",
    "weight_rebound_score": "前走馬体減からの回復・体調推移",
    "heavy_track_top3_rate": "道悪(稍重〜不良)実績",
    "heavy_aptitude_interaction": "道悪馬場適性マッチ度",
    "prev1_is_g1": "前走GⅠ出走ローテーション",
    "prev1_g1_finish_score": "前走GⅠでの着順スコア",
    "best_g1_finish_score": "過去GⅠ最高実績スコア",
    "graded_top3_count": "重賞(G1〜G3)での好走回数",
    "career_runs": "キャリア出走経験数",
    "age": "馬齢フレッシュ度",
    "bracket_no": "枠順条件",
    "horse_no": "馬番条件",
    "days_since_prev_race": "レース間隔(ローテーション)",
    "class_change": "前走からのクラス昇降級条件",
    "is_step_up_graded": "重賞昇級チャレンジャー条件",
    "is_drop_from_g1": "GⅠ戦線からの相手緩和メリット",
    "is_layoff_over_90d": "90日以上の長期休養明け",
}

# 同一概念の派生特徴量（生値・Zスコア・順位）を1つの分かりやすい日本語ファクター名へ集約するマップ
def _canonical_factor_concept(feat_name: str) -> str:
    base = re.sub(r"^(?:z_|rank_)", "", str(feat_name))
    concept_groups = {
        "ability_composite_raw": "総合基礎能力指数",
        "prev1_finish_norm": "直近走の着順成績",
        "prev3_finish_norm_mean": "直近3走の着順安定度",
        "prev5_finish_norm_mean": "近5走の着順実績",
        "prev5_best_finish": "近5走の最高着順実績",
        "prev1_margin": "直近走の着差内容(勝ち馬との差)",
        "prev3_margin_mean": "近3走の着差内容(接戦・圧勝度)",
        "prev5_margin_min": "近5走の最小着差パフォーマンス",
        "prev1_last3f_z": "近走の上がり3F末脚切れ味",
        "prev3_last3f_z_mean": "近走の上がり3F末脚切れ味",
        "prev1_last3f_rank": "近走の上がり3F末脚切れ味",
        "prev3_last3f_rank_mean": "近走の上がり3F末脚切れ味",
        "prev1_race_level": "過去対戦相手のレース格・レベル",
        "prev3_race_level_mean": "過去対戦相手のレース格・レベル",
        "prev5_race_level_max": "過去対戦相手のレース格・レベル",
        "early_speed_index": "先行力・位置取りの良さ",
        "prev1_c4_ratio": "先行力・位置取りの良さ",
        "prev3_c4_ratio_mean": "先行力・位置取りの良さ",
        "same_dist_top3_rate": "今回と同距離帯での好走実績",
        "same_dist_runs": "今回と同距離帯での好走実績",
        "same_venue_top3_rate": "当競馬場コースでの好走実績",
        "same_venue_runs": "当競馬場コースでの好走実績",
        "same_surface_top3_rate": "芝・ダート同条件の適性実績",
        "jockey_top2_rate": "騎手のコース・距離実績",
        "jockey_top3_rate": "騎手のコース・距離実績",
        "jockey_vd_top2_rate": "騎手のコース・距離実績",
        "jockey_vd_top3_rate": "騎手のコース・距離実績",
        "jockey_graded_top3_rate": "騎手の重賞レース実績",
        "combo_top3_rate": "人馬コンビ実績・相性",
        "combo_prior_runs": "人馬コンビ実績・相性",
        "jockey_win_front_share": "馬の脚質×騎手の勝ち馬タイプ適合",
        "jockey_win_fast3f_share": "馬の脚質×騎手の勝ち馬タイプ適合",
        "jockey_horse_style_fit": "馬の脚質×騎手の勝ち馬タイプ適合",
        "trainer_top2_rate": "管理厩舎(調教師)のコース実績",
        "trainer_top3_rate": "管理厩舎(調教師)のコース実績",
        "trainer_vd_top2_rate": "管理厩舎(調教師)のコース実績",
        "trainer_vd_top3_rate": "管理厩舎(調教師)のコース実績",
        "sire_top2_rate": "血統(種牡馬)のコース・距離適性",
        "sire_top3_rate": "血統(種牡馬)のコース・距離適性",
        "sire_vd_top2_rate": "血統(種牡馬)のコース・距離適性",
        "sire_vd_top3_rate": "血統(種牡馬)のコース・距離適性",
        "tb_bracket_fit": "当日の内外馬場バイアス適合",
        "tb_style_fit": "当日の脚質馬場バイアス適合",
        "tb_time_fit": "当日の高速/タフ馬場時計適性",
        "tb_inner_adv": "当日の内外馬場バイアス適合",
        "tb_front_adv": "当日の脚質馬場バイアス適合",
        "heavy_track_top3_rate": "道悪馬場への適性",
        "heavy_track_runs": "道悪馬場の経験数",
        "heavy_aptitude_interaction": "道悪馬場への適性",
        "is_heavy_track": "道悪馬場への適性",
        "track_cond_code": "当日の馬場状態適性",
        "surface_code": "芝・ダート同条件の適性実績",
        "distance": "今回の距離条件への適性",
        "field_size": "出走頭数・多頭数さばき",
        "sex_code": "牝馬・性別条件",
        "career_runs": "キャリア出走経験数",
        "tb_sample_races": "当日の馬場傾向データ",
        "tb_inner_top3_rate": "当日の内外馬場バイアス適合",
        "tb_outer_top3_rate": "当日の内外馬場バイアス適合",
        "tb_front_top3_rate": "当日の脚質馬場バイアス適合",
        "tb_closer_top3_rate": "当日の脚質馬場バイアス適合",
        "tb_std_time_diff": "当日の高速/タフ馬場時計適性",
        "jockey_heavy_top2_rate": "道悪馬場への適性",
        "jockey_heavy_top3_rate": "道悪馬場への適性",
        "sire_heavy_top2_rate": "道悪馬場への適性",
        "sire_heavy_top3_rate": "道悪馬場への適性",
        "best_g1_finish_score": "GⅠ・重賞での格上実績",
        "prev1_g1_finish_score": "GⅠ・重賞での格上実績",
        "prev1_is_g1": "GⅠ・重賞での格上実績",
        "graded_top3_count": "GⅠ・重賞での格上実績",
        "is_drop_from_g1": "GⅠ戦線からの相手緩和メリット",
        "is_step_up_graded": "昇級戦・格上挑戦の壁",
        "class_change": "前走からのクラス昇降級条件",
        "is_layoff_over_90d": "休養間隔・ローテーション",
        "days_since_prev_race": "休養間隔・ローテーション",
        "impost": "斤量条件・減量恩恵",
        "impost_diff_prev": "斤量条件・減量恩恵",
        "age3_weight_allowance": "3歳馬の定量減量アドバンテージ",
        "horse_weight": "馬格・当日馬体重コンディション",
        "weight_diff": "馬格・当日馬体重コンディション",
        "weight_diff_pct": "馬格・当日馬体重コンディション",
        "bracket_no": "枠順・馬番の有利不利",
        "horse_no": "枠順・馬番の有利不利",
        "age": "馬齢による成長・充実度",
    }
    if base in concept_groups:
        return concept_groups[base]
    return FEATURE_JAPANESE_LABELS.get(feat_name, FEATURE_JAPANESE_LABELS.get(base, base))


def _race_softmax(logits: np.ndarray, race_ids: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """レース単位でロジットを温度付きSoftmax正規化し、1着確率の合計を厳密に100%(1.0)にする。"""
    s = pd.Series(logits / max(temperature, 0.05))
    r = pd.Series(race_ids)
    max_per_race = s.groupby(r).transform("max")
    exp_s = np.exp(np.clip(s - max_per_race, -30.0, 30.0))
    sum_exp = exp_s.groupby(r).transform("sum").clip(lower=1e-12)
    return (exp_s / sum_exp).to_numpy()


def _normalize_race_top3_probs(
    raw_probs: np.ndarray, win_probs: np.ndarray, race_ids: np.ndarray
) -> np.ndarray:
    """レース内の3着内率合計が min(3, 頭数) になり、かつ各馬が [win_prob, 0.97] に収まるよう正規化する。"""
    df_tmp = pd.DataFrame({"p": np.clip(raw_probs, 1e-4, 0.97), "w": win_probs, "r": race_ids})
    out = np.zeros(len(df_tmp), dtype=float)
    for _, grp in df_tmp.groupby("r", sort=False):
        idx = grp.index.to_numpy()
        p = grp["p"].to_numpy().copy()
        w = grp["w"].to_numpy()
        target_sum = min(3.0, float(len(p)))
        for _ in range(6):
            s = float(np.sum(p))
            if s > 0:
                p = p * (target_sum / s)
            p = np.clip(p, w, 0.97)
        out[idx] = p
    return out


class TwoStageGradedModel:
    """
    全JRAレース基礎学習(Stage 1) × 重賞特化サンプル重み付け学習(Stage 2)
    ＋ 重賞検証データ上の温度確率校正 ＋ Shin市場オッズベイズ統合モデル
    """

    def __init__(self, recipe_config: Optional[Dict[str, Any]] = None) -> None:
        self.stage1_features = get_stage1_feature_names()
        self.stage2_features = get_stage2_feature_names()
        self.recipe_config: Dict[str, Any] = dict(recipe_config) if recipe_config else {}
        self.stage1_win_model: Optional[lgb.LGBMClassifier] = None
        self.stage1_top3_model: Optional[lgb.LGBMClassifier] = None
        self.stage2_win_model: Optional[lgb.LGBMClassifier] = None
        self.stage2_top3_model: Optional[lgb.LGBMClassifier] = None
        self.win_temperature: float = 1.0
        self.top3_temp: float = 1.0
        self.top3_bias: float = 0.0
        self.trained_at: Optional[str] = None
        self.model_version_: Optional[str] = None
        self.train_start_date_: Optional[str] = None
        self.train_end_date_: Optional[str] = None
        self.feature_importance_: List[Dict[str, Any]] = []
        self.walk_forward_summary_: Dict[str, Any] = {}

    def _make_lgbm_classifier(
        self, n_estimators: int = 140, learning_rate: float = 0.04, num_leaves: int = 23, seed: int = 42
    ) -> lgb.LGBMClassifier:
        rc = getattr(self, "recipe_config", None) or {}
        eff_lr = float(rc.get("learning_rate", learning_rate))
        eff_leaves = int(rc.get("num_leaves_override", num_leaves))
        eff_min_child = int(rc.get("min_child_samples", 25))
        eff_colsample = float(rc.get("colsample_bytree", 0.85))
        eff_reg_alpha = float(rc.get("reg_alpha", 1.0))
        eff_reg_lambda = float(rc.get("reg_lambda", 2.0))
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=int(rc.get("n_estimators_override", n_estimators)),
            learning_rate=eff_lr,
            num_leaves=eff_leaves,
            min_child_samples=eff_min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=eff_colsample,
            reg_alpha=eff_reg_alpha,
            reg_lambda=eff_reg_lambda,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    def _attach_stage1_predictions(
        self,
        df: pd.DataFrame,
        s1_win_raw: np.ndarray,
        s1_top3_raw: np.ndarray,
    ) -> pd.DataFrame:
        work = df.copy()
        r_ids = work["race_id"].to_numpy()
        s1_logits = logit(np.clip(s1_win_raw, 1e-5, 1.0 - 1e-5))
        work["stage1_win_prob"] = _race_softmax(s1_logits, r_ids, temperature=1.0)
        work["stage1_top3_prob"] = _normalize_race_top3_probs(
            s1_top3_raw, work["stage1_win_prob"].to_numpy(), r_ids
        )
        work["_s1_logit"] = s1_logits
        r_mean = work.groupby("race_id")["_s1_logit"].transform("mean")
        r_std = work.groupby("race_id")["_s1_logit"].transform("std").fillna(1.0).replace(0.0, 1.0)
        work["z_stage1_score"] = (work["_s1_logit"] - r_mean) / r_std
        work["rank_stage1_score"] = work.groupby("race_id")["stage1_win_prob"].rank(
            method="min", ascending=False
        )
        return work

    def _fit_core(self, feat_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        時系列展開Out-Of-FoldでStage 1特徴量を生成してStage 2への過学習リークを防ぎ、
        さらに重賞Out-Of-Fold予測上で確率校正パラメータ（Temperature）を最適化する。
        戻り値: (oof_s2_win_calibrated, oof_s2_top3_calibrated)
        """
        # オッズ完全分離の再検証
        assert not (set(self.stage1_features) & FORBIDDEN_ODDS_COLUMNS)
        assert not (set(self.stage2_features) & FORBIDDEN_ODDS_COLUMNS)

        df = feat_df.sort_values(["race_date", "race_no", "race_id", "horse_no"]).reset_index(drop=True)
        X1 = df[self.stage1_features].fillna(0.0).to_numpy(dtype=float)
        y_win = (df["finish_pos"] == 1).astype(int).to_numpy()
        y_top3 = (df["finish_pos"] <= 3).astype(int).to_numpy()

        # 日付順で4ブロックに分割して時系列Out-Of-Fold Stage 1予測を作成
        unique_races = df[["race_id", "race_date"]].drop_duplicates().sort_values("race_date")
        race_list = unique_races["race_id"].tolist()
        n_races = len(race_list)
        n_chunks = 4
        chunk_size = max(1, n_races // n_chunks)

        oof_s1_win = np.full(len(df), 1.0 / 14.0, dtype=float)
        oof_s1_top3 = np.full(len(df), 3.0 / 14.0, dtype=float)

        for k in range(1, n_chunks):
            train_races = set(race_list[: k * chunk_size])
            val_races = set(
                race_list[k * chunk_size : (k + 1) * chunk_size if k < n_chunks - 1 else n_races]
            )
            tr_mask = df["race_id"].isin(train_races).to_numpy()
            va_mask = df["race_id"].isin(val_races).to_numpy()
            if tr_mask.sum() < 50 or va_mask.sum() == 0 or y_win[tr_mask].sum() < 3:
                continue

            m_w = self._make_lgbm_classifier(n_estimators=110, seed=42 + k)
            m_t3 = self._make_lgbm_classifier(n_estimators=110, seed=142 + k)
            m_w.fit(X1[tr_mask], y_win[tr_mask])
            m_t3.fit(X1[tr_mask], y_top3[tr_mask])
            oof_s1_win[va_mask] = m_w.predict_proba(X1[va_mask])[:, 1]
            oof_s1_top3[va_mask] = m_t3.predict_proba(X1[va_mask])[:, 1]

        # 初期チャンク (k=0) は2分割Out-Of-Foldで補完（未来データは使わず初期チャンク内クロス予測）
        init_races = race_list[:chunk_size]
        if len(init_races) >= 10:
            half = len(init_races) // 2
            for tr_set, va_set in (
                (set(init_races[:half]), set(init_races[half:])),
                (set(init_races[half:]), set(init_races[:half])),
            ):
                tr_m = df["race_id"].isin(tr_set).to_numpy()
                va_m = df["race_id"].isin(va_set).to_numpy()
                if tr_m.sum() >= 30 and va_m.sum() > 0 and y_win[tr_m].sum() >= 2:
                    mw0 = self._make_lgbm_classifier(n_estimators=70, num_leaves=15, seed=7)
                    mt0 = self._make_lgbm_classifier(n_estimators=70, num_leaves=15, seed=17)
                    mw0.fit(X1[tr_m], y_win[tr_m])
                    mt0.fit(X1[tr_m], y_top3[tr_m])
                    oof_s1_win[va_m] = mw0.predict_proba(X1[va_m])[:, 1]
                    oof_s1_top3[va_m] = mt0.predict_proba(X1[va_m])[:, 1]

        # 全履歴データで最終 Stage 1 モデルを学習
        self.stage1_win_model = self._make_lgbm_classifier(n_estimators=150, seed=42)
        self.stage1_top3_model = self._make_lgbm_classifier(n_estimators=150, seed=142)
        self.stage1_win_model.fit(X1, y_win)
        self.stage1_top3_model.fit(X1, y_top3)

        # Stage 1 OOF予測を結合して Stage 2 特徴量行列を構築
        df_s2 = self._attach_stage1_predictions(df, oof_s1_win, oof_s1_top3)
        X2 = df_s2[self.stage2_features].fillna(0.0).to_numpy(dtype=float)

        # 重賞・OP高重みサンプルウェイト（レシピ設定による重賞強化倍率にも対応）
        rc = getattr(self, "recipe_config", None) or {}
        gr_boost = float(rc.get("graded_weight_boost", 1.0))
        eff_weight_map = {
            k: (v * gr_boost if k in ("G1", "G2", "G3") else v)
            for k, v in GRADE_SAMPLE_WEIGHTS.items()
        }
        sample_weights = (
            df_s2["race_class"].map(eff_weight_map).fillna(0.35).to_numpy(dtype=float)
        )

        # 確率校正用に後半チャンクの重賞でStage 2時系列検証ロジットを収集
        oof_s2_win_raw = np.full(len(df_s2), np.nan, dtype=float)
        oof_s2_top3_raw = np.full(len(df_s2), np.nan, dtype=float)
        for k in range(2, n_chunks):
            tr_races = set(race_list[: k * chunk_size])
            va_races = set(
                race_list[k * chunk_size : (k + 1) * chunk_size if k < n_chunks - 1 else n_races]
            )
            tr_m = df_s2["race_id"].isin(tr_races).to_numpy()
            va_m = df_s2["race_id"].isin(va_races).to_numpy()
            if tr_m.sum() < 80 or va_m.sum() == 0 or y_win[tr_m].sum() < 5:
                continue
            s2w = self._make_lgbm_classifier(n_estimators=120, num_leaves=19, seed=200 + k)
            s2t = self._make_lgbm_classifier(n_estimators=120, num_leaves=19, seed=300 + k)
            s2w.fit(X2[tr_m], y_win[tr_m], sample_weight=sample_weights[tr_m])
            s2t.fit(X2[tr_m], y_top3[tr_m], sample_weight=sample_weights[tr_m])
            oof_s2_win_raw[va_m] = s2w.predict_proba(X2[va_m])[:, 1]
            oof_s2_top3_raw[va_m] = s2t.predict_proba(X2[va_m])[:, 1]

        # 重賞検証データ上で温度スケーリング確率校正 (Calibration)
        graded_val_mask = (
            df_s2["grade"].isin(["G1", "G2", "G3"]).to_numpy() & ~np.isnan(oof_s2_win_raw)
        )
        if graded_val_mask.sum() < 30:
            graded_val_mask = ~np.isnan(oof_s2_win_raw)

        if graded_val_mask.sum() >= 20:
            val_logits = logit(np.clip(oof_s2_win_raw[graded_val_mask], 1e-5, 1.0 - 1e-5))
            val_rids = df_s2.loc[graded_val_mask, "race_id"].to_numpy()
            val_y = y_win[graded_val_mask]

            def cal_loss(params: np.ndarray) -> float:
                temp = float(params[0])
                p_cal = _race_softmax(val_logits, val_rids, temperature=temp)
                p_cal = np.clip(p_cal, 1e-5, 1.0 - 1e-5)
                return float(log_loss(val_y, p_cal))

            res = minimize(cal_loss, x0=[1.15], bounds=[(0.35, 3.5)], method="L-BFGS-B")
            base_temp = float(res.x[0]) if res.success else 1.0
            self.win_temperature = float(np.clip(base_temp * float(rc.get("temp_multiplier", 1.0)), 0.35, 3.5))

            val_t3_logits = logit(np.clip(oof_s2_top3_raw[graded_val_mask], 1e-5, 1.0 - 1e-5))
            val_yt3 = y_top3[graded_val_mask]

            def cal_t3_loss(params: np.ndarray) -> float:
                t_scale, bias = float(params[0]), float(params[1])
                p_t3 = expit(val_t3_logits / t_scale + bias)
                return float(log_loss(val_yt3, np.clip(p_t3, 1e-5, 1.0 - 1e-5)))

            res_t3 = minimize(
                cal_t3_loss, x0=[1.1, 0.0], bounds=[(0.35, 3.5), (-1.5, 1.5)], method="L-BFGS-B"
            )
            if res_t3.success:
                self.top3_temp = float(res_t3.x[0])
                self.top3_bias = float(res_t3.x[1])
        else:
            self.win_temperature = 1.1
            self.top3_temp = 1.05
            self.top3_bias = 0.0

        # 全履歴データで最終 Stage 2 重賞特化モデルを学習
        self.stage2_win_model = self._make_lgbm_classifier(n_estimators=150, num_leaves=21, seed=77)
        self.stage2_top3_model = self._make_lgbm_classifier(n_estimators=150, num_leaves=21, seed=177)
        self.stage2_win_model.fit(X2, y_win, sample_weight=sample_weights)
        self.stage2_top3_model.fit(X2, y_top3, sample_weight=sample_weights)

        # 特徴量重要度の記録
        imp_gain = self.stage2_win_model.booster_.feature_importance(importance_type="gain")
        imp_total = max(float(np.sum(imp_gain)), 1e-9)
        self.feature_importance_ = sorted(
            [
                {
                    "feature": fname,
                    "label": FEATURE_JAPANESE_LABELS.get(fname, fname),
                    "importance_pct": round(float(g / imp_total * 100.0), 2),
                }
                for fname, g in zip(self.stage2_features, imp_gain)
            ],
            key=lambda x: x["importance_pct"],
            reverse=True,
        )
        self.trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # OOF校正済み確率（無い初期行は最終モデル予測）
        full_s2_w = np.where(
            np.isnan(oof_s2_win_raw), self.stage2_win_model.predict_proba(X2)[:, 1], oof_s2_win_raw
        )
        full_s2_t3 = np.where(
            np.isnan(oof_s2_top3_raw),
            self.stage2_top3_model.predict_proba(X2)[:, 1],
            oof_s2_top3_raw,
        )
        cal_w = _race_softmax(
            logit(np.clip(full_s2_w, 1e-5, 1.0 - 1e-5)),
            df_s2["race_id"].to_numpy(),
            temperature=self.win_temperature,
        )
        cal_t3_raw = expit(
            logit(np.clip(full_s2_t3, 1e-5, 1.0 - 1e-5)) / self.top3_temp + self.top3_bias
        )
        cal_t3 = _normalize_race_top3_probs(cal_t3_raw, cal_w, df_s2["race_id"].to_numpy())
        return cal_w, cal_t3

    def predict_pure_probabilities(self, featured_df: pd.DataFrame) -> pd.DataFrame:
        """オッズを一切使わない純能力モデルの校正済み勝率（レース内合計100%）・3着内率を推論する。"""
        if self.stage1_win_model is None or self.stage2_win_model is None:
            raise RuntimeError("モデルが未学習です。先に『データ管理・学習』タブで学習を実行してください。")

        work_in = featured_df.copy()
        for col_req in self.stage1_features:
            if col_req not in work_in.columns:
                work_in[col_req] = 0.0
        X1 = work_in[self.stage1_features].fillna(0.0).to_numpy(dtype=float)
        s1_w = self.stage1_win_model.predict_proba(X1)[:, 1]
        s1_t3 = self.stage1_top3_model.predict_proba(X1)[:, 1]

        orig_index = featured_df.index
        df_s2 = self._attach_stage1_predictions(work_in.reset_index(drop=True), s1_w, s1_t3)
        for col_req2 in self.stage2_features:
            if col_req2 not in df_s2.columns:
                df_s2[col_req2] = 0.0
        X2 = df_s2[self.stage2_features].fillna(0.0).to_numpy(dtype=float)

        raw_w = self.stage2_win_model.predict_proba(X2)[:, 1]

        r_ids = df_s2["race_id"].to_numpy()
        pure_win = _race_softmax(
            logit(np.clip(raw_w, 1e-5, 1.0 - 1e-5)), r_ids, temperature=self.win_temperature
        )

        # --- 各馬ごとの個別特徴量寄与度（TreeSHAP対数オッズ寄与）を算出 ---
        # Stage 2内のメタ特徴量 (stage1_*) のSHAP寄与分は Stage 1 の具体ファクターSHAP比で按分展開し、
        # 使用者が具体的な競馬ファクター（上がり3F・コース実績・騎手相性等）で根拠を確認できるようにする
        s1_meta_names = {"stage1_win_prob", "stage1_top3_prob", "z_stage1_score", "rank_stage1_score"}
        shap_payloads: List[str] = [""] * len(df_s2)
        pos_summaries: List[str] = [""] * len(df_s2)
        neg_summaries: List[str] = [""] * len(df_s2)
        try:
            s1_contrib = self.stage1_win_model.booster_.predict(X1, pred_contrib=True)[:, :-1]
            s2_contrib = self.stage2_win_model.booster_.predict(X2, pred_contrib=True)[:, :-1]

            s2_meta_indices = [i for i, fn in enumerate(self.stage2_features) if fn in s1_meta_names]
            s2_direct_indices = [i for i, fn in enumerate(self.stage2_features) if fn not in s1_meta_names]

            for _, grp_sh in df_s2.groupby("race_id", sort=False):
                g_idx = grp_sh.index.to_numpy()
                # レース内平均からの相対寄与度（なぜこのレースの他馬より評価が高い/低いか）に中心化
                c1_rel = s1_contrib[g_idx] - np.mean(s1_contrib[g_idx], axis=0, keepdims=True)
                c2_rel = s2_contrib[g_idx] - np.mean(s2_contrib[g_idx], axis=0, keepdims=True)

                meta_sum_per_horse = (
                    np.sum(c2_rel[:, s2_meta_indices], axis=1, keepdims=True)
                    if s2_meta_indices
                    else np.zeros((len(g_idx), 1), dtype=float)
                )
                c1_l1 = np.sum(np.abs(c1_rel), axis=1, keepdims=True)
                c1_weights = np.divide(c1_rel, c1_l1, out=np.zeros_like(c1_rel), where=c1_l1 > 1e-9)
                # Stage 1寄与の按分 + Stage 2直接寄与を概念グループごとに合算
                for local_row_i, global_row_i in enumerate(g_idx):
                    concept_scores: Dict[str, float] = {}
                    for f1_i, f1_name in enumerate(self.stage1_features):
                        c_lbl = _canonical_factor_concept(f1_name)
                        val_add = float(meta_sum_per_horse[local_row_i, 0] * abs(c1_weights[local_row_i, f1_i]))
                        # 符号は Stage 1 自体の相対寄与方向に合わせる
                        signed_s1 = float(0.55 * c1_rel[local_row_i, f1_i]) + (
                            val_add if c1_rel[local_row_i, f1_i] >= 0 else -val_add
                        ) * 0.45
                        concept_scores[c_lbl] = concept_scores.get(c_lbl, 0.0) + signed_s1

                    for f2_i in s2_direct_indices:
                        f2_name = self.stage2_features[f2_i]
                        c_lbl = _canonical_factor_concept(f2_name)
                        concept_scores[c_lbl] = concept_scores.get(c_lbl, 0.0) + float(c2_rel[local_row_i, f2_i])

                    positives = sorted(
                        [(k, v) for k, v in concept_scores.items() if v > 0.015],
                        key=lambda x: x[1],
                        reverse=True,
                    )[:5]
                    negatives = sorted(
                        [(k, v) for k, v in concept_scores.items() if v < -0.015],
                        key=lambda x: x[1],
                    )[:4]

                    pos_list = [
                        {
                            "factor": k,
                            "impact": round(float(v), 3),
                            "strength": "特大" if v >= 0.25 else ("大" if v >= 0.12 else "中"),
                        }
                        for k, v in positives
                    ]
                    neg_list = [
                        {
                            "factor": k,
                            "impact": round(float(v), 3),
                            "severity": "大" if v <= -0.20 else "注意",
                        }
                        for k, v in negatives
                    ]

                    pos_summaries[global_row_i] = (
                        "・".join(f"{p['factor']}(+{p['impact']:.2f})" for p in pos_list[:3])
                        if pos_list
                        else "全体バランス標準"
                    )
                    neg_summaries[global_row_i] = (
                        "・".join(f"{n_it['factor']}({n_it['impact']:.2f})" for n_it in neg_list[:2])
                        if neg_list
                        else "大きな割引材料なし"
                    )
                    shap_payloads[global_row_i] = json.dumps(
                        {"positives": pos_list, "negatives": neg_list},
                        ensure_ascii=False,
                    )
        except Exception:
            pass

        # 単一の純モデル強さスコア (pure_win) から Plackett-Luce で 2着内・3着内確率を一貫算出（逆転現象の完全廃止）
        pure_top2 = np.zeros(len(df_s2), dtype=float)
        pure_top3 = np.zeros(len(df_s2), dtype=float)
        df_s2["pure_win_prob"] = pure_win
        for _, grp in df_s2.groupby("race_id", sort=False):
            pos_idx = grp.index.to_numpy()
            ex = compute_consistent_probabilities_and_exotics(
                grp["pure_win_prob"].to_numpy(), lead_intensities=None
            )
            pure_top2[pos_idx] = ex["top2_prob"]
            pure_top3[pos_idx] = ex["top3_prob"]

        df_s2["pure_top2_prob"] = pure_top2
        df_s2["pure_top3_prob"] = pure_top3
        df_s2["shap_reasons_json"] = shap_payloads
        df_s2["positive_reasons_summary"] = pos_summaries
        df_s2["negative_reasons_summary"] = neg_summaries
        df_s2.index = orig_index
        return df_s2

    @staticmethod
    def integrate_with_shin_market(
        df_with_pure: pd.DataFrame,
        pure_weight: float = 0.45,
        odds_mode: str = "integrated",
    ) -> pd.DataFrame:
        """
        各レースごとに単勝オッズからShinモデル市場推定勝率を算出し、
        - odds_mode == 'integrated'（実戦・期待値算出用）: 対数オッズ空間でベイズ統合（デフォルト 市場0.55 + モデル0.45）
        - odds_mode == 'pure'（純実力評価用・オッズ不使用モード）: 市場オッズを混ぜず純モデル勝率をそのまま採用
        さらに単一の最終強さスコアから 2着内率・3着内率を一貫導出して逆転現象を防止する。
        """
        out_frames: List[pd.DataFrame] = []
        w_p = float(np.clip(pure_weight, 0.0, 1.0))
        eff_mode = "pure" if str(odds_mode).lower() == "pure" else "integrated"

        snapshot_cols = [c for c in FEATURE_JAPANESE_LABELS.keys() if c in df_with_pure.columns]

        for _, grp in df_with_pure.groupby("race_id", sort=False):
            g = grp.copy()
            pure_p = np.clip(g["pure_win_prob"].astype(float).to_numpy(), 1e-5, 0.995)
            pure_p /= np.sum(pure_p)

            if "win_odds" in g.columns and g["win_odds"].notna().all():
                odds = g["win_odds"].astype(float).to_numpy()
                shin_p, shin_z = compute_shin_probabilities(odds)
            else:
                shin_p = pure_p.copy()
                shin_z = 0.0

            final_p = combine_model_and_market_log_odds(
                pure_probs=pure_p,
                shin_probs=shin_p,
                model_weight=w_p,
                odds_mode=eff_mode,
            )

            consistent_probs = compute_consistent_probabilities_and_exotics(
                final_p, lead_intensities=None
            )

            # 乖離警告フラグ判定 ＆ 市場オッズとのギャップ自然言語解説
            flags: List[str] = []
            gap_texts: List[str] = []
            mkt_ranks = pd.Series(-shin_p).rank(method="min").astype(int).to_numpy()
            mod_ranks = pd.Series(-pure_p).rank(method="min").astype(int).to_numpy()
            odds_arr = g["win_odds"].astype(float).to_numpy() if "win_odds" in g.columns else np.round(0.8 / np.clip(shin_p, 1e-4, 0.99), 1)

            for idx_g, (pp, sp, fp, t3p) in enumerate(zip(pure_p, shin_p, final_p, consistent_probs["top3_prob"])):
                m_rk = int(mkt_ranks[idx_g])
                p_rk = int(mod_ranks[idx_g])
                od_v = float(odds_arr[idx_g])
                if eff_mode == "pure":
                    flags.append("🧪純実力モード")
                    gap_texts.append(
                        f"オッズ不使用の純実力評価でメンバー中 {p_rk}位（推定勝率 {pp*100:.1f}%・3着内率 {t3p*100:.1f}%）。"
                        f"参考市場オッズは {m_rk}番人気（単勝{od_v:.1f}倍・市場勝率{sp*100:.1f}%）です。"
                    )
                    continue
                ratio = fp / max(sp, 1e-5)
                raw_ratio = pp / max(sp, 1e-5)
                diff = pp - sp
                if raw_ratio >= 1.30 and diff >= 0.020 and ratio > 1.05:
                    flags.append("🔥過小評価(妙味大)")
                    gap_texts.append(
                        f"市場人気は{m_rk}番人気（単勝{od_v:.1f}倍・市場推定勝率{sp*100:.1f}%）と控えめですが、"
                        f"純能力モデルはメンバー{p_rk}位（勝率{pp*100:.1f}%、市場比 +{diff*100:.1f}pt）と高く評価しており、"
                        f"オッズ妙味が大きい【市場過小評価馬】です。"
                    )
                elif sp >= 0.30 and t3p >= 0.65:
                    flags.append("👑実力人気軸")
                    gap_texts.append(
                        f"市場{m_rk}番人気（単勝{od_v:.1f}倍・市場勝率{sp*100:.1f}%）の有力本命馬。"
                        f"単勝単体のオッズ妙味は控えめ（純モデル勝率{pp*100:.1f}%）ですが、統合勝率 {fp*100:.1f}%・3着内率 {t3p*100:.1f}% と馬券圏内の信頼度が非常に高く、"
                        f"プラスEV穴馬と組む連系馬券（ワイド・馬連・三連複）の軸として最適です。"
                    )
                elif raw_ratio <= 0.68 and diff <= -0.035:
                    flags.append("⚠️過剰人気(注意)")
                    gap_texts.append(
                        f"市場では{m_rk}番人気（単勝{od_v:.1f}倍・市場推定勝率{sp*100:.1f}%）に支持されていますが、"
                        f"純能力モデルの評価は{p_rk}位（勝率{pp*100:.1f}%、市場比 {diff*100:.1f}pt）と低く、"
                        f"配当妙味が薄い【過剰人気注意馬】です（3着内率 {t3p*100:.1f}%）。"
                    )
                elif sp >= 0.25:
                    flags.append("👑実力人気軸")
                    gap_texts.append(
                        f"市場{m_rk}番人気（単勝{od_v:.1f}倍・市場勝率{sp*100:.1f}%）の上位人気馬。"
                        f"統合最終勝率 {fp*100:.1f}%・3着内率 {t3p*100:.1f}% と安定しており、連系馬券の相手・軸候補に適しています。"
                    )
                elif abs(np.log(max(raw_ratio, 1e-4))) >= 0.55:
                    flags.append("⚡モデル・市場乖離")
                    dir_word = "モデル強気（穴妙味あり）" if pp > sp else "市場先行（慎重評価）"
                    gap_texts.append(
                        f"市場{m_rk}番人気（単勝{od_v:.1f}倍・市場勝率{sp*100:.1f}%）に対し純モデル勝率は{pp*100:.1f}%で【{dir_word}】です。"
                    )
                else:
                    flags.append("")
                    gap_texts.append(
                        f"市場{m_rk}番人気（単勝{od_v:.1f}倍・市場勝率{sp*100:.1f}%）とAI評価（純モデル{pp*100:.1f}%・統合{fp*100:.1f}%）が概ね一致する妥当オッズ圏です。"
                    )

            g["shin_win_prob"] = shin_p
            g["shin_insider_z"] = shin_z
            g["odds_mode"] = eff_mode
            g["final_win_prob"] = consistent_probs["win_prob"]
            g["final_top2_prob"] = consistent_probs["top2_prob"]
            g["final_top3_prob"] = consistent_probs["top3_prob"]
            g["divergence_flag"] = flags
            g["market_gap_explanation"] = gap_texts

            # 振り返り外れ要因分析用の特徴量スナップショットJSON
            snaps: List[str] = []
            for _, hrow in g.iterrows():
                snap_dict = {col: round(float(hrow[col]), 3) for col in snapshot_cols if pd.notna(hrow[col])}
                snaps.append(json.dumps(snap_dict, ensure_ascii=False))
            g["feature_snapshot_json"] = snaps
            out_frames.append(g)

        return pd.concat(out_frames, ignore_index=True)

    def train_and_validate(
        self,
        history_df: pd.DataFrame,
        pure_weight: float = 0.45,
        odds_mode: str = "integrated",
        model_version: Optional[str] = None,
        save_path: Optional[Union[str, Path]] = DEFAULT_MODEL_PATH,
    ) -> Dict[str, Any]:
        """
        1. 全履歴データの特徴量生成
        2. Walk-Forward 時系列検証（年別の重賞 LogLoss / Brier Score / EV投資回収率 / 校正プロット算出）
        3. 全データでの本番2段階モデル学習・確率校正・ディスク保存
        """
        if history_df.empty or history_df["race_id"].nunique() < 20:
            raise ValueError("学習には最低20レース以上の履歴データが必要です。")

        feat_df = build_features(history_df)
        feat_df["year"] = pd.to_datetime(feat_df["race_date"]).dt.year

        # --- Walk-Forward 時系列検証（未来の重賞年ごとに過去データのみで学習して検証） ---
        years = sorted(feat_df["year"].unique())
        yearly_metrics: List[Dict[str, Any]] = []
        wf_graded_preds: List[pd.DataFrame] = []

        # 年単位が2年以上あれば年別Walk-Forward、1年のみの場合は日付順後半35%でWalk-Forward
        if len(years) >= 2:
            splits: List[Tuple[str, pd.Series, pd.Series]] = []
            for idx_y in range(1, len(years)):
                yr = years[idx_y]
                tr_cond = feat_df["year"] < yr
                te_cond = (feat_df["year"] == yr) & feat_df["grade"].isin(["G1", "G2", "G3"])
                if tr_cond.sum() >= 300 and te_cond.sum() >= 10:
                    splits.append((str(yr), tr_cond, te_cond))
        else:
            splits = []

        if not splits:
            # 単一年データ等のフォールバック: 時系列70%学習 → 後半30%の重賞で検証
            u_dates = sorted(feat_df["race_date"].unique())
            cut_d = u_dates[int(len(u_dates) * 0.65)]
            tr_cond = feat_df["race_date"] < cut_d
            te_cond = (feat_df["race_date"] >= cut_d) & feat_df["grade"].isin(["G1", "G2", "G3"])
            if tr_cond.sum() >= 100 and te_cond.sum() >= 8:
                splits.append((f"{cut_d}以降", tr_cond, te_cond))

        for period_label, tr_mask, te_graded_mask in splits:
            wf_model = TwoStageGradedModel()
            wf_model._fit_core(feat_df[tr_mask].copy())

            te_pure = wf_model.predict_pure_probabilities(feat_df[te_graded_mask].copy())
            te_int = wf_model.integrate_with_shin_market(
                te_pure, pure_weight=pure_weight, odds_mode=odds_mode
            )

            y_true_win = (te_int["finish_pos"] == 1).astype(int).to_numpy()
            p_pure = np.clip(te_int["pure_win_prob"].to_numpy(), 1e-5, 1.0 - 1e-5)
            p_final = np.clip(te_int["final_win_prob"].to_numpy(), 1e-5, 1.0 - 1e-5)

            ll_pure = float(log_loss(y_true_win, p_pure))
            ll_final = float(log_loss(y_true_win, p_final))
            bs_pure = float(brier_score_loss(y_true_win, p_pure))
            bs_final = float(brier_score_loss(y_true_win, p_final))

            # Walk-Forward 重賞回収率シミュレーション（単勝・複勝・連系ポートフォリオ実走検証）
            yr_stake = 0
            yr_return = 0
            top1_hits = 0
            n_gr = 0
            for _, r_grp in te_int.groupby("race_id", sort=False):
                n_gr += 1
                best_h = r_grp.sort_values("final_win_prob", ascending=False).iloc[0]
                if int(best_h["finish_pos"]) == 1:
                    top1_hits += 1

                port = build_ev_and_portfolio(
                    r_grp,
                    total_budget=10000,
                    min_ev_pct=105.0,
                    max_horse_share=0.55,
                    allowed_ticket_types=["単勝", "複勝", "ワイド", "馬連"],
                )
                if port["is_pass"] or port["bets_df"].empty:
                    continue

                fin_map = dict(zip(r_grp["horse_no"].astype(int), r_grp["finish_pos"].astype(int)))
                odds_map = dict(zip(r_grp["horse_no"].astype(int), r_grp["win_odds"].astype(float)))
                pl_map = dict(
                    zip(r_grp["horse_no"].astype(int), port["horse_table"]["place_odds_est"].astype(float))
                )

                for _, bet in port["bets_df"].iterrows():
                    st = int(bet["stake"])
                    yr_stake += st
                    ttype = str(bet["ticket_type"])
                    nums = [int(x) for x in str(bet["selection_nos"]).split("-")]
                    if ttype == "単勝" and fin_map.get(nums[0], 99) == 1:
                        yr_return += int(round(st * odds_map[nums[0]]))
                    elif ttype == "複勝" and fin_map.get(nums[0], 99) <= 3:
                        yr_return += int(round(st * pl_map[nums[0]]))
                    elif ttype == "ワイド" and len(nums) == 2:
                        if fin_map.get(nums[0], 99) <= 3 and fin_map.get(nums[1], 99) <= 3:
                            yr_return += int(round(st * float(bet["est_odds"])))
                    elif ttype == "馬連" and len(nums) == 2:
                        if {fin_map.get(nums[0], 99), fin_map.get(nums[1], 99)} == {1, 2}:
                            yr_return += int(round(st * float(bet["est_odds"])))

            roi_val = (yr_return / yr_stake * 100.0) if yr_stake > 0 else 100.0
            yearly_metrics.append(
                {
                    "year": period_label,
                    "graded_races": n_gr,
                    "entries": int(len(te_int)),
                    "pure_logloss": round(ll_pure, 4),
                    "final_logloss": round(ll_final, 4),
                    "pure_brier": round(bs_pure, 4),
                    "final_brier": round(bs_final, 4),
                    "top1_win_rate_pct": round(top1_hits / max(n_gr, 1) * 100.0, 1),
                    "total_stake": yr_stake,
                    "total_payout": yr_return,
                    "roi_pct": round(roi_val, 1),
                }
            )
            wf_graded_preds.append(te_int)

        # 全期間データでの本番モデル学習
        self._fit_core(feat_df)
        self.train_start_date_ = str(feat_df["race_date"].min())[:10]
        self.train_end_date_ = str(feat_df["race_date"].max())[:10]
        self.model_version_ = model_version or "keibaAI_0.0.1"

        # 校正プロット（Reliability Diagram）データ作成
        calibration_bins: List[Dict[str, Any]] = []
        if wf_graded_preds:
            all_wf = pd.concat(wf_graded_preds, ignore_index=True)
            y_all = (all_wf["finish_pos"] == 1).astype(float).to_numpy()
            p_pure_all = np.clip(all_wf["pure_win_prob"].to_numpy(), 1e-5, 1.0 - 1e-5)
            p_fin_all = np.clip(all_wf["final_win_prob"].to_numpy(), 1e-5, 1.0 - 1e-5)

            overall_ll = float(log_loss(y_all, p_fin_all))
            overall_bs = float(brier_score_loss(y_all, p_fin_all))
            tot_st = sum(m["total_stake"] for m in yearly_metrics)
            tot_ret = sum(m["total_payout"] for m in yearly_metrics)
            overall_roi = (tot_ret / tot_st * 100.0) if tot_st > 0 else 100.0

            # 確率分位ビン別に予測確率 vs 実勝率を集計
            all_wf["_y_win"] = y_all
            all_wf["_bin"] = pd.qcut(all_wf["pure_win_prob"], q=min(8, max(3, len(all_wf) // 40)), duplicates="drop")
            for _, bgrp in all_wf.groupby("_bin", observed=True):
                calibration_bins.append(
                    {
                        "pure_pred_mean": round(float(bgrp["pure_win_prob"].mean()), 4),
                        "final_pred_mean": round(float(bgrp["final_win_prob"].mean()), 4),
                        "actual_win_rate": round(float(bgrp["_y_win"].mean()), 4),
                        "count": int(len(bgrp)),
                    }
                )
        else:
            overall_ll = np.nan
            overall_bs = np.nan
            overall_roi = 100.0

        self.walk_forward_summary_ = {
            "model_version": self.model_version_,
            "trained_at": self.trained_at,
            "train_start_date": self.train_start_date_,
            "train_end_date": self.train_end_date_,
            "total_races": int(feat_df["race_id"].nunique()),
            "graded_races": int(feat_df[feat_df["grade"].isin(["G1", "G2", "G3"])]["race_id"].nunique()),
            "win_temperature": round(self.win_temperature, 3),
            "overall_logloss": round(overall_ll, 4) if not np.isnan(overall_ll) else None,
            "overall_brier": round(overall_bs, 4) if not np.isnan(overall_bs) else None,
            "overall_roi_pct": round(overall_roi, 1),
            "yearly_metrics": yearly_metrics,
            "calibration_bins": calibration_bins,
            "feature_importance": self.feature_importance_[:20],
        }

        if save_path is not None:
            self.save(save_path)
        return self.walk_forward_summary_

    def predict_target_graded_race(
        self,
        history_df: pd.DataFrame,
        target_shutsuba_df: pd.DataFrame,
        sameday_preceding_df: Optional[pd.DataFrame] = None,
        pure_weight: float = 0.45,
        odds_mode: str = "integrated",
        total_budget: int = 10000,
        min_ev_pct: float = 105.0,
        max_horse_share: float = 0.55,
        kelly_fraction: float = 0.25,
        allowed_ticket_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        対象重賞の出馬表（＋当日先行終了レース結果）から時系列特徴量・当日トラックバイアスを自動生成し、
        純能力モデル予測 → Shin市場勝率ベイズ統合 → EVポートフォリオ買い目最適化まで一気通貫で実行する。
        """
        t_date = str(pd.to_datetime(target_shutsuba_df["race_date"]).dt.strftime("%Y-%m-%d").iloc[0])
        t_rno = int(target_shutsuba_df["race_no"].iloc[0])
        if history_df is not None and not history_df.empty:
            h_dates = pd.to_datetime(history_df["race_date"]).dt.strftime("%Y-%m-%d")
            strict_past_mask = (h_dates < t_date) | (
                (h_dates == t_date) & (history_df["race_no"].astype(int) < t_rno)
            )
            filtered_history = history_df[strict_past_mask].copy()
        else:
            filtered_history = history_df

        featured_target = build_features(
            history_df=filtered_history,
            target_df=target_shutsuba_df,
            sameday_preceding_df=sameday_preceding_df,
        )
        tb_summary = extract_track_bias_summary(featured_target)
        pure_df = self.predict_pure_probabilities(featured_target)
        integrated_df = self.integrate_with_shin_market(
            pure_df, pure_weight=pure_weight, odds_mode=odds_mode
        )

        portfolio = build_ev_and_portfolio(
            integrated_df,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            kelly_fraction=kelly_fraction,
            allowed_ticket_types=allowed_ticket_types,
        )
        portfolio["track_bias_summary"] = tb_summary
        return portfolio

    def save(self, path: Union[str, Path] = DEFAULT_MODEL_PATH) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = p.with_suffix(f".tmp.{os.getpid()}.pkl")
        joblib.dump(self, tmp_p)
        os.replace(tmp_p, p)

    @classmethod
    def load(cls, path: Union[str, Path] = DEFAULT_MODEL_PATH) -> Optional["TwoStageGradedModel"]:
        p = Path(path)
        if not p.exists():
            return None
        return joblib.load(p)


def analyze_race_prediction_errors(
    pred_df: pd.DataFrame,
    finish_order_map: Dict[int, int],
    confirmed_results_df: Optional[pd.DataFrame] = None,
) -> Tuple[float, float, str, List[Dict[str, Any]]]:
    """
    確定着順と予測結果（および保存済み特徴量スナップショット）を照合し、
    LogLoss・Brier Score・外れた要因（どの特徴量が誤算または激走要因だったか）を自動診断する。
    ※ 枠順確定前(仮馬番)の予測に対しても confirmed_results_df があれば馬名照合で正確な着順を割り当てる。
    """
    from db import _clean_horse_name_for_match

    df = pred_df.copy()
    name_to_pos: Dict[str, int] = {}
    name_to_real_no: Dict[str, int] = {}
    if confirmed_results_df is not None and not confirmed_results_df.empty:
        for _, cr in confirmed_results_df.iterrows():
            cn = _clean_horse_name_for_match(cr.get("horse_name", ""))
            if cn and pd.notna(cr.get("finish_pos")):
                name_to_pos[cn] = int(cr["finish_pos"])
                name_to_real_no[cn] = int(cr["horse_no"])

    if name_to_pos:
        clean_nms = df["horse_name"].apply(_clean_horse_name_for_match)
        mapped_pos = clean_nms.map(name_to_pos)
        fallback_pos = df["horse_no"].astype(int).map(finish_order_map)
        df["actual_finish"] = mapped_pos.fillna(fallback_pos).fillna(len(df)).astype(int)
        df["_disp_no"] = clean_nms.map(name_to_real_no).fillna(df["horse_no"]).astype(int)
    else:
        df["actual_finish"] = df["horse_no"].astype(int).map(finish_order_map).fillna(len(df)).astype(int)
        df["_disp_no"] = df["horse_no"].astype(int)

    df["y_win"] = (df["actual_finish"] == 1).astype(int)
    if df["y_win"].sum() == 0:
        best_idx = df["actual_finish"].idxmin()
        df.loc[best_idx, "y_win"] = 1
    p_fin = np.clip(df["final_win_prob"].astype(float).to_numpy(), 1e-5, 1.0 - 1e-5)

    ll = float(log_loss(df["y_win"], p_fin, labels=[0, 1]))
    bs = float(brier_score_loss(df["y_win"], p_fin))

    # 予測順位と実着順の乖離スコア (正=予測以上の激走, 負=予測以下の凡走)
    n = len(df)
    df["pred_rank"] = df["final_win_prob"].rank(method="min", ascending=False).astype(int)
    df["rank_surprise"] = (df["pred_rank"] - df["actual_finish"]) / max(n - 1, 1)

    # 特徴量スナップショットを展開してサプライズとの共変動を集計
    snap_records: List[Dict[str, float]] = []
    for _, r in df.iterrows():
        raw_j = r.get("feature_snapshot_json")
        if raw_j and isinstance(raw_j, str):
            try:
                snap_records.append(json.loads(raw_j))
            except Exception:
                snap_records.append({})
        else:
            snap_records.append({})
    snap_df = pd.DataFrame(snap_records, index=df.index).fillna(0.0)

    factor_impacts: List[Dict[str, Any]] = []
    for col in snap_df.columns:
        vals = snap_df[col].to_numpy(dtype=float)
        if np.std(vals) < 1e-6:
            continue
        corr = float(np.corrcoef(vals, df["rank_surprise"].to_numpy())[0, 1])
        if np.isnan(corr):
            continue
        factor_impacts.append(
            {
                "feature": col,
                "label": FEATURE_JAPANESE_LABELS.get(col, col),
                "surprise_correlation": round(corr, 3),
                "abs_impact": round(abs(corr), 3),
            }
        )
    factor_impacts = sorted(factor_impacts, key=lambda x: x["abs_impact"], reverse=True)

    notes: List[str] = []
    win_cands = df[df["actual_finish"] == 1]
    winner = win_cands.iloc[0] if not win_cands.empty else df.sort_values("actual_finish").iloc[0]
    top_pred = df.sort_values("pred_rank").iloc[0]

    if str(winner["horse_name"]) == str(top_pred["horse_name"]):
        notes.append(
            f"✅ 予測1位の {winner['horse_name']}（{int(winner['_disp_no'])}番, 推定勝率{winner['final_win_prob']*100:.1f}%）が期待通り1着。"
        )
    else:
        notes.append(
            f"📌 1着は予測{int(winner['pred_rank'])}位の {winner['horse_name']}（{int(winner['_disp_no'])}番, 単勝{winner['win_odds']:.1f}倍）、"
            f"予測1位の {top_pred['horse_name']}（{int(top_pred['_disp_no'])}番）は{int(top_pred['actual_finish'])}着。"
        )

    # 激走穴馬（予測6位以下→3着以内）の要因抽出
    upsets = df[(df["actual_finish"] <= 3) & (df["pred_rank"] >= 6)].sort_values("actual_finish")
    for _, u in upsets.iterrows():
        u_snap = snap_df.loc[u.name] if not snap_df.empty else pd.Series(dtype=float)
        strong_feats = [
            FEATURE_JAPANESE_LABELS.get(k, k)
            for k, v in u_snap.sort_values(ascending=False).head(2).items()
            if v > 0.15
        ]
        reason_str = "・".join(strong_feats) if strong_feats else "展開利・位置取り"
        notes.append(
            f"🔥 穴馬激走: {u['horse_name']}（予測{int(u['pred_rank'])}位→{int(u['actual_finish'])}着）は【{reason_str}】が想定以上に機能。"
        )

    # 予測上位馬の凡走（予測1〜2位→4着以下）の誤算特徴量抽出
    beaten = df[(df["pred_rank"] <= 2) & (df["actual_finish"] >= 4)].sort_values("pred_rank")
    for _, b in beaten.iterrows():
        b_snap = snap_df.loc[b.name] if not snap_df.empty else pd.Series(dtype=float)
        weak_feats = [
            FEATURE_JAPANESE_LABELS.get(k, k)
            for k, v in b_snap.sort_values(ascending=True).head(2).items()
            if v < -0.10
        ]
        weak_str = "・".join(weak_feats) if weak_feats else "ペース・馬場展開の逆風"
        notes.append(
            f"⚠️ 上位馬誤算: {b['horse_name']}（予測{int(b['pred_rank'])}位→{int(b['actual_finish'])}着）は【{weak_str}】のマイナス影響が顕在化。"
        )

    if factor_impacts:
        top_f = factor_impacts[0]
        direction = "過小評価" if top_f["surprise_correlation"] > 0 else "過大評価"
        notes.append(
            f"🔍 最大誤差因子: レース全体で『{top_f['label']}』の影響が{direction}（サプライズ相関 {top_f['surprise_correlation']:+.2f}）となっていました。"
        )

    return ll, bs, "\n".join(notes), factor_impacts[:10]
