"""
walk_forward.py - 厳格リーク遮断・ホワイトリスト入力ガード・擬似リアルタイム（ウォークフォワード）自動更新エンジン＆CLI

機能概要:
  1. 未処理開催日 (last_processed_date の翌日 〜 最新日、または任意の start_date 〜 end_date) を古い順に1日ずつ処理
  2. 情報遮断: 開催日 D の特徴量生成・統計集計・モデル学習には厳密に race_date < D の過去データのみを使用（同日 D の他レース結果も除外）
  3. ホワイトリスト入力ガード: 発走前確定カラムのみを許可し、着順・タイム・上がり3F・通過順・払戻等の結果系カラムが1つでも混入したら ValueError で即時停止
  4. 予測保存後にのみ結果データと照合し、全レース集計・重賞(G1〜G3)限定・クラス別集計を odds_source フラグ付きで記録
  5. 設定された再学習頻度 (weekly / daily / monthly / every_N_races) で新バージョンモデルを学習・保存し、任意の過去バージョンへロールバック可能
  6. 日単位トランザクションと (pipeline_key, race_id) 主キーによる完全な冪等性（途中中断・再実行時の重複ゼロ保証）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from db import BASE_DIR, KeibaDB, now_jst
from ev_optimizer import build_ev_and_portfolio
from features import build_features
from model import DEFAULT_MODEL_PATH, TwoStageGradedModel

DEFAULT_VERSIONS_DIR = BASE_DIR / "models" / "versions"

# 予測入力に1つでも含まれていたら即座に ValueError で強制停止する禁止結果系カラム群
FORBIDDEN_RESULT_COLUMNS: FrozenSet[str] = frozenset(
    {
        "finish_pos",
        "finish_time",
        "margin_sec",
        "corner4_pos",
        "running_style",
        "last_3f",
        "prize_money",
        "popularity",
        "payout_amount",
        "total_payout",
        "hit_flag",
        "actual_finish",
        "y_win",
        "payouts_per_100",
        "payouts_json",
    }
)

# 発走前に確定している情報のみを許可する厳格ホワイトリスト
PRE_RACE_WHITELIST_COLUMNS: FrozenSet[str] = frozenset(
    {
        "race_id",
        "race_date",
        "post_time",
        "venue",
        "race_no",
        "race_name",
        "race_class",
        "grade",
        "surface",
        "distance",
        "track_condition",
        "weather",
        "bracket_no",
        "horse_no",
        "horse_id",
        "horse_name",
        "sex",
        "age",
        "sex_age",
        "impost",
        "jockey",
        "trainer",
        "sire",
        "horse_weight",
        "weight_diff",
        "win_odds",
        "place_odds_low",
        "odds_source",
    }
)

VALID_RETRAIN_FREQUENCIES = ("weekly", "daily", "monthly", "every_N_races")
VALID_ODDS_MODES = ("integrated", "pure")


def validate_pre_race_input(df: pd.DataFrame) -> None:
    """
    予測関数への入力DataFrameが発走前確定カラムのホワイトリストのみで構成されているか検証する。
    結果系カラム（着順・走破タイム・上がり3F・通過順・着差・払戻金等）や未知の非許可カラムが
    1つでも混入していた場合は ValueError で強制停止する。
    """
    cols = set(str(c) for c in df.columns)
    forbidden_hits = sorted(cols & FORBIDDEN_RESULT_COLUMNS)
    if forbidden_hits:
        raise ValueError(
            f"【リーク防止ガード発動】予測入力に結果系禁止カラムが混入しています: {forbidden_hits}"
        )
    non_whitelisted = sorted(cols - PRE_RACE_WHITELIST_COLUMNS)
    if non_whitelisted:
        raise ValueError(
            f"【ホワイトリスト違反】発走前ホワイトリスト外のカラムが混入しています: {non_whitelisted}"
        )


def validate_strict_prior_history(history_df: pd.DataFrame, target_date_str: str) -> None:
    """特徴量生成やモデル学習に渡す履歴データが厳密に race_date < target_date_str であることを検証する。"""
    if history_df is None or history_df.empty:
        return
    h_dates = pd.to_datetime(history_df["race_date"]).dt.strftime("%Y-%m-%d")
    if (h_dates >= str(target_date_str)[:10]).any():
        bad_max = str(h_dates.max())
        raise ValueError(
            f"【時系列リーク検出】開催日 {target_date_str} の処理に同日または未来のデータ ({bad_max}) が含まれています。"
        )


def extract_pre_race_whitelist_df(
    raw_day_df: pd.DataFrame, default_odds_source: str = "final_historical"
) -> pd.DataFrame:
    """
    過去レーステーブルから発走前ホワイトリスト列のみを抽出し、結果系カラムを完全に切り離す。
    """
    keep_cols = [c for c in raw_day_df.columns if c in PRE_RACE_WHITELIST_COLUMNS]
    pre_df = raw_day_df[keep_cols].copy()
    if "odds_source" not in pre_df.columns:
        pre_df["odds_source"] = default_odds_source
    validate_pre_race_input(pre_df)
    return pre_df


def predict_pre_race_day_strict(
    mdl: TwoStageGradedModel,
    prior_history_df: pd.DataFrame,
    pre_race_day_df: pd.DataFrame,
    odds_mode: str = "integrated",
    pure_weight: float = 0.45,
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
) -> Dict[str, Dict[str, Any]]:
    """
    厳格に検証された発走前データ (pre_race_day_df) と前日以前のデータ (prior_history_df: race_date < D) のみを用いて、
    同日他レース結果 (sameday_preceding_df=None) を一切使わずに当日各レースの予測確率・期待値・推奨買い目を算出する。
    """
    validate_pre_race_input(pre_race_day_df)
    if pre_race_day_df.empty:
        return {}

    day_dates = pd.to_datetime(pre_race_day_df["race_date"]).dt.strftime("%Y-%m-%d").unique()
    if len(day_dates) != 1:
        raise ValueError(f"predict_pre_race_day_strict は単一開催日単位で呼び出してください: {day_dates}")
    day_str = str(day_dates[0])
    validate_strict_prior_history(prior_history_df, day_str)

    eff_mode = "pure" if str(odds_mode).lower() == "pure" else "integrated"

    # build_features に渡すために標準スキーマのうち発走前カラムのみを整形（結果列は build_features 内部で NaN 初期化）
    target_for_feat = pre_race_day_df.copy()
    if eff_mode == "pure":
        # オッズ不使用モードでは確率推論時に単勝/複勝オッズ列の値すらマスクして完全非依存を保証
        saved_odds = target_for_feat["win_odds"].copy() if "win_odds" in target_for_feat.columns else None
        saved_pl_odds = (
            target_for_feat["place_odds_low"].copy() if "place_odds_low" in target_for_feat.columns else None
        )
        target_for_feat["win_odds"] = 10.0
        target_for_feat["place_odds_low"] = np.nan
    else:
        saved_odds = None
        saved_pl_odds = None

    # 同日 D の他レース結果は一切渡さない (sameday_preceding_df=None)
    featured_day = build_features(
        history_df=prior_history_df,
        target_df=target_for_feat,
        sameday_preceding_df=None,
    )
    pure_day = mdl.predict_pure_probabilities(featured_day)

    if eff_mode == "pure" and saved_odds is not None:
        # 純モデル確率確定後、仮想回収率評価のためにオッズを戻すが final_win_prob は pure_win_prob のまま固定される
        odds_map = dict(
            zip(
                zip(pre_race_day_df["race_id"].astype(str), pre_race_day_df["horse_no"].astype(int)),
                saved_odds.astype(float),
            )
        )
        pure_day["win_odds"] = [
            odds_map.get((str(r), int(h)), 10.0)
            for r, h in zip(pure_day["race_id"], pure_day["horse_no"])
        ]
        if saved_pl_odds is not None:
            pl_map = dict(
                zip(
                    zip(pre_race_day_df["race_id"].astype(str), pre_race_day_df["horse_no"].astype(int)),
                    saved_pl_odds.astype(float),
                )
            )
            pure_day["place_odds_low"] = [
                pl_map.get((str(r), int(h)), np.nan)
                for r, h in zip(pure_day["race_id"], pure_day["horse_no"])
            ]

    integrated_day = mdl.integrate_with_shin_market(
        pure_day, pure_weight=pure_weight, odds_mode=eff_mode
    )

    bundles_by_race: Dict[str, Dict[str, Any]] = {}
    for rid, r_grp in integrated_day.groupby("race_id", sort=False):
        bundle = build_ev_and_portfolio(
            r_grp.copy(),
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
        )
        bundles_by_race[str(rid)] = bundle
    return bundles_by_race


def _estimate_payouts_from_truth(
    truth_race_df: pd.DataFrame,
    horse_table_df: pd.DataFrame,
    official_payouts: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """
    隠しておいた確定結果から着順マップと100円あたり払戻辞書を構築する。
    公式払戻データ (race_reviews.payouts_json) が存在する場合はそれを使用し、
    過去CSV等で単勝オッズのみ記録されている場合は確定上位3頭のオッズ・想定オッズから整合的に算出する。
    """
    sorted_t = truth_race_df.sort_values(["finish_pos", "horse_no"]).reset_index(drop=True)
    finish_map = dict(zip(sorted_t["horse_no"].astype(int), sorted_t["finish_pos"].astype(int)))

    if official_payouts and int(official_payouts.get("win", 0)) > 0:
        return finish_map, official_payouts

    inv = {pos: hno for hno, pos in finish_map.items()}
    n1 = inv.get(1, 0)
    n2 = inv.get(2, 0)
    n3 = inv.get(3, 0)

    odds_by_hno = dict(zip(truth_race_df["horse_no"].astype(int), truth_race_df["win_odds"].astype(float)))
    pl_est_by_hno = dict(
        zip(horse_table_df["horse_no"].astype(int), horse_table_df["place_odds_est"].astype(float))
    )
    shin_by_hno = dict(
        zip(horse_table_df["horse_no"].astype(int), horse_table_df["shin_win_prob"].astype(float))
    )

    win_pay = int(round(odds_by_hno.get(n1, 1.0) * 100.0))
    place_dict: Dict[str, int] = {}
    for h_top in (n1, n2, n3):
        if h_top:
            place_dict[str(h_top)] = max(110, int(round(pl_est_by_hno.get(h_top, 1.5) * 100.0)))

    p1 = max(shin_by_hno.get(n1, 0.05), 1e-4)
    p2 = max(shin_by_hno.get(n2, 0.05), 1e-4)
    p3 = max(shin_by_hno.get(n3, 0.05), 1e-4)

    # Harville 市場同時確率からの控除率込み理論払戻 (馬連77.5%, ワイド77.5%/3組, 三連複75.0%)
    p_q12 = p1 * (p2 / max(1.0 - p1, 1e-4)) + p2 * (p1 / max(1.0 - p2, 1e-4))
    quinella_pay = max(130, int(round((0.775 / max(p_q12, 1e-5)) * 100.0)))

    wide_dict: Dict[str, int] = {}
    for ha, hb in ((n1, n2), (n1, n3), (n2, n3)):
        if ha and hb:
            pa, pb = max(shin_by_hno.get(ha, 0.05), 1e-4), max(shin_by_hno.get(hb, 0.05), 1e-4)
            p_pair_wide = min(0.85, 2.6 * (pa * pb / max(1.0 - 0.5 * (pa + pb), 0.1)))
            pkey = f"{min(ha, hb)}-{max(ha, hb)}"
            wide_dict[pkey] = max(110, int(round((0.258 / max(p_pair_wide, 1e-4)) * 100.0)))

    p_trio_mkt = 0.0
    for xa, xb, xc in ((p1, p2, p3), (p1, p3, p2), (p2, p1, p3), (p2, p3, p1), (p3, p1, p2), (p3, p2, p1)):
        p_trio_mkt += xa * (xb / max(1.0 - xa, 1e-4)) * (xc / max(1.0 - xa - xb, 1e-4))
    trio_pay = max(180, int(round((0.750 / max(p_trio_mkt, 1e-6)) * 100.0)))

    return finish_map, {
        "win": win_pay,
        "place": place_dict,
        "quinella": quinella_pay,
        "wide": wide_dict,
        "trio": trio_pay,
    }


def _should_trigger_retrain(
    retrain_frequency: str,
    current_date_str: str,
    last_retrain_date_str: Optional[str],
    races_since_retrain: int,
    every_n_races: int = 50,
) -> Tuple[bool, str]:
    """設定された再学習頻度に基づき、開催日 D 終了時点でモデル再学習を行うべきか判定する。"""
    if not last_retrain_date_str:
        return True, "initial_fit"

    cur_d = datetime.strptime(current_date_str[:10], "%Y-%m-%d").date()
    prev_d = datetime.strptime(last_retrain_date_str[:10], "%Y-%m-%d").date()

    freq = str(retrain_frequency)
    if freq == "daily":
        if cur_d > prev_d:
            return True, f"daily({current_date_str})"
    elif freq == "weekly":
        cur_iso = cur_d.isocalendar()[:2]
        prev_iso = prev_d.isocalendar()[:2]
        if cur_iso > prev_iso and races_since_retrain >= 1:
            return True, f"weekly({cur_iso[0]}-W{cur_iso[1]:02d})"
    elif freq == "monthly":
        if (cur_d.year, cur_d.month) > (prev_d.year, prev_d.month) and races_since_retrain >= 1:
            return True, f"monthly({cur_d.year}-{cur_d.month:02d})"
    elif freq == "every_N_races":
        if races_since_retrain >= max(1, int(every_n_races)):
            return True, f"every_{every_n_races}_races({races_since_retrain})"
    return False, ""


def rollback_to_model_version(
    db: KeibaDB,
    version_id: str,
    pipeline_key: Optional[str] = None,
    promote_to_production: bool = False,
) -> Dict[str, Any]:
    """指定された過去バージョンの学習済みモデルへ安全にロールバックする。"""
    vers_df = db.get_model_versions(pipeline_key=pipeline_key)
    hit = vers_df[vers_df["version_id"] == str(version_id)]
    if hit.empty:
        raise ValueError(f"指定されたモデルバージョンが存在しません: {version_id}")

    row = hit.iloc[0]
    m_path = Path(str(row["model_file_path"]))
    if not m_path.exists():
        raise FileNotFoundError(f"モデルファイルが存在しません: {m_path}")

    loaded = TwoStageGradedModel.load(m_path)
    if loaded is None:
        raise RuntimeError(f"モデルファイルの読み込みに失敗しました: {m_path}")

    eff_pipe = str(pipeline_key or row["pipeline_key"] or "default_integrated")
    with db._lock, db._connect() as conn:
        conn.execute("UPDATE model_versions SET is_active = FALSE WHERE pipeline_key = ?", [eff_pipe])
        conn.execute("UPDATE model_versions SET is_active = TRUE WHERE version_id = ?", [str(version_id)])
        conn.execute(
            "UPDATE wf_state SET active_model_version = ?, updated_at = CURRENT_TIMESTAMP WHERE pipeline_key = ?",
            [str(version_id), eff_pipe],
        )

    if promote_to_production:
        DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = DEFAULT_MODEL_PATH.with_suffix(f".rollback_tmp_{os.getpid()}.pkl")
        shutil.copy2(m_path, tmp_p)
        os.replace(tmp_p, DEFAULT_MODEL_PATH)

    return {
        "rolled_back_to": str(version_id),
        "pipeline_key": eff_pipe,
        "train_end_date": str(row["train_end_date"]),
        "promoted_to_production": bool(promote_to_production),
    }


def run_walk_forward_update(
    db: Optional[KeibaDB] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    odds_mode: str = "integrated",
    pure_weight: float = 0.45,
    retrain_frequency: str = "weekly",
    retrain_every_n_races: int = 50,
    min_warmup_races: int = 25,
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
    real_full_races_only: bool = False,
    pipeline_key: Optional[str] = None,
    versions_dir: Union[str, Path] = DEFAULT_VERSIONS_DIR,
    promote_production_model: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    擬似リアルタイム（ウォークフォワード）自動更新パイプラインを実行する。
      - start_date / end_date 未指定時: wf_state.last_processed_date の翌日から最新データ日まで自動差分消化
      - start_date / end_date 指定時: 指定期間のバックテスト実行（処理済み race_id は自動スキップ＝冪等）
    """
    if odds_mode not in VALID_ODDS_MODES:
        raise ValueError(f"Invalid odds_mode: {odds_mode}. Choose from {VALID_ODDS_MODES}")
    if retrain_frequency not in VALID_RETRAIN_FREQUENCIES:
        raise ValueError(
            f"Invalid retrain_frequency: {retrain_frequency}. Choose from {VALID_RETRAIN_FREQUENCIES}"
        )

    if db is None:
        db = KeibaDB()

    eff_pipe_key = pipeline_key or f"wf_{odds_mode}"
    v_dir = Path(versions_dir)
    v_dir.mkdir(parents=True, exist_ok=True)

    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(min(max(p, 0.0), 1.0), msg)

    all_df = db.load_all_results()
    if all_df.empty:
        return {
            "pipeline_key": eff_pipe_key,
            "processed_days": 0,
            "processed_races": 0,
            "skipped_races": 0,
            "retrains_executed": 0,
            "active_model_version": None,
            "message": "履歴データが空のため処理対象がありません。",
        }

    # 3頭以上揃っている有効レースを対象とする（real_full_races_only=True なら12桁実在フルレースのみ評価対象）
    race_counts = all_df.groupby("race_id")["horse_no"].transform("count")
    eval_universe_mask = race_counts >= 5
    if real_full_races_only:
        eval_universe_mask = eval_universe_mask & all_df["race_id"].astype(str).str.match(r"^20\d{10}$")

    # 状態テーブルから前回処理情報と処理済み race_id セットを取得
    with db._lock, db._connect() as conn:
        st_row = conn.execute(
            """
            SELECT last_processed_date, last_retrain_date, races_since_retrain, active_model_version
            FROM wf_state
            WHERE pipeline_key = ?
            """,
            [eff_pipe_key],
        ).fetchone()
        done_rids_rows = conn.execute(
            "SELECT race_id FROM wf_processed_races WHERE pipeline_key = ?",
            [eff_pipe_key],
        ).fetchall()
        official_rev_rows = conn.execute(
            "SELECT race_id, payouts_json FROM race_reviews WHERE payouts_json IS NOT NULL"
        ).fetchall()
        realtime_pred_rids = {
            str(r[0])
            for r in conn.execute("SELECT DISTINCT race_id FROM predictions").fetchall()
        }

    already_processed_rids: set[str] = {str(r[0]) for r in done_rids_rows}
    official_payouts_by_rid: Dict[str, Dict[str, Any]] = {}
    for r_id, p_js in official_rev_rows:
        try:
            official_payouts_by_rid[str(r_id)] = json.loads(p_js)
        except Exception:
            pass

    last_proc_date: Optional[str] = str(st_row[0])[:10] if (st_row and st_row[0]) else None
    last_retrain_date: Optional[str] = str(st_row[1])[:10] if (st_row and st_row[1]) else None
    races_since_retrain: int = int(st_row[2] or 0) if st_row else 0
    active_version_id: Optional[str] = str(st_row[3]) if (st_row and st_row[3]) else None

    # ウォームアップ境界日の自動決定（初期モデルが race_date < D0 で最低 min_warmup_races 確保できるよう設定）
    race_date_per_rid = (
        all_df.groupby("race_id", as_index=False)["race_date"].first().sort_values("race_date")
    )
    if len(race_date_per_rid) <= min_warmup_races:
        raise ValueError(
            f"ウォークフォワード実行には最低 {min_warmup_races + 1} レース以上の履歴が必要です（現在 {len(race_date_per_rid)} R）。"
        )
    min_viable_start_date = str(race_date_per_rid.iloc[min_warmup_races]["race_date"])[:10]
    # 同一日にちょうど境界が重なる場合は翌開催日へ進めて厳密に min_warmup_races 以上が < D0 になるよう保証
    while True:
        n_strict_before = int((race_date_per_rid["race_date"] < min_viable_start_date).sum())
        if n_strict_before >= max(20, min_warmup_races):
            break
        later_dates = sorted(
            d for d in race_date_per_rid["race_date"].unique() if str(d) > min_viable_start_date
        )
        if not later_dates:
            raise ValueError("事前学習に必要な過去レース数を満たす開催日が存在しません。")
        min_viable_start_date = str(later_dates[0])[:10]

    eval_candidates_df = all_df[eval_universe_mask].copy()
    all_eval_dates = sorted(eval_candidates_df["race_date"].astype(str).str.slice(0, 10).unique())

    if start_date is not None:
        eff_start = max(str(start_date)[:10], min_viable_start_date)
    elif last_proc_date is not None:
        later = [d for d in all_eval_dates if d > last_proc_date]
        eff_start = later[0] if later else "9999-12-31"
    else:
        eff_start = min_viable_start_date

    eff_end = str(end_date)[:10] if end_date is not None else (all_eval_dates[-1] if all_eval_dates else "0000-01-01")
    target_dates = [d for d in all_eval_dates if eff_start <= d <= eff_end]

    if not target_dates:
        db.log_pipeline_step(
            step_name="DATA_FETCH",
            status="SKIPPED",
            processed_count=0,
            skipped_count=len(already_processed_rids),
            leak_guard_status="PASS",
            pipeline_source=eff_pipe_key,
            target_ref=str(last_proc_date or "-"),
            message="未処理の開催日はありません（最新開催日まで処理済のためスキップ）",
        )
        return {
            "pipeline_key": eff_pipe_key,
            "processed_days": 0,
            "processed_races": 0,
            "skipped_races": 0,
            "retrains_executed": 0,
            "active_model_version": active_version_id,
            "last_processed_date": last_proc_date,
            "message": "未処理の開催日はありません（最新状態まで処理済みです）。",
        }

    db.log_pipeline_step(
        step_name="DATA_FETCH",
        status="SUCCESS",
        processed_count=len(target_dates),
        skipped_count=0,
        leak_guard_status="PASS",
        pipeline_source=eff_pipe_key,
        target_ref=f"{target_dates[0]}..{target_dates[-1]}",
        message=f"未処理対象 {len(target_dates)} 開催日を抽出しました",
    )

    # 現時点で有効かつ train_end_date < target_dates[0] を満たす学習済みモデルをロード（未来学習済みモデルの混入を厳格遮断）
    active_mdl: Optional[TwoStageGradedModel] = None
    first_day = target_dates[0]
    vers_df = db.get_model_versions(pipeline_key=eff_pipe_key)
    if not vers_df.empty:
        valid_past_vers = vers_df[vers_df["train_end_date"].astype(str) < first_day]
        if active_version_id and active_version_id in set(valid_past_vers["version_id"].astype(str)):
            v_row = valid_past_vers[valid_past_vers["version_id"] == active_version_id].iloc[0]
            active_mdl = TwoStageGradedModel.load(v_row["model_file_path"])
        elif not valid_past_vers.empty:
            v_row = valid_past_vers.iloc[0]
            active_mdl = TwoStageGradedModel.load(v_row["model_file_path"])
            if active_mdl is not None:
                active_version_id = str(v_row["version_id"])
                last_retrain_date = str(v_row["train_end_date"])[:10]

    retrains_executed = 0
    if active_mdl is None:
        # first_day より前のデータ (race_date < first_day) のみで初期バージョンモデルを学習
        _report(0.05, f"基準日 {first_day} より前の過去データのみで初期モデルを学習中...")
        init_train_df = all_df[all_df["race_date"] < first_day].copy()
        validate_strict_prior_history(init_train_df, first_day)
        init_end_d = str(init_train_df["race_date"].max())[:10]
        init_ver = f"wf_{eff_pipe_key}_{init_end_d.replace('-', '')}_{uuid.uuid4().hex[:6]}"
        init_path = v_dir / f"{init_ver}.pkl"

        active_mdl = TwoStageGradedModel()
        wf_init_rep = active_mdl.train_and_validate(
            init_train_df,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            model_version=init_ver,
            save_path=init_path,
        )
        db.register_model_version(
            version_id=init_ver,
            pipeline_key=eff_pipe_key,
            model_file_path=init_path,
            train_start_date=str(init_train_df["race_date"].min())[:10],
            train_end_date=init_end_d,
            total_races=wf_init_rep["total_races"],
            graded_races=wf_init_rep["graded_races"],
            eval_logloss=wf_init_rep["overall_logloss"],
            eval_brier=wf_init_rep["overall_brier"],
            eval_roi_pct=wf_init_rep["overall_roi_pct"],
            retrain_trigger=f"initial_pre_{first_day}",
            parent_version_id=active_version_id,
            make_active=True,
        )
        active_version_id = init_ver
        last_retrain_date = init_end_d
        races_since_retrain = 0
        retrains_executed += 1

    processed_days_cnt = 0
    processed_races_cnt = 0
    skipped_races_cnt = 0

    # 開催日 D を古い順に1日ずつ処理
    for day_idx, day_str in enumerate(target_dates):
        _report(
            (day_idx + 0.1) / max(len(target_dates), 1),
            f"[{day_idx + 1}/{len(target_dates)}] 開催日 {day_str} の未処理レースを予測・評価中...",
        )
        try:
            day_full_df = eval_candidates_df[eval_candidates_df["race_date"] == day_str].copy()
            day_rids_all = sorted(day_full_df["race_id"].astype(str).unique())
            unprocessed_rids = [r for r in day_rids_all if r not in already_processed_rids]
            skipped_races_cnt += len(day_rids_all) - len(unprocessed_rids)

            if not unprocessed_rids:
                continue

            day_target_truth_df = day_full_df[day_full_df["race_id"].isin(unprocessed_rids)].copy()

            # --- Step A: 厳格な情報遮断（race_date < D のみ抽出 ＆ 結果系カラム完全除去） ---
            prior_hist_df = all_df[all_df["race_date"] < day_str].copy()
            validate_strict_prior_history(prior_hist_df, day_str)
            if active_mdl.train_end_date_ and str(active_mdl.train_end_date_)[:10] >= day_str:
                raise ValueError(
                    f"【モデル学習期間リーク防止】モデル {active_version_id} の学習最終日 ({active_mdl.train_end_date_}) が対象日 {day_str} 以降です。"
                )

            feat_cutoff_str = str(prior_hist_df["race_date"].max())[:10] if not prior_hist_df.empty else f"<{day_str}"
            mdl_cutoff_str = str(active_mdl.train_end_date_ or feat_cutoff_str)[:10]

            pre_race_input_df = extract_pre_race_whitelist_df(
                day_target_truth_df, default_odds_source="final_historical"
            )
            # 既にリアルタイム発走前予測として記録されていたレースは odds_source を区別
            pre_race_input_df["odds_source"] = np.where(
                pre_race_input_df["race_id"].astype(str).isin(realtime_pred_rids),
                "realtime_pre_race",
                "final_historical",
            )

            # --- Step B: 発走前情報のみで予測＆仮想買い目算出 ---
            pred_exec_ts = now_jst().strftime("%Y-%m-%d %H:%M:%S")
            day_bundles = predict_pre_race_day_strict(
                mdl=active_mdl,
                prior_history_df=prior_hist_df,
                pre_race_day_df=pre_race_input_df,
                odds_mode=odds_mode,
                pure_weight=pure_weight,
                total_budget=total_budget,
                min_ev_pct=min_ev_pct,
                max_horse_share=max_horse_share,
            )

            # --- Step C: 予測完了後に初めて結果データを開封して答え合わせ・評価指標算出 ---
            settle_exec_ts = now_jst().strftime("%Y-%m-%d %H:%M:%S")
            race_eval_rows: List[Dict[str, Any]] = []
            horse_log_rows: List[Dict[str, Any]] = []

            for rid in unprocessed_rids:
                if rid not in day_bundles:
                    continue
                bundle = day_bundles[rid]
                ht = bundle["horse_table"].sort_values("horse_no").reset_index(drop=True)
                truth_sub = day_target_truth_df[day_target_truth_df["race_id"] == rid].copy()
                r_odds_src = "realtime_pre_race" if rid in realtime_pred_rids else "final_historical"

                finish_map, payouts_100 = _estimate_payouts_from_truth(
                    truth_race_df=truth_sub,
                    horse_table_df=ht,
                    official_payouts=official_payouts_by_rid.get(rid),
                )
                hname_by_no = dict(zip(truth_sub["horse_no"].astype(int), truth_sub["horse_name"].astype(str)))

                inv_fin = {pos: hno for hno, pos in finish_map.items()}
                n1 = int(inv_fin.get(1, 0))
                n2 = int(inv_fin.get(2, 0))
                n3 = int(inv_fin.get(3, 0))
                winner_nm = f"{n1}番 {hname_by_no.get(n1, '')}".strip()
                top3_names_str = (
                    f"1着:{n1}番{hname_by_no.get(n1, '')} / "
                    f"2着:{n2}番{hname_by_no.get(n2, '')} / "
                    f"3着:{n3}番{hname_by_no.get(n3, '')}"
                )

                actual_fin_vec = ht["horse_no"].astype(int).map(finish_map).fillna(len(ht)).astype(int)
                y_win_vec = (actual_fin_vec == 1).astype(int).to_numpy()
                p_eval_vec = np.clip(ht["final_win_prob"].astype(float).to_numpy(), 1e-5, 1.0 - 1e-5)

                ll_val = float(log_loss(y_win_vec, p_eval_vec, labels=[0, 1])) if y_win_vec.sum() >= 1 else np.nan
                bs_val = float(brier_score_loss(y_win_vec, p_eval_vec)) if y_win_vec.sum() >= 1 else np.nan

                top1_pred_row = ht.sort_values("final_win_prob", ascending=False).iloc[0]
                top1_pred_no = int(top1_pred_row["horse_no"])
                top1_pred_nm = f"{top1_pred_no}番 {top1_pred_row['horse_name']} ({float(top1_pred_row['final_win_prob'])*100:.1f}%)"
                top1_actual_pos = int(finish_map.get(top1_pred_no, 99))
                top1_hit = 1 if top1_actual_pos == 1 else 0
                top3_hit = 1 if top1_actual_pos <= 3 else 0

                r_stake = 0
                r_payout = 0
                rec_bet_parts: List[str] = []
                hit_bet_parts: List[str] = []
                if not bundle["is_pass"] and not bundle["bets_df"].empty:
                    for b_idx, (_, brow) in enumerate(bundle["bets_df"].iterrows()):
                        st_amt = int(brow["stake"])
                        r_stake += st_amt
                        if b_idx < 3:
                            rec_bet_parts.append(f"{brow['ticket_type']} {brow['selection_names']}({st_amt:,}円)")
                        hit_f, pay_amt = KeibaDB._evaluate_ticket_payout(
                            str(brow["ticket_type"]),
                            str(brow["selection_nos"]),
                            st_amt,
                            (n1, n2, n3),
                            payouts_100,
                        )
                        r_payout += int(pay_amt)
                        if hit_f == 1 and int(pay_amt) > 0:
                            hit_bet_parts.append(f"🎯{brow['ticket_type']} {brow['selection_names']}(+{int(pay_amt):,}円)")
                    if len(bundle["bets_df"]) > 3:
                        rec_bet_parts.append(f"他{len(bundle['bets_df'])-3}点")
                    rec_bets_str = " ／ ".join(rec_bet_parts)
                    hit_bets_str = " ／ ".join(hit_bet_parts) if hit_bet_parts else "不的中"
                else:
                    rec_bets_str = "見送り(ケン)"
                    hit_bets_str = "-"

                r_net = r_payout - r_stake
                r_roi = (r_payout / r_stake * 100.0) if r_stake > 0 else 100.0
                m0 = truth_sub.iloc[0]
                r_post_hm = str(m0.get("post_time") or f"{9 + (int(m0['race_no']) * 35)//60:02d}:{(int(m0['race_no']) * 35)%60:02d}")

                race_eval_rows.append(
                    {
                        "pipeline_key": eff_pipe_key,
                        "race_id": rid,
                        "race_date": day_str,
                        "venue": str(m0["venue"]),
                        "race_no": int(m0["race_no"]),
                        "race_name": str(m0["race_name"]),
                        "grade": str(m0["grade"]),
                        "race_class": str(m0["race_class"]),
                        "field_size": int(len(ht)),
                        "odds_mode": odds_mode,
                        "odds_source": r_odds_src,
                        "model_version": str(active_version_id),
                        "logloss": ll_val,
                        "brier_score": bs_val,
                        "top1_hit": top1_hit,
                        "top3_hit": top3_hit,
                        "winner_no": n1,
                        "top1_pred_no": top1_pred_no,
                        "is_pass": bool(bundle["is_pass"]),
                        "total_stake": int(r_stake),
                        "total_payout": int(r_payout),
                        "net_profit": int(r_net),
                        "roi_pct": round(float(r_roi), 2),
                        "feature_cutoff_date": feat_cutoff_str,
                        "model_trained_until": mdl_cutoff_str,
                        "predicted_at_ts": f"{pred_exec_ts} (< 発走前遮断)",
                        "race_post_datetime": f"{day_str} {r_post_hm}",
                        "settled_at_ts": f"{settle_exec_ts} (予測完了後照合)",
                        "whitelist_guard_status": "PASS",
                        "temporal_guard_status": "PASS",
                        "top1_pred_name": top1_pred_nm,
                        "winner_name": winner_nm,
                        "actual_top3_names": top3_names_str,
                        "recommended_bets_summary": rec_bets_str,
                        "hit_bets_summary": hit_bets_str,
                        "any_bet_hit": 1 if r_payout > 0 else 0,
                    }
                )

                for _, hrow in ht.iterrows():
                    hno_i = int(hrow["horse_no"])
                    horse_log_rows.append(
                        {
                            "pipeline_key": eff_pipe_key,
                            "race_id": rid,
                            "horse_no": hno_i,
                            "race_date": day_str,
                            "horse_name": str(hrow["horse_name"]),
                            "win_odds": float(hrow["win_odds"]),
                            "pure_win_prob": float(hrow["pure_win_prob"]),
                            "shin_win_prob": float(hrow["shin_win_prob"]),
                            "final_win_prob": float(hrow["final_win_prob"]),
                            "final_top2_prob": float(hrow["final_top2_prob"]),
                            "final_top3_prob": float(hrow["final_top3_prob"]),
                            "win_ev": float(hrow["win_ev"]),
                            "place_ev": float(hrow["place_ev"]),
                            "odds_mode": odds_mode,
                            "odds_source": r_odds_src,
                            "model_version": str(active_version_id),
                            "actual_finish": int(finish_map.get(hno_i, len(ht))),
                        }
                    )

            if not race_eval_rows:
                continue

            races_added_today = len(race_eval_rows)
            new_races_since_retrain = races_since_retrain + races_added_today
            next_last_proc = max(last_proc_date, day_str) if last_proc_date else day_str

            # --- Step D: 日単位アトミック・トランザクション保存（途中失敗時の半端な状態更新を防止） ---
            race_eval_df = pd.DataFrame(race_eval_rows)
            horse_log_df = pd.DataFrame(horse_log_rows)
            pool_df = pd.DataFrame(
                {
                    "pipeline_key": eff_pipe_key,
                    "race_id": [r["race_id"] for r in race_eval_rows],
                    "race_date": day_str,
                }
            )

            with db._lock, db._connect() as conn:
                conn.execute("BEGIN TRANSACTION")
                try:
                    conn.register("wf_r_in", race_eval_df)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO wf_processed_races
                        (pipeline_key, race_id, race_date, venue, race_no, race_name, grade, race_class,
                         field_size, odds_mode, odds_source, model_version, logloss, brier_score,
                         top1_hit, top3_hit, winner_no, top1_pred_no, is_pass,
                         total_stake, total_payout, net_profit, roi_pct, processed_at,
                         feature_cutoff_date, model_trained_until, predicted_at_ts, race_post_datetime,
                         settled_at_ts, whitelist_guard_status, temporal_guard_status,
                         top1_pred_name, winner_name, actual_top3_names,
                         recommended_bets_summary, hit_bets_summary, any_bet_hit)
                        SELECT
                         pipeline_key, race_id, CAST(race_date AS DATE), venue, race_no, race_name, grade, race_class,
                         field_size, odds_mode, odds_source, model_version, logloss, brier_score,
                         top1_hit, top3_hit, winner_no, top1_pred_no, is_pass,
                         total_stake, total_payout, net_profit, roi_pct, CURRENT_TIMESTAMP,
                         feature_cutoff_date, model_trained_until, predicted_at_ts, race_post_datetime,
                         settled_at_ts, whitelist_guard_status, temporal_guard_status,
                         top1_pred_name, winner_name, actual_top3_names,
                         recommended_bets_summary, hit_bets_summary, any_bet_hit
                        FROM wf_r_in
                        """
                    )
                    conn.unregister("wf_r_in")

                    conn.register("wf_h_in", horse_log_df)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO wf_predictions_log
                        (pipeline_key, race_id, horse_no, race_date, horse_name, win_odds,
                         pure_win_prob, shin_win_prob, final_win_prob, final_top2_prob, final_top3_prob,
                         win_ev, place_ev, odds_mode, odds_source, model_version, actual_finish, logged_at)
                        SELECT
                         pipeline_key, race_id, horse_no, CAST(race_date AS DATE), horse_name, win_odds,
                         pure_win_prob, shin_win_prob, final_win_prob, final_top2_prob, final_top3_prob,
                         win_ev, place_ev, odds_mode, odds_source, model_version, actual_finish, CURRENT_TIMESTAMP
                        FROM wf_h_in
                        """
                    )
                    conn.unregister("wf_h_in")

                    conn.register("wf_pool_in", pool_df)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO wf_learning_pool (pipeline_key, race_id, race_date, integrated_at)
                        SELECT pipeline_key, race_id, CAST(race_date AS DATE), CURRENT_TIMESTAMP
                        FROM wf_pool_in
                        """
                    )
                    conn.unregister("wf_pool_in")

                    # 日次＆累計セグメント別集計（全レース / 重賞限定 / 各グレード・クラス別）を更新
                    hist_proc = conn.execute(
                        """
                        SELECT CAST(race_date AS VARCHAR) AS race_date, grade, race_class,
                               logloss, brier_score, top1_hit, is_pass, total_stake, total_payout, net_profit
                        FROM wf_processed_races
                        WHERE pipeline_key = ? AND CAST(race_date AS VARCHAR) <= ?
                        """,
                        [eff_pipe_key, day_str],
                    ).df()
                    hist_proc["race_date"] = hist_proc["race_date"].str.slice(0, 10)

                    segment_defs = [
                        ("ALL", hist_proc),
                        ("GRADED", hist_proc[hist_proc["grade"].isin(["G1", "G2", "G3"])]),
                        ("G1", hist_proc[hist_proc["grade"] == "G1"]),
                        ("G2", hist_proc[hist_proc["grade"] == "G2"]),
                        ("G3", hist_proc[hist_proc["grade"] == "G3"]),
                        ("OP", hist_proc[hist_proc["race_class"] == "OP"]),
                        (
                            "CONDITIONAL",
                            hist_proc[~hist_proc["grade"].isin(["G1", "G2", "G3"]) & (hist_proc["race_class"] != "OP")],
                        ),
                    ]
                    for seg_name, seg_cum_df in segment_defs:
                        seg_day_df = seg_cum_df[seg_cum_df["race_date"] == day_str]
                        if seg_day_df.empty:
                            continue
                        d_rc = int(len(seg_day_df))
                        d_bet_rc = int((~seg_day_df["is_pass"]).sum())
                        d_ll = float(seg_day_df["logloss"].dropna().mean()) if seg_day_df["logloss"].notna().any() else None
                        d_bs = float(seg_day_df["brier_score"].dropna().mean()) if seg_day_df["brier_score"].notna().any() else None
                        d_hit = float(seg_day_df["top1_hit"].mean() * 100.0)
                        d_st = int(seg_day_df["total_stake"].sum())
                        d_pay = int(seg_day_df["total_payout"].sum())
                        d_net = d_pay - d_st
                        d_roi = (d_pay / d_st * 100.0) if d_st > 0 else 100.0

                        c_rc = int(len(seg_cum_df))
                        c_st = int(seg_cum_df["total_stake"].sum())
                        c_pay = int(seg_cum_df["total_payout"].sum())
                        c_net = c_pay - c_st
                        c_roi = (c_pay / c_st * 100.0) if c_st > 0 else 100.0

                        conn.execute(
                            """
                            INSERT OR REPLACE INTO wf_daily_metrics
                            (pipeline_key, race_date, segment, races_count, bet_races_count,
                             mean_logloss, mean_brier, top1_hit_rate, total_stake, total_payout, net_profit, roi_pct,
                             cum_races, cum_stake, cum_payout, cum_net_profit, cum_roi_pct, model_version)
                            VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                eff_pipe_key,
                                day_str,
                                seg_name,
                                d_rc,
                                d_bet_rc,
                                d_ll,
                                d_bs,
                                round(d_hit, 2),
                                d_st,
                                d_pay,
                                d_net,
                                round(d_roi, 2),
                                c_rc,
                                c_st,
                                c_pay,
                                c_net,
                                round(c_roi, 2),
                                str(active_version_id),
                            ],
                        )

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO wf_state
                        (pipeline_key, last_processed_date, last_retrain_date, races_since_retrain,
                         active_model_version, retrain_frequency, odds_mode, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                        """,
                        [
                            eff_pipe_key,
                            next_last_proc,
                            last_retrain_date,
                            new_races_since_retrain,
                            str(active_version_id),
                            retrain_frequency,
                            odds_mode,
                        ],
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise

            already_processed_rids.update(r["race_id"] for r in race_eval_rows)
            last_proc_date = next_last_proc
            races_since_retrain = new_races_since_retrain
            processed_days_cnt += 1
            processed_races_cnt += races_added_today

            db.log_pipeline_step(
                step_name="PRE_RACE_PREDICT",
                status="SUCCESS",
                processed_count=races_added_today,
                skipped_count=len(day_rids_all) - len(unprocessed_rids),
                leak_guard_status="PASS",
                pipeline_source=eff_pipe_key,
                target_ref=day_str,
                message=f"開催日 {day_str}: 特徴量基準 {feat_cutoff_str} 以前のみで {races_added_today}R 結果遮断予測完了",
            )
            db.log_pipeline_step(
                step_name="RESULT_SETTLE",
                status="SUCCESS",
                processed_count=races_added_today,
                skipped_count=0,
                leak_guard_status="PASS",
                pipeline_source=eff_pipe_key,
                target_ref=day_str,
                message=f"開催日 {day_str}: {races_added_today}R の確定結果と照合・収支記録完了",
            )

            # --- Step E: 開催日 D の確定データを学習プールに統合したうえで定期再学習判定 ---
            do_retrain, trigger_reason = _should_trigger_retrain(
                retrain_frequency=retrain_frequency,
                current_date_str=day_str,
                last_retrain_date_str=last_retrain_date,
                races_since_retrain=races_since_retrain,
                every_n_races=retrain_every_n_races,
            )
            if do_retrain:
                _report(
                    (day_idx + 0.7) / max(len(target_dates), 1),
                    f"開催日 {day_str} までの確定データを統合してモデル再学習を実行中 ({trigger_reason})...",
                )
                # 開催日 D 当日までのデータ (race_date <= day_str) のみで再学習（翌日 D+1 以降は厳格除外）
                train_upto_d = all_df[all_df["race_date"] <= day_str].copy()
                next_day_guard = (
                    datetime.strptime(day_str, "%Y-%m-%d").date()
                )
                if (pd.to_datetime(train_upto_d["race_date"]).dt.date > next_day_guard).any():
                    raise ValueError("再学習データに未来日が混入しました。")

                new_ver_id = f"wf_{eff_pipe_key}_{day_str.replace('-', '')}_{uuid.uuid4().hex[:6]}"
                new_ver_path = v_dir / f"{new_ver_id}.pkl"

                new_mdl = TwoStageGradedModel()
                wf_rep = new_mdl.train_and_validate(
                    train_upto_d,
                    pure_weight=pure_weight,
                    odds_mode=odds_mode,
                    model_version=new_ver_id,
                    save_path=new_ver_path,
                )
                latest_r_on_day = race_eval_rows[-1]
                db.register_model_version(
                    version_id=new_ver_id,
                    pipeline_key=eff_pipe_key,
                    model_file_path=new_ver_path,
                    train_start_date=str(train_upto_d["race_date"].min())[:10],
                    train_end_date=day_str,
                    total_races=wf_rep["total_races"],
                    graded_races=wf_rep["graded_races"],
                    eval_logloss=wf_rep["overall_logloss"],
                    eval_brier=wf_rep["overall_brier"],
                    eval_roi_pct=wf_rep["overall_roi_pct"],
                    retrain_trigger=trigger_reason,
                    parent_version_id=active_version_id,
                    make_active=True,
                    latest_learned_race_date=day_str,
                    latest_learned_race_name=f"{latest_r_on_day['venue']}{latest_r_on_day['race_no']}R {latest_r_on_day['race_name']}",
                    added_races_count=int(races_since_retrain),
                )
                db.log_pipeline_step(
                    step_name="MODEL_RETRAIN",
                    status="SUCCESS",
                    processed_count=int(wf_rep["total_races"]),
                    skipped_count=0,
                    leak_guard_status="PASS",
                    pipeline_source=eff_pipe_key,
                    target_ref=new_ver_id,
                    message=f"再学習完了 ({trigger_reason}): 総 {wf_rep['total_races']}R 学習・新モデル {new_ver_id}",
                )
                active_mdl = new_mdl
                active_version_id = new_ver_id
                last_retrain_date = day_str
                races_since_retrain = 0
                retrains_executed += 1

                with db._lock, db._connect() as conn:
                    conn.execute(
                        """
                        UPDATE wf_state
                        SET last_retrain_date = ?, races_since_retrain = 0,
                            active_model_version = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE pipeline_key = ?
                        """,
                        [day_str, new_ver_id, eff_pipe_key],
                    )

                if promote_production_model:
                    new_mdl.save(DEFAULT_MODEL_PATH)

        except Exception as day_exc:
            db.log_pipeline_step(
                step_name="PRE_RACE_PREDICT",
                status="ERROR",
                processed_count=0,
                error_count=1,
                leak_guard_status="FAIL" if "リーク" in str(day_exc) or "ホワイトリスト" in str(day_exc) else "PASS",
                pipeline_source=eff_pipe_key,
                target_ref=day_str,
                message=str(day_exc)[:300],
            )
            db.log_system_error(
                component="walk_forward",
                context_info=f"pipeline={eff_pipe_key}, race_date={day_str}",
                exc=day_exc,
                recovered=False,
            )
            raise

    _report(1.0, "ウォークフォワード自動更新が完了しました。")
    summary_metrics = get_walk_forward_evaluation_summary(db, pipeline_key=eff_pipe_key)
    return {
        "pipeline_key": eff_pipe_key,
        "odds_mode": odds_mode,
        "retrain_frequency": retrain_frequency,
        "processed_days": processed_days_cnt,
        "processed_races": processed_races_cnt,
        "skipped_races": skipped_races_cnt,
        "retrains_executed": retrains_executed,
        "active_model_version": active_version_id,
        "last_processed_date": last_proc_date,
        "evaluation_summary": summary_metrics,
    }


def get_walk_forward_evaluation_summary(
    db: KeibaDB, pipeline_key: str = "wf_integrated"
) -> Dict[str, Any]:
    """全レース集計・重賞(G1〜G3)限定・クラス別の評価サマリおよび状態情報を返す。"""
    with db._lock, db._connect() as conn:
        st_row = conn.execute(
            "SELECT * FROM wf_state WHERE pipeline_key = ?", [pipeline_key]
        ).df()
        proc_df = conn.execute(
            """
            SELECT *
            FROM wf_processed_races
            WHERE pipeline_key = ?
            ORDER BY race_date DESC, race_no DESC
            """,
            [pipeline_key],
        ).df()
        daily_df = conn.execute(
            """
            SELECT *
            FROM wf_daily_metrics
            WHERE pipeline_key = ?
            ORDER BY race_date ASC, segment ASC
            """,
            [pipeline_key],
        ).df()

    if proc_df.empty:
        return {
            "state": st_row.iloc[0].to_dict() if not st_row.empty else {},
            "segment_table": pd.DataFrame(),
            "recent_races": pd.DataFrame(),
            "daily_metrics": daily_df,
        }

    def _agg_segment(label: str, sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {
                "区分": label,
                "レース数": 0,
                "投資レース数": 0,
                "LogLoss": None,
                "Brier": None,
                "AI1位勝率(%)": 0.0,
                "AI1位複勝率(%)": 0.0,
                "投資額(円)": 0,
                "払戻額(円)": 0,
                "純損益(円)": 0,
                "回収率ROI(%)": 100.0,
            }
        st_sum = int(sub["total_stake"].sum())
        pay_sum = int(sub["total_payout"].sum())
        return {
            "区分": label,
            "レース数": int(len(sub)),
            "投資レース数": int((~sub["is_pass"]).sum()),
            "LogLoss": round(float(sub["logloss"].dropna().mean()), 4) if sub["logloss"].notna().any() else None,
            "Brier": round(float(sub["brier_score"].dropna().mean()), 4) if sub["brier_score"].notna().any() else None,
            "AI1位勝率(%)": round(float(sub["top1_hit"].mean() * 100.0), 1),
            "AI1位複勝率(%)": round(float(sub["top3_hit"].mean() * 100.0), 1),
            "投資額(円)": st_sum,
            "払戻額(円)": pay_sum,
            "純損益(円)": pay_sum - st_sum,
            "回収率ROI(%)": round((pay_sum / st_sum * 100.0) if st_sum > 0 else 100.0, 1),
        }

    seg_rows = [
        _agg_segment("全レース (ALL)", proc_df),
        _agg_segment("重賞限定 (G1〜G3)", proc_df[proc_df["grade"].isin(["G1", "G2", "G3"])]),
        _agg_segment("G1 / Jpn1", proc_df[proc_df["grade"] == "G1"]),
        _agg_segment("G2 / Jpn2", proc_df[proc_df["grade"] == "G2"]),
        _agg_segment("G3 / Jpn3・地方重賞", proc_df[proc_df["grade"] == "G3"]),
        _agg_segment("オープン・L (OP)", proc_df[proc_df["race_class"] == "OP"]),
        _agg_segment(
            "条件戦 (新馬〜3勝)",
            proc_df[~proc_df["grade"].isin(["G1", "G2", "G3"]) & (proc_df["race_class"] != "OP")],
        ),
    ]
    seg_table = pd.DataFrame([r for r in seg_rows if r["レース数"] > 0])

    return {
        "state": st_row.iloc[0].to_dict() if not st_row.empty else {},
        "segment_table": seg_table,
        "recent_races": proc_df,
        "daily_metrics": daily_df,
    }


def run_iterative_blind_self_training(
    db: KeibaDB,
    n_rounds: int = 3,
    odds_mode: str = "integrated",
    promote_best_model: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    【結果隠し自己反復トレーニング＆ノウハウ成長検証ループ】
    過去レースの結果（着順・タイム・上がり3F・通過順・払戻）を完全に伏せた状態（extract_pre_race_whitelist_df）で
    「前日以前のデータのみで予測 ➔ 予測完了後に実際の結果を見て答え合わせ ➔ 誤差傾向から学習レシピを調整」を
    n_rounds 回自動で繰り返し、今まで学んだノウハウで本当に精度が上がっているかを定量検証＆自己改善する。

    同時に、同一の直近ブラインド検証レース群に対して
    「過去データの35%のみ学習時 ➔ 70%学習時 ➔ 100%全蓄積データ学習時」の3段階でも結果隠し予測を行い、
    データとノウハウの蓄積によって予測精度が向上しているかも証明する。
    """
    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(min(max(float(p), 0.0), 1.0), msg)

    n_rounds = int(np.clip(n_rounds, 1, 10))
    run_group_id = "ST_" + now_jst().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4].upper()

    all_df = db.load_all_results()
    if all_df.empty or all_df["race_id"].nunique() < 25:
        raise ValueError("自己反復トレーニングを実行するには最低25レース以上の過去データがDBに必要です。")

    all_df = all_df[all_df["finish_pos"].notna() & (all_df["finish_pos"] >= 1)].copy()
    all_df["finish_pos"] = all_df["finish_pos"].astype(int)
    all_df["race_date"] = pd.to_datetime(all_df["race_date"]).dt.strftime("%Y-%m-%d")

    # 複数頭が揃っているレース（>=6頭）を結果隠しブラインド検証対象レースとする（1頭キャリア抜粋行は事前学習履歴としてのみ活用）
    rcnts = all_df.groupby("race_id")["horse_no"].count()
    eval_eligible_rids = set(rcnts[rcnts >= 6].index.astype(str).tolist())
    eval_pool_df = all_df[all_df["race_id"].astype(str).isin(eval_eligible_rids)].copy()
    if eval_pool_df["race_id"].nunique() < 15:
        eval_pool_df = all_df.copy()

    eval_dates = sorted(eval_pool_df["race_date"].unique().tolist())
    if len(eval_dates) < 6:
        raise ValueError("開催日数が少なすぎるため時系列ブラインド検証を実行できません。")

    # 後半25%（最大14開催日・最低4開催日）を時系列3ウィンドウに分けて高速かつ厳格にブラインド検証
    holdout_n_days = int(np.clip(int(round(len(eval_dates) * 0.25)), 4, 14))
    holdout_dates = eval_dates[-holdout_n_days:]
    holdout_start_date = holdout_dates[0]

    # 3つの時系列ウォークフォワード検証ウィンドウ（各ウィンドウ w の予測時は race_date < w_start のみで学習！）
    w_splits: List[List[str]] = [
        list(arr) for arr in np.array_split(holdout_dates, min(3, len(holdout_dates))) if len(arr) > 0
    ]

    def _evaluate_blind_on_dates(
        trained_mdl: TwoStageGradedModel,
        full_hist_source: pd.DataFrame,
        test_dates_list: List[str],
        pw: float,
    ) -> Tuple[List[Dict[str, Any]], List[float], List[float], List[float]]:
        """指定された開催日リストを1日ずつ、結果を完全に隠したホワイトリスト入力のみで予測し、後から答え合わせする。"""
        race_eval_rows: List[Dict[str, Any]] = []
        pure_lls: List[float] = []
        final_lls: List[float] = []
        briers: List[float] = []

        for d_str in test_dates_list:
            prior_h = full_hist_source[full_hist_source["race_date"] < d_str].copy()
            validate_strict_prior_history(prior_h, d_str)
            day_actual = eval_pool_df[eval_pool_df["race_date"] == d_str].copy()
            if day_actual.empty or prior_h.empty:
                continue

            # 結果系カラムを完全に切り離してホワイトリスト検査を通過した発走前データのみを入力
            pre_day = extract_pre_race_whitelist_df(day_actual, default_odds_source="final_historical")
            day_bundles = predict_pre_race_day_strict(
                mdl=trained_mdl,
                prior_history_df=prior_h,
                pre_race_day_df=pre_day,
                odds_mode=odds_mode,
                pure_weight=pw,
                total_budget=10000,
                min_ev_pct=105.0,
                max_horse_share=0.55,
            )

            # 予測が完了した後に初めて実際の着順と照合（答え合わせ）
            for rid, bnd in day_bundles.items():
                act_r = day_actual[day_actual["race_id"].astype(str) == str(rid)]
                if len(act_r) < 5:
                    continue
                ht = bnd["horse_table"].sort_values("horse_no").copy()
                fin_map = dict(zip(act_r["horse_no"].astype(int), act_r["finish_pos"].astype(int)))
                name_map = dict(zip(act_r["horse_no"].astype(int), act_r["horse_name"].astype(str)))
                odds_map = dict(zip(act_r["horse_no"].astype(int), act_r["win_odds"].astype(float)))

                ht["actual_finish"] = ht["horse_no"].astype(int).map(fin_map)
                ht = ht[ht["actual_finish"].notna()].copy()
                if len(ht) < 5 or int((ht["actual_finish"] == 1).sum()) == 0:
                    continue

                y_w = (ht["actual_finish"].astype(int) == 1).astype(int).to_numpy()
                p_pure = np.clip(ht["pure_win_prob"].astype(float).to_numpy(), 1e-5, 1.0 - 1e-5)
                p_pure /= np.sum(p_pure)
                p_fin = np.clip(ht["final_win_prob"].astype(float).to_numpy(), 1e-5, 1.0 - 1e-5)
                p_fin /= np.sum(p_fin)

                if y_w.sum() == 1 and len(y_w) >= 2:
                    pure_lls.append(float(log_loss(y_w, p_pure, labels=[0, 1])))
                    final_lls.append(float(log_loss(y_w, p_fin, labels=[0, 1])))
                    briers.append(float(brier_score_loss(y_w, p_fin)))

                ht_ranked = ht.sort_values("final_win_prob", ascending=False).reset_index(drop=True)
                top1_row = ht_ranked.iloc[0]
                top1_no = int(top1_row["horse_no"])
                top1_fin = int(top1_row["actual_finish"])

                win_rows = ht_ranked[ht_ranked["actual_finish"].astype(int) == 1]
                win_no = int(win_rows.iloc[0]["horse_no"])
                win_ai_rk = int(win_rows.index[0]) + 1

                # 仮想買い目の精算
                st_sum = 0
                pay_sum = 0
                if not bnd["is_pass"] and not bnd["bets_df"].empty:
                    pl_est_map = dict(zip(ht["horse_no"].astype(int), ht["place_odds_est"].astype(float)))
                    for _, bet in bnd["bets_df"].iterrows():
                        stk = int(bet["stake"])
                        st_sum += stk
                        ttype = str(bet["ticket_type"])
                        nums = [int(x) for x in re.findall(r"\d+", str(bet["selection_nos"]))]
                        if ttype == "単勝" and nums and fin_map.get(nums[0], 99) == 1:
                            pay_sum += int(round(stk * odds_map.get(nums[0], 1.0)))
                        elif ttype == "複勝" and nums and fin_map.get(nums[0], 99) <= 3:
                            pay_sum += int(round(stk * pl_est_map.get(nums[0], 1.1)))
                        elif ttype == "ワイド" and len(nums) == 2:
                            if fin_map.get(nums[0], 99) <= 3 and fin_map.get(nums[1], 99) <= 3:
                                pay_sum += int(round(stk * float(bet["est_odds"])))
                        elif ttype == "馬連" and len(nums) == 2:
                            if {fin_map.get(nums[0], 99), fin_map.get(nums[1], 99)} == {1, 2}:
                                pay_sum += int(round(stk * float(bet["est_odds"])))
                        elif ttype == "三連複" and len(nums) == 3:
                            if {fin_map.get(nums[0], 99), fin_map.get(nums[1], 99), fin_map.get(nums[2], 99)} == {1, 2, 3}:
                                pay_sum += int(round(stk * float(bet["est_odds"])))

                r_meta0 = act_r.iloc[0]
                race_eval_rows.append(
                    {
                        "race_id": str(rid),
                        "race_date": d_str,
                        "venue": str(r_meta0["venue"]),
                        "race_no": int(r_meta0["race_no"]),
                        "race_name": str(r_meta0["race_name"]),
                        "grade": str(r_meta0["grade"]),
                        "ai_top1": f"{top1_no}番 {top1_row['horse_name']} ({float(top1_row['final_win_prob'])*100:.1f}%)",
                        "ai_top1_finish": top1_fin,
                        "actual_winner": f"{win_no}番 {name_map.get(win_no, '')} (AI {win_ai_rk}位)",
                        "top1_hit": int(top1_fin == 1),
                        "top3_hit": int(top1_fin <= 3),
                        "winner_in_ai_top3": int(win_ai_rk <= 3),
                        "stake": st_sum,
                        "payout": pay_sum,
                    }
                )
        return race_eval_rows, pure_lls, final_lls, briers

    # ------------------------------------------------------------------
    # Part 1: 知識蓄積量（35% ➔ 70% ➔ 100%データ）によるブラインド精度成長の検証
    # ------------------------------------------------------------------
    _report(0.06, "【知識成長チェック】過去データ蓄積量（35% ➔ 70% ➔ 100%）ごとの結果隠し精度を比較中...")
    pre_holdout_df = all_df[all_df["race_date"] < holdout_start_date].copy()
    pre_dates = sorted(pre_holdout_df["race_date"].unique().tolist())
    growth_stages: List[Dict[str, Any]] = []
    if len(pre_dates) >= 9:
        for frac, stage_lbl in (
            (0.35, "① 初期ノウハウ段階（過去データ35%学習）"),
            (0.70, "② 中盤ノウハウ段階（過去データ70%学習）"),
            (1.00, "③ 最新ノウハウ段階（全蓄積データ100%学習）"),
        ):
            n_keep_d = max(3, int(round(len(pre_dates) * frac)))
            # 直近までの蓄積が増える過程を再現するため古い側から n_keep_d 日分のみ使用
            allowed_dates = set(pre_dates[:n_keep_d])
            sub_train = pre_holdout_df[pre_holdout_df["race_date"].isin(allowed_dates)].copy()
            if sub_train["race_id"].nunique() < 15:
                continue
            g_mdl = TwoStageGradedModel()
            g_feat = build_features(sub_train)
            g_mdl._fit_core(g_feat)
            # 同じブラインド検証期間で公平比較（特徴量履歴も学習済期間 + 直前期間のみ）
            avail_hist = pd.concat(
                [sub_train, all_df[(all_df["race_date"] >= holdout_start_date)]],
                ignore_index=True,
            )
            g_rows, g_plls, g_flls, g_brs = _evaluate_blind_on_dates(
                g_mdl, avail_hist, holdout_dates[: min(12, len(holdout_dates))], pw=0.45
            )
            if g_rows:
                growth_stages.append(
                    {
                        "段階": stage_lbl,
                        "学習レース数": int(sub_train["race_id"].nunique()),
                        "検証レース数": len(g_rows),
                        "純モデルLogLoss(小=優秀)": round(float(np.mean(g_plls)), 4) if g_plls else 0.0,
                        "統合LogLoss(小=優秀)": round(float(np.mean(g_flls)), 4) if g_flls else 0.0,
                        "AI1位勝率(%)": round(float(np.mean([r["top1_hit"] for r in g_rows]) * 100.0), 1),
                        "AI1位複勝率(%)": round(float(np.mean([r["top3_hit"] for r in g_rows]) * 100.0), 1),
                        "勝ち馬AI上位3頭内率(%)": round(float(np.mean([r["winner_in_ai_top3"] for r in g_rows]) * 100.0), 1),
                    }
                )

    # ------------------------------------------------------------------
    # Part 2: 結果を見ずに予測 ➔ 結果確認 ➔ レシピ改善を n_rounds 回反復
    # ------------------------------------------------------------------
    candidate_recipes: List[Dict[str, Any]] = [
        {
            "label": "標準ベースライン（現行バランス学習）",
            "pure_weight": 0.45,
            "config": {},
        },
        {
            "label": "重賞・人馬相性強化＆過学習抑制レシピ",
            "pure_weight": 0.43,
            "config": {
                "learning_rate": 0.036,
                "num_leaves_override": 18,
                "min_child_samples": 32,
                "reg_lambda": 3.0,
                "graded_weight_boost": 1.25,
            },
        },
        {
            "label": "深層特徴交互作用・確率シャープ化レシピ",
            "pure_weight": 0.48,
            "config": {
                "learning_rate": 0.042,
                "num_leaves_override": 26,
                "min_child_samples": 22,
                "colsample_bytree": 0.78,
                "temp_multiplier": 0.94,
                "graded_weight_boost": 1.15,
            },
        },
        {
            "label": "高正則化・堅実確率校正レシピ",
            "pure_weight": 0.40,
            "config": {
                "learning_rate": 0.033,
                "num_leaves_override": 15,
                "min_child_samples": 38,
                "reg_alpha": 1.5,
                "reg_lambda": 4.0,
                "graded_weight_boost": 1.35,
            },
        },
        {
            "label": "重賞特化・中庸木深さ最適化レシピ",
            "pure_weight": 0.46,
            "config": {
                "learning_rate": 0.038,
                "num_leaves_override": 21,
                "min_child_samples": 28,
                "colsample_bytree": 0.80,
                "reg_lambda": 2.6,
                "graded_weight_boost": 1.40,
                "temp_multiplier": 0.97,
            },
        },
    ]

    best_composite_loss = float("inf")
    best_round_no = 1
    best_recipe: Dict[str, Any] = candidate_recipes[0]
    best_sample_results: List[Dict[str, Any]] = []
    round_summaries: List[Dict[str, Any]] = []

    # 全データの事前特徴量は「各ウィンドウ開始日未満」にスライスして使うためリークゼロで高速化可能だが、
    # 完全リーク遮断を100%保証するため各ウィンドウごとに all_df[race_date < w_start] だけで build_features & fit する
    for r_idx in range(n_rounds):
        round_no = r_idx + 1
        if r_idx < len(candidate_recipes):
            cur_rec = candidate_recipes[r_idx]
        else:
            # 6周目以降は現時点の最良レシピ周辺を自動微調整して更なる改善を探索
            delta_pw = 0.03 if (r_idx % 2 == 1) else -0.03
            delta_tm = 0.96 if (r_idx % 2 == 1) else 1.04
            tuned_cfg = dict(best_recipe.get("config", {}))
            tuned_cfg["temp_multiplier"] = round(float(tuned_cfg.get("temp_multiplier", 1.0)) * delta_tm, 3)
            tuned_cfg["min_child_samples"] = max(18, int(tuned_cfg.get("min_child_samples", 25)) + (3 if r_idx % 2 == 0 else -3))
            cur_rec = {
                "label": f"最良レシピ適応微調整 #{r_idx - len(candidate_recipes) + 2}",
                "pure_weight": round(float(np.clip(float(best_recipe["pure_weight"]) + delta_pw, 0.30, 0.65)), 2),
                "config": tuned_cfg,
            }

        base_prog = 0.18 + 0.70 * (r_idx / max(n_rounds, 1))
        _report(
            base_prog,
            f"【第 {round_no}/{n_rounds} 回】結果を見せずに過去レースを予測 ➔ 結果照合中（{cur_rec['label']}）...",
        )

        round_rows: List[Dict[str, Any]] = []
        round_plls: List[float] = []
        round_flls: List[float] = []
        round_brs: List[float] = []

        for w_dates in w_splits:
            w_start = w_dates[0]
            tr_hist = all_df[all_df["race_date"] < w_start].copy()
            validate_strict_prior_history(tr_hist, w_start)
            if tr_hist["race_id"].nunique() < 15:
                continue
            cand_mdl = TwoStageGradedModel(recipe_config=cur_rec["config"])
            tr_feat = build_features(tr_hist)
            cand_mdl._fit_core(tr_feat)

            w_rows, w_plls, w_flls, w_brs = _evaluate_blind_on_dates(
                cand_mdl, all_df, w_dates, pw=float(cur_rec["pure_weight"])
            )
            round_rows.extend(w_rows)
            round_plls.extend(w_plls)
            round_flls.extend(w_flls)
            round_brs.extend(w_brs)

        if not round_rows:
            continue

        mean_pll = float(np.mean(round_plls)) if round_plls else 0.30
        mean_fll = float(np.mean(round_flls)) if round_flls else mean_pll
        mean_br = float(np.mean(round_brs)) if round_brs else 0.06
        top1_pct = float(np.mean([x["top1_hit"] for x in round_rows]) * 100.0)
        top3_pct = float(np.mean([x["top3_hit"] for x in round_rows]) * 100.0)
        win_in_t3_pct = float(np.mean([x["winner_in_ai_top3"] for x in round_rows]) * 100.0)
        tot_st = sum(int(x["stake"]) for x in round_rows)
        tot_pay = sum(int(x["payout"]) for x in round_rows)
        roi_pct = (tot_pay / tot_st * 100.0) if tot_st > 0 else 100.0
        n_graded = sum(1 for x in round_rows if x["grade"] in ("G1", "G2", "G3"))

        # オッズモードに応じて純モデル精度と統合精度の複合誤差で最良ノウハウを厳正判定
        comp_loss = mean_pll if odds_mode == "pure" else (0.55 * mean_fll + 0.45 * mean_pll)
        is_best = comp_loss < best_composite_loss - 1e-6
        if is_best:
            diff_note = (
                "初回ベースライン基準として登録"
                if round_no == 1
                else f"✅ 精度更新！最良ノウハウとして採用 (誤差 {best_composite_loss:.4f} ➔ {comp_loss:.4f})"
            )
            best_composite_loss = comp_loss
            best_round_no = round_no
            best_recipe = cur_rec
            best_sample_results = sorted(round_rows, key=lambda x: x["race_date"], reverse=True)[:40]
        else:
            diff_note = f"現行最良(第{best_round_no}回: {best_composite_loss:.4f})に届かず棄却・最良設定を維持"

        db.save_self_training_round(
            run_group_id=run_group_id,
            round_no=round_no,
            recipe_label=cur_rec["label"],
            evaluated_races=len(round_rows),
            graded_races=n_graded,
            pure_weight=float(cur_rec["pure_weight"]),
            pure_logloss=round(mean_pll, 4),
            final_logloss=round(mean_fll, 4),
            brier_score=round(mean_br, 4),
            top1_hit_pct=round(top1_pct, 1),
            top3_hit_pct=round(top3_pct, 1),
            roi_pct=round(roi_pct, 1),
            adopted_as_best=is_best,
            notes=diff_note,
            growth_list=growth_stages if round_no == 1 else [],
            sample_results=best_sample_results if is_best else [],
        )

        round_summaries.append(
            {
                "回数": f"第{round_no}回",
                "検証ノウハウレシピ": cur_rec["label"],
                "検証R数": len(round_rows),
                "純モデルLogLoss": round(mean_pll, 4),
                "統合LogLoss": round(mean_fll, 4),
                "Brier誤差": round(mean_br, 4),
                "AI1位1着率(%)": round(top1_pct, 1),
                "AI1位3着内率(%)": round(top3_pct, 1),
                "勝馬AI上位3内(%)": round(win_in_t3_pct, 1),
                "回収率ROI(%)": round(roi_pct, 1),
                "採用判定": "🏆 最良採用" if is_best else "維持(棄却)",
                "詳細メモ": diff_note,
            }
        )

    promoted_version: Optional[str] = None
    if promote_best_model and round_summaries:
        _report(0.92, f"最も精度が高かった第{best_round_no}回ノウハウ（{best_recipe['label']}）で本番モデルを更新保存中...")
        final_mdl = TwoStageGradedModel(recipe_config=best_recipe["config"])
        full_feat = build_features(all_df)
        final_mdl._fit_core(full_feat)
        final_mdl.train_start_date_ = str(all_df["race_date"].min())[:10]
        final_mdl.train_end_date_ = str(all_df["race_date"].max())[:10]
        promoted_version = f"v_selftune_{now_jst().strftime('%Y%m%d_%H%M%S')}"
        final_mdl.model_version_ = promoted_version
        final_mdl.save(DEFAULT_MODEL_PATH)

        DEFAULT_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
        ver_p = DEFAULT_VERSIONS_DIR / f"{promoted_version}.pkl"
        final_mdl.save(ver_p)

        best_row = round_summaries[best_round_no - 1]
        db.register_model_version(
            version_id=promoted_version,
            pipeline_key=f"self_train_{odds_mode}",
            model_file_path=str(ver_p),
            train_start_date=final_mdl.train_start_date_,
            train_end_date=final_mdl.train_end_date_,
            total_races=int(all_df["race_id"].nunique()),
            graded_races=int(all_df[all_df["grade"].isin(["G1", "G2", "G3"])]["race_id"].nunique()),
            eval_logloss=float(best_row["統合LogLoss"]),
            eval_brier=float(best_row["Brier誤差"]),
            eval_roi_pct=float(best_row["回収率ROI(%)"]),
            retrain_trigger=f"blind_self_training_{n_rounds}rounds_best_r{best_round_no}",
            make_active=True,
        )

    _report(1.0, f"全 {n_rounds} 回の結果隠し予測＆答え合わせ反復トレーニングが完了しました！")
    return {
        "run_group_id": run_group_id,
        "rounds_executed": len(round_summaries),
        "best_round_no": best_round_no,
        "best_recipe_label": best_recipe["label"],
        "best_pure_weight": float(best_recipe["pure_weight"]),
        "promoted_model_version": promoted_version,
        "rounds_df": pd.DataFrame(round_summaries),
        "growth_df": pd.DataFrame(growth_stages),
        "sample_blind_results_df": pd.DataFrame(best_sample_results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="擬似リアルタイム（ウォークフォワード）自動更新・バックテスト・DBバックアップ管理CLI"
    )
    parser.add_argument("--start-date", type=str, default=None, help="開始日 YYYY-MM-DD（省略時は前回処理日の翌日）")
    parser.add_argument("--end-date", type=str, default=None, help="終了日 YYYY-MM-DD（省略時はDB内の最新日）")
    parser.add_argument(
        "--odds-mode",
        type=str,
        choices=list(VALID_ODDS_MODES),
        default="integrated",
        help="integrated: 市場オッズ統合モード(実戦用) / pure: オッズ不使用モード(純粋実力評価用)",
    )
    parser.add_argument("--model-weight", type=float, default=0.45, help="オッズ統合時の純モデル重み (デフォルト 0.45 = 市場0.55+モデル0.45)")
    parser.add_argument(
        "--retrain-freq",
        type=str,
        choices=list(VALID_RETRAIN_FREQUENCIES),
        default="weekly",
        help="自動再学習の頻度 (weekly / daily / monthly / every_N_races)",
    )
    parser.add_argument("--every-n", type=int, default=50, help="every_N_races 選択時の再学習レース間隔")
    parser.add_argument("--real-only", action="store_true", help="12桁IDの実在フル結果レースのみを評価対象にする")
    parser.add_argument("--promote-model", action="store_true", help="再学習した最新モデルを本番推論モデルへ昇格する")
    parser.add_argument("--pipeline-key", type=str, default=None, help="状態管理パイプライン識別キー")
    parser.add_argument("--list-versions", action="store_true", help="保存済みモデルバージョン一覧を表示")
    parser.add_argument("--rollback", type=str, default=None, help="指定した version_id のモデルへロールバック")
    parser.add_argument("--backup", action="store_true", help="現在の本番DB・Parquet・モデルのバックアップを作成")
    parser.add_argument("--restore", type=str, default=None, help="指定したバックアップディレクトリからDB・モデルを復元")

    args = parser.parse_args()
    db = KeibaDB()

    if args.backup:
        mf = db.create_backup(tag="cli")
        print("Backup created successfully:", json.dumps(mf, ensure_ascii=False, indent=2))
        return

    if args.restore:
        res = db.restore_backup(args.restore)
        print("Backup restored successfully:", json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.list_versions:
        v_df = db.get_model_versions(pipeline_key=args.pipeline_key)
        print(v_df.to_string(index=False) if not v_df.empty else "No model versions registered yet.")
        return

    if args.rollback:
        rb = rollback_to_model_version(
            db,
            version_id=args.rollback,
            pipeline_key=args.pipeline_key,
            promote_to_production=bool(args.promote_model),
        )
        print("Model rollback completed:", json.dumps(rb, ensure_ascii=False, indent=2))
        return

    res = run_walk_forward_update(
        db=db,
        start_date=args.start_date,
        end_date=args.end_date,
        odds_mode=args.odds_mode,
        pure_weight=args.model_weight,
        retrain_frequency=args.retrain_freq,
        retrain_every_n_races=args.every_n,
        real_full_races_only=bool(args.real_only),
        pipeline_key=args.pipeline_key,
        promote_production_model=bool(args.promote_model),
        progress_callback=lambda p, m: print(f"[{p*100:5.1f}%] {m}"),
    )
    seg_tb = res.pop("evaluation_summary", {}).get("segment_table", pd.DataFrame())
    print("Walk-forward update completed:", json.dumps(res, ensure_ascii=False, indent=2))
    if isinstance(seg_tb, pd.DataFrame) and not seg_tb.empty:
        print("\n=== Segment Evaluation Summary ===")
        print(seg_tb.to_string(index=False))


if __name__ == "__main__":
    main()
