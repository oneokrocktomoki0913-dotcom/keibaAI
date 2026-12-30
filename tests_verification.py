"""
tests_verification.py - Phase 3 非破壊・完全分離ウォークフォワード＆確率/EV改善検証テストスイート

本番データ (data/keiba.duckdb, models/keiba_two_stage_model.pkl) には一切書き込みを行わず、
すべて tempfile.TemporaryDirectory() 内のテスト専用DB・テスト専用モデルディレクトリで検証を実行し、
テスト前後で本番ファイルの SHA-256 ハッシュが1バイトも変化していないことを保証する。
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from db import DEFAULT_DB_PATH, DEFAULT_PARQUET_PATH, RACE_RESULTS_COLUMNS, KeibaDB
from ev_optimizer import (
    build_ev_and_portfolio,
    compute_consistent_probabilities_and_exotics,
    compute_shin_probabilities,
    estimate_lead_runner_intensities,
)
from features import build_features
from model import DEFAULT_MODEL_PATH, TwoStageGradedModel
from walk_forward import (
    FORBIDDEN_RESULT_COLUMNS,
    extract_pre_race_whitelist_df,
    get_walk_forward_evaluation_summary,
    predict_pre_race_day_strict,
    rollback_to_model_version,
    run_walk_forward_update,
    validate_pre_race_input,
)


def _sha256_if_exists(p: Path) -> str:
    if not p.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_isolated_synthetic_history(seed: int = 2026) -> pd.DataFrame:
    """テスト専用の一時履歴データセット（48レース・12開催日・重賞含む）をメモリ上で生成する。"""
    rng = np.random.default_rng(seed)
    venues = ["東京", "中山", "京都", "大井"]
    jockeys = [f"テスト騎手{i}" for i in range(1, 15)]
    trainers = [f"テスト厩舎{i}" for i in range(1, 15)]
    sires = [f"テスト種牡馬{i}" for i in range(1, 10)]
    horses = [
        {
            "horse_id": f"TEST_H_{i:03d}",
            "horse_name": f"テストホース{i:03d}",
            "sex": "牡" if i % 3 != 0 else "牝",
            "age": 3 + (i % 4),
            "sire": sires[i % len(sires)],
            "trainer": trainers[i % len(trainers)],
            "ability": float(rng.normal(0.0, 1.0)),
            "front_pref": 1.0 if i % 6 == 0 else (0.6 if i % 3 == 0 else 0.15),
        }
        for i in range(1, 75)
    ]

    base_day = date(2026, 9, 5)
    rows: List[Dict[str, object]] = []
    race_counter = 0

    for d_idx in range(12):
        r_day = base_day + timedelta(days=d_idx * 3 + (d_idx // 2))
        r_day_str = r_day.strftime("%Y-%m-%d")
        venue = venues[d_idx % len(venues)]

        for r_no in (9, 10, 11, 12):
            race_counter += 1
            is_graded = r_no == 11
            grade = "G1" if (is_graded and d_idx % 3 == 0) else ("G3" if is_graded else "NONE")
            r_class = grade if is_graded else ("3勝" if r_no == 10 else "2勝")
            surface = "ダート" if venue == "大井" or r_no == 9 else "芝"
            dist = 2000 if r_no == 11 else 1600
            rid = f"TEST_{r_day_str.replace('-', '')}_{r_no:02d}"

            entrants = rng.choice(horses, size=12, replace=False)
            perf = np.array([float(h["ability"]) + float(rng.normal(0, 0.7)) for h in entrants])
            order = np.argsort(-perf)
            ranks = np.empty(len(entrants), dtype=int)
            ranks[order] = np.arange(1, len(entrants) + 1)

            raw_mkt = np.exp(np.array([float(h["ability"]) for h in entrants]))
            mkt_p = raw_mkt / np.sum(raw_mkt)
            win_odds = np.clip(np.round(0.80 / mkt_p, 1), 1.4, 240.0)
            pops = pd.Series(win_odds).rank(method="min").astype(int).to_numpy()

            for idx_h, h in enumerate(entrants):
                h_no = idx_h + 1
                b_no = int(np.clip(np.ceil(h_no * 8.0 / 12.0), 1, 8))
                f_pos = int(ranks[idx_h])
                c4 = float(np.clip(round((1.0 - float(h["front_pref"])) * 10.0 + rng.normal(0, 1.0)), 1, 12))
                style = "逃げ" if c4 <= 1.5 else ("先行" if c4 <= 4.5 else ("差し" if c4 <= 8.5 else "追込"))
                f_time = round(dist / 16.5 + (f_pos - 1) * 0.16, 2)
                rows.append(
                    {
                        "race_id": rid,
                        "race_date": r_day_str,
                        "post_time": f"{14 + (r_no - 9) // 2}:{(r_no * 15) % 60:02d}",
                        "venue": venue,
                        "race_no": r_no,
                        "race_name": f"テスト重賞{race_counter}" if is_graded else f"テスト特別{race_counter}",
                        "race_class": r_class,
                        "grade": grade,
                        "surface": surface,
                        "distance": dist,
                        "track_condition": "良",
                        "bracket_no": b_no,
                        "horse_no": h_no,
                        "horse_id": str(h["horse_id"]),
                        "horse_name": str(h["horse_name"]),
                        "sex": str(h["sex"]),
                        "age": int(h["age"]),
                        "impost": 57.0 if h["sex"] == "牡" else 55.0,
                        "jockey": jockeys[(idx_h + d_idx) % len(jockeys)],
                        "trainer": str(h["trainer"]),
                        "sire": str(h["sire"]),
                        "horse_weight": 486.0 + (idx_h % 5) * 4.0,
                        "weight_diff": float((idx_h % 3) * 2 - 2),
                        "win_odds": float(win_odds[idx_h]),
                        "popularity": int(pops[idx_h]),
                        "place_odds_low": round(max(1.1, float(win_odds[idx_h]) * 0.28), 1),
                        "finish_pos": f_pos,
                        "finish_time": f_time,
                        "margin_sec": round((f_pos - 1) * 0.16, 2),
                        "corner4_pos": c4,
                        "running_style": style,
                        "last_3f": round(34.2 + (f_pos - 1) * 0.14, 1),
                        "prize_money": 5000.0 if f_pos == 1 else 0.0,
                    }
                )

    return pd.DataFrame(rows)[RACE_RESULTS_COLUMNS]


def run_all_phase3_tests() -> Dict[str, object]:
    prod_hashes_before = {
        "duckdb": _sha256_if_exists(DEFAULT_DB_PATH),
        "parquet": _sha256_if_exists(DEFAULT_PARQUET_PATH),
        "model": _sha256_if_exists(DEFAULT_MODEL_PATH),
    }

    report: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Test 5-A: 全モジュールの構文・コンパイル確認
    # ------------------------------------------------------------------
    py_files = [
        "db.py",
        "features.py",
        "ev_optimizer.py",
        "model.py",
        "jra_fetcher.py",
        "auto_pilot.py",
        "walk_forward.py",
        "app.py",
    ]
    for fn in py_files:
        py_compile.compile(str(BASE_DIR / fn), doraise=True)
    report["syntax_check"] = f"PASS ({len(py_files)} files compiled with 0 errors)"

    with tempfile.TemporaryDirectory(prefix="keiba_phase3_isolated_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        synth_df = _make_isolated_synthetic_history(seed=2026)
        all_dates = sorted(synth_df["race_date"].unique())
        target_day_D = all_dates[8]  # 前に32レース、当日4レース、未来に12レース存在

        # テスト専用DB1（オリジナル）と DB2（当日結果＆未来データを極端に改ざん）を構築
        db1 = KeibaDB(
            db_path=tmp_root / "db1" / "test1.duckdb",
            parquet_path=tmp_root / "db1" / "test1.parquet",
        )
        db1.upsert_race_results(synth_df)

        tampered_df = synth_df.copy()
        on_or_after_D = tampered_df["race_date"] >= target_day_D
        strictly_after_D = tampered_df["race_date"] > target_day_D

        # 当日 D（同日先行9R・10Rを含む全レース）および未来日の結果系カラムを極端なダミー値へ破壊的改変
        tampered_df.loc[on_or_after_D, "finish_pos"] = 12 - (tampered_df.loc[on_or_after_D, "finish_pos"] % 12)
        tampered_df.loc[on_or_after_D, "finish_time"] = 999.9
        tampered_df.loc[on_or_after_D, "margin_sec"] = 88.8
        tampered_df.loc[on_or_after_D, "corner4_pos"] = 12.0
        tampered_df.loc[on_or_after_D, "running_style"] = "追込"
        tampered_df.loc[on_or_after_D, "last_3f"] = 59.9
        tampered_df.loc[on_or_after_D, "prize_money"] = 999999.0
        tampered_df.loc[on_or_after_D, "popularity"] = 12
        # さらに未来日 (> D) は馬体重・オッズ・騎手も極端に改変
        tampered_df.loc[strictly_after_D, "win_odds"] = 999.9
        tampered_df.loc[strictly_after_D, "horse_weight"] = 666.0

        db2 = KeibaDB(
            db_path=tmp_root / "db2" / "test2.duckdb",
            parquet_path=tmp_root / "db2" / "test2.parquet",
        )
        db2.upsert_race_results(tampered_df)

        # ------------------------------------------------------------------
        # Test 1: 未来データ＆当日結果改変テスト（リーク検出・差分 0.0 証明）
        # ------------------------------------------------------------------
        hist1 = db1.load_all_results()
        hist2 = db2.load_all_results()

        prior1 = hist1[hist1["race_date"] < target_day_D].copy()
        prior2 = hist2[hist2["race_date"] < target_day_D].copy()

        mdl_pre_D = TwoStageGradedModel()
        mdl_pre_D.train_and_validate(
            prior1,
            pure_weight=0.45,
            save_path=tmp_root / "models" / "pre_D.pkl",
        )

        pre_D_1 = extract_pre_race_whitelist_df(hist1[hist1["race_date"] == target_day_D])
        pre_D_2 = extract_pre_race_whitelist_df(hist2[hist2["race_date"] == target_day_D])

        feat1 = build_features(history_df=prior1, target_df=pre_D_1, sameday_preceding_df=None)
        feat2 = build_features(history_df=prior2, target_df=pre_D_2, sameday_preceding_df=None)
        num_feat_cols = mdl_pre_D.stage1_features
        max_feat_diff = float(
            np.max(np.abs(feat1[num_feat_cols].fillna(0.0).to_numpy() - feat2[num_feat_cols].fillna(0.0).to_numpy()))
        )

        bundles1 = predict_pre_race_day_strict(mdl_pre_D, prior1, pre_D_1, odds_mode="integrated")
        bundles2 = predict_pre_race_day_strict(mdl_pre_D, prior2, pre_D_2, odds_mode="integrated")

        max_prob_diff = 0.0
        max_ev_diff = 0.0
        for rid in sorted(bundles1.keys()):
            t1 = bundles1[rid]["horse_table"].sort_values("horse_no")
            t2 = bundles2[rid]["horse_table"].sort_values("horse_no")
            p_diff = float(np.max(np.abs(t1["final_win_prob"].to_numpy() - t2["final_win_prob"].to_numpy())))
            t3_diff = float(np.max(np.abs(t1["final_top3_prob"].to_numpy() - t2["final_top3_prob"].to_numpy())))
            e_diff = float(np.max(np.abs(t1["win_ev"].to_numpy() - t2["win_ev"].to_numpy())))
            max_prob_diff = max(max_prob_diff, p_diff, t3_diff)
            max_ev_diff = max(max_ev_diff, e_diff)

        assert max_feat_diff == 0.0, f"Feature leak detected: {max_feat_diff}"
        assert max_prob_diff == 0.0, f"Probability leak detected: {max_prob_diff}"
        assert max_ev_diff == 0.0, f"EV leak detected: {max_ev_diff}"
        report["test1_leak_detection"] = {
            "status": "PASS",
            "target_date_D": target_day_D,
            "max_feature_diff": max_feat_diff,
            "max_prob_diff": max_prob_diff,
            "max_ev_diff": max_ev_diff,
        }

        # ------------------------------------------------------------------
        # Test 2: 結果カラム混入ガードテスト（ValueError 強制停止確認）
        # ------------------------------------------------------------------
        tested_forbidden = ["finish_pos", "finish_time", "last_3f", "corner4_pos", "margin_sec", "payout_amount", "unknown_illegal_col"]
        caught_all = True
        for bad_col in tested_forbidden:
            polluted = pre_D_1.copy()
            polluted[bad_col] = 1
            raised = False
            try:
                validate_pre_race_input(polluted)
            except ValueError:
                raised = True
            if not raised:
                caught_all = False
                raise AssertionError(f"Guard failed to block forbidden column: {bad_col}")

            raised_in_pred = False
            try:
                predict_pre_race_day_strict(mdl_pre_D, prior1, polluted)
            except ValueError:
                raised_in_pred = True
            if not raised_in_pred:
                caught_all = False
                raise AssertionError(f"predict_pre_race_day_strict failed to block: {bad_col}")

        assert caught_all
        report["test2_forbidden_column_guard"] = {
            "status": "PASS",
            "blocked_columns_tested": tested_forbidden,
        }

        # ------------------------------------------------------------------
        # Test 3: 確率整合性・1強団子化解消・EV上限・逃げ馬共倒れ割引・買い目分散テスト
        # ------------------------------------------------------------------
        # 単勝1.6倍の圧倒的1強馬（海外実績等で純モデル勝率が 6.6% と低く出た過酷ケース）＋
        # 逃げ馬2頭（馬番2, 馬番3）＋ 大穴248倍馬（純モデルが5.5%と過大評価したケース）を含む15頭テストレース
        n_h = 15
        test_odds = np.array([177.5, 14.2, 15.8, 225.1, 1.6, 21.8, 27.7, 4.5, 217.9, 226.0, 5.9, 26.6, 229.3, 16.9, 248.9])
        pure_raw = np.array([0.052, 0.088, 0.084, 0.028, 0.066, 0.166, 0.060, 0.077, 0.049, 0.058, 0.092, 0.092, 0.032, 0.092, 0.055])
        pure_raw /= np.sum(pure_raw)
        shin_p, _ = compute_shin_probabilities(test_odds)

        # 馬番2, 3 を純粋な逃げ馬 (prev1_c4_ratio = 0.07)、他を差し・先行に設定
        c4_prev1 = np.array([0.55, 0.07, 0.07, 0.65, 0.25, 0.42, 0.70, 0.30, 0.60, 0.75, 0.68, 0.48, 0.80, 0.45, 0.72])
        race_sim_df = pd.DataFrame(
            {
                "race_id": ["TEST_G1_DOMINANT"] * n_h,
                "race_date": ["2026-12-29"] * n_h,
                "venue": ["大井"] * n_h,
                "race_no": [9] * n_h,
                "race_name": ["テスト大賞典"] * n_h,
                "grade": ["G1"] * n_h,
                "surface": ["ダート"] * n_h,
                "distance": [2000] * n_h,
                "track_condition": ["良"] * n_h,
                "bracket_no": [int(np.clip(np.ceil((i + 1) * 8.0 / n_h), 1, 8)) for i in range(n_h)],
                "horse_no": list(range(1, n_h + 1)),
                "horse_id": [f"TH_{i+1}" for i in range(n_h)],
                "horse_name": [f"テスト馬{i+1}" for i in range(n_h)],
                "sex": ["牡"] * n_h,
                "age": [4] * n_h,
                "impost": [57.0] * n_h,
                "jockey": [f"騎手{i+1}" for i in range(n_h)],
                "trainer": [f"厩舎{i+1}" for i in range(n_h)],
                "sire": [f"種牡馬{i+1}" for i in range(n_h)],
                "horse_weight": [490.0] * n_h,
                "weight_diff": [0.0] * n_h,
                "win_odds": test_odds,
                "pure_win_prob": pure_raw,
                "pure_top3_prob": np.clip(pure_raw * 3.0, 0.02, 0.90),
                "prev1_c4_ratio": c4_prev1,
                "prev3_c4_ratio_mean": c4_prev1,
            }
        )

        # (3a) オッズ統合モード検証
        integrated_sim = TwoStageGradedModel.integrate_with_shin_market(
            race_sim_df, pure_weight=0.45, odds_mode="integrated"
        )
        port_sim = build_ev_and_portfolio(
            integrated_sim,
            total_budget=10000,
            min_ev_pct=105.0,
            max_horse_share=0.55,
            max_ev_cap_pct=280.0,
        )
        ht_sim = port_sim["horse_table"]

        # 1.6倍の1番人気（馬番5）の勝率が団子化（20%以下）せず 35%以上を確保していること
        fav_row = ht_sim[ht_sim["horse_no"] == 5].iloc[0]
        fav_win_p = float(fav_row["final_win_prob"])
        fav_top3_p = float(fav_row["final_top3_prob"])
        assert fav_win_p >= 0.35, f"1.6x favorite win_prob bunched too low: {fav_win_p}"

        # 1着率と2着内率・3着内率の厳密単調整合性（逆転現象ゼロ）
        ht_by_win = ht_sim.sort_values("final_win_prob", ascending=False).reset_index(drop=True)
        diffs_top2 = np.diff(ht_by_win["final_top2_prob"].to_numpy())
        diffs_top3 = np.diff(ht_by_win["final_top3_prob"].to_numpy())
        assert np.all(diffs_top2 <= 1e-12), f"Win vs Top2 inversion detected: {diffs_top2}"
        assert np.all(diffs_top3 <= 1e-12), f"Win vs Top3 inversion detected: {diffs_top3}"
        assert np.all(ht_sim["final_win_prob"] <= ht_sim["final_top2_prob"] + 1e-12)
        assert np.all(ht_sim["final_top2_prob"] <= ht_sim["final_top3_prob"] + 1e-12)

        # EV異常値ガード: 全単勝EV・複勝EV・推奨買い目EVが 300%未満 (<= 280%) に収まっていること
        max_win_ev = float(ht_sim["win_ev"].max())
        max_place_ev = float(ht_sim["place_ev"].max())
        bets_sim = port_sim["bets_df"]
        max_bet_ev = float(bets_sim["expected_value"].max()) if not bets_sim.empty else 0.0
        assert max_win_ev <= 280.5 and max_place_ev <= 280.5 and max_bet_ev <= 280.5, (
            f"EV cap exceeded: win={max_win_ev}, place={max_place_ev}, bet={max_bet_ev}"
        )

        # 買い目分散: どの1頭も総予算の 55% (5,500円) を超えていないこと ＆ 実力1番人気(馬番5)が連系に含まれていること
        max_exp_pct = max(
            (v["share_of_budget_pct"] for v in port_sim["horse_exposure"].values()),
            default=0.0,
        )
        assert max_exp_pct <= 55.0 + 1e-9, f"Horse budget cap exceeded: {max_exp_pct}%"
        fav_in_exotics = any(
            "5" in re.findall(r"\d+", str(s_no)) and t_tp in ("ワイド", "馬連", "三連複")
            for s_no, t_tp in zip(bets_sim["selection_nos"], bets_sim["ticket_type"])
        )
        assert fav_in_exotics, "Solid 1.6x favorite (top3>=30%) was excluded from all exotic combinations!"

        # 逃げ馬同士（馬番2=index 1, 馬番3=index 2）の共倒れ割引（負の相関）検証
        leads = estimate_lead_runner_intensities(race_sim_df)
        ex_with_duel = compute_consistent_probabilities_and_exotics(
            ht_sim["final_win_prob"].to_numpy(), lead_intensities=leads
        )
        ex_no_duel = compute_consistent_probabilities_and_exotics(
            ht_sim["final_win_prob"].to_numpy(), lead_intensities=None
        )
        duel_mult_2_3 = float(ex_with_duel["duel_pair_multiplier"][1, 2])
        wide_with_duel = float(ex_with_duel["wide_mat"][1, 2])
        wide_no_duel = float(ex_no_duel["wide_mat"][1, 2])
        assert duel_mult_2_3 < 0.72 and wide_with_duel < wide_no_duel * 0.80, (
            f"Front-runner pace duel discount not effective: mult={duel_mult_2_3}, wide={wide_with_duel} vs {wide_no_duel}"
        )

        # オッズ不使用モード (pure) 切替時にオッズを書き換えても予測勝率が 0.0 差分であること
        pure_m1 = TwoStageGradedModel.integrate_with_shin_market(race_sim_df, odds_mode="pure")
        race_sim_alt_odds = race_sim_df.copy()
        race_sim_alt_odds["win_odds"] = np.linspace(2.0, 300.0, n_h)
        pure_m2 = TwoStageGradedModel.integrate_with_shin_market(race_sim_alt_odds, odds_mode="pure")
        pure_odds_sensitivity = float(
            np.max(np.abs(pure_m1["final_win_prob"].to_numpy() - pure_m2["final_win_prob"].to_numpy()))
        )
        assert pure_odds_sensitivity == 0.0

        report["test3_prob_ev_dispersion"] = {
            "status": "PASS",
            "fav_1_6x_win_prob_pct": round(fav_win_p * 100.0, 2),
            "fav_1_6x_top3_prob_pct": round(fav_top3_p * 100.0, 2),
            "monotonic_win_top2_top3": True,
            "max_ticket_ev_pct": max_bet_ev,
            "max_horse_budget_share_pct": max_exp_pct,
            "solid_fav_included_in_exotics": fav_in_exotics,
            "front_runner_duel_multiplier": round(duel_mult_2_3, 3),
            "front_runner_wide_prob_before_vs_after": [round(wide_no_duel, 5), round(wide_with_duel, 5)],
            "pure_mode_odds_sensitivity": pure_odds_sensitivity,
        }

        # ------------------------------------------------------------------
        # Test 4: ウォークフォワード途中再開・重複防止（冪等性）＆ モデルロールバック検証
        # ------------------------------------------------------------------
        wf_vdir = tmp_root / "wf_versions"
        d_start = all_dates[7]
        d_mid = all_dates[9]

        wf_run1 = run_walk_forward_update(
            db=db1,
            start_date=d_start,
            end_date=d_mid,
            odds_mode="integrated",
            retrain_frequency="weekly",
            min_warmup_races=20,
            versions_dir=wf_vdir,
            promote_production_model=False,
        )
        assert wf_run1["processed_races"] == 12

        # 同一期間を2回連続実行 → 新規処理 0件、全12件スキップ、ログ行数・損益集計の重複ゼロ
        wf_run2 = run_walk_forward_update(
            db=db1,
            start_date=d_start,
            end_date=d_mid,
            odds_mode="integrated",
            retrain_frequency="weekly",
            min_warmup_races=20,
            versions_dir=wf_vdir,
            promote_production_model=False,
        )
        assert wf_run2["processed_races"] == 0 and wf_run2["skipped_races"] == 12

        # 引数省略（デフォルト差分更新: 前回処理日 d_mid の翌日 〜 最新日まで自動再開）
        wf_run3 = run_walk_forward_update(
            db=db1,
            odds_mode="integrated",
            retrain_frequency="daily",
            min_warmup_races=20,
            versions_dir=wf_vdir,
            promote_production_model=False,
        )
        assert wf_run3["processed_races"] == 8  # 残り2開催日 × 4R = 8R

        eval_sum = get_walk_forward_evaluation_summary(db1, pipeline_key="wf_integrated")
        recent_proc = eval_sum["recent_races"]
        assert len(recent_proc) == 20
        assert recent_proc["race_id"].nunique() == 20
        assert set(recent_proc["odds_source"].unique()).issubset({"final_historical", "realtime_pre_race"})

        # モデルバージョン履歴とロールバック検証
        vers_df = db1.get_model_versions(pipeline_key="wf_integrated")
        assert len(vers_df) >= 2
        oldest_ver = str(vers_df.iloc[-1]["version_id"])
        rb_info = rollback_to_model_version(
            db1, version_id=oldest_ver, pipeline_key="wf_integrated", promote_to_production=False
        )
        assert rb_info["rolled_back_to"] == oldest_ver

        report["test4_walk_forward_idempotency_and_rollback"] = {
            "status": "PASS",
            "run1_processed": wf_run1["processed_races"],
            "run2_duplicate_processed": wf_run2["processed_races"],
            "run2_skipped": wf_run2["skipped_races"],
            "run3_resumed_differential": wf_run3["processed_races"],
            "total_unique_logged_races": int(recent_proc["race_id"].nunique()),
            "registered_model_versions": int(len(vers_df)),
            "rollback_verified_to": oldest_ver,
        }

        # ------------------------------------------------------------------
        # Test 5-B: バックアップ＆SHA-256チェックサム検証復元・エラーログ記録確認
        # ------------------------------------------------------------------
        b_manifest = db1.create_backup(
            backup_root=tmp_root / "backups",
            model_path=wf_vdir / f"{oldest_ver}.pkl",
            tag="phase3_test",
        )
        orig_count = db1.get_db_summary()["total_rows"]

        # テストDBを一時的に空テーブルへ破壊してから復元
        with db1._connect() as conn:
            conn.execute("DELETE FROM race_results")
        assert db1.get_db_summary()["total_rows"] == 0

        restore_res = db1.restore_backup(
            b_manifest["backup_dir"],
            model_path=wf_vdir / f"{oldest_ver}.pkl",
        )
        assert db1.get_db_summary()["total_rows"] == orig_count

        # エラーログ記録検証
        err_id = db1.log_system_error("phase3_test", "simulated_error_check", RuntimeError("test error"), recovered=True)
        err_logs = db1.get_system_error_logs(limit=5)
        assert not err_logs.empty and bool(err_id)

        report["test5_backup_restore_and_error_logging"] = {
            "status": "PASS",
            "restored_rows": orig_count,
            "restored_components": restore_res["restored_components"],
            "error_log_recorded": True,
        }

    # 本番ファイルが1バイトも変更・汚染されていないことを厳密検証
    prod_hashes_after = {
        "duckdb": _sha256_if_exists(DEFAULT_DB_PATH),
        "parquet": _sha256_if_exists(DEFAULT_PARQUET_PATH),
        "model": _sha256_if_exists(DEFAULT_MODEL_PATH),
    }
    assert prod_hashes_before == prod_hashes_after, (
        f"Production data was modified during tests! before={prod_hashes_before}, after={prod_hashes_after}"
    )
    report["production_data_isolation"] = {
        "status": "PASS (0 bytes modified)",
        "sha256_verified_identical": prod_hashes_after,
    }
    return report


if __name__ == "__main__":
    results = run_all_phase3_tests()
    print("=== PHASE 3 ALL VERIFICATION TESTS PASSED ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
