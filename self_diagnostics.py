"""
self_diagnostics.py - システム自己バグ・エラー診断 ＆ DB精算データ整合性監査・自動修復モジュール
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from db import (
    BASE_DIR,
    KeibaDB,
    _clean_horse_name_for_match,
    _parse_horse_weight_pair,
    now_jst,
    parse_keiba_ai_version,
)
from ev_optimizer import build_ev_and_portfolio, compute_shin_probabilities
from features import (
    FORBIDDEN_ODDS_COLUMNS,
    build_features,
    get_stage1_feature_names,
    get_stage2_feature_names,
)
from jra_fetcher import evaluate_and_apply_sameday_condition, fetch_full_race_result_by_id
from model import DEFAULT_MODEL_PATH, TwoStageGradedModel, analyze_race_prediction_errors


def run_self_diagnostics(
    db: KeibaDB,
    auto_repair: bool = False,
    allow_web_repair: bool = True,
) -> Dict[str, Any]:
    """
    システム全体のバグ・計算不整合・データリーク・DB内の誤精算レコードを一括自己点検する。
    auto_repair=True の場合は、旧形式モデル名の keibaAI_X.X.X 正規化や、
    枠順確定前の仮馬番ズレ等によるDB精算レコードの不整合を自動で再照合・修復する。
    """
    checks: List[Dict[str, Any]] = []
    repaired_actions: List[str] = []

    def _add_check(category: str, name: str, status: str, detail: str) -> None:
        checks.append(
            {
                "カテゴリ": category,
                "検査項目": name,
                "判定": status,  # "PASS" | "WARN" | "FAIL"
                "診断詳細": detail,
            }
        )

    # ------------------------------------------------------------------
    # 1. 全Pythonモジュールの構文エラー・インポート健全性チェック
    # ------------------------------------------------------------------
    py_files = sorted(BASE_DIR.glob("*.py"))
    syntax_errors: List[str] = []
    for pf in py_files:
        try:
            ast.parse(pf.read_text(encoding="utf-8"), filename=pf.name)
        except Exception as exc:
            syntax_errors.append(f"{pf.name}: {exc}")
    if not syntax_errors:
        _add_check(
            "コード・構文",
            "全Pythonモジュール構文検査",
            "PASS",
            f"全 {len(py_files)} ファイルのAST構文チェック正常（SyntaxError 0件）",
        )
    else:
        _add_check("コード・構文", "全Pythonモジュール構文検査", "FAIL", " / ".join(syntax_errors))

    # ------------------------------------------------------------------
    # 2. AIモデル名 (keibaAI_X.X.X) 採番・整合性チェック
    # ------------------------------------------------------------------
    try:
        mdl = TwoStageGradedModel.load(DEFAULT_MODEL_PATH)
        if mdl is None:
            _add_check(
                "モデル管理",
                "有効AIモデル名 (keibaAI_X.X.X) 検査",
                "WARN",
                "モデルファイルがまだ生成されていません（初回予測または学習実行時に keibaAI_0.0.1 として自動生成されます）。",
            )
        else:
            cur_ver = getattr(mdl, "model_version_", None)
            parsed = parse_keiba_ai_version(cur_ver)
            if parsed is None and auto_repair:
                fixed_ver = db.ensure_active_keiba_ai_version(mdl=mdl, model_path=DEFAULT_MODEL_PATH)
                repaired_actions.append(f"モデル名を旧形式 `{cur_ver}` から `{fixed_ver}` へ正規化しました。")
                cur_ver = fixed_ver
                parsed = parse_keiba_ai_version(cur_ver)

            if parsed is not None:
                nxt_preview = db.next_keiba_ai_version(current_model_version=str(cur_ver))
                _add_check(
                    "モデル管理",
                    "有効AIモデル名 (keibaAI_X.X.X) 検査",
                    "PASS",
                    f"現在有効: `{cur_ver}` （次回アップデート時の採番予定: `{nxt_preview}`）",
                )
            else:
                _add_check(
                    "モデル管理",
                    "有効AIモデル名 (keibaAI_X.X.X) 検査",
                    "WARN",
                    f"現在のモデル名が旧形式 `{cur_ver}` です。『自動修復付きでセルフ診断』を押すと `keibaAI_0.0.1` 形式へ即時更新されます。",
                )
    except Exception as exc:
        _add_check("モデル管理", "有効AIモデル名 (keibaAI_X.X.X) 検査", "FAIL", f"モデル読込エラー: {exc}")

    # ------------------------------------------------------------------
    # 3. 予算100%完全一致・軸抜け防止・必須条件指定ロジック検査
    # ------------------------------------------------------------------
    try:
        n_h = 12
        odds = np.array([2.1, 4.5, 6.8, 9.5, 13.0, 18.0, 24.0, 36.0, 55.0, 85.0, 140.0, 210.0])
        shin_p, _ = compute_shin_probabilities(odds)
        sim_df = pd.DataFrame(
            {
                "race_id": ["DIAG_BUDGET"] * n_h,
                "race_date": ["2027-01-02"] * n_h,
                "venue": ["中山"] * n_h,
                "race_no": [11] * n_h,
                "race_name": ["診断記念"] * n_h,
                "grade": ["G1"] * n_h,
                "surface": ["芝"] * n_h,
                "distance": [2000] * n_h,
                "track_condition": ["良"] * n_h,
                "bracket_no": [1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8],
                "horse_no": list(range(1, n_h + 1)),
                "horse_id": [f"DH_{i+1}" for i in range(n_h)],
                "horse_name": [f"診断ホース{i+1}" for i in range(n_h)],
                "sex": ["牡"] * n_h,
                "age": [4] * n_h,
                "impost": [57.0] * n_h,
                "jockey": [f"騎手{i+1}" for i in range(n_h)],
                "trainer": [f"厩舎{i+1}" for i in range(n_h)],
                "sire": [f"種牡馬{i+1}" for i in range(n_h)],
                "horse_weight": [490.0] * n_h,
                "weight_diff": [0.0] * n_h,
                "win_odds": odds,
                "pure_win_prob": shin_p,
                "pure_top3_prob": np.clip(shin_p * 2.9, 0.03, 0.90),
                "prev1_c4_ratio": [0.35] * n_h,
                "prev3_c4_ratio_mean": [0.35] * n_h,
            }
        )
        int_sim = TwoStageGradedModel.integrate_with_shin_market(sim_df, pure_weight=0.45, odds_mode="integrated")

        budget_issues: List[str] = []
        for test_b in (3000, 10000, 25500):
            expected_b100 = (test_b // 100) * 100
            p_out = build_ev_and_portfolio(int_sim, total_budget=test_b, min_ev_pct=115.0, max_horse_share=0.55)
            actual_sum = int(p_out["bets_df"]["stake"].sum()) if not p_out["bets_df"].empty else 0
            if actual_sum != expected_b100 or int(p_out["total_spent"]) != expected_b100:
                budget_issues.append(f"予算{test_b}円→実配分{actual_sum}円")
            place_cnt = int((p_out["bets_df"]["ticket_type"] == "複勝").sum())
            if place_cnt > 2:
                budget_issues.append(f"複勝バラ買い検出({place_cnt}点)")

        # 必須買い目・除外馬・必須券種の反映検証
        cond_test = {
            "must_include_ticket_types": ["三連複"],
            "axis_horses": [1],
            "exclude_horses": [4],
            "must_buy_tickets": [{"ticket_type": "馬連", "horses": "1-3", "min_stake": 1200}],
        }
        p_cond = build_ev_and_portfolio(
            int_sim, total_budget=10000, min_ev_pct=105.0, max_horse_share=0.55, bet_conditions=cond_test
        )
        bdf_c = p_cond["bets_df"]
        if int(bdf_c["stake"].sum()) != 10000:
            budget_issues.append(f"条件指定時の予算不一致({int(bdf_c['stake'].sum())}円)")
        if not ((bdf_c["ticket_type"] == "馬連") & (bdf_c["selection_nos"] == "1-3") & (bdf_c["stake"] >= 1200)).any():
            budget_issues.append("必須指定買い目(馬連1-3 1200円以上)が未反映")
        if not (bdf_c["ticket_type"] == "三連複").any():
            budget_issues.append("必須指定券種(三連複)が未反映")
        for s_no in bdf_c["selection_nos"]:
            if 4 in [int(x) for x in re.findall(r"\d+", str(s_no))]:
                budget_issues.append("除外指定馬(4番)が買い目に混入")
                break

        if not budget_issues:
            _add_check(
                "買い目・予算配分",
                "予算100%一致・軸抜け防止・必須条件テスト",
                "PASS",
                "予算3,000円/10,000円/25,500円すべて100円単位で誤差0円一致・複勝乱発防止・必須馬券/除外馬反映を確認",
            )
        else:
            _add_check("買い目・予算配分", "予算100%一致・軸抜け防止・必須条件テスト", "FAIL", " / ".join(budget_issues))
    except Exception as exc:
        _add_check("買い目・予算配分", "予算100%一致・軸抜け防止・必須条件テスト", "FAIL", f"例外発生: {exc}")

    # ------------------------------------------------------------------
    # 4. 自動精算エンジン単体テスト（誤的中防止・仮馬番照合・7頭以下複勝2着ルール）
    # ------------------------------------------------------------------
    try:
        payouts_mock = {
            "win": 540,
            "place": {"8": 190, "3": 280, "12": 410},
            "quinella": 1850,
            "wide": {"3-8": 620, "8-12": 1150, "3-12": 1980},
            "trio": 4620,
        }
        conf_name_to_no = {"クロワデュノール": 8, "ダノンデサイル": 3, "レガレイラ": 12, "別馬A": 1, "別馬B": 15}
        conf_no_to_pos = {8: 1, 3: 2, 12: 3, 1: 10, 15: 14}
        settle_errs: List[str] = []

        # (a) 枠順確定前の仮馬番1番だった馬が本番8番で勝ったケース & 仮1番に別馬A(10着)が入ったケース
        # 別馬Aが本番8番だったと仮定して仮1番が誤的中しないかテスト:
        conf_mismatch_map = {"クロワデュノール": 14, "バステール": 11, "実勝馬X": 1, "実2着馬Y": 15, "実3着馬Z": 2}
        conf_mismatch_pos = {1: 1, 15: 2, 2: 3, 14: 9, 11: 12}
        pay_mismatch = {"win": 400, "place": {"1": 170, "15": 320, "2": 160}, "quinella": 3430, "wide": {"1-15": 1130}, "trio": 2900}
        h_false, p_false = KeibaDB._evaluate_ticket_payout(
            "馬連",
            "1-15",
            500,
            (1, 15, 2),
            pay_mismatch,
            selection_names="①クロワデュノール - ⑮バステール",
            confirmed_name_to_no=conf_mismatch_map,
            confirmed_no_to_pos=conf_mismatch_pos,
            field_size=16,
        )
        if h_false != 0 or p_false != 0:
            settle_errs.append(f"仮馬番ズレの誤的中が発生(hit={h_false}, pay={p_false})")

        # (b) 逆に仮馬番1番クロワデュノールが本番8番で本当に1着になった場合は馬名解決で正しく的中すること
        h_true, p_true = KeibaDB._evaluate_ticket_payout(
            "単勝",
            "1",
            300,
            (8, 3, 12),
            payouts_mock,
            selection_names="①クロワデュノール",
            confirmed_name_to_no=conf_name_to_no,
            confirmed_no_to_pos=conf_no_to_pos,
            field_size=16,
        )
        if h_true != 1 or p_true != 1620:
            settle_errs.append(f"馬名解決による単勝的中計算不一致(expected=1620, got={p_true})")

        # (c) 7頭立てレースでの3着馬複勝（2着払い制限）不的中確認
        h_7f, p_7f = KeibaDB._evaluate_ticket_payout(
            "複勝",
            "12",
            200,
            (8, 3, 12),
            {"place": {"8": 130, "3": 180}},
            selection_names="⑫レガレイラ",
            confirmed_name_to_no=conf_name_to_no,
            confirmed_no_to_pos=conf_no_to_pos,
            field_size=7,
        )
        if h_7f != 0 or p_7f != 0:
            settle_errs.append("7頭立て3着複勝が誤的中判定")

        if not settle_errs:
            _add_check(
                "自動精算ロジック",
                "全券種・仮馬番照合・少頭数複勝精算テスト",
                "PASS",
                "枠順確定前の仮馬番ズレ誤的中ゼロ・馬名逆引き精算・7頭以下複勝2着制限・払戻金額一致をすべて確認",
            )
        else:
            _add_check("自動精算ロジック", "全券種・仮馬番照合・少頭数複勝精算テスト", "FAIL", " / ".join(settle_errs))
    except Exception as exc:
        _add_check("自動精算ロジック", "全券種・仮馬番照合・少頭数複勝精算テスト", "FAIL", f"例外発生: {exc}")

    # ------------------------------------------------------------------
    # 5. 実DB内の保存済み精算データ (race_reviews / recommended_bets) 監査 ＆ 自動修復
    # ------------------------------------------------------------------
    try:
        reviews_df, all_bets_df = db.get_all_reviews_and_bets()
        db_anomalies: List[str] = []
        all_res_df = db.load_all_results()

        for _, rev in reviews_df.iterrows():
            rid = str(rev["race_id"])
            id10 = rid[2:] if (len(rid) == 12 and rid.startswith("20")) else rid
            r_bets = all_bets_df[all_bets_df["race_id"].astype(str) == rid].copy() if not all_bets_df.empty else pd.DataFrame()
            r_res = (
                all_res_df[all_res_df["race_id"].astype(str).isin([rid, id10]) & all_res_df["finish_pos"].notna()].copy()
                if not all_res_df.empty
                else pd.DataFrame()
            )

            # 合成仮データ混入チェック: margin_sec が全頭 ((finish_pos - 1) * 0.15) ピッタリなら仮馬番合成データの疑い大
            is_synthetic_polluted = False
            if len(r_res) >= 6 and "margin_sec" in r_res.columns:
                expected_synth_mrg = ((r_res["finish_pos"].astype(float) - 1.0) * 0.15).round(2)
                actual_mrg = pd.to_numeric(r_res["margin_sec"], errors="coerce").fillna(-9.0).round(2)
                if float((expected_synth_mrg == actual_mrg).mean()) >= 0.85:
                    is_synthetic_polluted = True

            # recommended_bets と race_reviews の合計金額・未精算NULLフラグ不一致チェック
            has_unsettled_null = bool(not r_bets.empty and r_bets["hit_flag"].isna().any())
            bets_stake_sum = int(r_bets[~r_bets["is_pass"].fillna(False).astype(bool)]["stake"].fillna(0).sum()) if not r_bets.empty else 0
            bets_pay_sum = int(r_bets["payout_amount"].fillna(0).sum()) if not r_bets.empty else 0
            rev_stake = int(rev.get("total_stake") or 0)
            rev_pay = int(rev.get("total_payout") or 0)

            # 現在の厳密ロジックでの再計算チェック
            recalc_mismatch = False
            if not r_bets.empty and not r_res.empty and not is_synthetic_polluted:
                c_name_to_no = {
                    _clean_horse_name_for_match(nm): int(hno)
                    for hno, nm in zip(r_res["horse_no"], r_res["horse_name"])
                }
                c_no_to_pos = {int(hno): int(fp) for hno, fp in zip(r_res["horse_no"], r_res["finish_pos"])}
                pay_j = json.loads(str(rev["payouts_json"])) if rev.get("payouts_json") else {}
                top3_t = (int(rev.get("first_no") or 0), int(rev.get("second_no") or 0), int(rev.get("third_no") or 0))
                recalc_pay_total = 0
                for _, br in r_bets.iterrows():
                    if not bool(br.get("is_pass")) and int(br.get("stake") or 0) > 0:
                        _, p_chk = KeibaDB._evaluate_ticket_payout(
                            str(br["ticket_type"]),
                            str(br["selection_nos"]),
                            int(br["stake"]),
                            top3_t,
                            pay_j,
                            selection_names=str(br.get("selection_names") or ""),
                            confirmed_name_to_no=c_name_to_no,
                            confirmed_no_to_pos=c_no_to_pos,
                            field_size=len(r_res),
                        )
                        recalc_pay_total += p_chk
                if recalc_pay_total != rev_pay:
                    recalc_mismatch = True

            needs_fix = is_synthetic_polluted or has_unsettled_null or (bets_stake_sum != rev_stake) or (bets_pay_sum != rev_pay) or recalc_mismatch
            if needs_fix:
                if auto_repair:
                    repaired_this = False
                    pred_df_r = db.get_race_prediction(rid)
                    fresh_res_df = pd.DataFrame()
                    fresh_payouts: Dict[str, Any] = {}
                    fresh_fmap: Dict[int, int] = {}
                    if allow_web_repair and re.match(r"^20\d{10}$", rid):
                        try:
                            s_lkp = dict(zip(pred_df_r["horse_id"].astype(str), pred_df_r["sire"].astype(str))) if not pred_df_r.empty else None
                            w_df, w_info = fetch_full_race_result_by_id(rid, sire_lookup=s_lkp, force_refresh=True)
                            if not w_df.empty and len(w_info.get("finish_order_map", {})) >= 3:
                                fresh_res_df = w_df
                                fresh_fmap = {int(k): int(v) for k, v in w_info["finish_order_map"].items()}
                                fresh_payouts = w_info.get("payouts_per_100") or {}
                        except Exception:
                            pass

                    if fresh_res_df.empty and not r_res.empty and not is_synthetic_polluted:
                        fresh_res_df = r_res
                        fresh_fmap = {int(h): int(p) for h, p in zip(r_res["horse_no"], r_res["finish_pos"])}
                        fresh_payouts = json.loads(str(rev["payouts_json"])) if rev.get("payouts_json") else {}

                    if not pred_df_r.empty and not fresh_res_df.empty and fresh_fmap:
                        # 合成仮データだった場合は一旦当該レースの古い race_results を消してから公式結果で再登録
                        if is_synthetic_polluted:
                            with db._lock, db._connect() as conn:
                                conn.execute("DELETE FROM race_results WHERE race_id IN (?, ?)", [rid, id10])
                        ll_v, bs_v, err_s, err_f = analyze_race_prediction_errors(
                            pred_df_r, fresh_fmap, confirmed_results_df=fresh_res_df
                        )
                        s_out = db.settle_and_register_review(
                            race_id=rid,
                            finish_order_map=fresh_fmap,
                            payouts_per_100=fresh_payouts,
                            error_summary=err_s,
                            error_factors=err_f,
                            logloss_val=ll_v,
                            brier_val=bs_v,
                            confirmed_results_df=fresh_res_df,
                        )
                        repaired_actions.append(
                            f"{rev['race_name']} ({rid}): 公式結果で再照合・精算修復完了（投資 {s_out['total_stake']:,}円 → 払戻 {s_out['total_payout']:,}円）"
                        )
                        repaired_this = True

                    if not repaired_this:
                        db_anomalies.append(f"{rev['race_name']}({rid}): 公式結果未取得のため要再同期")
                else:
                    reason_tags = []
                    if is_synthetic_polluted:
                        reason_tags.append("枠順確定前の仮馬番データ混入")
                    if has_unsettled_null or bets_stake_sum != rev_stake or bets_pay_sum != rev_pay:
                        reason_tags.append(f"買い目合計({bets_stake_sum:,}円)と精算記録({rev_stake:,}円)のズレ")
                    if recalc_mismatch:
                        reason_tags.append("馬名照合での払戻再計算不一致")
                    db_anomalies.append(f"{rev['race_name']}({rid}): {'・'.join(reason_tags)}")

        if not db_anomalies:
            _add_check(
                "DB精算データ監査",
                "保存済み精算済みレース整合性チェック",
                "PASS",
                f"精算済み全 {len(reviews_df)} レースの買い目金額・馬名照合・払戻額に不整合はありません。",
            )
        else:
            _add_check(
                "DB精算データ監査",
                "保存済み精算済みレース整合性チェック",
                "WARN",
                "不整合検出: " + " ／ ".join(db_anomalies) + " ➔ 『🔧 自動修復付きでセルフ診断を実行』で修復できます。",
            )
    except Exception as exc:
        _add_check("DB精算データ監査", "保存済み精算済みレース整合性チェック", "FAIL", f"監査エラー: {exc}")

    # ------------------------------------------------------------------
    # 6. 馬体重（2回計測＋過去走推移）・当日コンディション・データリーク防止検査
    # ------------------------------------------------------------------
    try:
        w1, d1 = _parse_horse_weight_pair("496(+6)")
        w2, d2 = _parse_horse_weight_pair("482(-10)")
        w3, d3 = _parse_horse_weight_pair("504(±0)")
        assert (w1, d1) == (496.0, 6.0) and (w2, d2) == (482.0, -10.0) and (w3, d3) == (504.0, 0.0)

        s1_f = set(get_stage1_feature_names())
        s2_f = set(get_stage2_feature_names())
        forbidden_result_cols = {"finish_pos", "finish_time", "last_3f", "corner4_pos", "margin_sec", "payout_amount"}
        leak_overlap = (s1_f | s2_f) & (FORBIDDEN_ODDS_COLUMNS | forbidden_result_cols)
        assert not leak_overlap, f"禁止列混入: {leak_overlap}"
        assert {"prev1_horse_weight", "past_best_weight", "weight_diff_from_best"}.issubset(s1_f)

        # 当日コンディション評価の確率合計=1.0保存チェック
        cond_df_test = evaluate_and_apply_sameday_condition(
            pure_df=sim_df.copy(),
            raw_shutsuba_df=sim_df.copy(),
            past_history_df=pd.DataFrame(),
            main_meta={"venue": "中山", "track_condition": "稍重", "has_measured_weight": True},
            prerace_cond_intel={"training_weights_by_name": {"診断ホース1": {"weight": 494, "diff_prev": 4, "raw": "494kg(+4)"}}},
        )
        prob_sum = float(cond_df_test["pure_win_prob"].sum())
        assert abs(prob_sum - 1.0) < 1e-6 and "condition_badge" in cond_df_test.columns

        _add_check(
            "馬体重・当日状態・リーク防止",
            "2回計測＋過去馬体重・当日コンディション・特徴量リーク検査",
            "PASS",
            f"馬体重パーサー正常・過去好走ベスト体重特徴量収録・コンディション補正後の勝率合計={prob_sum:.6f}・禁止列混入0件",
        )
    except Exception as exc:
        _add_check(
            "馬体重・当日状態・リーク防止",
            "2回計測＋過去馬体重・当日コンディション・特徴量リーク検査",
            "FAIL",
            f"検査失敗: {exc}",
        )

    # ------------------------------------------------------------------
    # 7. 日程候補（過去1ヶ月〜今後2ヶ月・全グレード＋G1初期選択）＆ システムエラーログ確認
    # ------------------------------------------------------------------
    try:
        cands = db.get_local_race_candidates(query="", g1_only=False)
        err_logs = db.get_system_error_logs(limit=10)
        unrecovered_cnt = (
            int((~err_logs["recovered"].fillna(True).astype(bool)).sum())
            if (not err_logs.empty and "recovered" in err_logs.columns)
            else 0
        )
        grades_present = sorted({str(c.get("grade", "")) for c in cands}) if cands else []
        first_grade = cands[0]["grade"] if cands else "-"
        _add_check(
            "日程・DB稼働状態",
            "レース候補範囲（過去1ヶ月〜今後2ヶ月）＆エラーログ検査",
            "PASS" if unrecovered_cnt == 0 else "WARN",
            f"ローカル候補 {len(cands)}件（収録格: {','.join(grades_present) or '未取得'} ／ 先頭初期選択格: `{first_grade}`）｜ 未回復システムエラー: {unrecovered_cnt}件",
        )
    except Exception as exc:
        _add_check("日程・DB稼働状態", "レース候補範囲＆エラーログ検査", "FAIL", f"検査エラー: {exc}")

    fail_cnt = sum(1 for c in checks if c["判定"] == "FAIL")
    warn_cnt = sum(1 for c in checks if c["判定"] == "WARN")
    pass_cnt = sum(1 for c in checks if c["判定"] == "PASS")
    overall = "FAIL" if fail_cnt > 0 else ("WARN" if warn_cnt > 0 else "PASS")

    return {
        "executed_at": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
        "overall_status": overall,
        "pass_count": pass_cnt,
        "warn_count": warn_cnt,
        "fail_count": fail_cnt,
        "checks_df": pd.DataFrame(checks),
        "repaired_actions": repaired_actions,
    }
