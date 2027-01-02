"""
app.py - JRA中央 ＆ 地方ダートグレードGⅠ対応 競馬予測・学習済みレース閲覧・自動運転システム
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from auto_pilot import (
    disable_windows_startup,
    enable_windows_startup,
    get_daemon_status,
    get_windows_startup_status,
    load_autopilot_config,
    run_autopilot_tick,
    save_autopilot_config,
    start_background_daemon,
    stop_background_daemon,
)
from db import KeibaDB, is_cloud_environment, now_jst
from generate_dummy_data import generate_all_dummy_csvs
from jra_fetcher import (
    BIG_G1_PRESETS,
    build_entrants_horse_and_jockey_profiles,
    collect_and_learn_unpredicted_races,
    recall_and_predict_from_local_db,
    search_jra_races_by_name,
    smart_sync_or_recall_and_predict,
    sync_full_gameday_pipeline,
)
from model import DEFAULT_MODEL_PATH, TwoStageGradedModel
from self_diagnostics import run_self_diagnostics
from walk_forward import (
    get_walk_forward_evaluation_summary,
    rollback_to_model_version,
    run_iterative_blind_self_training,
    run_walk_forward_update,
)

st.set_page_config(
    page_title="JRA・地方GⅠ競馬予測 ＆ 自動学習システム",
    page_icon="🏇",
    layout="wide",
)


@st.cache_resource
def get_db() -> KeibaDB:
    return KeibaDB()


@st.cache_data(ttl=180, show_spinner=False)
def cached_search_races(query: str, g1_only: bool = False) -> List[Dict[str, Any]]:
    return search_jra_races_by_name(query=query, g1_only=g1_only)


def _format_seconds_to_clock(val: Any) -> str:
    """124.3 -> '2:04.3', 58.8 -> '0:58.8' のように走破時計文字列へ整形する。"""
    if val is None or pd.isna(val):
        return "-"
    try:
        sec = float(val)
    except (TypeError, ValueError):
        return str(val)
    if sec <= 0:
        return "-"
    m = int(sec // 60)
    rem = sec - m * 60
    return f"{m}:{rem:04.1f}"


def _format_weight_pair(hw: Any, wd: Any) -> str:
    """496.0, -8.0 -> '496(-8)' のように馬体重(増減)を整形する。"""
    if hw is None or pd.isna(hw):
        return "-"
    try:
        w_int = int(round(float(hw)))
    except (TypeError, ValueError):
        return str(hw)
    if wd is None or pd.isna(wd):
        return f"{w_int}"
    try:
        d_int = int(round(float(wd)))
    except (TypeError, ValueError):
        return f"{w_int}"
    if d_int > 0:
        return f"{w_int}(+{d_int})"
    if d_int < 0:
        return f"{w_int}({d_int})"
    return f"{w_int}(±0)"


def ensure_model_ready(db: KeibaDB) -> TwoStageGradedModel:
    """モデルやベース学習データが未準備でも裏側で自動準備し、常に keibaAI_X.X.X 形式のバージョン名で管理する。"""
    disk_mtime = DEFAULT_MODEL_PATH.stat().st_mtime if DEFAULT_MODEL_PATH.exists() else None
    cached_mdl = st.session_state.get("trained_model")
    cached_mtime = st.session_state.get("trained_model_mtime")

    if cached_mdl is not None and (disk_mtime is None or cached_mtime == disk_mtime):
        db.ensure_active_keiba_ai_version(mdl=cached_mdl, model_path=DEFAULT_MODEL_PATH)
        return cached_mdl

    mdl = TwoStageGradedModel.load(DEFAULT_MODEL_PATH)
    if mdl is not None:
        db.ensure_active_keiba_ai_version(mdl=mdl, model_path=DEFAULT_MODEL_PATH)
        st.session_state["trained_model"] = mdl
        st.session_state["trained_model_mtime"] = (
            DEFAULT_MODEL_PATH.stat().st_mtime if DEFAULT_MODEL_PATH.exists() else disk_mtime
        )
        return mdl

    hist_df = db.load_all_results()
    if hist_df.empty or hist_df["race_id"].nunique() < 20:
        gen_info = generate_all_dummy_csvs(n_non_graded=500, n_graded=50, seed=2026)
        db.import_csv_files(gen_info["history_files"])
        hist_df = db.load_all_results()

    init_ver = db.next_keiba_ai_version()
    new_mdl = TwoStageGradedModel()
    wf_rep = new_mdl.train_and_validate(hist_df, pure_weight=0.65, model_version=init_ver)
    new_mdl.save(DEFAULT_MODEL_PATH)
    ver_dir = DEFAULT_MODEL_PATH.parent / "versions"
    ver_dir.mkdir(parents=True, exist_ok=True)
    ver_p = ver_dir / f"{init_ver}.pkl"
    new_mdl.save(ver_p)
    db.register_model_version(
        version_id=init_ver,
        pipeline_key="wf_integrated",
        model_file_path=str(ver_p),
        train_start_date=str(new_mdl.train_start_date_ or ""),
        train_end_date=str(new_mdl.train_end_date_ or ""),
        total_races=wf_rep["total_races"],
        graded_races=wf_rep["graded_races"],
        eval_logloss=wf_rep["overall_logloss"],
        eval_brier=wf_rep["overall_brier"],
        eval_roi_pct=wf_rep["overall_roi_pct"],
        retrain_trigger="initial_auto_setup",
        make_active=True,
    )
    db.save_model_run(
        run_id=init_ver,
        total_races=wf_rep["total_races"],
        graded_races=wf_rep["graded_races"],
        wf_logloss=wf_rep["overall_logloss"] or np.nan,
        wf_brier=wf_rep["overall_brier"] or np.nan,
        wf_roi_pct=wf_rep["overall_roi_pct"],
        metrics_payload=wf_rep,
    )
    st.session_state["trained_model"] = new_mdl
    st.session_state["trained_model_mtime"] = (
        DEFAULT_MODEL_PATH.stat().st_mtime if DEFAULT_MODEL_PATH.exists() else None
    )
    return new_mdl


def render_learning_and_self_training_panel(db: KeibaDB, key_prefix: str = "main") -> None:
    """
    1. 使用者が予測させなかった過去レースをWebから自動収集して学ぶボタン
    2. 過去レースの結果を見せずに予測 ➔ 結果を見て答え合わせを何回も繰り返して精度向上を検証・自己改善するパネル
    """
    col_unpred, col_self = st.columns(2)

    with col_unpred:
        with st.container(border=True):
            st.markdown("##### 📥 予測させなかった過去レースを学ぶ")
            st.caption(
                "あなたが個別に予測を実行しなかった直近の終了済みレース（中央・地方の重賞や特別・平場戦）を自動探索して確定結果をDBへ蓄積し、ノウハウを学習します。"
            )
            u1, u2 = st.columns([1.0, 1.15], vertical_alignment="bottom")
            with u1:
                unpred_max = st.selectbox(
                    "1回で収集・学習する上限数",
                    options=[8, 15, 25],
                    index=1,
                    format_func=lambda n: f"最大 {n} レースずつ学ぶ",
                    key=f"{key_prefix}_unpred_max",
                )
            with u2:
                inc_under = st.checkbox(
                    "平場・特別戦も含めて幅広く学ぶ",
                    value=True,
                    key=f"{key_prefix}_unpred_under",
                )
            if st.button(
                "📥 予測しなかった過去レースを自動収集して学ぶ",
                width="stretch",
                key=f"{key_prefix}_btn_unpred_learn",
            ):
                u_prog = st.progress(0.0, text="未予測の過去レースを探索しています...")
                try:
                    u_res = collect_and_learn_unpredicted_races(
                        db=db,
                        max_races=int(unpred_max),
                        include_undercard=bool(inc_under),
                        retrain_after=True,
                        progress_callback=lambda p, m: u_prog.progress(min(max(p, 0.0), 1.0), text=m),
                    )
                    u_prog.empty()
                    st.session_state.pop("trained_model", None)
                    st.session_state["last_unpredicted_learn_result"] = u_res
                except Exception as u_err:
                    u_prog.empty()
                    st.error(f"未予測レース収集・学習中にエラーが発生しました: {u_err}")

            last_u = st.session_state.get("last_unpredicted_learn_result")
            if last_u:
                if last_u["collected_races"] > 0:
                    st.success(
                        f"新規 **{last_u['collected_races']}レース（{last_u['collected_rows']}頭）** をDBへ追加学習しました！"
                        f"（総蓄積: **{last_u['total_db_races']:,}R**）"
                    )
                    with st.expander("今回新しく学んだ未予測レース一覧を見る", expanded=False):
                        for t_str in last_u["collected_titles"]:
                            st.markdown(f"- {t_str}")
                else:
                    st.info(
                        f"直近日程の未予測レースはすべて学習DBへ取り込み済みです（総蓄積: **{last_u['total_db_races']:,}R**）。"
                    )

    with col_self:
        with st.container(border=True):
            st.markdown("##### 🧠 結果隠し予測 ➔ 答え合わせ 自己反復トレーニング")
            st.caption(
                "過去レースの結果を完全に伏せて予測し、後から結果を見て答え合わせ＆学習レシピ調整を何回も繰り返して、今まで学んだノウハウで精度が上がっているかを検証・改善します。"
            )
            r1, r2 = st.columns([1.0, 1.15], vertical_alignment="bottom")
            with r1:
                n_rounds_sel = st.selectbox(
                    "繰り返す反復回数",
                    options=[3, 5, 8],
                    index=0,
                    format_func=lambda n: f"{n}回 繰り返して自己検証・改善",
                    key=f"{key_prefix}_self_rounds",
                )
            with r2:
                st_mode_lbl = st.selectbox(
                    "精度検証モード",
                    options=["オッズ統合 (実戦精度)", "オッズ不使用 (純実力のみ)"],
                    index=0,
                    key=f"{key_prefix}_self_mode",
                )
                st_odds_mode = "pure" if "不使用" in st_mode_lbl else "integrated"

            if st.button(
                "🔁 結果を見ずに予測→答え合わせ反復トレーニングを開始",
                type="primary",
                width="stretch",
                key=f"{key_prefix}_btn_self_train",
            ):
                st_prog = st.progress(0.0, text="結果隠し反復トレーニングを準備しています...")
                try:
                    st_out = run_iterative_blind_self_training(
                        db=db,
                        n_rounds=int(n_rounds_sel),
                        odds_mode=st_odds_mode,
                        promote_best_model=True,
                        progress_callback=lambda p, m: st_prog.progress(p, text=m),
                    )
                    st_prog.empty()
                    st.session_state.pop("trained_model", None)
                    st.session_state["last_self_train_result"] = st_out
                except Exception as st_err:
                    st_prog.empty()
                    st.error(f"自己反復トレーニング中にエラーが発生しました: {st_err}")

    # 直近実行またはDB保存済みの自己反復トレーニング＆ノウハウ成長検証結果を常時表示
    live_st = st.session_state.get("last_self_train_result")
    saved_rounds_df = db.get_self_training_rounds(limit=25)

    if live_st is not None:
        st.success(
            f"✅ **全 {live_st['rounds_executed']} 回の結果隠し反復検証が完了！** "
            f"最良ノウハウ: **第{live_st['best_round_no']}回 `{live_st['best_recipe_label']}`** "
            f"（本番モデル `{live_st.get('promoted_model_version') or '-'}` へ反映済）"
        )
        g_df = live_st.get("growth_df", pd.DataFrame())
        r_df = live_st.get("rounds_df", pd.DataFrame())
        s_df = live_st.get("sample_blind_results_df", pd.DataFrame())
    elif not saved_rounds_df.empty:
        latest_grp = str(saved_rounds_df.iloc[0]["run_group_id"])
        grp_rows = saved_rounds_df[saved_rounds_df["run_group_id"] == latest_grp].sort_values("round_no")
        r_df = pd.DataFrame(
            {
                "回数": "第" + grp_rows["round_no"].astype(int).astype(str) + "回",
                "検証ノウハウレシピ": grp_rows["recipe_label"],
                "検証R数": grp_rows["evaluated_races"].astype(int),
                "純モデルLogLoss": grp_rows["pure_logloss"].round(4),
                "統合LogLoss": grp_rows["final_logloss"].round(4),
                "Brier誤差": grp_rows["brier_score"].round(4),
                "AI1位1着率(%)": grp_rows["top1_hit_pct"].round(1),
                "AI1位3着内率(%)": grp_rows["top3_hit_pct"].round(1),
                "回収率ROI(%)": grp_rows["roi_pct"].round(1),
                "採用判定": np.where(grp_rows["adopted_as_best"], "🏆 最良採用", "維持(棄却)"),
                "詳細メモ": grp_rows["notes"],
            }
        )
        g_df = pd.DataFrame()
        s_df = pd.DataFrame()
        for _, gr in grp_rows.iterrows():
            if g_df.empty and gr.get("growth_json"):
                try:
                    g_list = json.loads(str(gr["growth_json"]))
                    if g_list:
                        g_df = pd.DataFrame(g_list)
                except Exception:
                    pass
            if gr.get("adopted_as_best") and gr.get("sample_results_json"):
                try:
                    s_list = json.loads(str(gr["sample_results_json"]))
                    if s_list:
                        s_df = pd.DataFrame(s_list)
                except Exception:
                    pass
    else:
        g_df = pd.DataFrame()
        r_df = pd.DataFrame()
        s_df = pd.DataFrame()

    if not g_df.empty or not r_df.empty:
        with st.container(border=True):
            st.markdown("##### 📊 結果隠し（ブラインド）自己検証レポート ― 学んだノウハウで精度が上がっているか")
            if not g_df.empty:
                st.markdown("**① データ・ノウハウ蓄積段階ごとの精度比較（同じ未知レースを結果を見ずに予測）**")
                st.caption("LogLossは数値が小さいほど予測確率の精度が高く、勝率・複勝率は数値が大きいほど優秀です。")
                st.dataframe(
                    g_df,
                    hide_index=True,
                    alt="学習データ35%・70%・100%蓄積段階ごとのブラインド予測精度比較表",
                )
            if not r_df.empty:
                st.markdown("**② 反復トレーニング回数ごとの精度推移と最良ノウハウ採用履歴**")
                st.dataframe(
                    r_df,
                    hide_index=True,
                    alt="結果隠し予測と答え合わせを繰り返した各回の精度スコア推移一覧",
                )
            if not s_df.empty:
                with st.expander("▼ 🎯 実際に結果を伏せて予測 ➔ 答え合わせした過去レース別の明細を見る", expanded=False):
                    disp_s = pd.DataFrame(
                        {
                            "開催日": s_df["race_date"],
                            "場所": s_df["venue"],
                            "R": s_df["race_no"].astype(int).astype(str) + "R",
                            "レース名": s_df["race_name"],
                            "格": s_df["grade"],
                            "AI本命1位（事前予測）": s_df["ai_top1"],
                            "AI1位の実着順": s_df["ai_top1_finish"].astype(int).astype(str) + "着",
                            "実際の1着馬（AI評価順位）": s_df["actual_winner"],
                            "判定": np.where(
                                s_df["top1_hit"] == 1,
                                "🎯 1着ドンピシャ",
                                np.where(
                                    s_df["top3_hit"] == 1,
                                    "◯ 本命馬券圏内(2-3着)",
                                    np.where(s_df["winner_in_ai_top3"] == 1, "△ AI上位3頭内で決着", "× 波乱・課題抽出"),
                                ),
                            ),
                        }
                    )
                    st.dataframe(
                        disp_s,
                        hide_index=True,
                        alt="結果を隠して予測した各レースのAI本命馬と実際の勝ち馬の照合明細",
                    )


# =====================================================================
# タブ1: 🏇 レース予測（即時表示ダッシュボード ＋ 選択時予測・DB即時呼び起こし対応）
# =====================================================================
def render_tab_predict(db: KeibaDB) -> None:
    active_mdl = ensure_model_ready(db)
    db_sum = db.get_db_summary()
    pred_races_df = db.get_predicted_races_list()
    saved_st_df = db.get_self_training_rounds(limit=10)

    # -----------------------------------------------------------------
    # サイト起動直後に即表示されるAI学習ステータス・サマリバー（外部Web通信ゼロ）
    # -----------------------------------------------------------------
    top_k1, top_k2, top_k3, top_k4 = st.columns(4)
    top_k1.metric("蓄積学習レース数", f"{db_sum['total_races']:,} R")
    top_k1.caption(f"重賞 {db_sum['graded_races']}R ／ 蓄積延べ {db_sum['total_rows']:,}頭")

    top_k2.metric("DB保存済レース（即時呼出）", f"{len(pred_races_df):,} R")
    top_k2.caption("再予測時はWeb取得せず約0.5秒で呼び起こし")

    top_k3.metric("現在有効なAIモデル", str(active_mdl.model_version_ or "keibaAI_0.0.1"))
    top_k3.caption(f"学習期間: 〜 `{active_mdl.train_end_date_ or '-'}` （更新ごとにバージョン自動上昇）")

    if not saved_st_df.empty:
        best_st_rows = saved_st_df[saved_st_df["adopted_as_best"]]
        ref_st = best_st_rows.iloc[0] if not best_st_rows.empty else saved_st_df.iloc[0]
        top_k4.metric("結果隠し検証 AI1位複勝率", f"{float(ref_st['top3_hit_pct']):.1f}%")
        top_k4.caption(f"1着的中 {float(ref_st['top1_hit_pct']):.1f}% ／ LogLoss {float(ref_st['final_logloss']):.4f}")
    else:
        top_k4.metric("結果隠し自己検証", "いつでも実行可能")
        top_k4.caption("下の反復トレーニングボタンで精度検証")

    # -----------------------------------------------------------------
    # レース選択バー（過去1ヶ月〜今後2ヶ月の全グレード日程を表示し、初期選択はGⅠを優先！）
    # -----------------------------------------------------------------
    with st.container(border=True):
        st.markdown("##### 🎯 予測したいレースを選択し、予算や買いたい馬券条件を指定して『予測する』を押してください")
        c_p, c_q, c_f, c_sched_btn = st.columns([1.25, 1.65, 0.75, 0.95], vertical_alignment="bottom")
        with c_p:
            preset = st.selectbox(
                "🌟 主要GⅠ・地方交流GⅠクイック選択",
                options=["（過去1ヶ月〜今後2ヶ月：全グレード一覧・GⅠ初期優先）"] + BIG_G1_PRESETS,
                index=0,
            )
        with c_q:
            init_q = "" if preset.startswith("（") else preset
            race_q = st.text_input(
                "🔍 レース名・開催場・12桁IDで検索（空欄で過去1ヶ月〜今後2ヶ月一覧）",
                value=init_q,
                placeholder="例: 東京大賞典, 有馬記念, 中山金杯, フェブラリーS …",
            )
        with c_f:
            g1_only = st.checkbox("GⅠ / JpnⅠのみ", value=bool(not preset.startswith("（")))
        with c_sched_btn:
            refresh_web_sched = st.button("🌐 最新日程をWeb取得", width="stretch")

        if refresh_web_sched:
            with st.spinner("過去1ヶ月〜今後2ヶ月の中央JRA・地方NAR全重賞・特別日程をWebから取得して更新中..."):
                try:
                    web_all = cached_search_races("", g1_only=False)
                    db.save_race_schedule_cache(web_all)
                    st.session_state["_sched_3m_synced"] = True
                    st.toast(f"最新レース日程 {len(web_all)} 件を更新しました")
                except Exception as e_sc:
                    st.warning(f"Web日程更新に失敗したためDBキャッシュを表示します: {e_sc}")

        candidates = db.get_local_race_candidates(query=race_q, g1_only=g1_only)
        if not candidates and g1_only:
            candidates = db.get_local_race_candidates(query=race_q, g1_only=False)

        # G1以外の重賞・特別がまだ日程キャッシュに未収録の場合や検索時に一度だけオンデマンド補完
        has_non_g1_in_cands = any(c.get("grade") != "G1" for c in candidates)
        if not candidates and race_q.strip():
            try:
                web_cands = search_jra_races_by_name(query=race_q, g1_only=g1_only, force_refresh=False)
                if web_cands:
                    db.save_race_schedule_cache(web_cands)
                    candidates = db.get_local_race_candidates(query=race_q, g1_only=False) or web_cands
            except Exception:
                pass
        elif (not candidates or (not g1_only and not has_non_g1_in_cands and not st.session_state.get("_sched_3m_synced"))) and not race_q.strip():
            st.session_state["_sched_3m_synced"] = True
            try:
                web_init = cached_search_races("", g1_only=False)
                if web_init:
                    db.save_race_schedule_cache(web_init)
                    candidates = db.get_local_race_candidates(query="", g1_only=g1_only) or web_init
            except Exception:
                pass

        cfg = load_autopilot_config()
        target_race = None
        target_id12 = ""
        trigger_smart_predict = False
        trigger_param_recalc = False

        if not candidates:
            st.warning("該当するレースが見つかりませんでした。『🌐 最新日程をWeb取得』を押すか別のキーワードをお試しください。")
        else:
            cand_map = {
                f"[{c.get('organizer', '中央(JRA)')}] 【{c.get('grade_label', c['grade'])}】 "
                f"{c['race_date']} {c['venue']}{c['race_no']}R 『{c['race_name']}』 "
                f"({c['surface']}{c['distance']}m) ― {c['status']}": c
                for c in candidates
            }
            lbl_list = list(cand_map.keys())

            # 初期選択は基本G1（今後開催予定の直近G1 → 直近終了G1の順）に合わせつつ、リストには過去1ヶ月〜今後2ヶ月の全レースを収録
            quick_rid = st.session_state.pop("quick_recall_race_id", None)
            default_sel_idx = 0
            if quick_rid:
                for idx_l, lbl_k in enumerate(lbl_list):
                    if str(cand_map[lbl_k]["race_id_12"]) == str(quick_rid):
                        default_sel_idx = idx_l
                        trigger_smart_predict = True
                        break
            else:
                g1_upcoming_idxs = [
                    i for i, k in enumerate(lbl_list)
                    if cand_map[k].get("grade") == "G1" and int(cand_map[k].get("days_from_today", 0)) >= 0
                ]
                g1_recent_idxs = [
                    i for i, k in enumerate(lbl_list)
                    if cand_map[k].get("grade") == "G1"
                ]
                if g1_upcoming_idxs:
                    default_sel_idx = g1_upcoming_idxs[0]
                elif g1_recent_idxs:
                    default_sel_idx = g1_recent_idxs[0]

            sel_col, bud_col, act_col = st.columns([2.75, 0.95, 1.05], vertical_alignment="bottom")
            with sel_col:
                selected_lbl = st.selectbox(
                    "🎯 予測するレース（過去1ヶ月〜今後2ヶ月・初期選択はGⅠ優先）",
                    options=lbl_list,
                    index=default_sel_idx,
                )
            target_race = cand_map[selected_lbl]
            target_id12 = str(target_race["race_id_12"])

            with bud_col:
                budget = st.number_input(
                    "💰 購入予算 (円・100円単位で完全一致配分)",
                    min_value=500,
                    max_value=1000000,
                    value=int(cfg["budget_yen"]),
                    step=500,
                )
            with act_col:
                if st.button("予測する", type="primary", icon=":material/analytics:", width="stretch"):
                    trigger_smart_predict = True

        # 選択中レースの出走馬が既にDB保存済みなら馬名候補を取得して条件指定しやすくする
        known_entrant_options: List[str] = []
        if target_id12:
            snap_pre = db.get_race_shutsuba_snapshot(target_id12)
            if snap_pre is not None and not snap_pre["shutsuba_raw_df"].empty:
                for _, sr_p in snap_pre["shutsuba_raw_df"].sort_values("horse_no").iterrows():
                    known_entrant_options.append(f"{int(sr_p['horse_no'])}番 {sr_p['horse_name']}")
            else:
                pred_pre = db.get_race_prediction(target_id12)
                if not pred_pre.empty:
                    for _, pr_p in pred_pre.sort_values("horse_no").iterrows():
                        known_entrant_options.append(f"{int(pr_p['horse_no'])}番 {pr_p['horse_name']}")

        with st.expander("🎫 買いたい馬券・軸馬・必須条件 ＆ 期待値・オッズ設定を指定する（任意）", expanded=False):
            st.caption(
                "💡 『この券種・この買い目は必ず入れたい』『この馬を軸にして軸抜けを防ぎたい』『この馬は消したい』などの条件を指定できます。合計金額は常に上の購入予算ピッタリに配分されます。"
            )
            bc1, bc2, bc3 = st.columns([1.35, 1.15, 0.95])
            all_t_types = ["単勝", "複勝", "ワイド", "馬連", "三連複"]
            with bc1:
                allowed_types_sel = st.multiselect(
                    "使用する券種（選んだ券種のみでポートフォリオを構成）",
                    options=all_t_types,
                    default=all_t_types,
                )
                if not allowed_types_sel:
                    allowed_types_sel = all_t_types
            with bc2:
                must_types_sel = st.multiselect(
                    "必ず1点以上含めたい必須券種（任意）",
                    options=allowed_types_sel,
                    default=[],
                )
            with bc3:
                single_axis_mode = st.checkbox(
                    "指定軸馬の1頭軸集中（1頭投資上限を自動解除）",
                    value=False,
                )

            hc1, hc2 = st.columns(2)
            with hc1:
                if known_entrant_options:
                    axis_picked = st.multiselect(
                        "軸にしたい馬・必ず絡めたい馬（選択、または下の欄に馬番/馬名入力）",
                        options=known_entrant_options,
                        default=[],
                        key=f"axis_ms_{target_id12}",
                    )
                else:
                    axis_picked = []
                axis_free_txt = st.text_input(
                    "軸馬・必須馬の手入力（馬番または馬名・カンマ区切り可）",
                    value="",
                    placeholder="例: 5 または フォーエバーヤング",
                    key=f"axis_txt_{target_id12}",
                )
            with hc2:
                if known_entrant_options:
                    excl_picked = st.multiselect(
                        "買い目から除外する消し馬（選択、または下の欄に馬番/馬名入力）",
                        options=known_entrant_options,
                        default=[],
                        key=f"excl_ms_{target_id12}",
                    )
                else:
                    excl_picked = []
                excl_free_txt = st.text_input(
                    "除外馬（消し馬）の手入力（馬番または馬名・カンマ区切り可）",
                    value="",
                    placeholder="例: 12, 14",
                    key=f"excl_txt_{target_id12}",
                )

            st.markdown("**📌 『この馬券だけは絶対買いたい』個別必須買い目の指定（最大2件・空欄ならAI全自動）**")
            mb_col1, mb_col2, mb_col3, mb_col4, mb_col5, mb_col6 = st.columns([0.85, 1.15, 0.9, 0.85, 1.15, 0.9], vertical_alignment="bottom")
            with mb_col1:
                mb1_type = st.selectbox("必須① 券種", options=["（指定なし）"] + all_t_types, index=0, key=f"mb1_t_{target_id12}")
            with mb_col2:
                mb1_horses = st.text_input("必須① 馬番または馬名", value="", placeholder="例: 5 または 5-8", key=f"mb1_h_{target_id12}")
            with mb_col3:
                mb1_yen = st.number_input("必須① 金額(0=自動)", 0, 1000000, 0, 100, key=f"mb1_y_{target_id12}")
            with mb_col4:
                mb2_type = st.selectbox("必須② 券種", options=["（指定なし）"] + all_t_types, index=0, key=f"mb2_t_{target_id12}")
            with mb_col5:
                mb2_horses = st.text_input("必須② 馬番または馬名", value="", placeholder="例: 5-8-11", key=f"mb2_h_{target_id12}")
            with mb_col6:
                mb2_yen = st.number_input("必須② 金額(0=自動)", 0, 1000000, 0, 100, key=f"mb2_y_{target_id12}")

            st.markdown("---")
            s2, s3, s4, s5 = st.columns([1.0, 1.0, 1.0, 1.25])
            min_ev = s2.slider("最低期待値基準 (%)", 100.0, 135.0, float(cfg["min_ev_pct"]), 1.0)
            max_horse_pct = s3.slider("1頭投資上限 (%)", 50, 100, int(round(cfg["max_horse_share"] * 100)), 5)
            default_pw = float(cfg.get("pure_weight", 0.45))
            if default_pw > 0.60:
                default_pw = 0.45
            pure_w = s4.slider("モデル比重 (残りは市場)", 0.25, 0.85, default_pw, 0.05)
            odds_mode_lbl = s5.selectbox(
                "オッズモード",
                options=["オッズ統合モード (実戦・EV算出)", "オッズ不使用モード (純実力評価)"],
                index=0 if cfg.get("odds_mode", "integrated") != "pure" else 1,
            )
            odds_mode_val = "pure" if "不使用" in odds_mode_lbl else "integrated"

    if not candidates:
        budget = int(cfg["budget_yen"])

    # 条件辞書の組み立て
    axis_tokens_all = [x.split("番 ")[0] for x in axis_picked] + ([axis_free_txt.strip()] if axis_free_txt.strip() else [])
    excl_tokens_all = [x.split("番 ")[0] for x in excl_picked] + ([excl_free_txt.strip()] if excl_free_txt.strip() else [])
    must_buy_list: List[Dict[str, Any]] = []
    for m_tp, m_hs, m_yn in ((mb1_type, mb1_horses, mb1_yen), (mb2_type, mb2_horses, mb2_yen)):
        if not str(m_tp).startswith("（") and str(m_hs).strip():
            must_buy_list.append({"ticket_type": str(m_tp), "horses": str(m_hs).strip(), "min_stake": int(m_yn)})

    bet_conditions_payload: Dict[str, Any] = {
        "allowed_ticket_types": list(allowed_types_sel),
        "must_include_ticket_types": list(must_types_sel),
        "axis_horses": axis_tokens_all,
        "exclude_horses": excl_tokens_all,
        "single_axis_strict": bool(single_axis_mode),
        "must_buy_tickets": must_buy_list,
    }
    cond_sig_str = json.dumps(bet_conditions_payload, ensure_ascii=False, sort_keys=True)

    current_state = st.session_state.get("active_gameday_state")
    cur_params = (int(budget), float(min_ev), int(max_horse_pct), float(pure_w), odds_mode_val, cond_sig_str)

    # すでに表示中の同一レースで予算・期待値基準・必須条件・オッズモードだけ変更した場合はDB再利用で即座に再計算＆再精算
    if (
        not trigger_smart_predict
        and current_state is not None
        and target_id12
        and current_state.get("selected_race_key") == target_id12
        and current_state.get("params_sig") != cur_params
    ):
        trigger_param_recalc = True

    if (trigger_smart_predict or trigger_param_recalc) and target_id12 and target_race is not None:
        prog = st.progress(
            0.0,
            text=f"『{target_race['race_name']}』の蓄積DB確認・不足データの自動補完とAI予測を実行中...",
        )
        try:
            active_mdl = ensure_model_ready(db)
            gstate = smart_sync_or_recall_and_predict(
                main_race_id=target_id12,
                db=db,
                mdl=active_mdl,
                pure_weight=float(pure_w),
                odds_mode=odds_mode_val,
                total_budget=int(budget),
                min_ev_pct=float(min_ev),
                max_horse_share=float(max_horse_pct) / 100.0,
                allowed_ticket_types=list(allowed_types_sel),
                progress_callback=lambda p, msg: prog.progress(min(max(p, 0.0), 1.0), text=msg),
                race_meta_hint=target_race,
                prefer_db_only=bool(trigger_param_recalc and not trigger_smart_predict),
                bet_conditions=bet_conditions_payload,
            )
            gstate["selected_race_key"] = target_id12
            gstate["race_id_12"] = str(gstate["main_meta"].get("race_id", target_id12))
            gstate["params_sig"] = cur_params
            st.session_state["active_gameday_state"] = gstate
            current_state = gstate
            prog.empty()
        except Exception as err:
            prog.empty()
            st.error(f"予測・データ自動取得中にエラーが発生しました: {err}")

    # 実行時のデータ取得挙動（蓄積DB再利用 or 最新データ差分更新 or 新規取得）をコンパクトに表示
    if current_state is not None:
        s_mode = str(current_state.get("sync_mode") or "")
        s_summary = str(current_state.get("sync_status_summary") or "")
        if not s_summary:
            s_summary = (
                "蓄積DBを使用しました"
                if current_state.get("data_origin") == "local_db_recalled"
                else "最新データ（オッズ等）を自動取得・更新しました"
            )
        if s_mode == "db_reused" or current_state.get("data_origin") == "local_db_recalled":
            st.caption(f":green-badge[:material/database: 蓄積DB再利用] {s_summary}")
        elif s_mode == "incremental_updated":
            st.caption(f":blue-badge[:material/sync: 最新データ自動補完] {s_summary}")
        elif s_mode == "unreleased":
            st.caption(f":orange-badge[:material/schedule: 未解禁確認] {s_summary}")
        else:
            st.caption(f":blue-badge[:material/cloud_download: 自動取得・DB蓄積] {s_summary}")

    # -----------------------------------------------------------------
    # まだレース予測を実行していない初期画面: すぐに豊富な情報（保存済レース・未予測レース学習・自己反復検証・重要ノウハウ）を表示
    # -----------------------------------------------------------------
    if current_state is None:
        if not pred_races_df.empty:
            with st.container(border=True):
                st.markdown("##### 💾 自身のDBに蓄積済みの予測レース（クリックでWeb通信なし・約0.5秒で即呼び起こし）")
                q_cols = st.columns(min(4, len(pred_races_df)))
                for idx_q, (_, prow) in enumerate(pred_races_df.head(4).iterrows()):
                    rid_q = str(prow["race_id"])
                    btn_lbl = f"⚡ {str(prow['race_date'])[:10]} {prow['venue']} 『{prow['race_name']}』"
                    if q_cols[idx_q].button(btn_lbl, width="stretch", key=f"quick_open_{rid_q}"):
                        st.session_state["quick_recall_race_id"] = rid_q
                        st.rerun()

        render_learning_and_self_training_panel(db, key_prefix="home")

        info_c1, info_c2 = st.columns([1.05, 1.15])
        with info_c1:
            with st.container(border=True):
                st.markdown("##### 🧠 現在AIが重視している予測ノウハウ（特徴量重要度 Top 12）")
                imp_list = getattr(active_mdl, "feature_importance_", None) or []
                if imp_list:
                    imp_df = pd.DataFrame(imp_list[:12]).rename(
                        columns={"label": "学習ファクター（ノウハウ）", "importance_pct": "重要度シェア(%)"}
                    )[["学習ファクター（ノウハウ）", "重要度シェア(%)"]]
                    st.dataframe(imp_df, hide_index=True, alt="AIモデルが重視している予測特徴量トップ12")
                else:
                    st.caption("特徴量重要度データはまだ記録されていません。")

        with info_c2:
            with st.container(border=True):
                st.markdown("##### 📚 直近DBに蓄積された実在レース結果（抜粋）")
                recent_cat = db.get_learned_races_catalog(real_full_only=True).head(12)
                if not recent_cat.empty:
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "開催日": recent_cat["race_date"],
                                "場所": recent_cat["venue"],
                                "R": recent_cat["race_no"].astype(int).astype(str) + "R",
                                "レース名": recent_cat["race_name"],
                                "格": recent_cat["grade"].where(recent_cat["grade"] != "NONE", recent_cat["race_class"]),
                                "1着馬": recent_cat["winner_name"],
                                "1着騎手": recent_cat["winner_jockey"],
                            }
                        ),
                        hide_index=True,
                        alt="直近で学習DBに蓄積された実在過去レース一覧",
                    )
                else:
                    st.caption("『📥 予測しなかった過去レースを自動収集して学ぶ』からいつでも追加できます。")
        return

    # 予測結果表示中も、ワンクリックで初期ダッシュボードへ戻ったり未予測レース学習・自己反復トレーニングを開けるように配置
    with st.expander("▼ 🧠 予測させなかった過去レースを学ぶ ／ 結果隠し自己反復トレーニングを開く", expanded=False):
        if st.button("🏠 初期ダッシュボード表示へ戻す", key="back_to_home_dashboard"):
            st.session_state.pop("active_gameday_state", None)
            st.rerun()
        render_learning_and_self_training_panel(db, key_prefix="in_pred")

    meta = current_state["main_meta"]
    rel = current_state["release_schedule"]
    anom = current_state["anomaly_report"]
    intel = current_state["web_intel"]
    bundle = current_state["main_bundle"]
    auto_rev = current_state["auto_review_result"]
    day_cards = current_state["day_race_cards"]
    is_unreleased_entry = bool(current_state.get("is_unreleased_entry", False)) or (bundle is None)

    grade_disp = meta.get("grade_label") or meta.get("grade", "")
    course_disp = meta.get("course_detail") or f"{meta['surface']}{int(meta['distance'])}m"
    org_disp = meta.get("organizer") or "中央競馬 (JRA)"
    raw_cond_disp = meta.get("raw_track_condition") or meta.get("track_condition", "未発表")
    weather_disp = meta.get("weather") or "未発表"

    st.markdown(
        f"### 🏁 {meta['race_date']} {meta['venue']}{int(meta['race_no'])}R "
        f"**{meta['race_name']}** （{grade_disp}・{course_disp}・{meta.get('post_time', '15:40')}発走）"
    )

    # -----------------------------------------------------------------
    # 0. レース・コース・最新取得状況の確認パネル（最新データ取得の可視化）
    # -----------------------------------------------------------------
    with st.container(border=True):
        st.markdown("##### 📋 取得レース・コース情報 ＆ データ反映ステータス")
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.markdown(
            f"**主催・開催場**\n\n{org_disp} ／ **{meta['venue']} {int(meta['race_no'])}R**"
        )
        rc2.markdown(
            f"**コース・発走時刻**\n\n**{course_disp}** ／ **{meta.get('post_time', '15:40')} 発走**"
        )
        cond_note = (
            f"天候: **{weather_disp}** ／ 馬場: **{raw_cond_disp}**"
            if raw_cond_disp != "未発表"
            else f"天候: **{weather_disp}** ／ 馬場: **未発表** *(良想定で推論)*"
        )
        rc3.markdown(f"**天候・馬場状態**\n\n{cond_note}")

        if is_unreleased_entry:
            rc4.markdown(
                f"**データ取得状況**\n\n特別登録未解禁\n*(確認: `{current_state.get('synced_at', '-')}`)*"
            )
        else:
            f_sz = int(meta.get("field_size", len(bundle["horse_table"])))
            draw_st = "仮番(枠順未確定)" if meta.get("is_pre_draw") else "枠順・馬番確定済"
            wt_cnt = int(meta.get("measured_weight_count", 0))
            wt_st = (
                f"当日馬体重 測定済({wt_cnt}/{f_sz}頭)"
                if meta.get("has_measured_weight")
                else "当日馬体重 未発表(前走体重参照)"
            )
            origin_disp = (bundle.get("web_fetch_meta") or {}).get("data_origin") or f"取得: {current_state.get('synced_at', '-')}"
            rc4.markdown(
                f"**出走頭数・データ呼び出し元**\n\n"
                f"**{f_sz}頭**（{draw_st}） ／ {wt_st}\n\n"
                f"`{meta.get('odds_source', '-')}` ｜ {origin_disp}"
            )

    # -----------------------------------------------------------------
    # 1. 未解禁情報の伝達・解禁日案内 ＆ 当日他レース解析を踏まえたおすすめの再予測時刻
    # -----------------------------------------------------------------
    if not rel["is_race_finished"]:
        if not rel["is_all_ready"]:
            lead_title = (
                "**⚠️ まだ出走予定馬（特別登録）の段階から未解禁のため、現時点では予測を実行できません：**"
                if is_unreleased_entry
                else "**⚠️ 現在まだ解禁されていない予測情報があります（現在は取得済の最新データ＋暫定値で予測中）：**"
            )
            lines_md = [lead_title]
            for u_it in rel["unreleased_items"]:
                lines_md.append(f"- **{u_it['item']}**: {u_it['status']} ➔ **解禁予定: `{u_it['release_at']}`**")
            st.warning("\n".join(lines_md))

            other_cnt = int(rel.get("total_other_same_day", 0))
            prec_tot = int(rel.get("total_prec_flat", 0))
            prec_done = int(rel.get("finished_prec_flat", 0))
            same_surf_tot = int(rel.get("same_surf_prec_total", 0))
            same_surf_done = int(rel.get("same_surf_prec_finished", 0))
            other_race_summary = (
                f"当日の{meta['venue']}競馬場には他に **{other_cnt}レース**（先行平地 **{prec_tot}R**／解析済 **{prec_done}R**"
                + (f"、うち同コース{meta['surface']} **{same_surf_done}/{same_surf_tot}R**" if same_surf_tot > 0 else "")
                + "）があります。"
                if prec_tot > 0
                else "本レースは当日の1Rのため先行レースはありません。"
            )
            milestones_md = "\n".join(
                f"- **{m['label']}**: `{m['timing']}` — {m['reason']}"
                for m in rel.get("repredict_milestones", [])
            )
            st.info(
                f"⏰ **おすすめの再度予測（最終予測）ベスト時間**: **`{rel['best_repredict_window']}`**\n\n"
                f"{other_race_summary}\n\n"
                f"{milestones_md}\n\n"
                f"💡 『🤖 自動運転・成績』タブで自動運転をONにしておけば、**`{rel['autopilot_predict_at']}`** に自動で最新取得・当日他レース解析・最終予測まで完了します。"
            )
        else:
            st.success(
                f"✅ **出走枠順・確定騎手・当日馬体重・当日先行レース（1R〜{max(int(meta['race_no'])-1, 1)}R）まですべて解禁・反映済の最終予測です！**"
            )

    if is_unreleased_entry:
        with st.expander("▼ 📅 全項目の解禁スケジュール一覧を見る", expanded=True):
            st.dataframe(
                pd.DataFrame(rel["all_items"])[["item", "status", "release_at"]].rename(
                    columns={"item": "項目", "status": "現在の状態", "release_at": "解禁日時目安"}
                ),
                hide_index=True,
                alt="未解禁レースの全項目解禁スケジュール一覧",
            )
        articles = intel.get("articles", [])
        if articles:
            with st.expander("▼ 🌐 レース関連の最新ニュースを見る", expanded=False):
                for art in articles:
                    st.markdown(f"- [{art['title']}]({art['url']}) `{art.get('source', '')}` *({art['published']})*")
        return

    ht = bundle["horse_table"]

    # -----------------------------------------------------------------
    # 2. 当日の馬場・先行レース解析の要点
    # -----------------------------------------------------------------
    alert_summary = " ／ ".join(anom.get("alerts", []))
    kw_summary = (" ｜ 🌐Web報道: " + "・".join(intel["keyword_signals"])) if intel.get("keyword_signals") else ""
    st.info(f"**🧭 当日馬場・他レース解析**: {alert_summary}{kw_summary}")

    # -----------------------------------------------------------------
    # 3. 予測上位馬サマリ ＆ 推奨買い目（メイン出力）
    # -----------------------------------------------------------------
    col_top, col_bet = st.columns([1.15, 1.0])

    with col_top:
        st.markdown("#### 🎯 AI予測 上位注目馬")
        top_df = ht.sort_values("final_win_prob", ascending=False).head(6).copy()
        top_wt_col = (
            top_df["weight_display"]
            if "weight_display" in top_df.columns
            else pd.Series(
                [_format_weight_pair(w, d) for w, d in zip(top_df["horse_weight"], top_df["weight_diff"])],
                index=top_df.index,
            )
        )
        top_pos_reason = (
            top_df["positive_reasons_summary"].fillna("総合指数上位")
            if "positive_reasons_summary" in top_df.columns
            else pd.Series(["総合指数上位"] * len(top_df), index=top_df.index)
        )
        top_cond_col = (
            top_df["condition_badge"].fillna("⚪ B (標準)")
            if "condition_badge" in top_df.columns
            else pd.Series(["⚪ B (標準)"] * len(top_df), index=top_df.index)
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "馬番": top_df["horse_no"].astype(int),
                    "馬名": top_df["horse_name"],
                    "騎手": top_df["jockey"],
                    "当日状態": top_cond_col,
                    "馬体重": top_wt_col,
                    "オッズ": top_df["win_odds"].round(1),
                    "推定勝率": (top_df["final_win_prob"] * 100).round(1).astype(str) + "%",
                    "3着内率": (top_df["final_top3_prob"] * 100).round(1).astype(str) + "%",
                    "単勝EV": top_df["win_ev"].round(0).astype(int).astype(str) + "%",
                    "判定": top_df["divergence_flag"],
                    "主な高評価根拠": top_pos_reason,
                }
            ),
            column_config={
                "馬番": st.column_config.NumberColumn(pinned=True),
                "馬名": st.column_config.TextColumn(pinned=True),
            },
            hide_index=True,
            alt="AI予測の上位注目馬6頭と当日コンディション・勝率・期待値・主要評価根拠",
        )

    with col_bet:
        rec_lvl = str(bundle.get("recommendation_level") or "推奨（期待値基準クリア）")
        is_caution = bool(bundle.get("is_low_ev_caution", False))
        caution_msg = str(bundle.get("caution_message") or bundle.get("pass_reason") or "")
        rec_badge_md = (
            f":orange-badge[:material/warning: {rec_lvl}]"
            if is_caution
            else f":green-badge[:material/verified: {rec_lvl}]"
        )
        st.markdown(f"#### 💰 推奨買い目（軸一貫・予算完全一致） {rec_badge_md}")

        bets_df = bundle["bets_df"]
        if bets_df.empty:
            st.warning(caution_msg or "出走頭数不足等のため買い目を生成できませんでした。")
        else:
            if is_caution and caution_msg:
                st.warning(caution_msg)
            axis_sum_txt = str(bundle.get("axis_summary") or "")
            if axis_sum_txt:
                st.caption(f"🎯 **軸馬構成（軸抜け防止）**: {axis_sum_txt}")
            max_ev_disp = float(bundle.get("max_candidate_ev_pct", bets_df["expected_value"].max()))
            tgt_b100 = int(bundle.get("target_budget_100", (int(budget) // 100) * 100))
            st.caption(
                f"合計 **{bundle['total_spent']:,}円** / 指定予算 **{tgt_b100:,}円** "
                f"（{len(bets_df)}点 ／ 加重期待値 **{bundle['portfolio_ev_pct']:.1f}%** ／ 最大EV **{max_ev_disp:.1f}%**）"
            )
            short_bet_r = (
                bets_df["short_reason"].fillna("相対評価・効率上位選定")
                if "short_reason" in bets_df.columns
                else pd.Series(["相対評価・効率上位選定"] * len(bets_df), index=bets_df.index)
            )

            # 確定済みレースでは各買い目の実際の的中・払戻明細をその場で結合して透明化
            disp_bet_dict: Dict[str, Any] = {
                "券種": bets_df["ticket_type"],
                "買い目": bets_df["selection_names"],
                "的中率": (bets_df["est_prob"] * 100).round(1).astype(str) + "%",
                "想定オッズ": bets_df["est_odds"],
                "EV": bets_df["expected_value"].round(0).astype(int).astype(str) + "%",
                "金額(円)": bets_df["stake"],
            }
            if auto_rev is not None and auto_rev.get("settled_bets") is not None and not auto_rev["settled_bets"].empty:
                sb_df = auto_rev["settled_bets"].reset_index(drop=True)
                if len(sb_df) == len(bets_df):
                    disp_bet_dict["精算結果"] = [
                        f"🎯 的中 (+{int(p_amt or 0):,}円)" if int(h_fl or 0) == 1 else "不的中 (0円)"
                        for h_fl, p_amt in zip(sb_df["hit_flag"].fillna(0), sb_df["payout_amount"].fillna(0))
                    ]
            disp_bet_dict["選定理由要約"] = short_bet_r

            st.dataframe(
                pd.DataFrame(disp_bet_dict),
                hide_index=True,
                alt="軸一貫と予算完全一致に基づく推奨買い目一覧と精算結果・選定要約",
            )

    # -----------------------------------------------------------------
    # 3-B. 要件3: オンデマンド根拠深掘りUI（なぜその馬・なぜその買い目と資金配分か）
    # -----------------------------------------------------------------
    with st.expander(
        "💡 なぜこの馬・この買い目を選んだのか？（AI予測根拠・市場オッズとのギャップ・券種＆資金配分理由を見る）",
        expanded=False,
    ):
        why_mode = st.segmented_control(
            "根拠の表示対象",
            options=[
                "両方まとめて見る",
                "🐎 馬ごとの評価根拠（SHAP寄与・市場ギャップ）",
                "🎫 買い目・資金配分の選択理由",
            ],
            default="両方まとめて見る",
            key=f"why_mode_{meta['race_id']}",
        )

        ht_by_prob = ht.sort_values("final_win_prob", ascending=False).reset_index(drop=True)

        if why_mode in ("両方まとめて見る", "🐎 馬ごとの評価根拠（SHAP寄与・市場ギャップ）", None):
            st.markdown("##### 🐎 馬ごとのAI評価根拠（プラス要因・マイナス要因・市場人気とのギャップ）")
            wh_c1, wh_c2 = st.columns([1.8, 1.0], vertical_alignment="bottom")
            horse_opts = ht_by_prob["horse_no"].astype(int).tolist()
            h_row_by_no = {int(r["horse_no"]): r for _, r in ht_by_prob.iterrows()}
            h_rank_by_no = {int(r["horse_no"]): i + 1 for i, (_, r) in enumerate(ht_by_prob.iterrows())}
            with wh_c1:
                picked_why_hno = st.selectbox(
                    "詳しく根拠を聞く馬を選択（初期表示はAI予測1位）",
                    options=horse_opts,
                    index=0,
                    format_func=lambda hn: (
                        f"AI {h_rank_by_no[hn]}位｜{hn}番 {h_row_by_no[hn]['horse_name']} "
                        f"（最終勝率 {float(h_row_by_no[hn]['final_win_prob'])*100:.1f}%・単勝{float(h_row_by_no[hn]['win_odds']):.1f}倍 "
                        f"{h_row_by_no[hn].get('divergence_flag') or ''}）"
                    ),
                    key=f"why_horse_pick_{meta['race_id']}",
                )
            with wh_c2:
                compare_top3_why = st.checkbox(
                    "AI上位3頭を並べて比較する",
                    value=False,
                    key=f"why_top3_cmp_{meta['race_id']}",
                )

            target_hnos_to_explain = horse_opts[:3] if compare_top3_why else [int(picked_why_hno)]
            for exp_hno in target_hnos_to_explain:
                hr = h_row_by_no[int(exp_hno)]
                rk_i = h_rank_by_no[int(exp_hno)]
                with st.container(border=True):
                    st.markdown(
                        f"**AI評価 {rk_i}位：{int(hr['horse_no'])}番 {hr['horse_name']}**（騎手: {hr['jockey']}） ― "
                        f"純モデル勝率 **`{float(hr['pure_win_prob'])*100:.1f}%`** ／ "
                        f"市場推定勝率 **`{float(hr['shin_win_prob'])*100:.1f}%`**（単勝 {float(hr['win_odds']):.1f}倍） ➔ "
                        f"統合勝率 **`{float(hr['final_win_prob'])*100:.1f}%`**・3着内率 **`{float(hr['final_top3_prob'])*100:.1f}%`**"
                    )
                    gap_msg = str(hr.get("market_gap_explanation") or "")
                    if gap_msg:
                        st.info(f"📊 **市場オッズとのギャップ診断**: {gap_msg}")

                    shap_obj: Dict[str, Any] = {"positives": [], "negatives": []}
                    raw_sh_json = hr.get("shap_reasons_json")
                    if raw_sh_json and isinstance(raw_sh_json, str):
                        try:
                            shap_obj = json.loads(raw_sh_json)
                        except Exception:
                            shap_obj = {"positives": [], "negatives": []}

                    pos_items = shap_obj.get("positives") or []
                    neg_items = shap_obj.get("negatives") or []
                    p_col, n_col = st.columns(2)
                    with p_col:
                        st.markdown("**➕ 予測確率を押し上げた主要プラス要因（上位最大5項目）**")
                        if pos_items:
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "プラス評価ファクター": it["factor"],
                                            "押し上げ寄与度": f"+{float(it['impact']):.3f}",
                                            "影響度": it.get("strength", "中"),
                                        }
                                        for it in pos_items
                                    ]
                                ),
                                hide_index=True,
                                alt=f"{hr['horse_name']}の勝率を押し上げたプラス要因一覧",
                            )
                        else:
                            st.caption(str(hr.get("positive_reasons_summary") or "突出した単一要因はなく総合バランスで評価"))
                    with n_col:
                        st.markdown("**➖ マイナス評価・割引要因**")
                        if neg_items:
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "懸念・割引ファクター": it["factor"],
                                            "引き下げ寄与度": f"{float(it['impact']):.3f}",
                                            "注意度": it.get("severity", "注意"),
                                        }
                                        for it in neg_items
                                    ]
                                ),
                                hide_index=True,
                                alt=f"{hr['horse_name']}の勝率を引き下げたマイナス要因一覧",
                            )
                        else:
                            st.caption("✅ レース平均を下回る大きなマイナス割引材料はありません。")

        if why_mode in ("両方まとめて見る", "🎫 買い目・資金配分の選択理由", None):
            st.markdown("##### 🎫 提案馬券・資金配分の選択理由（なぜこの券種・なぜこの金額か）")
            if bundle["bets_df"].empty:
                st.warning(str(bundle.get("caution_message") or bundle.get("pass_reason") or "対象買い目がありません。"))
            else:
                if bundle.get("is_low_ev_caution") and bundle.get("caution_message"):
                    st.warning(str(bundle["caution_message"]))
                b_explain_df = bundle["bets_df"].reset_index(drop=True)
                b_pick_opts = [-1] + list(range(len(b_explain_df)))
                picked_b_idx = st.selectbox(
                    "理由を確認する買い目を選択",
                    options=b_pick_opts,
                    index=0,
                    format_func=lambda bi: (
                        f"すべての推奨買い目（計 {len(b_explain_df)} 点）の理由を一覧表示"
                        if bi == -1
                        else (
                            f"{bi+1}点目: 【{b_explain_df.iloc[bi]['ticket_type']}】 {b_explain_df.iloc[bi]['selection_names']} "
                            f"（{int(b_explain_df.iloc[bi]['stake']):,}円 ／ EV {float(b_explain_df.iloc[bi]['expected_value']):.0f}%）"
                        )
                    ),
                    key=f"why_bet_pick_{meta['race_id']}",
                )
                target_b_indices = list(range(len(b_explain_df))) if picked_b_idx == -1 else [int(picked_b_idx)]
                for b_i in target_b_indices:
                    br = b_explain_df.iloc[b_i]
                    with st.container(border=True):
                        st.markdown(
                            f"**{b_i+1}点目：【{br['ticket_type']}】 {br['selection_names']}** ｜ "
                            f"投資額 **`{int(br['stake']):,}円`** （想定的中率 **`{float(br['est_prob'])*100:.2f}%`** × "
                            f"想定オッズ **`{br['est_odds']}倍`** ＝ 期待値 **`{float(br['expected_value']):.1f}%`**）"
                        )
                        st.markdown(f"- 🎯 **なぜこの券種か**: {br.get('ticket_reason') or br.get('short_reason') or '期待値基準クリアのため選定'}")
                        st.markdown(f"- ⚖️ **なぜこの資金配分か**: {br.get('stake_reason') or 'Fractional Kellyと1頭上限ルールに基づき配分'}")

                exp_dict = bundle.get("horse_exposure") or {}
                if exp_dict:
                    exp_rows = [
                        {
                            "対象馬": k_lbl,
                            "関連買い目点数": f"{v_d['ticket_count']} 点",
                            "関連投資合計(円)": int(v_d["exposure_yen"]),
                            "総予算に対する依存度(%)": float(v_d["share_of_budget_pct"]),
                            "上限ルール判定": f"✅ 上限{max_horse_pct}%以内",
                        }
                        for k_lbl, v_d in exp_dict.items()
                    ]
                    st.caption("**馬別の資金依存度チェック（特定1頭への過集中防止確認）**")
                    st.dataframe(
                        pd.DataFrame(exp_rows).sort_values("関連投資合計(円)", ascending=False),
                        hide_index=True,
                        alt="推奨ポートフォリオにおける各馬の関連投資金額と予算依存度一覧",
                    )

    # 既にレース結果が確定している場合は自動で結果＆振り返り結論も簡潔に表示
    if auto_rev is not None:
        rev = auto_rev["review"]
        st.success(
            f"🏁 **確定結果（自動精算済）**: 🥇1着 **{rev['first_name']}**({rev['first_no']}番) → "
            f"🥈2着 **{rev['second_name']}**({rev['second_no']}番) → 🥉3着 **{rev['third_name']}**({rev['third_no']}番) ｜ "
            f"投資 `{int(rev['total_stake']):,}円` → 払戻 `{int(rev['total_payout']):,}円` "
            f"（純損益 **`{int(rev['net_profit']):+,}円`** / ROI **`{float(rev['roi_pct']):.1f}%`**）"
        )
        st.caption("🧠 **自動要因分析**: " + rev["error_analysis_summary"].replace("\n", " ／ "))

    # -----------------------------------------------------------------
    # 4. 出馬表・取得レース情報 全頭確認テーブル（馬番順で最新取得データをいつでも目視チェック可能）
    # -----------------------------------------------------------------
    st.markdown("#### 🐎 出馬表・最新取得データ確認一覧（全出走馬）")
    order_choice = st.segmented_control(
        "出馬表の並び順",
        options=["馬番順（公式出馬表順）", "AI推定勝率順"],
        default="馬番順（公式出馬表順）",
        label_visibility="collapsed",
    )
    if order_choice == "AI推定勝率順":
        entry_ht = ht.sort_values("final_win_prob", ascending=False).copy()
    else:
        entry_ht = ht.sort_values("horse_no", ascending=True).copy()

    wt_series = (
        entry_ht["weight_display"]
        if "weight_display" in entry_ht.columns
        else pd.Series(
            [_format_weight_pair(w, d) for w, d in zip(entry_ht["horse_weight"], entry_ht["weight_diff"])],
            index=entry_ht.index,
        )
    )
    tr_series = (
        entry_ht["affiliation_trainer"]
        if "affiliation_trainer" in entry_ht.columns
        else entry_ht["trainer"]
    )
    pop_series = (
        entry_ht["current_pop"].fillna(entry_ht["win_odds"].rank(method="min")).astype(int)
        if "current_pop" in entry_ht.columns
        else entry_ht["win_odds"].rank(method="min").astype(int)
    )
    ai_rank_map = dict(
        zip(
            ht.sort_values("final_win_prob", ascending=False)["horse_no"].astype(int),
            range(1, len(ht) + 1),
        )
    )

    tw_series = (
        entry_ht["training_weight_disp"].fillna("未発表/対象外")
        if "training_weight_disp" in entry_ht.columns
        else pd.Series(["未発表/対象外"] * len(entry_ht), index=entry_ht.index)
    )
    past_wt_series = (
        entry_ht["past_weight_profile_disp"].fillna("-")
        if "past_weight_profile_disp" in entry_ht.columns
        else pd.Series(["-"] * len(entry_ht), index=entry_ht.index)
    )
    cond_badge_series = (
        entry_ht["condition_badge"].fillna("⚪ B (標準)")
        if "condition_badge" in entry_ht.columns
        else pd.Series(["⚪ B (標準)"] * len(entry_ht), index=entry_ht.index)
    )
    cond_reason_series = (
        entry_ht["condition_reason"].fillna("-")
        if "condition_reason" in entry_ht.columns
        else pd.Series(["-"] * len(entry_ht), index=entry_ht.index)
    )

    st.dataframe(
        pd.DataFrame(
            {
                "枠": entry_ht["bracket_no"].astype(int),
                "馬番": entry_ht["horse_no"].astype(int),
                "馬名": entry_ht["horse_name"],
                "性齢": entry_ht["sex"] + entry_ht["age"].astype(int).astype(str),
                "斤量": entry_ht["impost"].round(1),
                "騎手": entry_ht["jockey"],
                "所属・厩舎": tr_series,
                "①調教後体重": tw_series,
                "②当日馬体重(増減)": wt_series,
                "過去走体重(好走ベスト)": past_wt_series,
                "当日コンディション": cond_badge_series,
                "単勝オッズ": entry_ht["win_odds"].round(1),
                "人気": pop_series.astype(str) + "人気",
                "AI順位": entry_ht["horse_no"].astype(int).map(ai_rank_map).astype(str) + "位",
                "最終勝率(%)": (entry_ht["final_win_prob"] * 100).round(1),
                "3着内率(%)": (entry_ht["final_top3_prob"] * 100).round(1),
                "単勝EV(%)": entry_ht["win_ev"].round(1),
                "妙味判定": entry_ht["divergence_flag"],
                "当日状態・馬体重診断": cond_reason_series,
            }
        ),
        column_config={
            "馬番": st.column_config.NumberColumn(pinned=True),
            "馬名": st.column_config.TextColumn(pinned=True),
        },
        hide_index=True,
        alt="全出走馬の事前2回計測馬体重・過去走ベスト馬体重・当日コンディション・オッズ・AI予測一覧",
    )

    # -----------------------------------------------------------------
    # 4-B. 出走馬の過去戦績 ＆ 騎手の「勝ち馬タイプ」・人馬相性分析
    # -----------------------------------------------------------------
    st.markdown("#### 🔍 出走馬の過去戦績 ＆ 騎手の「勝ち馬タイプ」・人馬相性分析")
    st.caption(
        "各馬が過去にどんなレースに出てどんな結果を残したか、および各騎手が過去に勝ったレースでどんなタイプの馬（逃げ・先行 vs 差し・追込、人気傾向、馬体重など）に乗っていたかをAIが学習・集計しています。表の行をクリックすると下に全過去レースと騎手の勝鞍一覧を表示します。"
    )

    hj_profiles = current_state.get("horse_jockey_profiles")
    if not hj_profiles or not isinstance(hj_profiles, dict) or hj_profiles.get("summary_df") is None:
        hj_profiles = build_entrants_horse_and_jockey_profiles(
            shutsuba_raw_df=ht,
            integrated_horse_table=ht,
            past_history_df=db.load_all_results(),
            target_date=str(meta["race_date"]),
            target_surface=str(meta["surface"]),
        )

    hj_sum_df = hj_profiles.get("summary_df", pd.DataFrame())
    hj_details = hj_profiles.get("details_by_horse_no", {})

    if not hj_sum_df.empty and hj_details:
        if order_choice == "AI推定勝率順":
            ai_order_hnos = ht.sort_values("final_win_prob", ascending=False)["horse_no"].astype(int).tolist()
            order_idx_map = {h_n: i for i, h_n in enumerate(ai_order_hnos)}
            hj_disp_df = (
                hj_sum_df.assign(_rk=hj_sum_df["馬番"].astype(int).map(order_idx_map))
                .sort_values("_rk")
                .drop(columns=["_rk"])
                .reset_index(drop=True)
            )
        else:
            hj_disp_df = hj_sum_df.sort_values("馬番", ascending=True).reset_index(drop=True)

        hj_sel_evt = st.dataframe(
            hj_disp_df,
            column_config={
                "馬番": st.column_config.NumberColumn(pinned=True),
                "馬名": st.column_config.TextColumn(pinned=True),
            },
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"hj_profile_table_{meta['race_id']}",
            alt="出走各馬の過去戦績・脚質タイプと騎手の勝ち馬傾向・人馬相性一覧",
        )

        top1_hno = int(ht.sort_values("final_win_prob", ascending=False).iloc[0]["horse_no"])
        clicked_hno = None
        if hj_sel_evt and getattr(hj_sel_evt, "selection", None) and hj_sel_evt.selection.rows:
            sel_row_idx = int(hj_sel_evt.selection.rows[0])
            if 0 <= sel_row_idx < len(hj_disp_df):
                clicked_hno = int(hj_disp_df.iloc[sel_row_idx]["馬番"])

        ordered_hnos_for_pick = [int(x) for x in hj_disp_df["馬番"].tolist() if int(x) in hj_details]
        default_pick_hno = clicked_hno if (clicked_hno in ordered_hnos_for_pick) else (
            top1_hno if top1_hno in ordered_hnos_for_pick else ordered_hnos_for_pick[0]
        )

        ctrl_c1, ctrl_c2 = st.columns([1.15, 1.35], vertical_alignment="bottom")
        with ctrl_c1:
            if clicked_hno is not None:
                active_hno = clicked_hno
                det_tmp = hj_details[active_hno]
                st.markdown(
                    f"**選択中（表クリック）**: **{active_hno}番 {det_tmp['horse_name']}** × **{det_tmp['jockey']}** 騎手"
                )
            else:
                active_hno = st.selectbox(
                    "詳細履歴を確認する馬・騎手ペア（上の表の行クリックでも切替できます）",
                    options=ordered_hnos_for_pick,
                    index=ordered_hnos_for_pick.index(default_pick_hno),
                    format_func=lambda hn: (
                        f"{hn}番 {hj_details[hn]['horse_name']} × {hj_details[hn]['jockey']} "
                        f"（AI {hj_details[hn]['ai_rank']}位 ／ {hj_details[hn]['compat_badge']}）"
                    ),
                    key=f"hj_pick_select_{meta['race_id']}",
                )
        with ctrl_c2:
            detail_view_mode = st.segmented_control(
                "過去レース表示モード",
                options=[
                    "馬の過去走 ＆ 騎手の勝鞍を両方表示",
                    "馬の過去レース全履歴",
                    "騎手が勝ったレース一覧",
                    "騎手の直近騎乗（全着順）",
                ],
                default="馬の過去走 ＆ 騎手の勝鞍を両方表示",
                key=f"hj_view_mode_{meta['race_id']}",
            )

        det = hj_details[int(active_hno)]
        j_st = det["jockey_stats"]

        with st.container(border=True):
            st.markdown(
                f"##### 🔎 {det['horse_no']}番 **{det['horse_name']}** × **{det['jockey']}** 騎手 "
                f"（AI予測 **{det['ai_rank']}位** ｜ 相性診断: **{det['compat_badge']}**）"
            )
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("馬の過去通算成績", det["record_str"].split(" (")[0])
            p1.caption(f"{det['major_ach']} ｜ コース適性: {det['surf_apt_str']}")

            p2.metric("馬の脚質・平均馬格", det["horse_style_summary"].split(" (")[0])
            p2.caption(det["horse_style_summary"])

            p3.metric("人馬コンビ過去実績", det["combo_str"])
            p3.caption(f"直近3走: {det['recent3_str']}")

            p4.metric(
                "騎手の勝鞍脚質バランス",
                f"先行 {j_st['front_win_pct']:.0f}% : 差し {j_st['closer_win_pct']:.0f}%",
            )
            p4.caption(f"分析勝鞍 {j_st['wins_analyzed']}勝 ｜ {det['jockey_phys_tag']} ｜ 平均{j_st['avg_win_pop']:.1f}人気")

            show_horse_tb = detail_view_mode in ("馬の過去走 ＆ 騎手の勝鞍を両方表示", "馬の過去レース全履歴", None)
            show_jwin_tb = detail_view_mode in ("馬の過去走 ＆ 騎手の勝鞍を両方表示", "騎手が勝ったレース一覧", None)
            show_jrec_tb = detail_view_mode == "騎手の直近騎乗（全着順）"

            if show_horse_tb:
                st.markdown(f"**🐎 {det['horse_name']} が過去に出走したレースと結果（全 {len(det['horse_runs_df'])} 走）**")
                if det["horse_runs_df"].empty:
                    st.info(f"{det['horse_name']} の過去出走履歴データはありません（新馬・初出走等）。")
                else:
                    st.dataframe(
                        det["horse_runs_df"],
                        hide_index=True,
                        alt=f"{det['horse_name']}の過去出走レース名・条件・人気・着順・脚質一覧",
                    )

            if show_jwin_tb:
                st.markdown(
                    f"**🏆 {det['jockey']} 騎手が過去に勝ったレースと騎乗馬タイプ（分析勝鞍 {j_st['wins_analyzed']} 勝）**"
                )
                if j_st["wins_analyzed"] > 0:
                    st.caption(
                        f"💡 **勝ち馬タイプ内訳**: 逃げ **{j_st['nige_wins']}勝** ・ 先行 **{j_st['senko_wins']}勝** "
                        f"（前目押し切り計 **{j_st['front_win_pct']:.1f}%**） ／ "
                        f"差し **{j_st['sashi_wins']}勝** ・ 追込 **{j_st['oikomi_wins']}勝** "
                        f"（差し・追込計 **{j_st['closer_win_pct']:.1f}%**） ｜ "
                        f"1〜2番人気での勝利 **{j_st['fav12_win_pct']:.0f}%** ・ 4番人気以下での穴勝利 **{j_st['ana4_win_pct']:.0f}%** ｜ "
                        f"勝ち馬の平均馬体重 **{j_st['avg_win_weight']:.0f}kg**（ダート勝鞍比率 {j_st['dirt_win_pct']:.0f}%）"
                    )
                    st.dataframe(
                        det["jockey_wins_df"],
                        hide_index=True,
                        alt=f"{det['jockey']}騎手が1着で勝たせたレースと勝ち馬の脚質・馬体重・人気一覧",
                    )
                else:
                    st.info(f"{det['jockey']} 騎手の対象日以前の勝鞍データはまだありません。")

            if show_jrec_tb:
                st.markdown(f"**🏇 {det['jockey']} 騎手の過去・直近騎乗履歴（全着順）**")
                st.caption(det["jockey_recent_summary"])
                if det["jockey_recent_df"].empty:
                    st.info(f"{det['jockey']} 騎手の直近騎乗履歴データはありません。")
                else:
                    st.dataframe(
                        det["jockey_recent_df"],
                        hide_index=True,
                        alt=f"{det['jockey']}騎手の直近騎乗レースと騎乗馬・着順・脚質一覧",
                    )

    # -----------------------------------------------------------------
    # 5. 補足詳細データ（情報解禁チェックリスト ＆ 当日他レース1R〜12R一覧）
    # -----------------------------------------------------------------
    with st.expander("▼ 📅 情報解禁チェックリスト ＆ 純モデル勝率・市場勝率の内訳を見る", expanded=False):
        st.markdown("**情報解禁チェックリスト**")
        st.dataframe(
            pd.DataFrame(rel["all_items"])[["item", "status", "release_at"]].rename(
                columns={"item": "項目", "status": "現在の状態", "release_at": "解禁日時目安"}
            ),
            hide_index=True,
            alt="各予測要素の解禁状況チェックリスト",
        )

        st.markdown("**純能力モデル勝率 vs 市場オッズ勝率（Shinモデル）内訳**")
        detail_ht = ht.sort_values("final_win_prob", ascending=False)
        st.dataframe(
            pd.DataFrame(
                {
                    "馬番": detail_ht["horse_no"].astype(int),
                    "馬名": detail_ht["horse_name"],
                    "純モデル勝率(%)": (detail_ht["pure_win_prob"] * 100).round(1),
                    "市場勝率[Shin](%)": (detail_ht["shin_win_prob"] * 100).round(1),
                    "統合最終勝率(%)": (detail_ht["final_win_prob"] * 100).round(1),
                    "複勝EV(%)": detail_ht["place_ev"].round(1),
                }
            ),
            hide_index=True,
            alt="純モデル勝率と市場推定勝率の比較表",
        )

    with st.expander(
        f"▼ 🏟️ 当日の他レース（{meta['venue']} 1R〜12R）予測＆結果・馬場推移グラフ・ネット記事を見る",
        expanded=False,
    ):
        board_rows = [
            {
                "R": f"{c['race_no']}R",
                "発走": c.get("post_time", ""),
                "レース名": c["race_name"],
                "コース": f"{c['surface']}{c['distance']}m",
                "馬場": c["track_condition"],
                "AI予測1位": c["pred_top1"],
                "確定1着": c["actual_1st"],
                "確定2着": c["actual_2nd"],
                "確定3着": c["actual_3rd"],
                "馬場メモ": c["race_note"],
            }
            for c in day_cards
        ]
        st.dataframe(pd.DataFrame(board_rows), hide_index=True, alt="当日同会場1Rから12Rの予測と確定結果一覧")

        tdf = anom.get("timeline_df", pd.DataFrame())
        if not tdf.empty:
            fig_tb = px.line(
                tdf,
                x="race_label",
                y="time_diff_per_km",
                color="surface",
                markers=True,
                title="当日1R〜12R 基準時計差の推移 (秒/1000m: 負=高速 / 正=時計掛かる)",
            )
            fig_tb.update_layout(height=280)
            st.plotly_chart(fig_tb)

        articles = intel.get("articles", [])
        if articles:
            st.markdown("**🌐 ネット現地馬場・レース関連記事**")
            for art in articles:
                st.markdown(f"- [{art['title']}]({art['url']}) `{art.get('source', '')}` *({art['published']})*")


# =====================================================================
# タブ2: 📚 学習済み過去レース（一覧クリックで出走前人気・馬情報・確定結果を表示）
# =====================================================================
def render_tab_learned_history(db: KeibaDB) -> None:
    st.subheader("📚 学習済み過去レース一覧（行をクリックすると出走馬情報・人気・確定結果を表示）")

    db_sum = db.get_db_summary()
    real_cat_df = db.get_learned_races_catalog(real_full_only=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("実在フル結果レース数", f"{len(real_cat_df):,} R")
    k2.metric("総学習レース数（抜粋・初期含む）", f"{db_sum['total_races']:,} R")
    k3.metric("学習済み重賞（G1〜G3）", f"{db_sum['graded_races']:,} R")
    k4.metric("蓄積出走延べ頭数", f"{db_sum['total_rows']:,} 頭")

    f_col1, f_col2, f_col3 = st.columns([1.25, 1.15, 1.4], vertical_alignment="bottom")
    with f_col1:
        src_mode = st.segmented_control(
            "表示対象データ",
            options=["実在フル結果レース", "全学習データを含む"],
            default="実在フル結果レース",
        )
    with f_col2:
        grade_filter = st.segmented_control(
            "グレード絞り込み",
            options=["すべて", "G1 / Jpn1", "重賞 (G1〜G3)"],
            default="すべて",
        )
    with f_col3:
        kw_filter = st.text_input(
            "🔍 レース名・競馬場・1着馬名で検索",
            value="",
            placeholder="例: 有馬記念, 東京大賞典, 中山, 大井 …",
        )

    cat_df = (
        real_cat_df
        if src_mode != "全学習データを含む"
        else db.get_learned_races_catalog(real_full_only=False)
    )

    if cat_df.empty:
        st.info("まだ該当する学習済みレースがありません。レース予測を実行すると自動で蓄積されます。")
        return

    filtered = cat_df.copy()
    if grade_filter == "G1 / Jpn1":
        filtered = filtered[filtered["grade"] == "G1"]
    elif grade_filter == "重賞 (G1〜G3)":
        filtered = filtered[filtered["grade"].isin(["G1", "G2", "G3"])]

    if kw_filter.strip():
        kw = kw_filter.strip().lower()
        mask = (
            filtered["race_name"].fillna("").astype(str).str.lower().str.contains(kw, regex=False)
            | filtered["venue"].fillna("").astype(str).str.lower().str.contains(kw, regex=False)
            | filtered["winner_name"].fillna("").astype(str).str.lower().str.contains(kw, regex=False)
            | filtered["race_date"].fillna("").astype(str).str.lower().str.contains(kw, regex=False)
        )
        filtered = filtered[mask]

    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        st.warning("条件に一致する学習済みレースが見つかりませんでした。フィルタを変更してください。")
        return

    st.caption(f"該当 **{len(filtered):,} レース** — **表の行をクリック**すると、下にそのレースの全出走馬情報・出走前人気・確定結果が表示されます。")

    list_display_df = pd.DataFrame(
        {
            "開催日": filtered["race_date"],
            "競馬場": filtered["venue"],
            "R": filtered["race_no"].astype(int).astype(str) + "R",
            "レース名": filtered["race_name"],
            "格/クラス": np.where(
                filtered["grade"].isin(["G1", "G2", "G3", "OP"]),
                filtered["grade"],
                filtered["race_class"],
            ),
            "コース": filtered["surface"] + filtered["distance"].astype(int).astype(str) + "m",
            "馬場": filtered["track_condition"],
            "頭数": filtered["field_size"].astype(int),
            "1着馬": filtered["winner_name"].fillna("-"),
            "1着騎手": filtered["winner_jockey"].fillna("-"),
            "1着人気": np.where(
                filtered["winner_pop"].notna(),
                filtered["winner_pop"].fillna(0).astype(int).astype(str) + "人気",
                "-",
            ),
            "1着単勝": filtered["winner_odds"].round(1),
            "勝ち時計": [
                _format_seconds_to_clock(t) for t in filtered["win_time_sec"]
            ],
            "データ種別": filtered["data_source_type"],
        }
    )

    sel_event = st.dataframe(
        list_display_df,
        column_config={
            "レース名": st.column_config.TextColumn(pinned=True),
        },
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        height=320,
        alt="学習済み過去レース一覧テーブル（行クリックで詳細表示）",
        key="learned_races_table",
    )

    sel_rows = sel_event.selection.rows if sel_event and sel_event.selection else []
    sel_idx = int(sel_rows[0]) if sel_rows else 0
    if sel_idx >= len(filtered):
        sel_idx = 0
    picked_race = filtered.iloc[sel_idx]
    picked_race_id = str(picked_race["race_id"])

    detail_df = db.get_learned_race_detail(picked_race_id)
    if detail_df.empty:
        return

    st.markdown("---")
    d_head_col, d_sort_col = st.columns([2.6, 1.0], vertical_alignment="bottom")
    with d_head_col:
        cls_badge = (
            picked_race["grade"]
            if picked_race["grade"] in ("G1", "G2", "G3", "OP")
            else picked_race["race_class"]
        )
        st.markdown(
            f"#### 🏁 {picked_race['race_date']} {picked_race['venue']}{int(picked_race['race_no'])}R "
            f"**{picked_race['race_name']}** （{cls_badge}）の出走馬情報 ＆ 確定結果"
        )
        if not sel_rows:
            st.caption("👆 上の一覧で任意のレース行をクリックすると、表示レースが切り替わります（現在は先頭行を表示中）。")
    with d_sort_col:
        detail_order = st.segmented_control(
            "詳細テーブルの並び順",
            options=["確定着順", "馬番順"],
            default="確定着順",
        )

    with st.container(border=True):
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.markdown(
            f"**開催日・場所**\n\n{picked_race['race_date']} ／ **{picked_race['venue']} {int(picked_race['race_no'])}R**"
        )
        mc2.markdown(
            f"**コース・馬場状態**\n\n**{picked_race['surface']}{int(picked_race['distance'])}m** ／ 馬場: **{picked_race['track_condition']}**"
        )
        mc3.markdown(
            f"**登録頭数・勝ち時計**\n\n**{int(picked_race['field_size'])}頭** ／ 勝ち時計: **`{_format_seconds_to_clock(picked_race['win_time_sec'])}`**"
        )
        win_pop_txt = f"{int(picked_race['winner_pop'])}番人気" if pd.notna(picked_race["winner_pop"]) else "-"
        win_od_txt = f"{float(picked_race['winner_odds']):.1f}倍" if pd.notna(picked_race["winner_odds"]) else "-"
        mc4.markdown(
            f"**1着馬（出走前人気・オッズ）**\n\n**{picked_race['winner_name'] or '-'}** （{win_pop_txt}・単勝 {win_od_txt}）"
        )

    if detail_order == "馬番順":
        d_show = detail_df.sort_values(["horse_no", "finish_pos"], ascending=[True, True]).copy()
    else:
        d_show = detail_df.sort_values(["finish_pos", "horse_no"], ascending=[True, True]).copy()

    st.dataframe(
        pd.DataFrame(
            {
                "着順": np.where(
                    d_show["finish_pos"].notna(),
                    d_show["finish_pos"].fillna(0).astype(int).astype(str) + "着",
                    "-",
                ),
                "枠": d_show["bracket_no"].fillna(1).astype(int),
                "馬番": d_show["horse_no"].fillna(1).astype(int),
                "馬名": d_show["horse_name"],
                "性齢": d_show["sex"].fillna("") + d_show["age"].fillna(0).astype(int).astype(str),
                "斤量": d_show["impost"].round(1),
                "騎手": d_show["jockey"],
                "調教師(厩舎)": d_show["trainer"],
                "父(血統)": d_show["sire"],
                "馬体重(増減)": [
                    _format_weight_pair(w, d) for w, d in zip(d_show["horse_weight"], d_show["weight_diff"])
                ],
                "出走前人気": np.where(
                    d_show["popularity"].notna(),
                    d_show["popularity"].fillna(0).astype(int).astype(str) + "人気",
                    "-",
                ),
                "単勝オッズ": d_show["win_odds"].round(1),
                "走破タイム": [_format_seconds_to_clock(t) for t in d_show["finish_time"]],
                "着差(秒)": np.where(
                    d_show["margin_sec"].notna(),
                    d_show["margin_sec"].round(2).astype(str),
                    "-",
                ),
                "4角通過": np.where(
                    d_show["corner4_pos"].notna(),
                    d_show["corner4_pos"].round(0).astype(int).astype(str) + "番手",
                    "-",
                ),
                "脚質": d_show["running_style"].fillna("-"),
                "上がり3F": np.where(
                    d_show["last_3f"].notna(),
                    d_show["last_3f"].round(1).astype(str),
                    "-",
                ),
            }
        ),
        column_config={
            "着順": st.column_config.TextColumn(pinned=True),
            "馬名": st.column_config.TextColumn(pinned=True),
        },
        hide_index=True,
        alt="選択した過去レースの出走馬情報・出走前人気・確定結果一覧",
    )


# =====================================================================
# タブ3: 🤖 自動運転・成績（「勝手に予測 → 勝手に結果確認 → 勝手に学習」）
# =====================================================================
def render_tab_autopilot_and_stats(db: KeibaDB) -> None:
    st.subheader("🤖 完全自動サイクル（発走直前に自動予測 ➔ 自動結果精算 ➔ 自動モデル再学習）")

    is_cloud = is_cloud_environment()
    d_status = get_daemon_status()
    win_startup = get_windows_startup_status()
    latest_run = db.get_latest_model_run()
    cfg = load_autopilot_config()

    if is_cloud:
        ca1, ca2 = st.columns([2.4, 1.1], vertical_alignment="center")
        with ca1:
            st.success(
                "☁️ **クラウド自動運転モード（GitHub Actions 定期実行連携・PC電源OFF対応）**\n\n"
                "GitHub Actions が毎日 **09:15** および **13:00〜21:40 (日本時間)** に20分間隔で自動巡回し、\n"
                "発走直前予測 ➔ 確定結果回収・精算 ➔ 2段階LightGBM再学習 ➔ GitHubへの自動保存を行います。"
            )
        with ca2:
            if st.button("⚡ 今すぐ手動で巡回を1回実行", type="primary", width="stretch"):
                with st.spinner("スケジュール更新・直前予測・未精算結果回収・自動再学習をチェック中..."):
                    tick_res = run_autopilot_tick(db=db, cloud_mode=True)
                st.success(
                    f"巡回完了: 予約更新 {tick_res['queued']}件 / 新規予測 {len(tick_res['predicted'])}件 / "
                    f"結果精算 {len(tick_res['settled'])}件 / 自動再学習 {'実行済' if tick_res['retrained'] else 'なし'}"
                )
                st.rerun()
    else:
        a1, a2, a3 = st.columns([1.4, 1.1, 1.1], vertical_alignment="center")
        with a1:
            if d_status["running"]:
                st.success(
                    f"🟢 **バックグラウンド自動運転：稼働中** (PID: `{d_status['pid']}`)\n\n"
                    f"最終チェック: `{d_status.get('last_tick_at') or '-'}` （ブラウザを閉じても自動で監視・予測・学習を継続します）"
                )
            else:
                st.info(
                    "⚪ **バックグラウンド自動運転：停止中**\n\n"
                    "右のボタンでONにすると、今後のJRA・地方交流重賞を発走直前に自動で予測し、結果確定後に自動で収支分析・再学習します。"
                )
        with a2:
            if d_status["running"]:
                if st.button("⏹️ 自動運転を停止する", width="stretch"):
                    stop_background_daemon()
                    st.rerun()
            else:
                if st.button("▶️ 自動運転をONにする（常駐開始）", type="primary", width="stretch"):
                    start_background_daemon()
                    st.rerun()
        with a3:
            if st.button("⚡ 今すぐ自動巡回を1回実行", width="stretch"):
                with st.spinner("スケジュール更新・直前予測・未精算結果回収・自動再学習をチェック中..."):
                    tick_res = run_autopilot_tick(db=db)
                st.success(
                    f"巡回完了: 監視予約 {tick_res['queued']}件 / 新規予測 {len(tick_res['predicted'])}件 / "
                    f"結果精算 {len(tick_res['settled'])}件 / 自動再学習 {'実行済' if tick_res['retrained'] else 'なし'}"
                )
                st.rerun()

        if win_startup.get("supported"):
            ws_col1, ws_col2 = st.columns([2.4, 1.2], vertical_alignment="center")
            with ws_col1:
                if win_startup["enabled"]:
                    st.caption("🖥️ **Windows起動時の自動開始: ON** （PC再起動後も自動で自動運転デーモンが常駐します）")
                else:
                    st.caption("🖥️ **Windows起動時の自動開始: OFF** （PC再起動後も自動継続したい場合は右のボタンで登録できます）")
            with ws_col2:
                if win_startup["enabled"]:
                    if st.button("Windows自動起動を解除", width="stretch"):
                        disable_windows_startup()
                        st.rerun()
                else:
                    if st.button("🖥️ PC起動時に自動運転を開始する", width="stretch"):
                        enable_windows_startup()
                        st.rerun()

    if latest_run:
        st.caption(
            f"🧠 最新学習モデル: `{latest_run['run_id']}` （更新: `{latest_run['trained_at']}` ／ "
            f"総学習レース **{latest_run['total_races']}R**・重賞 **{latest_run['graded_races']}R** ／ "
            f"Walk-Forward LogLoss `{latest_run['wf_logloss']}`・ROI `{latest_run['wf_roi_pct']}%`）"
        )

    tasks_df = db.get_autopilot_tasks()
    if not tasks_df.empty:
        stage_jp = {
            "SCHEDULED": "🕒 発走直前の自動予測待ち",
            "PRELIM_PREDICTED": "📝 事前予測済（直前更新待ち）",
            "FINAL_PREDICTED": "🎯 直前予測済（結果確定待ち）",
            "SETTLED": "🏁 結果精算済（再学習待ち）",
            "LEARNED": "🧠 結果反映・自動再学習完了",
            "PAST_SKIPPED": "済（開始前の過去レース）",
        }
        active_tasks = tasks_df[tasks_df["stage"] != "PAST_SKIPPED"].copy()
        if not active_tasks.empty:
            st.markdown("##### 📅 自動予測・結果回収・自動学習スケジュール")
            st.dataframe(
                pd.DataFrame(
                    {
                        "開催日": active_tasks["race_date"].astype(str).str.slice(0, 10),
                        "発走": active_tasks["post_time"],
                        "場所": active_tasks["venue"],
                        "レース名": active_tasks["race_name"],
                        "格": active_tasks["grade"],
                        "直前自動予測時刻": active_tasks["scheduled_predict_at"],
                        "自動サイクル状態": active_tasks["stage"].map(stage_jp).fillna(active_tasks["stage"]),
                    }
                ),
                hide_index=True,
                alt="今後の重賞自動予測・結果回収スケジュール一覧",
            )

    st.markdown("---")
    # =================================================================
    # 要件2: モデルの成長度合い・アップデート状況の可視化
    # =================================================================
    st.markdown("#### 🧬 モデルの成長度合い・最新アップデート状況（要件2）")
    growth_info = db.get_model_growth_and_comparison(pipeline_key="wf_integrated", recent_limit=25)
    m_card = growth_info["current_model_card"]
    ov_perf = growth_info["overall_performance"]
    d_init = growth_info["delta_vs_initial"]
    d_prev = growth_info["delta_vs_prev"]
    tl_df = growth_info["timeline_df"]
    vc_df = growth_info["version_comparison_df"]
    rec_rev_df = growth_info["recent_reviews_df"]

    with st.container(border=True):
        st.markdown("##### 📌 現在のモデルバージョン・最新学習データ情報")
        mc_1, mc_2, mc_3, mc_4 = st.columns(4)
        mc_1.metric("現在の有効モデル", str(m_card["version_id"]))
        mc_1.caption(f"学習更新日時: `{m_card['created_at']}`")

        mc_2.metric("学習済みレース総数", f"{int(m_card['total_races']):,} R")
        mc_2.caption(f"うち重賞 {int(m_card['graded_races']):,} R ／ 学習上限 `{m_card['train_end_date']}`")

        mc_3.metric("直近の追加学習レース", str(m_card["latest_learned_race_name"])[:18])
        mc_3.caption(f"開催日: `{m_card['latest_learned_race_date']}`")

        if d_init:
            ll_delta_val = float(d_init["delta_logloss"])
            mc_4.metric(
                "初期モデルからの精度変化",
                f"LogLoss {ll_delta_val:+.4f}",
                delta=f"{'改善' if ll_delta_val <= 0 else '悪化'} ({d_init['roi_badge']})",
                delta_color="inverse" if ll_delta_val != 0 else "off",
            )
            prev_note = f"前回世代比: {d_prev['logloss_badge']}" if d_prev else f"比較基準: {d_init['base_version']}"
            mc_4.caption(f"{d_init['brier_badge']} ｜ {prev_note}")
        else:
            mc_4.metric("ウォークフォワード検証R数", f"{int(ov_perf['evaluated_races']):,} R")
            mc_4.caption("下のウォークフォワード更新を実行すると世代差分を比較表示")

    # 収支・リスク安定性KPIサマリ
    if ov_perf["evaluated_races"] > 0:
        pk1, pk2, pk3, pk4, pk5 = st.columns(5)
        pk1.metric("累積LogLoss / Brier", f"{ov_perf['cum_logloss'] or '-'}", f"Brier {ov_perf['cum_brier'] or '-'}")
        pk2.metric("累積回収率 (ROI)", f"{ov_perf['cum_roi_pct']:.1f}%", f"純損益 {ov_perf['cum_net_profit_yen']:+,}円")
        pk3.metric("推奨馬券 的中率", f"{ov_perf['ticket_hit_rate_pct']:.1f}%", f"AI1位勝率 {ov_perf['top1_win_rate_pct']:.1f}%")
        pk4.metric("プラス収支レース率", f"{ov_perf['plus_balance_rate_pct']:.1f}%", f"投資 {ov_perf['bet_races']}R 中")
        pk5.metric("最大ドローダウン", f"-{ov_perf['max_drawdown_yen']:,} 円", f"対投資比 -{ov_perf['max_drawdown_pct']:.1f}%")

    chart_tab_choice = st.segmented_control(
        "成長推移グラフ・世代比較の表示切替",
        options=[
            "📉 予測精度の推移 (LogLoss・Brier)",
            "💰 収支・的中率・ドローダウン推移",
            "🗂️ モデルバージョン世代別 比較一覧",
        ],
        default="📉 予測精度の推移 (LogLoss・Brier)",
        key="growth_chart_mode",
    )

    if chart_tab_choice == "📉 予測精度の推移 (LogLoss・Brier)":
        if not tl_df.empty and tl_df["累積LogLoss"].notna().any():
            c_g1, c_g2 = st.columns(2)
            with c_g1:
                fig_ll = px.line(
                    tl_df,
                    x="開催日",
                    y=["累積LogLoss", "日次LogLoss"],
                    markers=True,
                    title="LogLoss 推移（低いほど予測確率が正確＝モデル成長）",
                )
                fig_ll.update_layout(height=300, legend_title_text="指標")
                st.plotly_chart(fig_ll)
            with c_g2:
                fig_bs = px.line(
                    tl_df,
                    x="開催日",
                    y=["累積Brier", "日次Brier"],
                    markers=True,
                    title="Brierスコア 推移（低いほど二乗確率誤差が小さい）",
                )
                fig_bs.update_layout(height=300, legend_title_text="指標")
                st.plotly_chart(fig_bs)
        elif not vc_df.empty and vc_df["LogLoss"].notna().any():
            fig_vll = px.bar(
                vc_df.dropna(subset=["LogLoss"]),
                x="バージョンID",
                y="LogLoss",
                title="モデルバージョン別の検証LogLoss比較（低いほど優秀）",
            )
            fig_vll.update_layout(height=300)
            st.plotly_chart(fig_vll)
        else:
            st.info("下の『▶️ 未処理レースを順次に予測・評価・学習』ボタンを押すと、時系列のLogLoss・Brier成長推移グラフが描画されます。")

    elif chart_tab_choice == "💰 収支・的中率・ドローダウン推移":
        if not tl_df.empty:
            c_p1, c_p2 = st.columns(2)
            with c_p1:
                fig_roi = px.line(
                    tl_df,
                    x="開催日",
                    y=["累積ROI(%)", "馬券的中率(%)", "プラス収支率(%)"],
                    markers=True,
                    title="累積回収率(ROI)・的中率・プラス収支率の推移 (%)",
                )
                fig_roi.add_hline(y=100.0, line_dash="dash", annotation_text="損益分岐 100%")
                fig_roi.update_layout(height=300, legend_title_text="指標")
                st.plotly_chart(fig_roi)
            with c_p2:
                fig_dd = px.line(
                    tl_df,
                    x="開催日",
                    y=["累積純損益(円)", "現在ドローダウン(円)"],
                    markers=True,
                    title="累積純損益とドローダウン推移 (円)",
                )
                fig_dd.update_layout(height=300, legend_title_text="金額(円)")
                st.plotly_chart(fig_dd)
        else:
            st.info("ウォークフォワード評価を実行すると累積ROI・的中率・プラス収支率・ドローダウン推移グラフが表示されます。")

    else:
        if not vc_df.empty:
            st.dataframe(vc_df, hide_index=True, alt="モデルバージョン世代ごとの学習レース数と精度・ROI比較表")
        else:
            st.caption("登録済みのモデルバージョン履歴はまだありません。")

    st.markdown("##### 📋 直近レースの答え合わせ振り返りリスト（予測順位・推奨買い目 vs 実際の着順・収支）")
    if not rec_rev_df.empty:
        st.dataframe(
            rec_rev_df,
            column_config={
                "開催日": st.column_config.TextColumn(pinned=True),
                "レース": st.column_config.TextColumn(pinned=True),
            },
            hide_index=True,
            alt="直近で結果照合されたレースのAI予測・推奨買い目と実着順・収支の一覧",
        )
    else:
        st.caption("まだ結果照合済みのレースがありません。下のウォークフォワード更新またはレース終了後の自動精算で記録されます。")

    st.markdown("---")
    # =================================================================
    # 要件1: 自動学習サイクルの稼働・健全性 ＆ データリーク防止証明の可視化
    # =================================================================
    st.markdown("#### 🛡️ 自動学習サイクル（データ取得→発走前予測→結果照合→再学習）稼働状況 ＆ リーク防止証明（要件1）")
    health_sum = db.get_pipeline_step_health_summary(limit_logs=30)
    leak_audit_df = db.get_leak_prevention_audit_table(pipeline_key="wf_integrated", limit=35)

    if health_sum["overall_leak_status"] == "PASS":
        st.success(
            f"🔒 **データリーク防止チェック結果：`PASS`（結果列混入・未来情報参照 0件 ／ 監査済 {health_sum['total_wf_audited_races']:,} レース）** ― "
            "すべての予測は結果系カラム（着順・走破時計・上がり3F・通過順・払戻）を完全に遮断したホワイトリスト入力のみで実行されています。"
        )
    else:
        st.error(
            f"⚠️ **データリーク防止チェック結果：`FAIL`（要確認 {health_sum['leak_failures_count']} 件）** ― 監査ログを確認してください。"
        )

    st.markdown("**① 各ステップの最終実行ステータス・処理件数一覧**")
    st.dataframe(
        health_sum["step_summary_df"],
        hide_index=True,
        alt="データ取得・発走前予測・結果照合・モデル再学習の4ステップ稼働ステータス一覧",
    )

    with st.expander("▼ 🔒 レース別のデータリーク防止証明ログ（特徴量基準日 vs 発走・照合タイムスタンプ ＆ PASS/FAIL検査）を見る", expanded=True):
        if not leak_audit_df.empty:
            st.dataframe(
                leak_audit_df,
                column_config={
                    "開催日": st.column_config.TextColumn(pinned=True),
                    "レース": st.column_config.TextColumn(pinned=True),
                },
                hide_index=True,
                alt="各レースの使用特徴量基準日と予測時刻・発走確定時刻・結果列混入チェック結果の証明一覧",
            )
        else:
            st.caption("まだ監査ログがありません。ウォークフォワード更新または予測実行時に自動記録されます。")

    if not health_sum["recent_logs_df"].empty:
        with st.expander("▼ 📜 パイプライン各ステップの実行履歴詳細ログを見る", expanded=False):
            st.dataframe(
                health_sum["recent_logs_df"],
                hide_index=True,
                alt="自動学習パイプライン各ステップの実行日時・成否・処理件数履歴一覧",
            )

    st.markdown("---")
    st.markdown("#### 📈 重賞リアルタイム予測 通算成績（実戦ベット記録）")
    reviews_df, _ = db.get_all_reviews_and_bets()
    if reviews_df.empty:
        st.caption("まだ結果確定済みの予測レースはありません（レース終了後に自動記録されます）。")
    else:
        tot_stake = int(reviews_df["total_stake"].sum())
        tot_payout = int(reviews_df["total_payout"].sum())
        tot_profit = tot_payout - tot_stake
        tot_roi = (tot_payout / tot_stake * 100.0) if tot_stake > 0 else 100.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("確定重賞数", f"{len(reviews_df)} R")
        m2.metric("累計投資額", f"{tot_stake:,} 円")
        m3.metric("累計払戻額", f"{tot_payout:,} 円")
        m4.metric("累計純損益 / ROI", f"{tot_profit:+,} 円", f"回収率 {tot_roi:.1f}%")

        st.dataframe(
            reviews_df[
                [
                    "race_date",
                    "venue",
                    "race_name",
                    "grade",
                    "track_condition",
                    "first_name",
                    "second_name",
                    "third_name",
                    "total_stake",
                    "total_payout",
                    "net_profit",
                    "roi_pct",
                ]
            ].rename(
                columns={
                    "race_date": "日付",
                    "venue": "場所",
                    "race_name": "レース名",
                    "grade": "格",
                    "track_condition": "馬場",
                    "first_name": "1着",
                    "second_name": "2着",
                    "third_name": "3着",
                    "total_stake": "投資(円)",
                    "total_payout": "払戻(円)",
                    "net_profit": "純損益(円)",
                    "roi_pct": "ROI(%)",
                }
            ),
            hide_index=True,
            alt="確定した重賞予測の収支・通算成績テーブル",
        )

    st.markdown("---")
    st.markdown("#### 🧠 未予測レースの収集学習 ＆ 結果隠し自己反復トレーニング")
    render_learning_and_self_training_panel(db, key_prefix="tab3")

    st.markdown("---")
    st.markdown("#### 🔄 擬似リアルタイム（ウォークフォワード）自動更新・検証")
    wf_c1, wf_c2, wf_c3, wf_c4 = st.columns([1.15, 1.15, 0.9, 1.2], vertical_alignment="bottom")
    with wf_c1:
        wf_mode_ui = st.selectbox(
            "ウォークフォワード評価モード",
            options=["integrated (オッズ統合・実戦)", "pure (オッズ不使用・純実力)"],
            index=0,
        )
        wf_odds_mode = "pure" if wf_mode_ui.startswith("pure") else "integrated"
    with wf_c2:
        wf_freq_ui = st.selectbox(
            "自動再学習の頻度",
            options=["weekly", "daily", "monthly", "every_N_races"],
            index=0,
        )
    with wf_c3:
        wf_real_only = st.checkbox("実在フル結果のみ", value=True)
    with wf_c4:
        if st.button("▶️ 未処理レースを順次に予測・評価・学習", type="primary", width="stretch"):
            wf_prog = st.progress(0.0, text="未処理開催日を古い順にリーク遮断ウォークフォワード処理中...")
            try:
                wf_out = run_walk_forward_update(
                    db=db,
                    odds_mode=wf_odds_mode,
                    retrain_frequency=wf_freq_ui,
                    real_full_races_only=wf_real_only,
                    progress_callback=lambda p, m: wf_prog.progress(p, text=m),
                )
                wf_prog.empty()
                st.success(
                    f"完了: 処理開催日 {wf_out['processed_days']}日 / 新規評価 {wf_out['processed_races']}R / "
                    f"重複スキップ {wf_out['skipped_races']}R / 再学習 {wf_out['retrains_executed']}回 "
                    f"(現在モデル: `{wf_out.get('active_model_version') or '-'}`)"
                )
            except Exception as wf_err:
                wf_prog.empty()
                st.error(f"ウォークフォワード更新エラー: {wf_err}")

    wf_pipe_key = f"wf_{wf_odds_mode}"
    wf_eval = get_walk_forward_evaluation_summary(db, pipeline_key=wf_pipe_key)
    seg_df = wf_eval.get("segment_table", pd.DataFrame())
    if not seg_df.empty:
        wf_st = wf_eval.get("state", {})
        st.caption(
            f"最終処理日: `{wf_st.get('last_processed_date') or '-'}` ｜ "
            f"有効モデル版: `{wf_st.get('active_model_version') or '-'}`"
        )
        st.dataframe(seg_df, hide_index=True, alt="ウォークフォワード全レースおよび重賞・クラス別評価集計")

    with st.expander("▼ ⚙️ 自動運転の詳細設定・モデルロールバック・DBバックアップ・動作ログを見る", expanded=False):
        c_set, c_log = st.columns([1.0, 1.3])
        with c_set:
            st.markdown("**自動運転ルール設定**")
            g_sel = st.multiselect(
                "自動予測する対象グレード",
                options=["G1", "G2", "G3"],
                default=cfg.get("target_grades", ["G1", "G2", "G3"]),
            )
            lead_m = st.slider(
                "発走何分前に最終自動予測するか（馬体重＆直前レース確定後）",
                min_value=10,
                max_value=45,
                value=int(cfg.get("lead_minutes_before_post", 20)),
                step=5,
            )
            auto_b = st.number_input("1レース予算 (円)", 1000, 1000000, int(cfg.get("budget_yen", 10000)), 1000)
            if st.button("💾 自動運転設定を保存"):
                save_autopilot_config(
                    {
                        **cfg,
                        "target_grades": g_sel or ["G1"],
                        "lead_minutes_before_post": int(lead_m),
                        "budget_yen": int(auto_b),
                    }
                )
                st.success("設定を保存しました。")
                st.rerun()

        with c_log:
            st.markdown("**直近の自動運転アクティビティログ**")
            logs_df = db.get_autopilot_logs(limit=25)
            if not logs_df.empty:
                st.dataframe(logs_df, hide_index=True, alt="自動運転の実行ログ一覧")
            else:
                st.caption("ログはまだありません。")

        st.markdown("---")
        db_sum = db.get_db_summary()
        st.caption(
            f"現在の学習DB蓄積量: 総レース数 **{db_sum['total_races']:,} R** （うち重賞 {db_sum['graded_races']} R ／ 出走 {db_sum['total_rows']:,} 頭）"
        )
        u_csvs = st.file_uploader("手動で過去レースCSVを追加インポート（任意）", type=["csv"], accept_multiple_files=True)
        if u_csvs and st.button("📂 CSVインポート実行"):
            res_i = db.import_csv_files(u_csvs)
            st.success(f"{res_i['races']} レース取り込み完了")
            st.rerun()

        if st.button("🚀 今すぐ全蓄積データでモデルを手動再学習（Walk-Forward検証更新）"):
            with st.spinner("2段階LightGBM再学習中..."):
                next_ver = db.next_keiba_ai_version()
                m_new = TwoStageGradedModel()
                wf = m_new.train_and_validate(db.load_all_results(), model_version=next_ver)
                m_new.save(DEFAULT_MODEL_PATH)
                ver_dir = DEFAULT_MODEL_PATH.parent / "versions"
                ver_dir.mkdir(parents=True, exist_ok=True)
                ver_p = ver_dir / f"{next_ver}.pkl"
                m_new.save(ver_p)
                db.register_model_version(
                    version_id=next_ver,
                    pipeline_key="wf_integrated",
                    model_file_path=str(ver_p),
                    train_start_date=str(m_new.train_start_date_ or ""),
                    train_end_date=str(m_new.train_end_date_ or ""),
                    total_races=wf["total_races"],
                    graded_races=wf["graded_races"],
                    eval_logloss=wf["overall_logloss"],
                    eval_brier=wf["overall_brier"],
                    eval_roi_pct=wf["overall_roi_pct"],
                    retrain_trigger="manual_full_retrain",
                    make_active=True,
                )
                db.save_model_run(
                    run_id=next_ver,
                    total_races=wf["total_races"],
                    graded_races=wf["graded_races"],
                    wf_logloss=wf["overall_logloss"] or np.nan,
                    wf_brier=wf["overall_brier"] or np.nan,
                    wf_roi_pct=wf["overall_roi_pct"],
                    metrics_payload=wf,
                )
                st.session_state["trained_model"] = m_new
                st.session_state["trained_model_mtime"] = (
                    DEFAULT_MODEL_PATH.stat().st_mtime if DEFAULT_MODEL_PATH.exists() else None
                )
            st.success(
                f"再学習完了！新モデル **`{next_ver}`** へアップデートしました "
                f"(Walk-Forward LogLoss: {wf['overall_logloss']}, ROI: {wf['overall_roi_pct']}%)"
            )

        st.markdown("---")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            st.markdown("**⏪ モデルバージョン履歴 ＆ ロールバック**")
            vers_df = db.get_model_versions()
            if not vers_df.empty:
                st.dataframe(
                    vers_df[
                        [
                            "version_id",
                            "train_end_date",
                            "total_races",
                            "graded_races",
                            "eval_logloss",
                            "eval_roi_pct",
                            "is_active",
                        ]
                    ],
                    hide_index=True,
                    alt="保存済みモデルバージョン履歴一覧",
                )
                rb_target = st.selectbox("ロールバック先バージョン", options=vers_df["version_id"].tolist())
                if st.button("⏪ 選択バージョンへロールバック"):
                    rb_res = rollback_to_model_version(db, version_id=rb_target, promote_to_production=True)
                    st.session_state.pop("trained_model", None)
                    st.success(f"モデル `{rb_res['rolled_back_to']}` へロールバックしました。")
                    st.rerun()
            else:
                st.caption("バージョン履歴はまだありません（ウォークフォワード更新時に自動記録されます）。")

        with b_col2:
            st.markdown("**💾 データベース＆モデル バックアップ・エラーログ**")
            if st.button("📦 今すぐ本番DB・モデルのバックアップを作成"):
                mf = db.create_backup(tag="ui")
                st.success(f"バックアップ作成完了: `{mf['backup_dir']}`")
            backups = db.list_backups()
            if backups:
                st.caption(f"保存済みバックアップ数: **{len(backups)} 世代**（最新: `{backups[0]['created_at_jst']}`）")
            err_df = db.get_system_error_logs(limit=10)
            if not err_df.empty:
                st.markdown("**直近のエラー記録**")
                st.dataframe(err_df, hide_index=True, alt="システムエラー記録ログ")


# =====================================================================
# タブ4: 🩺 セルフ診断・バグチェック（エラー監査・予算/精算/リーク検査・DB自動修復）
# =====================================================================
def render_tab_self_diagnostics(db: KeibaDB) -> None:
    st.subheader("🩺 システム自己診断・バグ／エラーチェッカー")
    st.caption(
        "モデルバージョン(`keibaAI_X.X.X`)・予算100%完全一致配分・軸抜け防止・必須条件指定・自動精算の誤的中防止・DB内保存済み精算レコードの整合性・馬体重3層解析・データリーク防止をワンクリックでセルフ点検・自動修復します。"
    )

    d_col1, d_col2 = st.columns(2)
    run_diag_only = d_col1.button(
        "🩺 セルフ診断（バグ・エラーチェック）を実行",
        icon=":material/fact_check:",
        width="stretch",
    )
    run_diag_repair = d_col2.button(
        "🔧 自動修復付きでセルフ診断を実行（DB精算ズレ・モデル名等を自動修正）",
        type="primary",
        icon=":material/build_circle:",
        width="stretch",
    )

    if run_diag_only or run_diag_repair:
        with st.spinner("全モジュール・精算ロジック・保存済みDBデータの整合性をセルフ診断中..."):
            diag_res = run_self_diagnostics(
                db=db,
                auto_repair=bool(run_diag_repair),
                allow_web_repair=True,
            )
            if run_diag_repair and diag_res.get("repaired_actions"):
                # 修復後に再検証してPASS移行を確認
                post_diag = run_self_diagnostics(db=db, auto_repair=False, allow_web_repair=False)
                post_diag["repaired_actions"] = diag_res["repaired_actions"]
                diag_res = post_diag
                st.session_state.pop("trained_model", None)
            st.session_state["latest_self_diag_report"] = diag_res

    diag_rep = st.session_state.get("latest_self_diag_report")
    if diag_rep is None:
        # タブを開いた時点で高速リードオンリー診断を自動表示
        diag_rep = run_self_diagnostics(db=db, auto_repair=False, allow_web_repair=False)
        st.session_state["latest_self_diag_report"] = diag_rep

    ov_st = diag_rep["overall_status"]
    dk1, dk2, dk3, dk4 = st.columns(4)
    dk1.metric(
        "総合セルフ診断結果",
        "正常 (PASS)" if ov_st == "PASS" else ("要確認 (WARN)" if ov_st == "WARN" else "異常検出 (FAIL)"),
    )
    dk2.metric("正常クリア項目", f"{diag_rep['pass_count']} 件")
    dk3.metric("注意・修復可能項目", f"{diag_rep['warn_count']} 件")
    dk4.metric("エラー項目", f"{diag_rep['fail_count']} 件")
    st.caption(f"最終診断実行時刻: `{diag_rep['executed_at']}`")

    if diag_rep.get("repaired_actions"):
        st.success(
            "🔧 **自動修復を実行しました**:\n"
            + "\n".join(f"- {act}" for act in diag_rep["repaired_actions"])
        )

    if ov_st == "PASS":
        st.success("✅ すべての自己診断チェックに合格しました（構文・モデル採番・予算一致・軸一貫・自動精算・リーク遮断・DB整合性すべて正常）。")
    elif ov_st == "WARN":
        st.warning("⚠️ 注意項目があります。上の『🔧 自動修復付きでセルフ診断を実行』を押すと旧データ不整合を自動修正できます。")
    else:
        st.error("🚨 異常（FAIL）が検出されました。下の診断詳細テーブルを確認してください。")

    chk_df = diag_rep["checks_df"].copy()
    chk_df["ステータス"] = chk_df["判定"].map(
        {"PASS": "🟢 PASS (正常)", "WARN": "🟡 WARN (注意)", "FAIL": "🔴 FAIL (要修正)"}
    ).fillna(chk_df["判定"])
    st.dataframe(
        chk_df[["カテゴリ", "検査項目", "ステータス", "診断詳細"]],
        hide_index=True,
        alt="システム各機能のセルフバグ・エラー診断結果一覧",
    )


def main() -> None:
    db = get_db()
    st.title("🏇 JRA・地方GⅠ競馬予測 ＆ 自動学習システム")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🏇 レース予測",
            "📚 学習済み過去レース",
            "🤖 自動運転・成績",
            "🩺 セルフ診断・バグチェック",
        ]
    )
    with tab1:
        render_tab_predict(db)
    with tab2:
        render_tab_learned_history(db)
    with tab3:
        render_tab_autopilot_and_stats(db)
    with tab4:
        render_tab_self_diagnostics(db)


if __name__ == "__main__":
    main()
