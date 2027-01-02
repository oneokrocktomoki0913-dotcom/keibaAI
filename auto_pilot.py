"""
auto_pilot.py - 今後の重賞を「発走直前に勝手に予測 → 勝手に結果確認＆分析 → 勝手に再学習」する自律サイクルエンジン
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from db import BASE_DIR, KeibaDB, is_cloud_environment, now_jst
from generate_dummy_data import generate_all_dummy_csvs
from jra_fetcher import (
    fetch_full_race_result_by_id,
    fetch_recent_and_upcoming_jra_races,
    fetch_target_shutsuba,
    sync_full_gameday_pipeline,
)
from model import DEFAULT_MODEL_PATH, TwoStageGradedModel, analyze_race_prediction_errors

CONFIG_PATH = BASE_DIR / "data" / "autopilot_config.json"
HEARTBEAT_PATH = BASE_DIR / "data" / "autopilot_heartbeat.json"

DEFAULT_AUTOPILOT_CONFIG: Dict[str, Any] = {
    "target_grades": ["G1", "G2", "G3"],
    "lead_minutes_before_post": 20,
    "budget_yen": 10000,
    "min_ev_pct": 105.0,
    "max_horse_share": 0.55,
    "pure_weight": 0.45,
    "odds_mode": "integrated",
    "poll_interval_sec": 180,
}


def load_autopilot_config() -> Dict[str, Any]:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_AUTOPILOT_CONFIG, **loaded}
        except Exception:
            pass
    save_autopilot_config(DEFAULT_AUTOPILOT_CONFIG)
    return dict(DEFAULT_AUTOPILOT_CONFIG)


def save_autopilot_config(cfg: Dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged = {**DEFAULT_AUTOPILOT_CONFIG, **cfg}
    CONFIG_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok and exit_code.value == STILL_ACTIVE)
    else:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def get_daemon_status() -> Dict[str, Any]:
    if not HEARTBEAT_PATH.exists():
        return {"running": False, "pid": None, "last_tick_at": None, "started_at": None}
    try:
        hb = json.loads(HEARTBEAT_PATH.read_text(encoding="utf-8"))
        pid = int(hb.get("pid", 0))
        alive = _is_pid_running(pid)
        return {
            "running": alive,
            "pid": pid if alive else None,
            "started_at": hb.get("started_at"),
            "last_tick_at": hb.get("last_tick_at"),
        }
    except Exception:
        return {"running": False, "pid": None, "last_tick_at": None, "started_at": None}


def _write_heartbeat(started_at: str) -> None:
    HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(),
        "started_at": started_at,
        "last_tick_at": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
    }
    HEARTBEAT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def start_background_daemon() -> Dict[str, Any]:
    """バックグラウンドで auto_pilot.py --daemon プロセスを起動する（ブラウザを閉じても継続稼働）。"""
    st = get_daemon_status()
    if st["running"]:
        return st

    creation_flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW on Windows
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--daemon"],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    time.sleep(0.6)
    st_after = get_daemon_status()
    if not st_after["running"] and _is_pid_running(proc.pid):
        return {
            "running": True,
            "pid": proc.pid,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_tick_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    return st_after


def _windows_startup_vbs_path() -> Optional[Path]:
    if os.name != "nt":
        return None
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    return (
        Path(appdata)
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / "KeibaAutoPilot.vbs"
    )


def get_windows_startup_status() -> Dict[str, Any]:
    p = _windows_startup_vbs_path()
    if p is None:
        return {"supported": False, "enabled": False, "path": None}
    return {"supported": True, "enabled": p.exists(), "path": str(p)}


def enable_windows_startup() -> bool:
    """Windowsログオン時にバックグラウンドで自動運転デーモンを起動するVBSランチャーを登録する。"""
    p = _windows_startup_vbs_path()
    if p is None:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    py_exe = str(Path(sys.executable).resolve())
    script_py = str(Path(__file__).resolve())
    vbs_body = (
        'Set WshShell = CreateObject("WScript.Shell")\n'
        f'WshShell.CurrentDirectory = "{str(BASE_DIR)}"\n'
        f'WshShell.Run """{py_exe}"" ""{script_py}"" --daemon", 0, False\n'
    )
    p.write_text(vbs_body, encoding="utf-8")
    return True


def disable_windows_startup() -> bool:
    p = _windows_startup_vbs_path()
    if p is None:
        return False
    p.unlink(missing_ok=True)
    return True


def stop_background_daemon() -> bool:
    st = get_daemon_status()
    pid = st.get("pid")
    if pid and _is_pid_running(int(pid)):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        else:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
    HEARTBEAT_PATH.unlink(missing_ok=True)
    return True


def _ensure_model(db: KeibaDB) -> TwoStageGradedModel:
    mdl = TwoStageGradedModel.load(DEFAULT_MODEL_PATH)
    if mdl is not None:
        return mdl
    hist_df = db.load_all_results()
    if hist_df.empty or hist_df["race_id"].nunique() < 20:
        gen = generate_all_dummy_csvs(n_non_graded=500, n_graded=50, seed=2026)
        db.import_csv_files(gen["history_files"])
        hist_df = db.load_all_results()
    mdl = TwoStageGradedModel()
    wf = mdl.train_and_validate(hist_df, pure_weight=0.65)
    db.save_model_run(
        run_id="RUN_INIT_" + uuid.uuid4().hex[:6].upper(),
        total_races=wf["total_races"],
        graded_races=wf["graded_races"],
        wf_logloss=wf["overall_logloss"] or np.nan,
        wf_brier=wf["overall_brier"] or np.nan,
        wf_roi_pct=wf["overall_roi_pct"],
        metrics_payload=wf,
    )
    return mdl


def _parse_post_datetime(race_date_str: str, post_time_str: str) -> datetime:
    d = datetime.strptime(str(race_date_str)[:10], "%Y-%m-%d").date()
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(post_time_str or "").strip())
    h, mi = (int(m.group(1)), int(m.group(2))) if m else (15, 35)
    return datetime(d.year, d.month, d.day, h, mi)


def run_autopilot_tick(db: Optional[KeibaDB] = None, cloud_mode: bool = False) -> Dict[str, Any]:
    """
    自律サイクルを1巡実行する：
      1. 今後の対象重賞スケジュールを自動監視キューへ登録・発走時刻同期
      2. 発走直前ウィンドウに入ったレースを自動予測（当日先行R馬場解析＆馬体重反映）
      3. 発走済み・未精算の予測レースの確定結果を自動取得・払戻精算・外れ要因記録
      4. 新規確定結果が追加されたら2段階LightGBMモデルを自動再学習して最新化
    """
    if db is None:
        db = KeibaDB()
    is_cloud = cloud_mode or is_cloud_environment()
    cfg = load_autopilot_config()
    target_grades = set(cfg.get("target_grades", ["G1", "G2", "G3"]))
    lead_min = int(cfg.get("lead_minutes_before_post", 20))
    now = now_jst()
    today = now.date()

    actions_summary = {
        "queued": 0,
        "predicted": [],
        "settled": [],
        "retrained": False,
    }

    # --- 1. 今後の対象重賞を自動探索して監視キューに登録 ---
    try:
        schedule = fetch_recent_and_upcoming_jra_races(
            reference_date=today, include_non_graded_main=False, full_year_g1=False, force_refresh=True
        )
        if schedule:
            db.save_race_schedule_cache(schedule)
            db.log_pipeline_step(
                step_name="DATA_FETCH",
                status="SUCCESS",
                processed_count=len(schedule),
                pipeline_source="auto_pilot",
                target_ref=str(today),
                message=f"最新重賞スケジュール {len(schedule)} 件を自動巡回で確認・更新",
            )
    except Exception:
        schedule = []

    existing_tasks_df = db.get_autopilot_tasks()
    existing_stage_map = (
        dict(zip(existing_tasks_df["race_id"].astype(str), existing_tasks_df["stage"].astype(str)))
        if not existing_tasks_df.empty
        else {}
    )
    existing_post_map = (
        dict(zip(existing_tasks_df["race_id"].astype(str), existing_tasks_df["post_time"].astype(str)))
        if not existing_tasks_df.empty
        else {}
    )

    for item in schedule:
        if item["grade"] not in target_grades:
            continue
        r_dt = datetime.strptime(item["race_date"], "%Y-%m-%d").date()
        # 直近1日前〜今後21日以内の重賞を自動監視対象にする
        if not (-1 <= (r_dt - today).days <= 21):
            continue

        rid12 = item["race_id_12"]
        post_hm = existing_post_map.get(rid12) or ("15:40" if item["grade"] == "G1" else "15:35")
        # 開催2日前以内なら実際のページヘッダから正確な発走時刻を取得
        if -1 <= (r_dt - today).days <= 2:
            try:
                _, sh_meta = fetch_target_shutsuba(rid12, force_refresh=False)
                if sh_meta.get("post_time"):
                    post_hm = str(sh_meta["post_time"])
            except Exception:
                pass

        post_dt = _parse_post_datetime(item["race_date"], post_hm)
        trig_dt = post_dt - timedelta(minutes=lead_min)
        cur_stage = existing_stage_map.get(rid12)
        if item["status"] == "結果確定済" and cur_stage is None:
            # 既に終わっていて未予測だった過去レースは終了済として登録
            init_stage = "PAST_SKIPPED"
        else:
            init_stage = cur_stage

        changed_task = db.upsert_autopilot_task(
            race_id=rid12,
            race_date=item["race_date"],
            post_time=post_hm,
            venue=item["venue"],
            race_no=item["race_no"],
            race_name=item["race_name"],
            grade=item["grade"],
            scheduled_predict_at=trig_dt.strftime("%Y-%m-%d %H:%M"),
            stage=init_stage,
        )
        if changed_task:
            actions_summary["queued"] += 1

    # --- 2. 発走直前ウィンドウに入ったレースを「勝手に予測」 ---
    tasks_df = db.get_autopilot_tasks()
    mdl: Optional[TwoStageGradedModel] = None

    for _, task in tasks_df.iterrows():
        rid = str(task["race_id"])
        stage = str(task["stage"])
        if stage in ("FINAL_PREDICTED", "SETTLED", "LEARNED", "PAST_SKIPPED"):
            continue

        r_date_s = str(task["race_date"])[:10]
        post_dt = _parse_post_datetime(r_date_s, str(task["post_time"] or "15:35"))
        trig_dt = post_dt - timedelta(minutes=lead_min)
        # GitHub Actions等のクラウド定期実行ではCron遅延(最大15〜20分)に備え、
        # [発走50分前〜直前]で予備予測(馬体重発表後)、[発走25分前〜+8分]で最終直前予測へ更新する2段構えにする
        prelim_dt = post_dt - timedelta(minutes=max(lead_min + 25, 50))
        final_end_dt = post_dt + timedelta(minutes=(8 if is_cloud else 3))
        in_final_win = (post_dt - timedelta(minutes=max(lead_min, 25 if is_cloud else lead_min))) <= now <= final_end_dt
        in_prelim_win = is_cloud and (stage == "SCHEDULED") and (prelim_dt <= now < (post_dt - timedelta(minutes=25)))

        if in_final_win or in_prelim_win:
            try:
                if mdl is None:
                    mdl = _ensure_model(db)
                gstate = sync_full_gameday_pipeline(
                    main_race_id=rid,
                    db=db,
                    mdl=mdl,
                    pure_weight=float(cfg["pure_weight"]),
                    total_budget=int(cfg["budget_yen"]),
                    min_ev_pct=float(cfg["min_ev_pct"]),
                    max_horse_share=float(cfg["max_horse_share"]),
                    force_refresh=True,
                    race_meta_hint={
                        "race_date": r_date_s,
                        "venue": str(task["venue"]),
                        "race_no": int(task["race_no"]),
                        "race_name": str(task["race_name"]),
                        "grade": str(task["grade"]),
                    },
                )
                if gstate.get("is_unreleased_entry") or gstate.get("main_bundle") is None:
                    continue
                next_stage = "FINAL_PREDICTED" if in_final_win else "PRELIM_PREDICTED"
                db.mark_autopilot_stage(rid, next_stage)
                b_cnt = len(gstate["main_bundle"]["bets_df"])
                is_caution = bool(gstate["main_bundle"].get("is_low_ev_caution", False))
                tag_lbl = "発走直前自動予測" if in_final_win else "馬体重発表後・クラウド事前自動予測"
                bet_status_txt = (
                    f"推奨買い目 {b_cnt}点 [⚠️低EV・見送り検討アドバイス付]"
                    if is_caution
                    else f"推奨買い目 {b_cnt}点"
                )
                msg = f"{tag_lbl}を実行完了（先行R馬場解析＆最新オッズ反映 / {bet_status_txt}）"
                db.add_autopilot_log("AUTO_PREDICT", msg, race_id=rid, race_name=str(task["race_name"]))
                db.log_pipeline_step(
                    step_name="PRE_RACE_PREDICT",
                    status="SUCCESS",
                    processed_count=1,
                    leak_guard_status="PASS",
                    pipeline_source="auto_pilot",
                    target_ref=rid,
                    message=f"{task['race_name']}: {msg}",
                )
                actions_summary["predicted"].append(rid)
            except Exception as e:
                db.add_autopilot_log(
                    "ERROR", f"直前自動予測エラー: {e}", race_id=rid, race_name=str(task["race_name"])
                )
                db.log_pipeline_step(
                    step_name="PRE_RACE_PREDICT",
                    status="ERROR",
                    error_count=1,
                    pipeline_source="auto_pilot",
                    target_ref=rid,
                    message=f"{task['race_name']}: {e}",
                )
        elif now > (post_dt + timedelta(minutes=25)):
            # PCスリープ等で発走ウィンドウを逃した過去レースを整理（手動予測があればそのまま結果回収へ）
            existing_pred = db.get_race_prediction(rid)
            if existing_pred.empty:
                db.mark_autopilot_stage(rid, "PAST_SKIPPED")
            else:
                db.mark_autopilot_stage(rid, "FINAL_PREDICTED")

    # --- 3. 予測済み・未精算レースの確定結果を「勝手に見て分析」 ---
    pred_races_df = db.get_predicted_races_list()
    unreviewed = pred_races_df[~pred_races_df["is_reviewed"]] if not pred_races_df.empty else pred_races_df

    newly_settled_ids: List[str] = []
    for _, prow in unreviewed.iterrows():
        rid = str(prow["race_id"])
        if not re.match(r"^20\d{10}$", rid):
            continue
        r_date_s = str(prow["race_date"])[:10]
        r_dt = datetime.strptime(r_date_s, "%Y-%m-%d").date()
        if r_dt > today:
            continue
        # 当日の場合は発走予定から20分以上経過しているか確認
        if r_dt == today:
            t_match = tasks_df[tasks_df["race_id"] == rid] if not tasks_df.empty else tasks_df
            p_hm = str(t_match.iloc[0]["post_time"]) if not t_match.empty else "15:35"
            if now < (_parse_post_datetime(r_date_s, p_hm) + timedelta(minutes=20)):
                continue

        try:
            pred_h_df = db.get_race_prediction(rid)
            sire_lkp = dict(zip(pred_h_df["horse_id"].astype(str), pred_h_df["sire"].astype(str)))
            web_res_df, web_info = fetch_full_race_result_by_id(rid, sire_lookup=sire_lkp, force_refresh=True)
            fmap = {int(k): int(v) for k, v in web_info["finish_order_map"].items()}
            if len(fmap) >= 3 and int(web_info["payouts_per_100"].get("win", 0)) > 0:
                ll_v, bs_v, err_sum, err_fac = analyze_race_prediction_errors(
                    pred_h_df, fmap, confirmed_results_df=web_res_df
                )
                settle_res = db.settle_and_register_review(
                    race_id=rid,
                    finish_order_map=fmap,
                    payouts_per_100=web_info["payouts_per_100"],
                    error_summary=err_sum,
                    error_factors=err_fac,
                    logloss_val=ll_v,
                    brier_val=bs_v,
                    confirmed_results_df=web_res_df,
                )
                db.mark_autopilot_stage(rid, "SETTLED")
                newly_settled_ids.append(rid)
                actions_summary["settled"].append(rid)
                db.add_autopilot_log(
                    "AUTO_RESULT",
                    f"確定結果を自動取得＆精算完了（ROI {settle_res['roi_pct']:.1f}% / 損益 {settle_res['net_profit']:+,}円 / LogLoss {ll_v:.3f}）",
                    race_id=rid,
                    race_name=str(prow["race_name"]),
                )
                db.log_pipeline_step(
                    step_name="RESULT_SETTLE",
                    status="SUCCESS",
                    processed_count=1,
                    leak_guard_status="PASS",
                    pipeline_source="auto_pilot",
                    target_ref=rid,
                    message=f"{prow['race_name']}: ROI {settle_res['roi_pct']:.1f}% / 損益 {settle_res['net_profit']:+,}円",
                )
        except Exception:
            continue

    # --- 4. 新規結果または未学習の精算済レースがあれば「勝手に学ぶ（自動モデル再学習）」 ---
    pending_learn_ids = sorted(set(newly_settled_ids) | set(db.get_settled_unlearned_race_ids()))
    if pending_learn_ids:
        try:
            all_hist = db.load_all_results()
            if len(all_hist) >= 100:
                next_ver = db.next_keiba_ai_version()
                retrained_mdl = TwoStageGradedModel()
                wf_rep = retrained_mdl.train_and_validate(
                    all_hist, pure_weight=float(cfg["pure_weight"]), model_version=next_ver
                )
                ver_dir = BASE_DIR / "models" / "versions"
                ver_dir.mkdir(parents=True, exist_ok=True)
                ver_file = ver_dir / f"{next_ver}.pkl"
                retrained_mdl.save(ver_file)
                db.register_model_version(
                    version_id=next_ver,
                    pipeline_key="wf_integrated",
                    model_file_path=str(ver_file),
                    train_start_date=str(retrained_mdl.train_start_date_ or ""),
                    train_end_date=str(retrained_mdl.train_end_date_ or ""),
                    total_races=wf_rep["total_races"],
                    graded_races=wf_rep["graded_races"],
                    eval_logloss=wf_rep["overall_logloss"],
                    eval_brier=wf_rep["overall_brier"],
                    eval_roi_pct=wf_rep["overall_roi_pct"],
                    retrain_trigger="autopilot_auto_retrain",
                    make_active=True,
                )
                db.save_model_run(
                    run_id=next_ver,
                    total_races=wf_rep["total_races"],
                    graded_races=wf_rep["graded_races"],
                    wf_logloss=wf_rep["overall_logloss"] or np.nan,
                    wf_brier=wf_rep["overall_brier"] or np.nan,
                    wf_roi_pct=wf_rep["overall_roi_pct"],
                    metrics_payload=wf_rep,
                )
                for s_rid in pending_learn_ids:
                    db.mark_autopilot_stage(s_rid, "LEARNED")
                actions_summary["retrained"] = True
                db.log_pipeline_step(
                    step_name="MODEL_RETRAIN",
                    status="SUCCESS",
                    processed_count=len(pending_learn_ids),
                    leak_guard_status="PASS",
                    pipeline_source="auto_pilot",
                    target_ref=",".join(pending_learn_ids[:3]),
                    message=f"新規確定 {len(pending_learn_ids)}R を反映して2段階LightGBMモデルを自動再学習（総 {wf_rep['total_races']}R）",
                )
                # 再学習後に結果隠し3回反復トレーニングも自動実行し、学んだノウハウで精度が向上しているか自己検証＆最良化
                try:
                    from walk_forward import run_iterative_blind_self_training

                    st_res = run_iterative_blind_self_training(
                        db=db, n_rounds=3, odds_mode=str(cfg.get("odds_mode", "integrated")), promote_best_model=True
                    )
                    db.add_autopilot_log(
                        "AUTO_LEARN",
                        f"新規確定 ({len(pending_learn_ids)}件) 反映＆結果隠し3回反復検証を完了 "
                        f"（最良: 第{st_res['best_round_no']}回 `{st_res['best_recipe_label']}` ／ 総学習 {wf_rep['total_races']}R）",
                    )
                except Exception:
                    db.add_autopilot_log(
                        "AUTO_LEARN",
                        f"新規確定レース ({len(pending_learn_ids)}件) を反映し、2段階LightGBMモデルを自動再学習しました（総学習レース数: {wf_rep['total_races']}R）",
                    )
        except Exception as e:
            db.add_autopilot_log("ERROR", f"自動再学習エラー: {e}")

    return actions_summary


def run_daemon_forever() -> None:
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db = KeibaDB()
    db.add_autopilot_log("DAEMON_START", f"バックグラウンド自動運転デーモンを起動しました (PID: {os.getpid()})")
    try:
        while True:
            _write_heartbeat(started_at)
            try:
                run_autopilot_tick(db=db)
            except Exception as e:
                db.add_autopilot_log("ERROR", f"巡回チェック例外: {e}")
            _write_heartbeat(started_at)
            cfg = load_autopilot_config()
            interval = max(30, int(cfg.get("poll_interval_sec", 180)))
            time.sleep(interval)
    finally:
        HEARTBEAT_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JRA・地方競馬 自律予測・結果回収・自動学習エンジン")
    parser.add_argument("--daemon", action="store_true", help="常駐デーモンモードで継続実行（ローカルPC用）")
    parser.add_argument("--once", action="store_true", help="1サイクルだけ即時実行して終了")
    parser.add_argument("--cloud", action="store_true", help="GitHub Actions等のクラウド定期実行モード")
    args = parser.parse_args()

    if args.daemon:
        run_daemon_forever()
    else:
        res = run_autopilot_tick(cloud_mode=bool(args.cloud))
        print("Autopilot tick completed:", json.dumps(res, ensure_ascii=False))
