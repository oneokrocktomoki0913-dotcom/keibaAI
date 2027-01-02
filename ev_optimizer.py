"""
ev_optimizer.py - Shin市場勝率・単一強さスコア一貫確率導出(Plackett-Luce/MC)・逃げ馬共倒れ割引・EVシュリンケージ・分散投資最適化
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

CIRCLED_NUMS = {
    1: "①", 2: "②", 3: "③", 4: "④", 5: "⑤", 6: "⑥",
    7: "⑦", 8: "⑧", 9: "⑨", 10: "⑩", 11: "⑪", 12: "⑫",
    13: "⑬", 14: "⑭", 15: "⑮", 16: "⑯", 17: "⑰", 18: "⑱",
}


def format_horse_label(horse_no: int, horse_name: str) -> str:
    prefix = CIRCLED_NUMS.get(int(horse_no), f"({int(horse_no)})")
    return f"{prefix}{horse_name}"


def compute_shin_probabilities(win_odds: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Shin (1992, 1993) モデルにより単勝オッズから控除率および大穴バイアス（Favorite-Longshot Bias）を
    非線形除去し、市場推定勝率 (合計=1.0) とインサイダー比率パラメータ z を算出する。
    """
    odds = np.asarray(win_odds, dtype=float)
    odds = np.clip(odds, 1.01, 9999.0)
    q = 1.0 / odds
    overround = float(np.sum(q))

    if overround <= 1.0005 or len(odds) <= 1:
        probs = q / max(overround, 1e-9)
        return probs, 0.0

    def shin_probs_given_z(z: float) -> np.ndarray:
        term = np.sqrt(z * z + 4.0 * (1.0 - z) * (q * q) / overround)
        return (term - z) / (2.0 * (1.0 - z))

    def objective(z: float) -> float:
        return float(np.sum(shin_probs_given_z(z)) - 1.0)

    try:
        f_low = objective(1e-7)
        f_high = objective(0.45)
        if f_low * f_high <= 0:
            z_opt = float(brentq(objective, 1e-7, 0.45, xtol=1e-7))
            probs = shin_probs_given_z(z_opt)
            probs = np.clip(probs, 1e-5, 0.99)
            probs /= np.sum(probs)
            return probs, z_opt
    except Exception:
        pass

    def power_obj(k: float) -> float:
        return float(np.sum(np.power(q, k)) - 1.0)

    try:
        k_opt = float(brentq(power_obj, 1.0, 3.0, xtol=1e-6))
        probs = np.power(q, k_opt)
        probs /= np.sum(probs)
        return probs, 0.02
    except Exception:
        return q / overround, 0.0


def combine_model_and_market_log_odds(
    pure_probs: np.ndarray,
    shin_probs: np.ndarray,
    model_weight: float = 0.45,
    odds_mode: str = "integrated",
    max_positive_logit_shift: float = 1.60,
    max_negative_fav_logit_shift: float = 1.20,
) -> np.ndarray:
    """
    純モデル勝率とShin市場勝率を対数オッズ（Logit）空間でベイズ統合する。
    - odds_mode == "pure"（オッズ不使用モード）の場合は市場オッズを一切混ぜず純モデル勝率を正規化して返す。
    - odds_mode == "integrated"（オッズ統合モード）の場合:
        1. デフォルト比率は 市場 0.55 + 純モデル 0.45（model_weight で任意変更可）。
        2. 大穴馬でモデルが市場より極端に高い確率を出した場合の過信（EV異常インフレ原因）を
           対数オッズ差の双曲線関数ソフト上限でシュリンケージする。
        3. 単勝1倍台（市場勝率35%以上）の圧倒的1強馬で海外実績等により純モデル側が過小評価している場合、
           負方向の乖離幅をソフト制限しつつ市場信頼度を適応的に高め、勝率20%以下への不自然な団子化を防ぐ。
    """
    p_pure = np.clip(np.asarray(pure_probs, dtype=float), 1e-5, 0.995)
    p_pure = p_pure / np.sum(p_pure)

    if str(odds_mode).lower() == "pure":
        return p_pure

    p_mkt = np.clip(np.asarray(shin_probs, dtype=float), 1e-5, 0.995)
    p_mkt = p_mkt / np.sum(p_mkt)

    w_mod_base = float(np.clip(model_weight, 0.0, 1.0))
    if w_mod_base >= 0.999:
        return p_pure
    if w_mod_base <= 0.001:
        return p_mkt

    l_pure = logit(np.clip(p_pure, 1e-5, 1.0 - 1e-5))
    l_mkt = logit(np.clip(p_mkt, 1e-5, 1.0 - 1e-5))
    raw_delta = l_pure - l_mkt

    # 正の乖離（穴馬に対するモデル強気）は max_positive_logit_shift で滑らかにシュリンケージ
    pos_shrunk = max_positive_logit_shift * np.tanh(np.maximum(raw_delta, 0.0) / max_positive_logit_shift)

    # 負の乖離（人気馬に対するモデル弱気）: 市場勝率が高い1強馬ほど海外実績・未観測情報の市場織り込みを尊重
    is_strong_fav = p_mkt >= 0.32
    neg_cap = np.where(is_strong_fav, max_negative_fav_logit_shift, 2.20)
    neg_shrunk = -neg_cap * np.tanh(np.maximum(-raw_delta, 0.0) / neg_cap)

    eff_delta = np.where(raw_delta >= 0.0, pos_shrunk, neg_shrunk)

    # 圧倒的1番人気 (p_mkt >= 0.35) に対しては市場重みの下限を適応的に引き上げる (最大 0.70 市場 / 0.30 モデル)
    fav_boost = np.clip((p_mkt - 0.32) / 0.28, 0.0, 1.0) * 0.15
    w_mod_vec = np.clip(w_mod_base - fav_boost, 0.15, 0.95)

    blended_logit = l_mkt + w_mod_vec * eff_delta
    raw_final = expit(blended_logit)
    raw_final = np.clip(raw_final, 1e-5, 0.995)
    return raw_final / np.sum(raw_final)


def _plackett_luce_trio_tensor(
    strengths: np.ndarray, gamma2: float = 0.93, gamma3: float = 0.87
) -> np.ndarray:
    """
    単一の強さスコアベクトル strengths から Stern補正付き Plackett-Luce モデルにより、
    全順列 (i, j, k) [i!=j!=k] の 1-2-3着同時確率テンソル (N, N, N) を厳密算出する。
    単一ベクトルから導出するため、周辺確率 P(1着), P(2着内), P(3着内) の順序整合性が数学的に保証される。
    """
    n = len(strengths)
    u1 = np.clip(np.asarray(strengths, dtype=float), 1e-7, None)
    u1 = u1 / np.sum(u1)
    u2 = np.power(u1, gamma2)
    u3 = np.power(u1, gamma3)

    p1 = u1

    denom2 = np.sum(u2) - u2[:, None]
    p2_given_1 = u2[None, :] / np.clip(denom2, 1e-12, None)
    np.fill_diagonal(p2_given_1, 0.0)
    row_s2 = p2_given_1.sum(axis=1, keepdims=True)
    p2_given_1 = np.divide(p2_given_1, row_s2, out=np.zeros_like(p2_given_1), where=row_s2 > 0)

    total_u3 = np.sum(u3)
    denom3 = total_u3 - u3[:, None, None] - u3[None, :, None]
    p3_given_12 = np.broadcast_to(u3[None, None, :], (n, n, n)).copy() / np.clip(denom3, 1e-12, None)

    idx = np.arange(n)
    p3_given_12[idx, idx, :] = 0.0
    p3_given_12[idx, :, idx] = 0.0
    p3_given_12[:, idx, idx] = 0.0

    sum3 = p3_given_12.sum(axis=2, keepdims=True)
    p3_given_12 = np.divide(p3_given_12, sum3, out=np.zeros_like(p3_given_12), where=sum3 > 0)

    return p1[:, None, None] * p2_given_1[:, :, None] * p3_given_12


def _monte_carlo_plackett_luce_tensor(
    strengths: np.ndarray,
    n_sims: int = 25000,
    seed: int = 42,
) -> np.ndarray:
    """
    Gumbel-Max トリックを用いた単一強さスコアからの高速ベクトル化モンテカルロ・シミュレーション。
    method='monte_carlo' が指定された場合に使用可能。
    """
    n = len(strengths)
    u = np.clip(np.asarray(strengths, dtype=float), 1e-7, None)
    u = u / np.sum(u)
    log_u = np.log(u)

    rng = np.random.default_rng(seed)
    gumbel_noise = rng.gumbel(loc=0.0, scale=1.0, size=(n_sims, n))
    scores = log_u[None, :] + gumbel_noise
    top3_idx = np.argpartition(-scores, kth=min(2, n - 1), axis=1)[:, :3]
    top3_scores = np.take_along_axis(scores, top3_idx, axis=1)
    order_in_top3 = np.argsort(-top3_scores, axis=1)
    ranked_top3 = np.take_along_axis(top3_idx, order_in_top3, axis=1)

    joint = np.zeros((n, n, n), dtype=float)
    np.add.at(joint, (ranked_top3[:, 0], ranked_top3[:, 1], ranked_top3[:, 2]), 1.0 / float(n_sims))
    return joint


def estimate_lead_runner_intensities(df: pd.DataFrame) -> np.ndarray:
    """
    発走前に確定している過去走の通過順指標（prev1_c4_ratio, prev3_c4_ratio_mean, early_speed_index）のみから、
    各馬の「ハナ・先行争い負荷（逃げ度合い 0.0〜1.0）」をリークなしで推定する。
    """
    n = len(df)
    p1 = (
        df["prev1_c4_ratio"].fillna(0.50).astype(float).to_numpy()
        if "prev1_c4_ratio" in df.columns
        else np.full(n, 0.50)
    )
    p3 = (
        df["prev3_c4_ratio_mean"].fillna(0.50).astype(float).to_numpy()
        if "prev3_c4_ratio_mean" in df.columns
        else p1.copy()
    )
    eff_c4 = 0.55 * p1 + 0.45 * p3

    # eff_c4 <= 0.14 は純粋な逃げタイプ (intensity ≈ 0.85〜1.0), 0.15〜0.28 は先行前目 (0.25〜0.75), 0.35以上は0
    intensities = np.clip((0.32 - eff_c4) / 0.22, 0.0, 1.0)
    return intensities


def compute_consistent_probabilities_and_exotics(
    strength_probs: np.ndarray,
    lead_intensities: Optional[np.ndarray] = None,
    method: str = "plackett_luce",
    mc_sims: int = 25000,
    mc_seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    単一の最終強さスコア (strength_probs) から 1着率・2着内率・3着内率・馬連・ワイド・三連複同時確率を一貫算出する。
    1. 周辺確率 (win_prob, top2_prob, top3_prob) は単一強さスコアから導出するため、
       1着率上位馬と下位馬の3着内率逆転現象が一切発生しない。
    2. 連系同時確率 (quinella_mat, wide_mat, joint_123) には「逃げ馬同士のペース競合・共倒れ割引（負の相関）」を適用する。
    """
    n = len(strength_probs)
    u = np.clip(np.asarray(strength_probs, dtype=float), 1e-6, 0.995)
    u = u / np.sum(u)

    if method == "monte_carlo":
        base_joint = _monte_carlo_plackett_luce_tensor(u, n_sims=mc_sims, seed=mc_seed)
    else:
        base_joint = _plackett_luce_trio_tensor(u, gamma2=0.93, gamma3=0.88)

    tot = float(np.sum(base_joint))
    if tot > 0:
        base_joint = base_joint / tot

    # 単一スコアから導出された厳密整合的な周辺確率
    p_1st = base_joint.sum(axis=(1, 2))
    p_2nd = base_joint.sum(axis=(0, 2))
    p_3rd = base_joint.sum(axis=(0, 1))
    p_top2 = np.clip(p_1st + p_2nd, p_1st, 0.99)
    p_top3 = np.clip(p_1st + p_2nd + p_3rd, p_top2, 0.995)

    # 連系テンソルに対する「逃げ馬同士の共倒れ割引（負の相関）」適用
    corr_joint = base_joint.copy()
    duel_pair_multiplier = np.ones((n, n), dtype=float)

    if lead_intensities is not None:
        lead = np.clip(np.asarray(lead_intensities, dtype=float), 0.0, 1.0)
        n_strong_leaders = float(np.sum(lead >= 0.65))
        crowd_factor = 1.0 + 0.18 * max(n_strong_leaders - 2.0, 0.0)

        # ペア共倒れ係数: 両馬とも逃げ度合いが高いとき exp(-0.48 * L_i * L_j * crowd) で同時好走確率を割引
        pair_conflict = np.outer(lead, lead)
        np.fill_diagonal(pair_conflict, 0.0)
        duel_pair_multiplier = np.exp(-0.48 * crowd_factor * pair_conflict)
        np.fill_diagonal(duel_pair_multiplier, 1.0)

        # 3頭順列 (i, j, k) 内の全3ペアについて競合割引を反映し、総確率質量を1.0に再正規化
        trio_mult = (
            duel_pair_multiplier[:, :, None]
            * duel_pair_multiplier[:, None, :]
            * duel_pair_multiplier[None, :, :]
        )
        corr_joint = corr_joint * trio_mult
        c_mass = float(np.sum(corr_joint))
        if c_mass > 0:
            corr_joint = corr_joint / c_mass

    # 馬連行列 (i, j)
    p_12 = corr_joint.sum(axis=2)
    quinella_mat = p_12 + p_12.T
    np.fill_diagonal(quinella_mat, 0.0)

    # ワイド行列 (i, j)
    p_13 = corr_joint.sum(axis=1)
    p_23 = corr_joint.sum(axis=0)
    wide_mat = (p_12 + p_12.T) + (p_13 + p_13.T) + (p_23 + p_23.T)
    np.fill_diagonal(wide_mat, 0.0)

    return {
        "win_prob": p_1st,
        "top2_prob": p_top2,
        "top3_prob": p_top3,
        "base_joint_123": base_joint,
        "joint_123": corr_joint,
        "quinella_mat": quinella_mat,
        "wide_mat": wide_mat,
        "duel_pair_multiplier": duel_pair_multiplier,
    }


def shrink_probability_and_guard_ev(
    model_prob: float,
    market_prob: float,
    est_odds: float,
    tau_prior: float = 0.020,
    soft_ev_knee_pct: float = 190.0,
    max_ev_cap_pct: float = 280.0,
) -> Tuple[float, float]:
    """
    極端な大穴に対するモデルの確率過大評価を抑える2段階シュリンケージ＋EV上限ガード。
    1. 市場確率が極小の大穴ほどベイズ信頼度重み alpha = p_mkt / (p_mkt + tau) で市場確率側へ引き戻す。
    2. シュリンケージ後も soft_ev_knee_pct (190%) を超える高EV領域は双曲線正接で滑らかに減衰させ、
       max_ev_cap_pct (280% < 300%) を上限として EV 500%〜1000% の異常値インフレを防止する。
    """
    p_mod = float(np.clip(model_prob, 1e-6, 0.99))
    p_mkt = float(np.clip(market_prob, 1e-6, 0.99))
    odds = float(max(est_odds, 1.01))

    if p_mod > p_mkt:
        alpha = float(np.clip(0.32 + 0.68 * (p_mkt / (p_mkt + tau_prior)), 0.32, 0.96))
        p_eff = p_mkt + alpha * (p_mod - p_mkt)
    else:
        p_eff = p_mod

    raw_ev = p_eff * odds * 100.0
    if raw_ev > soft_ev_knee_pct:
        headroom = max(max_ev_cap_pct - soft_ev_knee_pct, 10.0)
        guarded_ev = soft_ev_knee_pct + headroom * float(np.tanh((raw_ev - soft_ev_knee_pct) / 110.0))
        p_eff = guarded_ev / (odds * 100.0)
    else:
        guarded_ev = raw_ev

    return float(np.clip(p_eff, 1e-6, 0.99)), float(round(guarded_ev, 1))


def estimate_place_odds(
    win_odds: np.ndarray,
    shin_probs: np.ndarray,
    provided_place_odds: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    複勝オッズが未取得の場合、Shin市場勝率から単一Plackett-Luceで導出した市場3着内率と
    JRA/地方複勝控除率（払戻率約80%＋人気薄ディスカウント）を用いて現実的な複勝オッズを推定する。
    """
    n = len(win_odds)
    mkt_tensors = compute_consistent_probabilities_and_exotics(shin_probs, lead_intensities=None)
    p_mkt_top3 = np.clip(mkt_tensors["top3_prob"], 0.003, 0.96)
    place_slots = 3.0 if n >= 8 else 2.0
    p_mkt_place = p_mkt_top3 * (place_slots / 3.0)

    effective_return = 0.80 * np.power(p_mkt_place, 0.04)
    est = np.clip(effective_return / p_mkt_place, 1.10, 120.0)
    est = np.round(est, 2)

    if provided_place_odds is not None:
        prov = np.asarray(provided_place_odds, dtype=float)
        valid = ~np.isnan(prov) & (prov >= 1.0)
        est = np.where(valid, prov, est)
    return est


def build_ev_and_portfolio(
    pred_df: pd.DataFrame,
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
    max_anchor_horse_share: Optional[float] = None,
    kelly_fraction: float = 0.25,
    max_tickets: int = 12,
    max_ev_cap_pct: float = 280.0,
    prob_method: str = "plackett_luce",
    allowed_ticket_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    全券種（単勝・複勝・ワイド・馬連・三連複）の期待値算出とリスク分散ポートフォリオ最適化を実行する。

    改善仕様:
      1. 単一強さスコア (final_win_prob) から 1着・2着内・3着内・連系同時確率を一貫算出（逆転現象ゼロ）
      2. 逃げ馬同士のペア・三連複にはペース競合による共倒れ割引（負の相関）を適用
      3. 大穴の確率過信シュリンケージ＋EV上限ガード (デフォルト最大280% < 300%) を適用
      4. 同一馬が絡む買い目の合計金額を総予算の50〜60%以内（max_horse_share）に厳格制限し、
         さらに特定1頭の穴馬への買い目点数集中も抑制
      5. 単勝EV < 100% でも 3着内率 >= 30% の実力人気馬は排除せず、「実力人気馬 × プラスEV穴馬」連系を積極構成
    """
    if allowed_ticket_types is None:
        allowed_ticket_types = ["単勝", "複勝", "ワイド", "馬連", "三連複"]

    df = pred_df.sort_values("horse_no").reset_index(drop=True).copy()
    n = len(df)
    if n < 3:
        return {
            "horse_table": df,
            "bets_df": pd.DataFrame(),
            "is_pass": True,
            "pass_reason": "出走頭数不足",
            "is_low_ev_caution": True,
            "recommendation_level": "対象外（頭数不足）",
            "caution_message": "出走頭数が3頭未満のため買い目を生成できません。",
            "max_candidate_ev_pct": 0.0,
        }

    horse_nos = df["horse_no"].astype(int).to_numpy()
    horse_names = df["horse_name"].astype(str).to_numpy()
    labels = [format_horse_label(hno, hnm) for hno, hnm in zip(horse_nos, horse_names)]

    win_odds = df["win_odds"].astype(float).to_numpy()
    shin_probs = df["shin_win_prob"].astype(float).to_numpy()
    shin_probs = np.clip(shin_probs, 1e-6, 0.995)
    shin_probs = shin_probs / np.sum(shin_probs)

    strength_probs = df["final_win_prob"].astype(float).to_numpy()
    strength_probs = np.clip(strength_probs, 1e-6, 0.995)
    strength_probs = strength_probs / np.sum(strength_probs)

    lead_intensities = estimate_lead_runner_intensities(df)

    # モデル側: 単一強さスコアからの一貫周辺確率 ＋ 逃げ馬共倒れ割引付き連系同時確率
    model_exotics = compute_consistent_probabilities_and_exotics(
        strength_probs,
        lead_intensities=lead_intensities,
        method=prob_method,
    )
    # 市場側: Shin市場勝率からの基準同時確率（想定連系オッズおよびシュリンケージ基準用）
    mkt_exotics = compute_consistent_probabilities_and_exotics(
        shin_probs,
        lead_intensities=None,
        method="plackett_luce",
    )

    final_win_probs = model_exotics["win_prob"]
    final_top2 = model_exotics["top2_prob"]
    final_top3 = model_exotics["top3_prob"]
    mkt_top3 = np.clip(mkt_exotics["top3_prob"], 1e-5, 0.98)

    prov_place = df["place_odds_low"].to_numpy() if "place_odds_low" in df.columns else None
    place_odds = estimate_place_odds(win_odds, shin_probs, prov_place)

    # 単勝・複勝もシュリンケージ＆EV上限ガードを通して記録
    win_evs = np.zeros(n, dtype=float)
    place_evs = np.zeros(n, dtype=float)
    shrunk_win_p = np.zeros(n, dtype=float)
    shrunk_place_p = np.zeros(n, dtype=float)
    place_slots = 3.0 if n >= 8 else 2.0

    for i in range(n):
        sw_p, sw_ev = shrink_probability_and_guard_ev(
            final_win_probs[i],
            shin_probs[i],
            win_odds[i],
            tau_prior=0.020,
            max_ev_cap_pct=max_ev_cap_pct,
        )
        shrunk_win_p[i] = sw_p
        win_evs[i] = sw_ev

        p_mod_pl = final_top3[i] * (place_slots / 3.0)
        p_mkt_pl = mkt_top3[i] * (place_slots / 3.0)
        sp_p, sp_ev = shrink_probability_and_guard_ev(
            p_mod_pl,
            p_mkt_pl,
            place_odds[i],
            tau_prior=0.045,
            max_ev_cap_pct=max_ev_cap_pct,
        )
        shrunk_place_p[i] = sp_p
        place_evs[i] = sp_ev

    df["final_win_prob"] = final_win_probs
    df["final_top2_prob"] = final_top2
    df["final_top3_prob"] = final_top3
    df["lead_intensity"] = np.round(lead_intensities, 3)
    df["place_odds_est"] = place_odds
    df["fair_odds"] = np.round(1.0 / np.clip(final_win_probs, 1e-4, 0.99), 2)
    df["win_ev"] = win_evs
    df["place_ev"] = place_evs

    # 実力人気馬フラグ: 単勝EV < 100% でも 3着内率 >= 30% の馬は連系の有力軸として保護
    is_solid_popular = (win_evs < 100.0) & (final_top3 >= 0.30)
    is_value_horse = (
        (win_evs >= 100.0)
        | (place_evs >= 102.0)
        | (df["pure_win_prob"].to_numpy() > shin_probs * 1.06)
    )

    # 基準EV未満のレースでも相対的に最も期待値・モデル評価効率が良い馬を拾うための相対妙味マスク
    best_single_ev = np.maximum(win_evs, place_evs)
    rel_ev_ratio = df["pure_win_prob"].to_numpy() / np.clip(shin_probs, 1e-5, 1.0)
    rel_score = best_single_ev + 15.0 * np.clip(rel_ev_ratio, 0.5, 2.0)
    rel_rank_order = np.argsort(-rel_score)
    is_rel_value = is_value_horse.copy()
    is_rel_value[rel_rank_order[: min(4, n)]] = True

    top3_rank_order = np.argsort(-final_top3)
    top3_top_set = set(int(x) for x in top3_rank_order[: min(3, n)])
    in_top_pool = np.zeros(n, dtype=bool)
    in_top_pool[top3_rank_order[: min(9, n)]] = True
    exotic_eligible = is_value_horse | is_rel_value | is_solid_popular | in_top_pool

    all_candidates: List[Dict[str, Any]] = []

    # 1. 単勝候補（基準達成フラグ meets_strict と相対上位フォールバック候補を一括収集）
    if "単勝" in allowed_ticket_types:
        for i in range(n):
            p_eff = float(shrunk_win_p[i])
            ev = float(win_evs[i])
            meets_strict = bool(ev >= min_ev_pct and final_win_probs[i] >= 0.025)
            is_viable = bool(meets_strict or final_win_probs[i] >= 0.025 or (i in top3_top_set))
            if is_viable:
                all_candidates.append(
                    {
                        "ticket_type": "単勝",
                        "horses_idx": (i,),
                        "selection_nos": f"{horse_nos[i]}",
                        "selection_names": labels[i],
                        "est_prob": p_eff,
                        "est_odds": round(float(win_odds[i]), 2),
                        "expected_value": ev,
                        "has_solid_anchor": bool(final_top3[i] >= 0.30),
                        "pairs_solid_and_value": False,
                        "pairs_anchor_and_rel": bool(final_top3[i] >= 0.30 and is_rel_value[i]),
                        "meets_strict": meets_strict,
                    }
                )

    # 2. 複勝候補
    if "複勝" in allowed_ticket_types:
        for i in range(n):
            p_eff = float(shrunk_place_p[i])
            ev = float(place_evs[i])
            meets_strict = bool(ev >= min_ev_pct and final_top3[i] >= 0.14)
            is_viable = bool(meets_strict or final_top3[i] >= 0.12 or (i in top3_top_set))
            if is_viable:
                all_candidates.append(
                    {
                        "ticket_type": "複勝",
                        "horses_idx": (i,),
                        "selection_nos": f"{horse_nos[i]}",
                        "selection_names": labels[i],
                        "est_prob": p_eff,
                        "est_odds": round(float(place_odds[i]), 2),
                        "expected_value": ev,
                        "has_solid_anchor": bool(final_top3[i] >= 0.30),
                        "pairs_solid_and_value": False,
                        "pairs_anchor_and_rel": bool(final_top3[i] >= 0.30),
                        "meets_strict": meets_strict,
                    }
                )

    # 3. ワイド・馬連候補（実力人気馬 × プラスEV/相対妙味馬の連系を重点評価）
    q_mod = model_exotics["quinella_mat"]
    q_mkt = np.clip(mkt_exotics["quinella_mat"], 1e-6, 0.95)
    w_mod = model_exotics["wide_mat"]
    w_mkt = np.clip(mkt_exotics["wide_mat"], 1e-6, 0.98)

    eligible_indices = [idx for idx in range(n) if exotic_eligible[idx]]
    for i, j in combinations(eligible_indices, 2):
        has_anchor = bool(is_solid_popular[i] or is_solid_popular[j] or final_top3[i] >= 0.30 or final_top3[j] >= 0.30)
        has_val = bool(is_value_horse[i] or is_value_horse[j])
        has_rel_val = bool(has_val or is_rel_value[i] or is_rel_value[j] or (i in top3_top_set and j in top3_top_set))
        if not has_rel_val:
            continue
        is_solid_x_value = bool(
            (is_solid_popular[i] and is_value_horse[j]) or (is_solid_popular[j] and is_value_horse[i])
        )
        is_anchor_x_rel = bool(
            is_solid_x_value or (has_anchor and (is_rel_value[i] or is_rel_value[j]))
        )
        eff_min_ev = max(101.5, min_ev_pct - 3.5) if is_solid_x_value else (max(102.0, min_ev_pct - 2.5) if has_anchor else min_ev_pct)

        if "ワイド" in allowed_ticket_types:
            o_w = float(np.clip(0.775 / w_mkt[i, j], 1.15, 220.0))
            p_w_eff, ev_w = shrink_probability_and_guard_ev(
                float(w_mod[i, j]),
                float(w_mkt[i, j]),
                o_w,
                tau_prior=0.025,
                max_ev_cap_pct=max_ev_cap_pct,
            )
            meets_strict_w = bool(has_val and ev_w >= eff_min_ev and p_w_eff >= 0.035)
            is_viable_w = bool(meets_strict_w or p_w_eff >= 0.030 or (i in top3_top_set and j in top3_top_set))
            if is_viable_w:
                all_candidates.append(
                    {
                        "ticket_type": "ワイド",
                        "horses_idx": (i, j),
                        "selection_nos": f"{horse_nos[i]}-{horse_nos[j]}",
                        "selection_names": f"{labels[i]} - {labels[j]}",
                        "est_prob": p_w_eff,
                        "est_odds": round(o_w, 1),
                        "expected_value": ev_w,
                        "has_solid_anchor": has_anchor,
                        "pairs_solid_and_value": is_solid_x_value,
                        "pairs_anchor_and_rel": is_anchor_x_rel,
                        "meets_strict": meets_strict_w,
                    }
                )

        if "馬連" in allowed_ticket_types:
            o_q = float(np.clip(0.775 / q_mkt[i, j], 1.4, 800.0))
            p_q_eff, ev_q = shrink_probability_and_guard_ev(
                float(q_mod[i, j]),
                float(q_mkt[i, j]),
                o_q,
                tau_prior=0.012,
                max_ev_cap_pct=max_ev_cap_pct,
            )
            meets_strict_q = bool(has_val and ev_q >= eff_min_ev and p_q_eff >= 0.012)
            is_viable_q = bool(meets_strict_q or p_q_eff >= 0.010 or (i in top3_top_set and j in top3_top_set))
            if is_viable_q:
                all_candidates.append(
                    {
                        "ticket_type": "馬連",
                        "horses_idx": (i, j),
                        "selection_nos": f"{horse_nos[i]}-{horse_nos[j]}",
                        "selection_names": f"{labels[i]} - {labels[j]}",
                        "est_prob": p_q_eff,
                        "est_odds": round(o_q, 1),
                        "expected_value": ev_q,
                        "has_solid_anchor": has_anchor,
                        "pairs_solid_and_value": is_solid_x_value,
                        "pairs_anchor_and_rel": is_anchor_x_rel,
                        "meets_strict": meets_strict_q,
                    }
                )

    # 4. 三連複候補
    if "三連複" in allowed_ticket_types:
        j_mod = model_exotics["joint_123"]
        j_mkt = mkt_exotics["joint_123"]
        trio_pool = sorted(
            eligible_indices,
            key=lambda idx: float(final_top3[idx]) * (1.15 if is_value_horse[idx] else (1.06 if is_rel_value[idx] else 1.0)),
            reverse=True,
        )[: min(8, len(eligible_indices))]
        trio_pool = sorted(trio_pool)

        for i, j, k in combinations(trio_pool, 3):
            has_val_t = bool(is_value_horse[i] or is_value_horse[j] or is_value_horse[k])
            has_rel_t = bool(has_val_t or is_rel_value[i] or is_rel_value[j] or is_rel_value[k])
            if not has_rel_t:
                continue
            p_trio_raw = float(
                j_mod[i, j, k]
                + j_mod[i, k, j]
                + j_mod[j, i, k]
                + j_mod[j, k, i]
                + j_mod[k, i, j]
                + j_mod[k, j, i]
            )
            p_mkt_trio = float(
                max(
                    j_mkt[i, j, k]
                    + j_mkt[i, k, j]
                    + j_mkt[j, i, k]
                    + j_mkt[j, k, i]
                    + j_mkt[k, i, j]
                    + j_mkt[k, j, i],
                    1e-6,
                )
            )
            o_trio = float(np.clip(0.750 / p_mkt_trio, 1.8, 1800.0))
            p_trio_eff, ev_trio = shrink_probability_and_guard_ev(
                p_trio_raw,
                p_mkt_trio,
                o_trio,
                tau_prior=0.006,
                max_ev_cap_pct=max_ev_cap_pct,
            )
            has_anchor = bool(final_top3[i] >= 0.30 or final_top3[j] >= 0.30 or final_top3[k] >= 0.30)
            has_solid_pop = bool(is_solid_popular[i] or is_solid_popular[j] or is_solid_popular[k])
            eff_min_ev = max(102.5, min_ev_pct - 2.5) if has_solid_pop else (max(103.0, min_ev_pct - 1.5) if has_anchor else (min_ev_pct + 3.0))
            meets_strict_t = bool(has_val_t and ev_trio >= eff_min_ev and p_trio_eff >= 0.007)
            is_viable_t = bool(meets_strict_t or p_trio_eff >= 0.006 or {i, j, k} == top3_top_set)
            if is_viable_t:
                all_candidates.append(
                    {
                        "ticket_type": "三連複",
                        "horses_idx": (i, j, k),
                        "selection_nos": f"{horse_nos[i]}-{horse_nos[j]}-{horse_nos[k]}",
                        "selection_names": f"{labels[i]} - {labels[j]} - {labels[k]}",
                        "est_prob": p_trio_eff,
                        "est_odds": round(o_trio, 1),
                        "expected_value": ev_trio,
                        "has_solid_anchor": has_anchor,
                        "pairs_solid_and_value": has_solid_pop,
                        "pairs_anchor_and_rel": bool(has_solid_pop or has_anchor),
                        "meets_strict": meets_strict_t,
                    }
                )

    # 万一 allowed_ticket_types の指定が特殊で候補が空の場合の最終セーフティネット（買い目0点を完全に防止）
    if not all_candidates:
        best_i = int(np.argmax(final_win_probs))
        fallback_ttype = allowed_ticket_types[0] if allowed_ticket_types else "単勝"
        if fallback_ttype == "複勝":
            all_candidates.append(
                {
                    "ticket_type": "複勝",
                    "horses_idx": (best_i,),
                    "selection_nos": f"{horse_nos[best_i]}",
                    "selection_names": labels[best_i],
                    "est_prob": float(shrunk_place_p[best_i]),
                    "est_odds": round(float(place_odds[best_i]), 2),
                    "expected_value": float(place_evs[best_i]),
                    "has_solid_anchor": True,
                    "pairs_solid_and_value": False,
                    "pairs_anchor_and_rel": True,
                    "meets_strict": False,
                }
            )
        else:
            all_candidates.append(
                {
                    "ticket_type": "単勝",
                    "horses_idx": (best_i,),
                    "selection_nos": f"{horse_nos[best_i]}",
                    "selection_names": labels[best_i],
                    "est_prob": float(shrunk_win_p[best_i]),
                    "est_odds": round(float(win_odds[best_i]), 2),
                    "expected_value": float(win_evs[best_i]),
                    "has_solid_anchor": True,
                    "pairs_solid_and_value": False,
                    "pairs_anchor_and_rel": True,
                    "meets_strict": False,
                }
            )

    # 1頭あたり投資上限: 原則 総予算の50〜60%以内（本命軸でも最大70%以内、かつ穴馬1頭への点数集中も制限）
    base_share = float(np.clip(max_horse_share, 0.30, 0.60))
    anchor_share = (
        float(np.clip(max_anchor_horse_share, base_share, 0.70))
        if max_anchor_horse_share is not None
        else base_share
    )
    budget_100 = max(100, int(total_budget // 100) * 100)
    per_horse_yen_cap: Dict[int, int] = {}
    per_horse_ticket_cap: Dict[int, int] = {}
    for h_i in range(n):
        is_main_anchor = bool(final_top3[h_i] >= 0.45 and win_odds[h_i] <= 4.0)
        sh = anchor_share if is_main_anchor else base_share
        per_horse_yen_cap[h_i] = max(100, int((total_budget * sh) // 100) * 100)
        # 単勝10倍以上の穴馬1頭が全買い目の過半数を占拠するのを禁止
        per_horse_ticket_cap[h_i] = (
            max(3, int(max_tickets * 0.45)) if win_odds[h_i] >= 10.0 else max(4, int(max_tickets * 0.65))
        )

    type_cap_ratio = {"単勝": 0.35, "複勝": 0.35, "ワイド": 0.25, "馬連": 0.22, "三連複": 0.15}

    def _allocate_portfolio(
        sorted_cands: List[Dict[str, Any]], eff_max_tickets: int
    ) -> Tuple[List[Dict[str, Any]], List[int], Dict[int, int], Dict[int, int], int, List[int]]:
        sel = sorted_cands[: max(eff_max_tickets * 3, 30)]
        h_exp: Dict[int, int] = {i: 0 for i in range(n)}
        h_tcnt: Dict[int, int] = {i: 0 for i in range(n)}
        st_list = [0] * len(sel)
        act_cnt = 0
        sp_yen = 0

        t_caps = [
            max(100, int((budget_100 * type_cap_ratio.get(c["ticket_type"], 0.20)) // 100) * 100)
            for c in sel
        ]
        k_sum = max(sum(c["kelly_frac"] for c in sel[:eff_max_tickets]), 1e-6)
        sc_fac = min(3.2, 0.85 / k_sum)
        tgt_stakes = [
            min(
                t_caps[idx],
                max(100, int(round((budget_100 * c["kelly_frac"] * sc_fac) / 100.0)) * 100),
            )
            for idx, c in enumerate(sel)
        ]

        prog_flag = True
        while prog_flag and sp_yen + 100 <= budget_100:
            prog_flag = False
            for idx, c in enumerate(sel):
                if sp_yen + 100 > budget_100:
                    break
                if st_list[idx] == 0:
                    if act_cnt >= eff_max_tickets:
                        continue
                    if any(h_tcnt[h_i] + 1 > per_horse_ticket_cap[h_i] for h_i in c["horses_idx"]):
                        continue
                if st_list[idx] >= tgt_stakes[idx] or st_list[idx] + 100 > t_caps[idx]:
                    continue
                if any(h_exp[h_i] + 100 > per_horse_yen_cap[h_i] for h_i in c["horses_idx"]):
                    continue

                if st_list[idx] == 0:
                    act_cnt += 1
                    for h_i in c["horses_idx"]:
                        h_tcnt[h_i] += 1
                st_list[idx] += 100
                sp_yen += 100
                for h_i in c["horses_idx"]:
                    h_exp[h_i] += 100
                prog_flag = True

        return sel, st_list, h_exp, h_tcnt, sp_yen, t_caps

    # Step A: まず従来通りの厳格期待値基準（min_ev_pct）クリア候補のみでポートフォリオ構築を試行
    strict_candidates = [dict(c) for c in all_candidates if c["meets_strict"]]
    for c in strict_candidates:
        p = c["est_prob"]
        b = max(c["est_odds"] - 1.0, 0.05)
        edge = max(0.0, (c["expected_value"] / 100.0) - 1.0)
        raw_kelly = max(0.0, edge / b) * kelly_fraction
        stability_boost = 1.22 if c["pairs_solid_and_value"] else (1.12 if c["has_solid_anchor"] else 1.0)
        # p^0.35 を掛けることで極低確率の大穴ばかりが上位を独占するのを防ぐ
        c["kelly_frac"] = raw_kelly
        c["utility"] = edge * (p ** 0.35) * stability_boost

    total_kelly_demand = sum(c["kelly_frac"] for c in strict_candidates)
    strict_best_ev = max((c["expected_value"] for c in strict_candidates), default=0.0)

    use_fallback_mode = False
    fallback_reason_code = ""
    selected: List[Dict[str, Any]] = []
    stakes: List[int] = []
    horse_exposure: Dict[int, int] = {i: 0 for i in range(n)}
    horse_ticket_cnt: Dict[int, int] = {i: 0 for i in range(n)}
    spent = 0
    ticket_caps: List[int] = []

    if not strict_candidates:
        use_fallback_mode = True
        fallback_reason_code = "below_min_ev"
    elif total_kelly_demand < 0.012 or strict_best_ev < max(101.5, min_ev_pct - 3.0):
        use_fallback_mode = True
        fallback_reason_code = "thin_edge"
    else:
        strict_sorted = sorted(strict_candidates, key=lambda x: x["utility"], reverse=True)
        selected, stakes, horse_exposure, horse_ticket_cnt, spent, ticket_caps = _allocate_portfolio(
            strict_sorted, max_tickets
        )
        if spent < 300 or not any(s > 0 for s in stakes):
            use_fallback_mode = True
            fallback_reason_code = "constraint_shortfall"

    # Step B: 基準未達・薄エッジ時も買い目を0点（見送り）にせず、モデル評価×相対EV効率上位から厳選提案を生成
    if use_fallback_mode:
        fb_candidates = [dict(c) for c in all_candidates]
        for c in fb_candidates:
            p = float(c["est_prob"])
            ev_ratio = max(float(c["expected_value"]) / 100.0, 0.20)
            strict_boost = 1.35 if c["meets_strict"] else (1.16 if c["expected_value"] >= 100.0 else 1.0)
            anchor_boost = (
                1.22
                if (c.get("pairs_solid_and_value") or c.get("pairs_anchor_and_rel"))
                else (1.12 if c["has_solid_anchor"] else 1.0)
            )
            # EV <= 100% でもゼロにならず、控除率負けが最小かつ的中安定度の高い上位候補を優先する相対効率スコア
            rel_utility = (ev_ratio ** 3.2) * (p ** 0.32) * anchor_boost * strict_boost
            c["utility"] = rel_utility
            c["kelly_frac"] = max(0.005, rel_utility * 0.14)

        fb_sorted = sorted(
            fb_candidates,
            key=lambda x: (x["utility"], x["expected_value"], x["est_prob"]),
            reverse=True,
        )
        # 低期待値局面では無駄に点数を広げすぎず厳選（最大6点目安、ただし予算上限制約を満たす範囲で分散）
        fb_max_tickets = max(4, min(max_tickets, 6))
        selected, stakes, horse_exposure, horse_ticket_cnt, spent, ticket_caps = _allocate_portfolio(
            fb_sorted, fb_max_tickets
        )

        # 極小予算などで万一0円になった場合も最低1点は必ず割り当てる
        if spent == 0 and selected:
            for idx_s, c_s in enumerate(selected):
                if all(horse_exposure[h_i] + 100 <= per_horse_yen_cap[h_i] for h_i in c_s["horses_idx"]):
                    stakes[idx_s] = 100
                    spent = 100
                    for h_i in c_s["horses_idx"]:
                        horse_exposure[h_i] += 100
                        horse_ticket_cnt[h_i] += 1
                    break

    final_rows: List[Dict[str, Any]] = []
    duel_mat = model_exotics["duel_pair_multiplier"]
    utility_rank_map = {idx: rk + 1 for rk, idx in enumerate(range(len(selected)))}

    for idx, c in enumerate(selected):
        if stakes[idx] > 0:
            st_yen = int(stakes[idx])
            ttype = str(c["ticket_type"])
            h_idxs = c["horses_idx"]
            p_pct = c["est_prob"] * 100.0
            ev_v = float(c["expected_value"])
            od_v = float(c["est_odds"])
            is_rel_pick = bool(ev_v < min_ev_pct or not c.get("meets_strict", False))

            # --- ① なぜその券種を選んだか (ticket_reason & short_reason) ---
            if ttype == "単勝":
                hi = h_idxs[0]
                pl_ev_i = float(place_evs[hi])
                if is_rel_pick:
                    short_r = f"相対EV上位({ev_v:.0f}%)・AI勝率{p_pct:.1f}%効率優先"
                    ticket_r = (
                        f"基準期待値（{min_ev_pct:.0f}%）には届かないものの、推定1着率 {p_pct:.1f}% × 単勝 {od_v:.1f}倍で"
                        f"期待値 {ev_v:.0f}%（複勝想定EV {pl_ev_i:.0f}%）とレース内で相対的なリターン効率が上位のため単勝を選定しました。"
                    )
                elif ev_v >= pl_ev_i + 3.0:
                    short_r = f"単勝EV {ev_v:.0f}%（複勝EV {pl_ev_i:.0f}%より頭妙味優位）"
                    ticket_r = (
                        f"複勝EV（{pl_ev_i:.0f}%・想定{place_odds[hi]:.1f}倍）と比較して単勝EV（{ev_v:.0f}%・単勝{od_v:.1f}倍）の方が高く、"
                        f"推定1着率 {p_pct:.1f}% に対する勝ち切りリターンが優位なため単勝を採用しました。"
                    )
                else:
                    short_r = f"単勝EV {ev_v:.0f}%（複勝EV {pl_ev_i:.0f}%より頭妙味優位）"
                    ticket_r = (
                        f"推定1着率 {p_pct:.1f}% × 単勝オッズ {od_v:.1f}倍で期待値 {ev_v:.0f}% と基準（{min_ev_pct:.0f}%）を上回り、"
                        f"市場評価に対する1着期待値エッジが明確なため単勝を選択しました。"
                    )
            elif ttype == "複勝":
                hi = h_idxs[0]
                w_ev_i = float(win_evs[hi])
                t3_i = float(final_top3[hi]) * 100.0
                if is_rel_pick:
                    short_r = f"3着内率{t3_i:.0f}%安定・相対EV上位({ev_v:.0f}%)"
                    ticket_r = (
                        f"全体的にオッズ妙味が渋い中、3着内率 {t3_i:.1f}% と好走安定度が高く、"
                        f"複勝想定 {od_v:.2f}倍（EV {ev_v:.0f}%）で控除率ロスを最小限に抑えられる堅実候補として複勝を採用しました。"
                    )
                elif w_ev_i < min_ev_pct:
                    short_r = f"3着内率{t3_i:.0f}%安定・複勝EV {ev_v:.0f}%優先"
                    ticket_r = (
                        f"単勝EV（{w_ev_i:.0f}%）は基準未満ですが、3着内率 {t3_i:.1f}% に対して複勝想定 {od_v:.2f}倍（EV {ev_v:.0f}%）と妙味があり、"
                        f"勝ち切れず2〜3着でも確実に回収できる複勝を優先しました。"
                    )
                else:
                    short_r = f"3着内率{t3_i:.0f}%安定・複勝EV {ev_v:.0f}%優先"
                    ticket_r = (
                        f"想定的中率 {p_pct:.1f}% × 想定 {od_v:.2f}倍（EV {ev_v:.0f}%）。連系ワイドよりも相手抜けリスクがなく、"
                        f"ポートフォリオ全体の的中安定度を高める土台として複勝を採用しました。"
                    )
            elif ttype == "ワイド":
                i0, i1 = h_idxs[0], h_idxs[1]
                o_q_alt = float(np.clip(0.775 / q_mkt[i0, i1], 1.4, 800.0))
                _, ev_q_alt = shrink_probability_and_guard_ev(
                    float(q_mod[i0, i1]), float(q_mkt[i0, i1]), o_q_alt, tau_prior=0.012, max_ev_cap_pct=max_ev_cap_pct
                )
                duel_m = float(duel_mat[i0, i1])
                duel_txt = (
                    f"（先行競合割引 ×{duel_m:.2f} 織込済）"
                    if duel_m < 0.92
                    else "（脚質面の共倒れ懸念も小さい組合せ）"
                )
                if is_rel_pick:
                    short_r = f"AI上位×相対妙味ペアの効率ワイド (EV {ev_v:.0f}%)"
                    ticket_r = (
                        f"基準EV（{min_ev_pct:.0f}%）未満のレース環境において、AI評価上位馬と相対的にオッズ効率が良い馬を組み合わせ、"
                        f"的中率 {p_pct:.1f}%・想定 {od_v:.1f}倍（EV {ev_v:.0f}%、馬連想定EV {ev_q_alt:.0f}%）と最もバランス良く回収を狙えるワイドを選定しました{duel_txt}。"
                    )
                elif c["pairs_solid_and_value"]:
                    short_r = f"実力人気軸×妙味馬の堅実ワイド (的中率{p_pct:.1f}%)"
                    ticket_r = (
                        f"3着内率が高い実力人気軸と市場過小評価の妙味馬の組み合わせです。"
                        f"馬連（想定EV {ev_q_alt:.0f}%）より的中率（{p_pct:.1f}%）が約2.5〜3倍高く、3着滑り込みでも回収できるワイド（想定{od_v:.1f}倍・EV {ev_v:.0f}%）を採用しました{duel_txt}。"
                    )
                else:
                    short_r = f"高EV馬同士のヘッジワイド (EV {ev_v:.0f}%)"
                    ticket_r = (
                        f"高期待値馬同士のペアリングで、馬連（想定EV {ev_q_alt:.0f}%）の取りこぼしリスクを抑えるヘッジとして"
                        f"的中率 {p_pct:.1f}%・想定 {od_v:.1f}倍（EV {ev_v:.0f}%）のワイドを選択しました{duel_txt}。"
                    )
            elif ttype == "馬連":
                i0, i1 = h_idxs[0], h_idxs[1]
                o_w_alt = float(np.clip(0.775 / w_mkt[i0, i1], 1.15, 220.0))
                _, ev_w_alt = shrink_probability_and_guard_ev(
                    float(w_mod[i0, i1]), float(w_mkt[i0, i1]), o_w_alt, tau_prior=0.025, max_ev_cap_pct=max_ev_cap_pct
                )
                if is_rel_pick:
                    short_r = f"連対上位ペア・相対EV効率優先馬連 (EV {ev_v:.0f}%)"
                    ticket_r = (
                        f"AIの1-2着同時確率（{p_pct:.2f}%）と想定オッズ {od_v:.1f}倍のバランスがレース内で相対上位（EV {ev_v:.0f}% ／ ワイド想定EV {ev_w_alt:.0f}%）のため、"
                        f"リターン効率重視で馬連を採用しました。"
                    )
                else:
                    short_r = f"連対力上位ペア・ワイド({ev_w_alt:.0f}%)超え高EV馬連"
                    ticket_r = (
                        f"両馬とも2着内率が高く（1-2着同時確率 {p_pct:.2f}%）、同ペアのワイド想定EV（{ev_w_alt:.0f}%）と比較して"
                        f"馬連オッズ {od_v:.1f}倍（EV {ev_v:.0f}%）の配当効率が優れているため馬連を採用しました。"
                    )
            else:
                if is_rel_pick:
                    short_r = f"AI上位軸＋相対妙味馬の三連複 (EV {ev_v:.0f}%)"
                    ticket_r = (
                        f"3着内率上位馬を中心にレース内で相対EVが高い組み合わせ（想定的中率 {p_pct:.2f}% × 想定 {od_v:.1f}倍 ＝ EV {ev_v:.0f}%）を厳選し、"
                        f"少額でリターン効率を補う三連複として採用しました。"
                    )
                else:
                    short_r = f"上位軸＋妙味馬の少額高配当三連複 (EV {ev_v:.0f}%)"
                    ticket_r = (
                        f"3着内率上位の実力馬に市場過小評価馬を絡めた3頭ボックス1点構成です。"
                        f"想定的中率 {p_pct:.2f}% × 想定 {od_v:.1f}倍で期待値 {ev_v:.0f}% を確保しており、少額で上振れリターンを狙うために三連複を採用しました。"
                    )

            # --- ② なぜこの金額・資金配分なのか (stake_reason) ---
            bud_pct = st_yen / max(budget_100, 1) * 100.0
            sp_pct = st_yen / max(spent, 1) * 100.0
            u_rk = utility_rank_map.get(idx, idx + 1)

            hit_horse_caps = [
                (labels[h_i], horse_exposure[h_i], per_horse_yen_cap[h_i])
                for h_i in h_idxs
                if horse_exposure[h_i] >= per_horse_yen_cap[h_i] - 100
            ]
            max_dep_h = max(h_idxs, key=lambda h_i: horse_exposure[h_i])
            dep_pct = horse_exposure[max_dep_h] / max(budget_100, 1) * 100.0
            cap_pct_h = per_horse_yen_cap[max_dep_h] / max(budget_100, 1) * 100.0

            if hit_horse_caps:
                ch_lbl, ch_exp, ch_cap = hit_horse_caps[0]
                ch_cap_pct = ch_cap / max(budget_100, 1) * 100.0
                stake_r = (
                    f"投資額 {st_yen:,}円（総投資の{sp_pct:.0f}%／予算比{bud_pct:.0f}%）。"
                    f"相関リスクを抑える分散ルールにより、{ch_lbl} が絡む買い目合計を総予算の {ch_cap_pct:.0f}%以内（{ch_exp:,}円／上限{ch_cap:,}円）に制限して1頭への過集中を防いでいます。"
                )
            elif st_yen >= ticket_caps[idx]:
                t_cap_pct = type_cap_ratio.get(ttype, 0.20) * 100.0
                stake_r = (
                    f"投資額 {st_yen:,}円（総投資の{sp_pct:.0f}%）。評価×安定度スコア上位（{u_rk}位）のため厚めに配分しつつ、"
                    f"『{ttype}』1点あたりのリスク上限（予算の{t_cap_pct:.0f}%＝{ticket_caps[idx]:,}円）で頭打ち制御しています（軸馬依存度 {dep_pct:.0f}% ≦ 上限{cap_pct_h:.0f}%）。"
                )
            elif use_fallback_mode:
                stake_r = (
                    f"投資額 {st_yen:,}円（総投資の{sp_pct:.0f}%／予算比{bud_pct:.0f}%）。"
                    f"相対期待値({ev_v:.0f}%)×的中安定度({p_pct:.2f}%)の効率スコア（優先度{u_rk}位）から配分し、"
                    f"同一馬の最大依存度も予算の {dep_pct:.0f}%（上限{cap_pct_h:.0f}%以内）に分散しています。"
                )
            else:
                stake_r = (
                    f"投資額 {st_yen:,}円（総投資の{sp_pct:.0f}%／予算比{bud_pct:.0f}%）。"
                    f"Fractional Kelly基準で期待値({ev_v:.0f}%)と的中率({p_pct:.2f}%)から最適配分（優先度{u_rk}位）し、"
                    f"同一馬の最大依存度も予算の {dep_pct:.0f}%（上限{cap_pct_h:.0f}%以内）に分散しています。"
                )

            final_rows.append(
                {
                    "ticket_type": ttype,
                    "selection_nos": c["selection_nos"],
                    "selection_names": c["selection_names"],
                    "est_prob": round(c["est_prob"], 4),
                    "est_odds": c["est_odds"],
                    "expected_value": c["expected_value"],
                    "stake": st_yen,
                    "short_reason": short_r,
                    "ticket_reason": ticket_r,
                    "stake_reason": stake_r,
                }
            )

    assert all(horse_exposure[h_i] <= per_horse_yen_cap[h_i] for h_i in range(n)), "Horse exposure cap violated!"

    bets_df = pd.DataFrame(final_rows).sort_values(
        ["stake", "expected_value"], ascending=[False, False]
    ).reset_index(drop=True)

    exposure_named = {
        labels[h_i]: {
            "horse_no": int(horse_nos[h_i]),
            "horse_name": str(horse_names[h_i]),
            "exposure_yen": int(exp),
            "ticket_count": int(horse_ticket_cnt[h_i]),
            "share_of_budget_pct": round(exp / max(budget_100, 1) * 100.0, 1),
            "share_of_spent_pct": round(exp / max(spent, 1) * 100.0, 1),
        }
        for h_i, exp in horse_exposure.items()
        if exp > 0
    }

    portfolio_ev = float(
        np.sum(bets_df["stake"] * bets_df["expected_value"]) / max(bets_df["stake"].sum(), 1)
    )
    max_cand_ev = float(bets_df["expected_value"].max()) if not bets_df.empty else 0.0
    all_pool_max_ev = max((float(c["expected_value"]) for c in all_candidates), default=max_cand_ev)
    disp_max_ev = max(max_cand_ev, all_pool_max_ev)
    top1_win_prob = float(np.max(final_win_probs))
    weighted_hit_prob = float(
        np.sum(bets_df["stake"] * bets_df["est_prob"]) / max(bets_df["stake"].sum(), 1)
    )

    # 推奨度ラベルおよび「見送り（ケン）検討推奨」注意書きアドバイスの生成
    is_low_ev_caution = False
    caution_message = ""
    if use_fallback_mode or max_cand_ev < min_ev_pct or portfolio_ev < 100.0:
        is_low_ev_caution = True
        if disp_max_ev < min_ev_pct:
            recommendation_level = "見送り検討（低期待値）"
            caution_message = (
                f"※全体的に期待値が低め（最大EV {max_cand_ev:.1f}% ／ 加重平均EV {portfolio_ev:.1f}%、設定基準 {min_ev_pct:.0f}%）のため、"
                f"無理に買わず見送り（ケン）や少額での参加も検討推奨です。"
                f"（購入する場合に最も期待値・リターン効率が良い上位候補を提案しています）"
            )
        else:
            recommendation_level = "やや慎重・見送り検討（薄エッジ）"
            caution_message = (
                f"※一部候補を除き全体的に期待値エッジが薄め（提案最大EV {max_cand_ev:.1f}% ／ 加重平均EV {portfolio_ev:.1f}%、設定基準 {min_ev_pct:.0f}%）のため、"
                f"無理に買わず見送り（ケン）や少額投資も検討推奨です。"
            )
    elif top1_win_prob < 0.17 or weighted_hit_prob < 0.045:
        is_low_ev_caution = True
        recommendation_level = "慎重推奨（混戦・波乱リスク高）"
        caution_message = (
            f"※期待値基準は満たしていますが（最大EV {max_cand_ev:.1f}% ／ 加重平均EV {portfolio_ev:.1f}%）、"
            f"上位馬が拮抗し波乱リスクが高め（AI1位勝率 {top1_win_prob*100:.1f}%）のため、少額参加や見送り（ケン）も検討推奨です。"
        )
    else:
        is_low_ev_caution = False
        recommendation_level = (
            "好機・推奨（高期待値）" if portfolio_ev >= min_ev_pct + 10.0 else "推奨（期待値基準クリア）"
        )
        caution_message = ""

    return {
        "horse_table": df,
        "bets_df": bets_df,
        "is_pass": False,
        "pass_reason": "",
        "is_low_ev_caution": is_low_ev_caution,
        "recommendation_level": recommendation_level,
        "caution_message": caution_message,
        "max_candidate_ev_pct": round(max_cand_ev, 1),
        "fallback_mode_used": bool(use_fallback_mode),
        "fallback_reason_code": fallback_reason_code,
        "total_spent": int(spent),
        "max_horse_cap": int(max(per_horse_yen_cap.values())),
        "portfolio_ev_pct": round(portfolio_ev, 1),
        "horse_exposure": exposure_named,
        "duel_pair_multiplier": model_exotics["duel_pair_multiplier"],
    }
