"""
generate_dummy_data.py - 全クラス500レース＋重賞50レース（計550レース）＋予測検証用重賞出馬表・当日先行レースCSV自動生成スクリプト
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
HISTORY_OUT_DIR = BASE_DIR / "data" / "dummy_csv" / "history"
PRED_OUT_DIR = BASE_DIR / "data" / "dummy_csv" / "prediction"

VENUES = ["東京", "中山", "京都", "阪神", "中京", "新潟", "小倉", "札幌"]
JOCKEYS = [
    ("C.ルメール", 0.42), ("川田将雅", 0.40), ("戸崎圭太", 0.30), ("横山武史", 0.29),
    ("松山弘平", 0.27), ("坂井瑠星", 0.31), ("武豊", 0.28), ("鮫島克駿", 0.23),
    ("岩田望来", 0.25), ("三浦皇成", 0.21), ("西村淳也", 0.26), ("菅原明良", 0.24),
    ("田辺裕信", 0.22), ("藤岡佑介", 0.22), ("池添謙一", 0.25), ("M.デムーロ", 0.26),
    ("団野大成", 0.21), ("浜中俊", 0.22), ("津村明秀", 0.20), ("吉田隼人", 0.21),
    ("佐々木大輔", 0.22), ("永島まなみ", 0.17), ("丹内祐次", 0.19), ("丸山元気", 0.18),
]
TRAINERS = [
    ("木村哲也", 0.36), ("友道康夫", 0.34), ("中内田充正", 0.37), ("矢作芳人", 0.33),
    ("国枝栄", 0.31), ("堀宣行", 0.35), ("須貝尚介", 0.29), ("杉山晴紀", 0.32),
    ("手塚貴久", 0.27), ("高野友和", 0.30), ("斉藤崇史", 0.29), ("鹿戸雄一", 0.28),
    ("池江泰寿", 0.27), ("萩原清", 0.25), ("宮田敬介", 0.28), ("上村洋行", 0.29),
    ("安田翔伍", 0.28), ("藤原英昭", 0.27), ("音無秀孝", 0.24), ("武井亮", 0.22),
    ("田中博康", 0.31), ("清水久詞", 0.23), ("大竹正博", 0.24), ("庄野靖志", 0.21),
]
SIRES = [
    # (種牡馬名, 基礎力, 芝適性[-1ダ..+1芝], 最適距離m, 道悪適性)
    ("キタサンブラック", 0.34, 0.85, 2200, 0.30),
    ("エピファネイア", 0.32, 0.80, 2100, 0.15),
    ("ロードカナロア", 0.31, 0.65, 1500, 0.05),
    ("キズナ", 0.33, 0.60, 2000, 0.28),
    ("ドゥラメンテ", 0.34, 0.75, 2100, 0.22),
    ("ハーツクライ", 0.30, 0.85, 2200, 0.10),
    ("モーリス", 0.28, 0.70, 1700, 0.25),
    ("ルーラーシップ", 0.25, 0.60, 2000, 0.35),
    ("スワーヴリチャード", 0.31, 0.75, 2000, 0.18),
    ("コントレイル", 0.30, 0.85, 2000, 0.05),
    ("ドレフォン", 0.26, -0.55, 1700, 0.20),
    ("ヘニーヒューズ", 0.27, -0.85, 1400, 0.25),
    ("シニスターミニスター", 0.26, -0.85, 1800, 0.30),
    ("オルフェーヴル", 0.26, 0.45, 2200, 0.42),
    ("ゴールドシップ", 0.24, 0.75, 2400, 0.45),
    ("ダイワメジャー", 0.25, 0.65, 1500, 0.12),
]

NAME_PREFIXES = [
    "イクイノ", "ドウデュ", "リバティ", "スターズ", "ソール", "ジャスティン", "ダノン", "サトノ",
    "マイネル", "コスモ", "ウイン", "テーオー", "メイショウ", "レッド", "ロード", "シャフリ",
    "クロノ", "ヴェラ", "プログノー", "タイトル", "ディープ", "グラン", "セリフォ", "ナミュ",
    "レガレイ", "アーバン", "シンエン", "チェルヴィ", "ステレン", "ジャンタル", "タスティ", "ベラジオ",
]
NAME_SUFFIXES = [
    "アーク", "フォース", "クラウン", "ノヴァ", "グロウ", "パレス", "レガシー", "インパクト",
    "オーラ", "ブレイズ", "ミラージュ", "オペラ", "ホルダー", "ボンド", "エンペラー", "クイーン",
    "カイザー", "ソレイユ", "ヴェール", "ロマン", "フェスタ", "ストーム", "フレア", "ビクター",
]

GRADED_CATALOG = [
    ("フェブラリーS", "G1", "東京", "ダート", 1600),
    ("高松宮記念", "G1", "中京", "芝", 1200),
    ("大阪杯", "G1", "阪神", "芝", 2000),
    ("桜花賞", "G1", "阪神", "芝", 1600),
    ("皐月賞", "G1", "中山", "芝", 2000),
    ("天皇賞(春)", "G1", "京都", "芝", 3200),
    ("ヴィクトリアM", "G1", "東京", "芝", 1600),
    ("日本ダービー", "G1", "東京", "芝", 2400),
    ("安田記念", "G1", "東京", "芝", 1600),
    ("宝塚記念", "G1", "京都", "芝", 2200),
    ("スプリンターズS", "G1", "中山", "芝", 1200),
    ("秋華賞", "G1", "京都", "芝", 2000),
    ("菊花賞", "G1", "京都", "芝", 3000),
    ("天皇賞(秋)", "G1", "東京", "芝", 2000),
    ("エリザベス女王杯", "G1", "京都", "芝", 2200),
    ("マイルCS", "G1", "京都", "芝", 1600),
    ("ジャパンC", "G1", "東京", "芝", 2400),
    ("有馬記念", "G1", "中山", "芝", 2500),
    ("中山記念", "G2", "中山", "芝", 1800),
    ("金鯱賞", "G2", "中京", "芝", 2000),
    ("阪神大賞典", "G2", "阪神", "芝", 3000),
    ("日経賞", "G2", "中山", "芝", 2500),
    ("マイラーズC", "G2", "京都", "芝", 1600),
    ("札幌記念", "G2", "札幌", "芝", 2000),
    ("オールカマー", "G2", "中山", "芝", 2200),
    ("毎日王冠", "G2", "東京", "芝", 1800),
    ("京都大賞典", "G2", "京都", "芝", 2400),
    ("アルゼンチン共和国杯", "G2", "東京", "芝", 2500),
    ("中山金杯", "G3", "中山", "芝", 2000),
    ("京都金杯", "G3", "京都", "芝", 1600),
    ("根岸S", "G3", "東京", "ダート", 1400),
    ("共同通信杯", "G3", "東京", "芝", 1800),
    ("ダイヤモンドS", "G3", "東京", "芝", 3400),
    ("マーチS", "G3", "中山", "ダート", 1800),
    ("ダービー卿CT", "G3", "中山", "芝", 1600),
    ("新潟大賞典", "G3", "新潟", "芝", 2000),
    ("エプソムC", "G3", "東京", "芝", 1800),
    ("七夕賞", "G3", "小倉", "芝", 2000),
    ("関屋記念", "G3", "新潟", "芝", 1600),
    ("新潟記念", "G3", "新潟", "芝", 2000),
    ("シリウスS", "G3", "中京", "ダート", 1900),
    ("富士S", "G3", "東京", "芝", 1600),
    ("武蔵野S", "G3", "東京", "ダート", 1600),
    ("鳴尾記念", "G3", "京都", "芝", 2000),
    ("チャレンジC", "G3", "京都", "芝", 2000),
]


def _format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}"


def _build_horse_pool(rng: np.random.Generator, n_horses: int = 680) -> List[Dict[str, Any]]:
    used_names = set()
    horses: List[Dict[str, Any]] = []
    for idx in range(n_horses):
        while True:
            nm = rng.choice(NAME_PREFIXES) + rng.choice(NAME_SUFFIXES)
            if nm in used_names:
                nm = nm + str(rng.integers(2, 9))
            if nm not in used_names:
                used_names.add(nm)
                break

        sire_name, sire_ab, sire_turf, sire_dist, sire_heavy = SIRES[idx % len(SIRES)]
        tr_name, tr_ab = TRAINERS[int(rng.integers(0, len(TRAINERS)))]
        sex = rng.choice(["牡", "牝", "セ"], p=[0.54, 0.38, 0.08])
        birth_year = int(rng.choice([2019, 2020, 2021, 2022, 2023], p=[0.12, 0.22, 0.28, 0.24, 0.14]))

        # 潜在能力（重賞級エリート馬〜条件馬の階層分布）
        base_talent = float(rng.normal(0.0, 0.55) + 0.55 * sire_ab + 0.35 * tr_ab)
        turf_pref = float(np.clip(sire_turf + rng.normal(0.0, 0.35), -1.0, 1.0))
        opt_dist = int(np.clip(sire_dist + rng.normal(0, 280), 1200, 3000))
        heavy_skill = float(np.clip(sire_heavy + rng.normal(0.0, 0.25), -0.4, 0.7))
        style_frontness = float(rng.uniform(-0.95, 0.95))  # +1:逃げ, -1:追込
        base_weight = int(np.clip(rng.normal(486 if sex != "牝" else 460, 20), 418, 546))

        # 初期クラス割当
        if base_talent >= 0.85:
            cur_level = int(rng.choice([3, 4, 5], p=[0.3, 0.4, 0.3]))
        elif base_talent >= 0.45:
            cur_level = int(rng.choice([1, 2, 3], p=[0.35, 0.4, 0.25]))
        else:
            cur_level = int(rng.choice([0, 1], p=[0.6, 0.4]))

        horses.append(
            {
                "horse_id": f"202010{idx+1000:04d}",
                "horse_name": nm,
                "sex": sex,
                "birth_year": birth_year,
                "trainer": tr_name,
                "trainer_ab": tr_ab,
                "sire": sire_name,
                "sire_ab": sire_ab,
                "talent": base_talent,
                "turf_pref": turf_pref,
                "opt_dist": opt_dist,
                "heavy_skill": heavy_skill,
                "frontness": style_frontness,
                "base_weight": base_weight,
                "cur_level": cur_level,  # 0:新馬/未勝利, 1:1勝, 2:2勝, 3:3勝, 4:OP, 5:重賞
                "last_finish": 6,
                "last_run_date": date(2023, 10, 1),
                "runs": 0,
            }
        )
    return horses


def _simulate_single_race(
    rng: np.random.Generator,
    race_id: str,
    r_date: date,
    venue: str,
    race_no: int,
    race_name: str,
    race_class: str,
    grade: str,
    surface: str,
    distance: int,
    track_condition: str,
    entrants: List[Dict[str, Any]],
    daily_bias: Dict[str, float],
    include_results: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """1レース分の出走・オッズ生成・着順＆払戻シミュレーションを実行する。"""
    n = len(entrants)
    shuffled = list(entrants)
    rng.shuffle(shuffled)

    is_turf = surface == "芝"
    is_heavy = track_condition in ("稍重", "重", "不良")
    inner_bias = daily_bias["inner_bias"] if is_turf else daily_bias["inner_bias"] * 0.4
    front_bias = daily_bias["front_bias"] if is_turf else daily_bias["front_bias"] * 0.5
    clock_bias = daily_bias["clock_bias"]  # 負=高速馬場, 正=タフ馬場

    true_latents: List[float] = []
    public_latents: List[float] = []
    meta_rows: List[Dict[str, Any]] = []

    max_age_in_race = max(max(2, r_date.year - h["birth_year"]) for h in shuffled)

    for idx, h in enumerate(shuffled):
        horse_no = idx + 1
        bracket_no = int(np.ceil(horse_no * 8.0 / n))
        age = max(2, r_date.year - h["birth_year"])

        # 定量・3歳減量を反映したリアルな斤量
        base_imp = 57.0 if age >= 4 else (55.0 if r_date.month <= 9 else 56.0)
        if h["sex"] == "牝":
            base_imp -= 2.0
        if race_class in ("G3", "OP") and rng.random() < 0.35:
            # ハンデ戦要素
            base_imp += np.round(np.clip((h["talent"] - 0.5) * 1.5, -2.0, 1.5) * 2) / 2.0
        impost = float(np.clip(base_imp, 51.0, 59.0))

        # 重賞では上位騎手が有力馬に乗りやすいリアル配分
        if grade in ("G1", "G2", "G3") and h["talent"] > 0.75:
            j_idx = int(rng.integers(0, min(10, len(JOCKEYS))))
        else:
            j_idx = int(rng.integers(0, len(JOCKEYS)))
        jockey_name, jockey_ab = JOCKEYS[j_idx]

        w_diff = int(np.round(rng.normal(0, 5) / 2.0) * 2)
        h_weight = int(h["base_weight"] + w_diff)

        # 真の走破能力スコア計算（特徴量と整合する潜在構造）
        surf_fit = h["turf_pref"] * (0.35 if is_turf else -0.35)
        dist_fit = -0.28 * abs(distance - h["opt_dist"]) / 600.0
        heavy_fit = (0.48 * h["heavy_skill"]) if is_heavy else 0.0
        impost_effect = -0.14 * (impost - 56.0) + (0.18 if (age == 3 and max_age_in_race >= 4) else 0.0)

        inner_pos = 1.0 - 2.0 * (bracket_no - 1.0) / 7.0
        bias_effect = 0.52 * inner_pos * inner_bias + 0.55 * h["frontness"] * front_bias

        true_score = (
            1.25 * h["talent"]
            + 0.75 * jockey_ab
            + 0.45 * h["trainer_ab"]
            + surf_fit
            + dist_fit
            + heavy_fit
            + impost_effect
            + bias_effect
        )
        true_latents.append(true_score)

        # 市場大衆の評価スコア: 前走着順に過剰反応し、当日トラックバイアスや3歳斤量恩恵・道悪適性を過小評価する
        recency_hype = 0.45 * (6.0 - min(h["last_finish"], 12)) / 5.0
        public_score = (
            1.05 * h["talent"]
            + 0.85 * jockey_ab
            + recency_hype
            + 0.5 * surf_fit
            + float(rng.normal(0.0, 0.28))
        )
        public_latents.append(public_score)

        meta_rows.append(
            {
                "horse_ref": h,
                "bracket_no": bracket_no,
                "horse_no": horse_no,
                "age": age,
                "impost": impost,
                "jockey": jockey_name,
                "horse_weight": h_weight,
                "weight_diff": w_diff,
            }
        )

    # 市場単勝オッズ算出（JRA控除率約20% → オーバーラウンド約1.25 ＋ 人気薄過剰投票バイアス）
    pub_arr = np.array(public_latents)
    raw_mkt_p = np.exp(1.45 * (pub_arr - np.max(pub_arr)))
    raw_mkt_p /= np.sum(raw_mkt_p)
    # Favorite-longshot bias: 大穴ほど実際の確率よりオッズが売れやすい (p^0.86)
    biased_pool_share = np.power(raw_mkt_p, 0.87)
    biased_pool_share /= np.sum(biased_pool_share)
    win_odds_arr = np.clip(np.round(0.795 / biased_pool_share, 1), 1.2, 350.0)
    pop_ranks = pd.Series(win_odds_arr).rank(method="min").astype(int).to_numpy()
    place_odds_arr = np.clip(np.round(1.0 + 0.24 * np.power(np.maximum(win_odds_arr - 1.0, 0.1), 0.82), 1), 1.1, 80.0)

    # 実走パフォーマンス抽選
    perf_noise = rng.gumbel(loc=0.0, scale=0.46, size=n)
    perf_scores = np.array(true_latents) + perf_noise
    order_idx = np.argsort(-perf_scores)  # 0番目が1着
    finish_positions = np.empty(n, dtype=int)
    for rank_zero, h_i in enumerate(order_idx):
        finish_positions[h_i] = rank_zero + 1

    # 基準走破時計
    speed_per_km = (59.3 if is_turf else 61.7) + clock_bias + (0.9 if is_heavy else 0.0)
    win_time_sec = round(distance / 1000.0 * speed_per_km + float(rng.normal(0.0, 0.22)), 1)
    best_perf = perf_scores[order_idx[0]]

    post_h = 9 + ((race_no * 35) // 60)
    post_m = (race_no * 35) % 60
    post_time_str = f"{post_h:02d}:{post_m:02d}"

    rows_out: List[Dict[str, Any]] = []
    for i, m in enumerate(meta_rows):
        h = m["horse_ref"]
        f_pos = int(finish_positions[i])
        margin = round(max(0.0, float((best_perf - perf_scores[i]) * 0.62)), 1)
        if f_pos == 1:
            margin = 0.0
        elif margin == 0.0:
            margin = 0.1
        f_time = round(win_time_sec + margin, 1)

        # 4角通過順と上がり3F
        raw_c4 = (1.0 - (h["frontness"] + 1.0) / 2.0) * (n - 1) + 1.0 + float(rng.normal(0, 1.5))
        c4_pos = int(np.clip(round(raw_c4), 1, n))
        style_str = (
            "逃げ" if c4_pos == 1 else ("先行" if c4_pos <= n * 0.38 else ("差し" if c4_pos <= n * 0.72 else "追込"))
        )
        base_3f = (34.1 if is_turf else 36.8) + (0.7 if is_heavy else 0.0) + 0.3 * clock_bias
        last_3f = round(base_3f + margin * 0.45 - 0.25 * (-h["frontness"]) + float(rng.normal(0, 0.18)), 1)

        prize = 0.0
        if f_pos == 1:
            prize = 15000.0 if grade == "G1" else (6500.0 if grade == "G2" else (4100.0 if grade == "G3" else 1100.0))

        row_dict: Dict[str, Any] = {
            "レースID": race_id,
            "日付": r_date.strftime("%Y-%m-%d"),
            "発走時刻": post_time_str,
            "競馬場": venue,
            "R": race_no,
            "レース名": race_name,
            "クラス": race_class,
            "グレード": "" if grade == "NONE" else grade,
            "芝ダ": surface,
            "距離": distance,
            "馬場状態": track_condition,
            "枠番": m["bracket_no"],
            "馬番": m["horse_no"],
            "血統登録番号": h["horse_id"],
            "馬名": h["horse_name"],
            "性齢": f"{h['sex']}{m['age']}",
            "斤量": m["impost"],
            "騎手": m["jockey"],
            "調教師": h["trainer"],
            "種牡馬": h["sire"],
            "馬体重": f"{m['horse_weight']}({m['weight_diff']:+d})",
            "単勝オッズ": float(win_odds_arr[i]),
            "人気": int(pop_ranks[i]),
            "複勝オッズ下限": float(place_odds_arr[i]),
        }
        if include_results:
            row_dict.update(
                {
                    "着順": f_pos,
                    "タイム": _format_mmss(f_time),
                    "着差": margin,
                    "通過順": f"{c4_pos}-{c4_pos}",
                    "脚質": style_str,
                    "上がり3F": last_3f,
                    "本賞金": prize,
                }
            )
            # 馬の状態更新（昇級・最終出走日）
            h["last_finish"] = f_pos
            h["last_run_date"] = r_date
            h["runs"] += 1
            if f_pos == 1 and h["cur_level"] < 5:
                h["cur_level"] += 1
            elif f_pos <= 2 and h["cur_level"] == 4:
                h["cur_level"] = 5

        rows_out.append(row_dict)

    # 払戻金情報（テスト検証用）
    n1 = meta_rows[order_idx[0]]["horse_no"]
    n2 = meta_rows[order_idx[1]]["horse_no"]
    n3 = meta_rows[order_idx[2]]["horse_no"]
    o1 = float(win_odds_arr[order_idx[0]])
    o2 = float(win_odds_arr[order_idx[1]])
    o3 = float(win_odds_arr[order_idx[2]])
    p1 = float(place_odds_arr[order_idx[0]])
    p2 = float(place_odds_arr[order_idx[1]])
    p3 = float(place_odds_arr[order_idx[2]])

    quinella_pay = int(round(max(220, o1 * o2 * 62.0) / 10.0) * 10)
    trio_pay = int(round(max(450, o1 * o2 * o3 * 24.0) / 10.0) * 10)
    pair12 = f"{min(n1, n2)}-{max(n1, n2)}"
    pair13 = f"{min(n1, n3)}-{max(n1, n3)}"
    pair23 = f"{min(n2, n3)}-{max(n2, n3)}"

    outcome_info = {
        "race_id": race_id,
        "race_name": race_name,
        "top3_horse_nos": [int(n1), int(n2), int(n3)],
        "finish_order_map": {
            str(meta_rows[idx]["horse_no"]): int(finish_positions[idx]) for idx in range(n)
        },
        "payouts_per_100": {
            "win": int(round(o1 * 100)),
            "place": {
                str(n1): int(round(p1 * 100)),
                str(n2): int(round(p2 * 100)),
                str(n3): int(round(p3 * 100)),
            },
            "quinella": quinella_pay,
            "wide": {
                pair12: int(round(max(140, quinella_pay * 0.34) / 10.0) * 10),
                pair13: int(round(max(160, o1 * o3 * 21.0) / 10.0) * 10),
                pair23: int(round(max(180, o2 * o3 * 21.0) / 10.0) * 10),
            },
            "trio": trio_pay,
        },
    }

    rows_out = sorted(rows_out, key=lambda x: x["馬番"])
    return rows_out, outcome_info


def generate_all_dummy_csvs(
    n_non_graded: int = 500,
    n_graded: int = 50,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    全クラス500レース＋重賞50レース（計550レース）のリアルな履歴CSV群と、
    重賞予測テスト用の出馬表CSV＋当日先行レース結果CSV＋確定結果サンプルJSONを生成する。
    """
    HISTORY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    horses = _build_horse_pool(rng, n_horses=680)

    # 50開催日を設定し、各開催日に「先行一般・特別戦10レース + メイン重賞1レース」= 計550レース(500一般 + 50重賞)を配置
    # これにより全重賞で同日・同競馬場の先行レースからのトラックバイアス学習が可能になる
    start_d = date(2024, 1, 7)
    n_days = n_graded
    undercard_per_day = n_non_graded // n_days
    extra_undercards = n_non_graded % n_days

    all_history_rows: List[Dict[str, Any]] = []

    for day_idx in range(n_days):
        curr_date = start_d + timedelta(days=day_idx * 21)
        g_name, g_grade, g_venue, g_surf, g_dist = GRADED_CATALOG[day_idx % len(GRADED_CATALOG)]
        t_cond = str(rng.choice(["良", "稍重", "重", "不良"], p=[0.68, 0.18, 0.10, 0.04]))

        # 当日固有のトラックバイアス生成
        daily_bias = {
            "inner_bias": float(rng.normal(0.0, 0.42)),
            "front_bias": float(rng.normal(0.0, 0.42)),
            "clock_bias": float(rng.normal(0.0, 0.35)),
        }

        n_under = undercard_per_day + (1 if day_idx < extra_undercards else 0)
        for u_i in range(n_under):
            r_no = (u_i % 10) + 1
            # 11Rの重賞と同馬場種別を多めに配置して当日トラックバイアス集計精度を高める
            u_surf = g_surf if (u_i % 3 != 0) else ("ダート" if g_surf == "芝" else "芝")
            u_dist = int(rng.choice([1200, 1400, 1600, 1800, 2000, 2400] if u_surf == "芝" else [1200, 1400, 1600, 1800]))

            if r_no <= 2:
                u_cls, req_lvl = ("新馬" if r_no == 1 and day_idx % 2 == 0 else "未勝利"), 0
            elif r_no <= 5:
                u_cls, req_lvl = "1勝", 1
            elif r_no <= 7:
                u_cls, req_lvl = "2勝", 2
            elif r_no <= 9:
                u_cls, req_lvl = "3勝", 3
            else:
                u_cls, req_lvl = "OP", 4

            eligible = [
                h for h in horses
                if abs(h["cur_level"] - req_lvl) <= 1 and (curr_date - h["last_run_date"]).days >= 14
            ]
            if len(eligible) < 15:
                eligible = [h for h in horses if abs(h["cur_level"] - req_lvl) <= 2]
            field_sz = int(rng.integers(12, 17))
            chosen = list(rng.choice(eligible, size=min(field_sz, len(eligible)), replace=False))

            rid = f"{curr_date.strftime('%Y%m%d')}_{g_venue}_{r_no:02d}_{day_idx:02d}{u_i:02d}"
            r_rows, _ = _simulate_single_race(
                rng=rng,
                race_id=rid,
                r_date=curr_date,
                venue=g_venue,
                race_no=r_no,
                race_name=f"{g_venue}{r_no}R({u_cls})",
                race_class=u_cls,
                grade="OP" if u_cls == "OP" else "NONE",
                surface=u_surf,
                distance=u_dist,
                track_condition=t_cond,
                entrants=chosen,
                daily_bias=daily_bias,
                include_results=True,
            )
            all_history_rows.extend(r_rows)

        # 11R メイン重賞レース生成
        graded_eligible = [
            h for h in horses if h["cur_level"] >= 4 and (curr_date - h["last_run_date"]).days >= 18
        ]
        if len(graded_eligible) < 16:
            graded_eligible = sorted(horses, key=lambda x: x["talent"], reverse=True)[:45]
        g_field_sz = int(rng.integers(14, 19))
        g_chosen = list(rng.choice(graded_eligible, size=min(g_field_sz, len(graded_eligible)), replace=False))

        g_rid = f"{curr_date.strftime('%Y%m%d')}_{g_venue}_11"
        g_rows, _ = _simulate_single_race(
            rng=rng,
            race_id=g_rid,
            r_date=curr_date,
            venue=g_venue,
            race_no=11,
            race_name=f"{g_name}({g_grade})",
            race_class=g_grade,
            grade=g_grade,
            surface=g_surf,
            distance=g_dist,
            track_condition=t_cond,
            entrants=g_chosen,
            daily_bias=daily_bias,
            include_results=True,
        )
        all_history_rows.extend(g_rows)

    hist_df = pd.DataFrame(all_history_rows)
    hist_df["_year"] = pd.to_datetime(hist_df["日付"]).dt.year

    saved_history_files: List[str] = []
    for yr, y_df in hist_df.groupby("_year"):
        out_p = HISTORY_OUT_DIR / f"jra_race_results_{yr}.csv"
        y_df.drop(columns=["_year"]).to_csv(out_p, index=False, encoding="utf-8-sig")
        saved_history_files.append(str(out_p))

    # --- 予測・買い目作成・結果登録テスト用の未確定重賞（有馬記念 G1 ＆ 当日中山1R〜10R先行結果）生成 ---
    last_hist_date = pd.to_datetime(hist_df["日付"]).max().date()
    target_date = last_hist_date + timedelta(days=14)
    target_venue = "中山"
    target_bias = {
        "inner_bias": +0.62,   # 明確な内枠有利バイアス
        "front_bias": +0.55,   # 明確な逃げ・先行有利バイアス
        "clock_bias": -0.35,   # 高速馬場
    }

    sameday_prec_rows: List[Dict[str, Any]] = []
    for r_no in range(1, 11):
        p_surf = "芝" if r_no in (2, 5, 6, 8, 9, 10) else "ダート"
        p_dist = int(rng.choice([1600, 1800, 2000, 2200] if p_surf == "芝" else [1200, 1800]))
        p_cls = "未勝利" if r_no <= 3 else ("1勝" if r_no <= 6 else ("2勝" if r_no <= 8 else "3勝"))
        pool_sub = [h for h in horses if h["cur_level"] <= 3]
        p_chosen = list(rng.choice(pool_sub, size=14, replace=False))
        p_rid = f"{target_date.strftime('%Y%m%d')}_{target_venue}_{r_no:02d}"
        p_rows, _ = _simulate_single_race(
            rng=rng,
            race_id=p_rid,
            r_date=target_date,
            venue=target_venue,
            race_no=r_no,
            race_name=f"{target_venue}{r_no}R",
            race_class=p_cls,
            grade="NONE",
            surface=p_surf,
            distance=p_dist,
            track_condition="良",
            entrants=p_chosen,
            daily_bias=target_bias,
            include_results=True,
        )
        sameday_prec_rows.extend(p_rows)

    prec_csv_path = PRED_OUT_DIR / "sameday_preceding_1R_10R.csv"
    pd.DataFrame(sameday_prec_rows).to_csv(prec_csv_path, index=False, encoding="utf-8-sig")

    # 対象重賞 11R 有馬記念(G1) 16頭立て（出馬表CSVには着順を含めず、別途検証用正解JSONに保存）
    top_elites = sorted(horses, key=lambda h: (h["runs"] >= 3, h["talent"]), reverse=True)[:32]
    arima_entrants = list(rng.choice(top_elites, size=16, replace=False))
    target_rid = f"{target_date.strftime('%Y%m%d')}_{target_venue}_11"

    # 着順・払戻の真のシミュレーション結果も取得しつつ、出馬表CSVからは結果列を除外
    full_target_rows, target_outcome = _simulate_single_race(
        rng=rng,
        race_id=target_rid,
        r_date=target_date,
        venue=target_venue,
        race_no=11,
        race_name="有馬記念(G1)",
        race_class="G1",
        grade="G1",
        surface="芝",
        distance=2500,
        track_condition="良",
        entrants=arima_entrants,
        daily_bias=target_bias,
        include_results=True,
    )

    shutsuba_cols = [
        "レースID", "日付", "発走時刻", "競馬場", "R", "レース名", "クラス", "グレード",
        "芝ダ", "距離", "馬場状態", "枠番", "馬番", "血統登録番号", "馬名", "性齢",
        "斤量", "騎手", "調教師", "種牡馬", "馬体重", "単勝オッズ", "人気", "複勝オッズ下限",
    ]
    shutsuba_df = pd.DataFrame(full_target_rows)[shutsuba_cols]
    shutsuba_csv_path = PRED_OUT_DIR / "target_shutsuba_g1.csv"
    shutsuba_df.to_csv(shutsuba_csv_path, index=False, encoding="utf-8-sig")

    confirmed_csv_path = PRED_OUT_DIR / "target_confirmed_result_g1.csv"
    pd.DataFrame(full_target_rows).to_csv(confirmed_csv_path, index=False, encoding="utf-8-sig")

    sample_json_path = PRED_OUT_DIR / "target_sample_payouts.json"
    with open(sample_json_path, "w", encoding="utf-8") as f:
        json.dump(target_outcome, f, ensure_ascii=False, indent=2)

    n_total_races = int(hist_df["レースID"].nunique())
    n_graded_actual = int(hist_df[hist_df["グレード"].isin(["G1", "G2", "G3"])]["レースID"].nunique())

    return {
        "total_races": n_total_races,
        "non_graded_races": n_total_races - n_graded_actual,
        "graded_races": n_graded_actual,
        "total_entries": len(hist_df),
        "history_files": saved_history_files,
        "shutsuba_csv": str(shutsuba_csv_path),
        "preceding_csv": str(prec_csv_path),
        "confirmed_result_csv": str(confirmed_csv_path),
        "sample_payouts_json": str(sample_json_path),
    }


if __name__ == "__main__":
    summary = generate_all_dummy_csvs()
    print("=== ダミーJRAデータ生成完了 ===")
    print(f"総履歴レース数: {summary['total_races']} (一般・特別: {summary['non_graded_races']} / 重賞: {summary['graded_races']})")
    print(f"総出走レコード数: {summary['total_entries']}")
    print("履歴CSV:", summary["history_files"])
    print("予測対象重賞出馬表CSV:", summary["shutsuba_csv"])
    print("当日先行レース結果CSV:", summary["preceding_csv"])
