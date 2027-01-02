"""
jra_fetcher.py - JRA重賞/ビッグGⅠ検索・当日全1R〜12R一括収集・馬場異変検知・Web馬場情報取得モジュール
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from db import (
    BASE_DIR,
    _normalize_grade_and_class,
    _normalize_track_condition,
    _parse_corner4,
    _parse_horse_weight_pair,
    _parse_time_to_seconds,
    is_cloud_environment,
    now_jst,
    today_jst,
)

MAX_FETCH_WORKERS = 3 if is_cloud_environment() else 6

CACHE_DIR = BASE_DIR / "data" / "web_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
}

VENUE_TO_CODE: Dict[str, str] = {
    "札幌": "01",
    "函館": "02",
    "福島": "03",
    "新潟": "04",
    "東京": "05",
    "中山": "06",
    "中京": "07",
    "京都": "08",
    "阪神": "09",
    "小倉": "10",
}
CODE_TO_VENUE: Dict[str, str] = {v: k for k, v in VENUE_TO_CODE.items()}

NAR_VENUE_TO_CODE: Dict[str, str] = {
    "門別": "30",
    "盛岡": "35",
    "水沢": "36",
    "浦和": "42",
    "船橋": "43",
    "大井": "44",
    "川崎": "45",
    "金沢": "46",
    "笠松": "47",
    "名古屋": "48",
    "園田": "50",
    "姫路": "51",
    "高知": "54",
    "佐賀": "55",
}
NAR_CODE_TO_VENUE: Dict[str, str] = {v: k for k, v in NAR_VENUE_TO_CODE.items()}
ALL_CODE_TO_VENUE: Dict[str, str] = {**CODE_TO_VENUE, **NAR_CODE_TO_VENUE}
ALL_VENUES_PATTERN: str = "|".join(list(VENUE_TO_CODE.keys()) + list(NAR_VENUE_TO_CODE.keys()))

# 主要ビッグGⅠ・地方ダートグレードGⅠ/JpnⅠプリセット（クイック検索用）
BIG_G1_PRESETS: List[str] = [
    "東京大賞典",
    "有馬記念",
    "日本ダービー",
    "ジャパンカップ",
    "天皇賞（秋）",
    "天皇賞（春）",
    "宝塚記念",
    "皐月賞",
    "菊花賞",
    "桜花賞",
    "オークス",
    "大阪杯",
    "安田記念",
    "マイルCS",
    "フェブラリーS",
    "高松宮記念",
    "スプリンターズS",
    "チャンピオンズC",
    "ホープフルS",
    "帝王賞",
    "ジャパンダートクラシック",
    "羽田盃",
    "川崎記念",
    "かしわ記念",
    "さきたま杯",
    "マイルCS南部杯",
    "JBCクラシック",
    "全日本2歳優駿",
]


def _is_nar_race_id(race_id: str) -> bool:
    digits = re.sub(r"\D", "", str(race_id))
    return len(digits) == 12 and digits[4:6] in NAR_CODE_TO_VENUE


def _normalize_query_text(s: str) -> str:
    """検索クエリ・レース名の表記ゆれ（ダービー=東京優駿、オークス=優駿牝馬、S=ステークス等）を正規化する。"""
    t = str(s).strip().upper()
    t = (
        t.replace("　", "")
        .replace(" ", "")
        .replace("（", "(")
        .replace("）", ")")
        .replace("Ｇ", "G")
        .replace("Ⅰ", "1")
        .replace("Ⅱ", "2")
        .replace("Ⅲ", "3")
        .replace("東京優駿", "日本ダービー")
        .replace("優駿牝馬", "オークス")
        .replace("ステークス", "S")
        .replace("カップ", "C")
        .replace("マイル", "M")
        .replace("フューチュリティS", "FS")
        .replace("フューチュリティ", "F")
        .replace("ジュベナイルフィリーズ", "JF")
        .replace("チャンピオンシップ", "CS")
    )
    return t


def _http_get_text(url: str, ttl_sec: int = 300, force_refresh: bool = False) -> str:
    """キャッシュ＋リトライ付きHTTP GET（クラウドIPからの一時的な通信揺らぎにも耐性を持たせる）。"""
    cache_key = hashlib.md5(url.encode("utf-8")).hexdigest()
    cache_file = CACHE_DIR / f"{cache_key}.txt"
    if not force_refresh and ttl_sec > 0 and cache_file.exists():
        age_sec = time.time() - cache_file.stat().st_mtime
        if age_sec <= ttl_sec:
            return cache_file.read_text(encoding="utf-8")

    last_exc: Optional[Exception] = None
    raw = b""
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code == 404:
                resp.raise_for_status()
            if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(1.2 * (attempt + 1))
                continue
            resp.raise_for_status()
            raw = resp.content
            break
        except requests.HTTPError as http_exc:
            last_exc = http_exc
            if getattr(http_exc.response, "status_code", None) == 404 or attempt >= 2:
                if cache_file.exists():
                    return cache_file.read_text(encoding="utf-8")
                raise last_exc
            time.sleep(0.8 * (attempt + 1))
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
            else:
                if cache_file.exists():
                    return cache_file.read_text(encoding="utf-8")
                raise last_exc

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("euc-jp", errors="replace")

    if ttl_sec > 0:
        try:
            cache_file.write_text(text, encoding="utf-8")
        except Exception:
            pass
    return text


class RaceNotYetPublishedError(ValueError):
    """対象レースの出馬表および特別登録がまだJRA/Yahoo上で公開されていない場合の構造化例外。"""

    def __init__(self, message: str, meta: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.meta: Dict[str, Any] = meta or {}


def _to_id10_and_id12(race_id: str) -> Tuple[str, str]:
    digits = re.sub(r"\D", "", str(race_id))
    if len(digits) == 12:
        return digits[2:], digits
    if len(digits) == 10:
        return digits, "20" + digits
    raise ValueError(f"Invalid JRA race_id format: {race_id}")


def _parse_monthly_schedule_html(
    html: str,
    yr: int,
    mo: int,
    ref: date,
    regist_ids_on_top: set[str],
    include_non_graded_main: bool,
) -> Dict[str, Dict[str, Any]]:
    soup = BeautifulSoup(html, "lxml")
    found: Dict[str, Dict[str, Any]] = {}
    current_day_num = 1

    for tr in soup.select("table tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        row_text = tr.get_text(" ", strip=True)
        if row_text.startswith("2着"):
            continue

        first_col_txt = tds[0].get_text(" ", strip=True)
        m_day = re.search(r"(\d{1,2})日", first_col_txt)
        if m_day:
            current_day_num = int(m_day.group(1))

        m_kai = re.search(
            r"(\d{1,2})回(札幌|函館|福島|新潟|東京|中山|中京|京都|阪神|小倉)(\d{1,2})日",
            row_text,
        )
        if not m_kai:
            continue

        kai = int(m_kai.group(1))
        venue = m_kai.group(2)
        nichiji = int(m_kai.group(3))
        v_code = VENUE_TO_CODE[venue]
        race_date_str = f"{yr:04d}-{mo:02d}-{current_day_num:02d}"

        race_col = tds[1] if len(tds) >= 3 and "回" in first_col_txt else tds[0]
        for td_cand in tds:
            t_c = td_cand.get_text(" ", strip=True)
            if "m" in t_c and ("芝" in t_c or "ダート" in t_c or "障害" in t_c):
                race_col = td_cand
                break

        rc_text = race_col.get_text(" ", strip=True)
        if "障害" in rc_text:
            continue

        id10: Optional[str] = None
        has_winner = "1着" in row_text and bool(tr.select_one("a[href*='/directory/horse/']"))
        for a in tr.find_all("a", href=True):
            m_id = re.search(r"/keiba/race/(?:index|denma|result|regist)/(\d{10})", a["href"])
            if m_id:
                id10 = m_id.group(1)
                break

        if not id10:
            id10 = f"{yr % 100:02d}{v_code}{kai:02d}{nichiji:02d}11"

        id12 = "20" + id10
        race_no = int(id10[-2:])

        m_surf_dist = re.search(r"(芝|ダート)[^\d]*(\d{3,4})m", rc_text)
        surface = m_surf_dist.group(1) if m_surf_dist else "芝"
        distance = int(m_surf_dist.group(2)) if m_surf_dist else 2000

        head_part = rc_text[: m_surf_dist.start()].strip() if m_surf_dist else rc_text
        grade = "NONE"
        for g_tok, g_std in (("GIII", "G3"), ("GII", "G2"), ("GI", "G1"), (" L", "OP")):
            if g_tok in head_part:
                grade = g_std
                head_part = head_part.replace(g_tok, "").strip()
                break
        race_name = head_part.strip()
        if grade == "NONE":
            _, grade = _normalize_grade_and_class(rc_text, "", race_name)

        if not include_non_graded_main and grade not in ("G1", "G2", "G3"):
            continue

        try:
            r_dt = datetime.strptime(race_date_str, "%Y-%m-%d").date()
        except ValueError:
            r_dt = ref

        if has_winner:
            status_label = "結果確定済"
        elif id10 in regist_ids_on_top or (0 <= (r_dt - ref).days <= 8):
            status_label = "今週・直近開催(出馬表/特別登録公開中)"
        elif r_dt > ref:
            status_label = "開催予定"
        else:
            status_label = "開催済"

        found[id12] = {
            "race_id_10": id10,
            "race_id_12": id12,
            "kaisai_id_8": id10[:8],
            "race_date": race_date_str,
            "venue": venue,
            "race_no": race_no,
            "race_name": race_name,
            "grade": grade,
            "surface": surface,
            "distance": distance,
            "status": status_label,
            "days_from_today": (r_dt - ref).days,
        }
    return found


def fetch_recent_and_upcoming_jra_races(
    reference_date: Optional[date] = None,
    include_non_graded_main: bool = True,
    full_year_g1: bool = True,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """
    過去約1ヶ月〜今後約2ヶ月（先月・今月・来月・再来月）の全重賞・特別・メイン戦に加え、
    full_year_g1=True なら年間全GⅠスケジュールを並列取得する。
    """
    ref = reference_date or today_jst()
    months_set: set[Tuple[int, int]] = set()
    near_months: set[Tuple[int, int]] = set()
    for delta_m in (-1, 0, 1, 2):
        y = ref.year
        m = ref.month + delta_m
        while m <= 0:
            y -= 1
            m += 12
        while m >= 13:
            y += 1
            m -= 12
        months_set.add((y, m))
        near_months.add((y, m))

    if full_year_g1:
        for gm in (2, 3, 4, 5, 6, 9, 10, 11, 12):
            months_set.add((ref.year, gm))
            if ref.month >= 11:
                months_set.add((ref.year + 1, 2))

    regist_ids_on_top: set[str] = set()
    try:
        top_html = _http_get_text("https://sports.yahoo.co.jp/keiba/", ttl_sec=180, force_refresh=force_refresh)
        for m_reg in re.finditer(r"/keiba/race/regist/(\d{10})", top_html):
            regist_ids_on_top.add(m_reg.group(1))
    except Exception:
        pass

    races_by_id: Dict[str, Dict[str, Any]] = {}

    def _load_one_month(ym: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
        yr, mo = ym
        url = f"https://sports.yahoo.co.jp/keiba/schedule/monthly/?year={yr}&month={mo}"
        ttl = 300 if ym in near_months else 86400
        html = _http_get_text(url, ttl_sec=ttl, force_refresh=(force_refresh and ym in near_months))
        parsed = _parse_monthly_schedule_html(
            html, yr, mo, ref, regist_ids_on_top, include_non_graded_main=(include_non_graded_main and ym in near_months)
        )
        if ym not in near_months:
            parsed = {k: v for k, v in parsed.items() if v["grade"] == "G1"}
        return parsed

    with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as ex:
        futs = [ex.submit(_load_one_month, ym) for ym in sorted(months_set)]
        for f in as_completed(futs):
            try:
                races_by_id.update(f.result())
            except Exception:
                continue

    nar_months: set[Tuple[int, int]] = set(near_months)
    if full_year_g1:
        for nm in range(1, 13):
            nar_months.add((ref.year, nm))
        if ref.month >= 11:
            for nm in (1, 2, 3, 4, 5):
                nar_months.add((ref.year + 1, nm))

    with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as ex:
        nfuts = [
            ex.submit(
                _fetch_nar_monthly_schedule,
                yr,
                mo,
                ref,
                include_local_heavy=(include_non_graded_main and (yr, mo) in near_months),
                only_g1=((yr, mo) not in near_months),
                force_refresh=(force_refresh and (yr, mo) in near_months),
            )
            for (yr, mo) in sorted(nar_months)
        ]
        for f in as_completed(nfuts):
            try:
                races_by_id.update(f.result())
            except Exception:
                continue

    results = list(races_by_id.values())
    for r_it in results:
        r_it.setdefault("organizer", "地方(NAR)" if _is_nar_race_id(r_it["race_id_12"]) else "中央(JRA)")
        r_it.setdefault("grade_label", r_it["grade"])

    results.sort(
        key=lambda x: (
            0 if (x["grade"] == "G1" and 0 <= x["days_from_today"] <= 65) else (
                1 if (x["grade"] == "G1" and -32 <= x["days_from_today"] < 0) else (
                    2 if 0 <= x["days_from_today"] <= 14 else (
                        3 if -14 <= x["days_from_today"] < 0 else (
                            4 if -32 <= x["days_from_today"] <= 65 else 5
                        )
                    )
                )
            ),
            abs(x["days_from_today"]),
            x["race_date"],
        )
    )
    return results


def _fetch_nar_day_racelist(kaisai_date_8: str, force_refresh: bool = False) -> List[Dict[str, Any]]:
    """指定開催日 (YYYYMMDD) の地方競馬全レース一覧を nar.netkeiba.com から取得する。"""
    url = f"https://nar.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date_8}"
    try:
        html = _http_get_text(url, ttl_sec=180, force_refresh=force_refresh)
    except Exception:
        return []

    soup = BeautifulSoup(html, "lxml")
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for li in soup.select("li"):
        a = li.select_one("a[href*='race_id=']")
        if not a:
            continue
        href = a.get("href", "")
        m_id = re.search(r"race_id=(\d{12})", href)
        if not m_id:
            continue
        id12 = m_id.group(1)
        if id12 in seen or id12[4:6] not in NAR_CODE_TO_VENUE:
            continue
        seen.add(id12)
        txt = li.get_text(" ", strip=True)
        title_el = li.select_one(".ItemTitle")
        raw_title = title_el.get_text(strip=True) if title_el else f"{int(id12[-2:])}R"
        clean_title = re.sub(r"\([^)]*上[^)]*\)$|\(\d歳[^)]*\)$", "", raw_title).strip() or raw_title
        m_post = re.search(r"(\d{1,2}:\d{2})", txt)
        m_sd = re.search(r"(芝|ダ)(\d{3,4})m", txt)
        items.append(
            {
                "race_id_12": id12,
                "venue_code": id12[4:6],
                "venue": NAR_CODE_TO_VENUE[id12[4:6]],
                "race_no": int(id12[-2:]),
                "race_name": clean_title,
                "raw_title": raw_title,
                "post_time": m_post.group(1) if m_post else "15:40",
                "surface": "芝" if (m_sd and m_sd.group(1) == "芝") else "ダート",
                "distance": int(m_sd.group(2)) if m_sd else 1600,
                "is_finished": "result.html" in href,
            }
        )
    return items


def _fetch_nar_monthly_schedule(
    yr: int,
    mo: int,
    ref: date,
    include_local_heavy: bool = False,
    only_g1: bool = False,
    force_refresh: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """nar.netkeiba.com の月間重賞スケジュールから東京大賞典等の地方GⅠ・ダートグレード競走を取得する。"""
    url = f"https://nar.netkeiba.com/top/schedule.html?year={yr}&month={mo}"
    ttl = 300 if not only_g1 else 86400
    try:
        html = _http_get_text(url, ttl_sec=ttl, force_refresh=force_refresh)
    except Exception:
        return {}

    soup = BeautifulSoup(html, "lxml")
    found: Dict[str, Dict[str, Any]] = {}
    day_cache: Dict[str, List[Dict[str, Any]]] = {}

    for tr in soup.select("table tr"):
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue
        dt_txt = tds[0].get_text(strip=True)
        r_name = tds[1].get_text(strip=True)
        g_raw = tds[2].get_text(strip=True)
        venue = tds[3].get_text(strip=True)
        dist_txt = tds[4].get_text(strip=True)

        if venue not in NAR_VENUE_TO_CODE:
            continue
        m_md = re.search(r"(\d{1,2})/(\d{1,2})", dt_txt)
        if not m_md:
            continue
        m_num, d_num = int(m_md.group(1)), int(m_md.group(2))
        if m_num != mo:
            continue

        g_up = g_raw.upper().replace("Ⅰ", "1").replace("Ⅱ", "2").replace("Ⅲ", "3")
        if g_up in ("GI", "G1") or "東京大賞典" in r_name:
            grade = "G1"
            grade_label = "GI"
        elif "JPN1" in g_up or "JPNI" in g_raw.upper():
            grade = "G1"
            grade_label = "JpnI"
        elif "JPN2" in g_up or "JPNII" in g_raw.upper() or g_up in ("GII", "G2"):
            grade = "G2"
            grade_label = "JpnII"
        elif "JPN3" in g_up or "JPNIII" in g_raw.upper() or g_up in ("GIII", "G3"):
            grade = "G3"
            grade_label = "JpnIII"
        elif "重賞" in g_raw and include_local_heavy:
            grade = "G3"
            grade_label = "地方重賞"
        else:
            continue

        if only_g1 and grade != "G1":
            continue

        m_dist = re.search(r"(\d{3,4})", dist_txt)
        distance = int(m_dist.group(1)) if m_dist else 2000
        surface = "芝" if "芝" in dist_txt else "ダート"
        race_date_str = f"{yr:04d}-{mo:02d}-{d_num:02d}"
        ymd8 = f"{yr:04d}{mo:02d}{d_num:02d}"
        v_code = NAR_VENUE_TO_CODE[venue]

        try:
            r_dt = datetime.strptime(race_date_str, "%Y-%m-%d").date()
        except ValueError:
            r_dt = ref
        days_diff = (r_dt - ref).days

        default_rno = 9 if "東京大賞典" in r_name else 11
        id12 = f"{yr:04d}{v_code}{mo:02d}{d_num:02d}{default_rno:02d}"
        race_no = default_rno
        status_label = "開催予定" if days_diff > 0 else "開催済"

        # 直近開催 (-14日〜+6日) は当日のレース一覧から正確な race_id (R番号) と確定状況を解決
        if -14 <= days_diff <= 6:
            if ymd8 not in day_cache:
                day_cache[ymd8] = _fetch_nar_day_racelist(ymd8, force_refresh=False)
            rn_norm = _normalize_query_text(r_name)
            for cand in day_cache[ymd8]:
                if cand["venue_code"] != v_code:
                    continue
                cn_norm = _normalize_query_text(cand["race_name"])
                if rn_norm in cn_norm or cn_norm in rn_norm:
                    id12 = cand["race_id_12"]
                    race_no = cand["race_no"]
                    surface = cand["surface"]
                    distance = cand["distance"]
                    status_label = "結果確定済" if cand["is_finished"] else "今週・直近開催(出馬表公開中)"
                    break

        found[id12] = {
            "race_id_10": id12[2:],
            "race_id_12": id12,
            "kaisai_id_8": id12[:10],
            "race_date": race_date_str,
            "venue": venue,
            "race_no": race_no,
            "race_name": r_name,
            "grade": grade,
            "grade_label": grade_label,
            "organizer": "地方(NAR)",
            "surface": surface,
            "distance": distance,
            "status": status_label,
            "days_from_today": days_diff,
        }
    return found


def _resolve_nar_race_id(id12: str, race_name_hint: str = "", force_refresh: bool = False) -> str:
    """地方競馬の仮レース番号(11R等)で指定されたIDを、当日レース一覧から実際のレース番号IDへ解決する。"""
    if not _is_nar_race_id(id12):
        return id12
    ymd8 = id12[:4] + id12[6:10]
    v_code = id12[4:6]
    day_list = _fetch_nar_day_racelist(ymd8, force_refresh=force_refresh)
    if not day_list:
        return id12
    if any(c["race_id_12"] == id12 for c in day_list) and not race_name_hint:
        return id12
    if race_name_hint:
        q_n = _normalize_query_text(race_name_hint)
        for c in day_list:
            if c["venue_code"] == v_code:
                c_n = _normalize_query_text(c["race_name"])
                if q_n in c_n or c_n in q_n:
                    return c["race_id_12"]
    return id12


def search_jra_races_by_name(
    query: str = "",
    g1_only: bool = False,
    reference_date: Optional[date] = None,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """
    レース名キーワード（例: '有馬記念', '日本ダービー', '天皇賞', '中山金杯'）でJRA重賞を検索する。
    g1_only=True の場合は GⅠ レースに絞り込む。
    """
    q_raw = str(query).strip()
    only_digits = re.sub(r"\D", "", q_raw)
    if len(only_digits) in (10, 12):
        id10, id12 = _to_id10_and_id12(only_digits)
        is_nar = _is_nar_race_id(id12)
        v_name = NAR_CODE_TO_VENUE.get(id12[4:6], "大井") if is_nar else CODE_TO_VENUE.get(id10[2:4], "中山")
        r_date = f"{id12[:4]}-{id12[6:8]}-{id12[8:10]}" if is_nar else f"20{id10[:2]}-01-01"
        return [
            {
                "race_id_10": id10,
                "race_id_12": id12,
                "kaisai_id_8": id12[:10] if is_nar else id10[:8],
                "race_date": r_date,
                "venue": v_name,
                "race_no": int(id10[-2:]),
                "race_name": f"指定レース({id12})",
                "grade": "G1",
                "grade_label": "GI" if is_nar else "G1",
                "organizer": "地方(NAR)" if is_nar else "中央(JRA)",
                "surface": "ダート" if is_nar else "芝",
                "distance": 2000,
                "status": "ID直接指定",
                "days_from_today": 0,
            }
        ]

    pool = fetch_recent_and_upcoming_jra_races(
        reference_date=reference_date,
        include_non_graded_main=not g1_only,
        full_year_g1=True,
        force_refresh=force_refresh,
    )
    if g1_only:
        pool = [r for r in pool if r["grade"] == "G1"]

    if not q_raw:
        if not g1_only:
            win_pool = [r for r in pool if -32 <= int(r.get("days_from_today", 0)) <= 65]
            return win_pool if win_pool else pool
        return pool

    q_norm = _normalize_query_text(q_raw)
    matched: List[Tuple[int, Dict[str, Any]]] = []
    for item in pool:
        rn_norm = _normalize_query_text(item["race_name"])
        venue_norm = _normalize_query_text(item["venue"])
        grade_norm = _normalize_query_text(item["grade"])
        full_norm = f"{rn_norm}{venue_norm}{grade_norm}"

        if q_norm == rn_norm:
            matched.append((100, item))
        elif q_norm in rn_norm or rn_norm in q_norm:
            matched.append((85, item))
        elif q_norm in full_norm:
            matched.append((65, item))
        else:
            tokens = [tok for tok in re.split(r"[\s・/()]+", q_raw) if tok]
            if tokens and all(_normalize_query_text(t) in full_norm for t in tokens):
                matched.append((70, item))

    matched.sort(
        key=lambda pair: (
            -pair[0],
            0 if pair[1]["grade"] == "G1" else (1 if pair[1]["grade"] in ("G2", "G3") else 2),
            abs(pair[1]["days_from_today"]),
        )
    )
    return [m[1] for m in matched]


def _parse_race_header_meta(soup: BeautifulSoup, fallback_id10: str) -> Dict[str, Any]:
    """Yahoo競馬ページのヘッダから日付・場所・R・発走時刻・レース名・格・芝ダ・距離・天気・馬場状態を抽出する。"""
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
    full_txt = "\n".join(lines[:150])

    race_date = f"20{fallback_id10[:2]}-01-01"
    m_dt = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", full_txt)
    if m_dt:
        race_date = f"{int(m_dt.group(1)):04d}-{int(m_dt.group(2)):02d}-{int(m_dt.group(3)):02d}"

    venue = CODE_TO_VENUE.get(fallback_id10[2:4], "中山")
    race_no = int(fallback_id10[-2:])

    m_post = re.search(r"(\d{1,2}:\d{2})発走", full_txt)
    post_time = m_post.group(1) if m_post else f"{9 + (race_no * 35)//60:02d}:{(race_no * 35)%60:02d}"

    is_obstacle = "障害" in full_txt[:500]
    m_sd_full = re.search(r"(芝|ダート)[^\d\n]*(\d{3,4})m(?:\s*[（\(]([^）\)]+)[）\)])?", full_txt)
    surface = m_sd_full.group(1) if m_sd_full else "芝"
    distance = int(m_sd_full.group(2)) if m_sd_full else 2000
    turn_note = f" ({m_sd_full.group(3).strip()})" if (m_sd_full and m_sd_full.group(3)) else ""
    course_detail = f"{surface}{distance}m{turn_note}"

    m_weather = re.search(r"天気：\s*(晴|曇|雨|小雨|雪|小雪)", full_txt)
    weather = m_weather.group(1) if m_weather else "未発表"

    m_cond = re.search(r"馬場：\s*(良|稍重|重|不良)", full_txt)
    track_condition = m_cond.group(1) if m_cond else "良"
    raw_track_condition = m_cond.group(1) if m_cond else "未発表"

    title_txt = soup.title.get_text(strip=True) if soup.title else ""
    m_title = re.search(r"\d{4}年(.+?)\s*(?:出馬表|特別登録|結果|オッズ)", title_txt)
    race_name = m_title.group(1).strip() if m_title else f"{venue}{race_no}R"

    grade_token = ""
    for g_cand in ("GIII", "GII", "GI"):
        if re.search(rf"\b{g_cand}\b", full_txt):
            grade_token = g_cand
            break
    race_class, grade = _normalize_grade_and_class(full_txt[:650], grade_token, race_name)

    return {
        "race_id": "20" + fallback_id10,
        "organizer": "中央競馬 (JRA)",
        "race_date": race_date,
        "post_time": post_time,
        "venue": venue,
        "race_no": race_no,
        "race_name": race_name,
        "race_class": race_class,
        "grade": grade,
        "grade_label": grade,
        "surface": surface,
        "distance": distance,
        "course_detail": course_detail,
        "weather": weather,
        "track_condition": track_condition,
        "raw_track_condition": raw_track_condition,
        "has_explicit_weather": bool(m_weather),
        "has_explicit_track_condition": bool(m_cond),
        "is_obstacle": is_obstacle,
    }


def _fetch_netkeiba_shutuba_and_odds(
    id12: str, force_refresh: bool = False
) -> Dict[str, Dict[str, Any]]:
    """netkeibaの出馬表とオッズJSON APIから単複オッズ（確定/リアルタイム/予想）と想定騎手・斤量を取得する。"""
    info_by_horse_id: Dict[str, Dict[str, Any]] = {}
    try:
        nk_html = _http_get_text(
            f"https://race.netkeiba.com/race/shutuba.html?race_id={id12}",
            ttl_sec=90,
            force_refresh=force_refresh,
        )
        nk_soup = BeautifulSoup(nk_html, "lxml")

        odds_json_txt = _http_get_text(
            f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={id12}&type=1&action=init",
            ttl_sec=60,
            force_refresh=force_refresh,
        )
        odds_payload = json.loads(odds_json_txt)
        odds_status = odds_payload.get("status", "")
        win_odds_dict = (odds_payload.get("data") or {}).get("odds", {}).get("1", {})
        place_odds_dict = (odds_payload.get("data") or {}).get("odds", {}).get("2", {})

        for tr in nk_soup.select("tr.HorseList"):
            tr_id = tr.get("id", "")
            m_tr = re.search(r"(\d+)$", tr_id)
            row_key = m_tr.group(1) if m_tr else ""

            h_link = tr.select_one("span.HorseName a[href*='/horse/']")
            if not h_link:
                continue
            m_hid = re.search(r"/horse/(\d+)", h_link.get("href", ""))
            if not m_hid:
                continue
            hid = m_hid.group(1)
            h_name = h_link.get_text(strip=True)

            tds = tr.find_all("td")
            jockey_td = tr.select_one("td.Jockey")
            jockey_nm = jockey_td.get_text(strip=True) if jockey_td else ""
            jockey_id = ""
            if jockey_td:
                j_link_nk = jockey_td.find("a", href=True)
                if j_link_nk:
                    m_jid_nk = re.search(r"/jockey/(?:result/recent/)?([A-Za-z0-9]+)", j_link_nk["href"])
                    if m_jid_nk:
                        jockey_id = m_jid_nk.group(1)

            impost_val = np.nan
            if len(tds) > 5:
                m_imp = re.search(r"(\d{2}\.\d|\d{2})", tds[5].get_text(strip=True))
                if m_imp:
                    impost_val = float(m_imp.group(1))

            umaban_txt = tds[1].get_text(strip=True) if len(tds) > 1 else ""
            cand_keys = [
                k
                for k in (
                    umaban_txt.zfill(2) if umaban_txt.isdigit() else "",
                    umaban_txt,
                    row_key,
                    row_key.zfill(2),
                )
                if k
            ]

            w_odds = np.nan
            p_odds = np.nan
            for ck in cand_keys:
                if ck in win_odds_dict and win_odds_dict[ck]:
                    try:
                        w_odds = float(str(win_odds_dict[ck][0]).replace(",", ""))
                        break
                    except ValueError:
                        pass
            for ck in cand_keys:
                if ck in place_odds_dict and place_odds_dict[ck]:
                    try:
                        p_odds = float(str(place_odds_dict[ck][0]).replace(",", ""))
                        break
                    except ValueError:
                        pass

            wt_td = tr.select_one("td.Weight")
            nk_hw_raw = re.sub(r"\s+", "", wt_td.get_text(strip=True)) if wt_td else ""
            if not re.search(r"\d{3}", nk_hw_raw):
                nk_hw_raw = ""

            tr_td = tr.select_one("td.Trainer")
            nk_aff_trainer = re.sub(r"\s+", "・", tr_td.get_text(" ", strip=True).strip()) if tr_td else ""

            info_by_horse_id[hid] = {
                "horse_name": h_name,
                "jockey": jockey_nm,
                "jockey_id": jockey_id,
                "impost": impost_val,
                "win_odds": w_odds,
                "place_odds_low": p_odds,
                "horse_weight_raw": nk_hw_raw,
                "affiliation_trainer": nk_aff_trainer,
                "odds_source": "JRA公式オッズ" if odds_status in ("result", "middle") else "Netkeiba予想オッズ",
            }
    except Exception:
        pass
    return info_by_horse_id


def _fetch_nar_target_shutsuba(
    id12: str, force_refresh: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """地方競馬（NAR: 東京大賞典等のダートグレード・地方各場）の出馬表・血統・リアルタイムオッズを取得する。"""
    venue = NAR_CODE_TO_VENUE.get(id12[4:6], "大井")
    race_date = f"{id12[:4]}-{id12[6:8]}-{id12[8:10]}"
    race_no = int(id12[-2:])

    try:
        sh_html = _http_get_text(
            f"https://nar.netkeiba.com/race/shutuba.html?race_id={id12}",
            ttl_sec=90,
            force_refresh=force_refresh,
        )
        sh_soup = BeautifulSoup(sh_html, "lxml")
    except Exception:
        sh_soup = None

    horse_trs = sh_soup.select("tr.HorseList") if sh_soup is not None else []
    if sh_soup is None or not horse_trs:
        raise RaceNotYetPublishedError(
            f"地方競馬レース ({id12}) の出馬表データがまだ公開されていません。",
            meta={
                "race_id": id12,
                "organizer": "地方競馬 (NAR)",
                "race_date": race_date,
                "venue": venue,
                "race_no": race_no,
                "surface": "ダート",
                "distance": 2000,
            },
        )

    title_txt = sh_soup.title.get_text(strip=True) if sh_soup.title else ""
    rname_el = sh_soup.select_one(".RaceName")
    raw_rname = rname_el.get_text(" ", strip=True) if rname_el else title_txt.split("|")[0].replace("出馬表", "").strip()
    race_name = re.sub(r"\((?:GI|GII|GIII|G1|G2|G3|JpnI|JpnII|JpnIII|Jpn1|Jpn2|Jpn3|重賞|準重賞)\)", "", raw_rname, flags=re.IGNORECASE).strip() or f"{venue}{race_no}R"

    rd1 = sh_soup.select_one(".RaceData01")
    rd1_txt = rd1.get_text(" ", strip=True) if rd1 else ""
    rd2 = sh_soup.select_one(".RaceData02")
    rd2_txt = rd2.get_text(" ", strip=True) if rd2 else ""

    m_post = re.search(r"(\d{1,2}:\d{2})発走", rd1_txt)
    post_time = m_post.group(1) if m_post else "15:40"

    m_sd = re.search(r"(芝|ダ|ダート)\s*(\d{3,4})m(?:\s*[（\(]([^）\)]+)[）\)])?", rd1_txt)
    surface = "芝" if (m_sd and m_sd.group(1) == "芝") else "ダート"
    distance = int(m_sd.group(2)) if m_sd else 2000
    turn_str = f" ({m_sd.group(3).strip()})" if (m_sd and m_sd.group(3)) else ""
    course_detail = f"{surface}{distance}m{turn_str}"

    m_wth = re.search(r"天候\s*[:：]\s*(晴|曇|雨|小雨|雪|小雪)", rd1_txt)
    weather = m_wth.group(1) if m_wth else "未発表"
    m_cnd = re.search(r"馬場\s*[:：]\s*(良|稍重|稍|重|不良|不)", rd1_txt)
    has_exp_cond = bool(m_cnd)
    track_condition = _normalize_track_condition(m_cnd.group(1)) if m_cnd else "良"
    raw_track_condition = track_condition if has_exp_cond else "未発表"

    g_hint = ""
    for gk, gl in (
        ("JpnIII", "JpnIII"),
        ("Jpn3", "JpnIII"),
        ("JpnII", "JpnII"),
        ("Jpn2", "JpnII"),
        ("JpnI", "JpnI"),
        ("Jpn1", "JpnI"),
        ("GIII", "GIII"),
        ("GII", "GII"),
        ("GI", "GI"),
    ):
        if gk.upper() in title_txt.upper() or gk.upper() in raw_rname.upper():
            g_hint = gl
            break
    if not g_hint and "東京大賞典" in race_name:
        g_hint = "GI"
    race_class, grade = _normalize_grade_and_class(
        f"{raw_rname} {rd2_txt}",
        g_hint or ("重賞" if "重賞" in title_txt else ""),
        race_name,
    )
    grade_label = g_hint if g_hint else grade

    # shutuba_past.html から種牡馬(父)と前走馬体重を一括補完
    sire_by_hid: Dict[str, str] = {}
    prev_wt_by_hid: Dict[str, str] = {}
    try:
        p5_html = _http_get_text(
            f"https://nar.netkeiba.com/race/shutuba_past.html?race_id={id12}",
            ttl_sec=600,
            force_refresh=force_refresh,
        )
        p5_soup = BeautifulSoup(p5_html, "lxml")
        for ptr in p5_soup.select("tr.HorseList"):
            ptds = ptr.find_all("td")
            pha = ptr.select_one("a[href*='/horse/']")
            if not pha or len(ptds) < 6:
                continue
            pm_h = re.search(r"/horse/(\d+)", pha.get("href", ""))
            if not pm_h:
                continue
            phid = pm_h.group(1)
            p3_parts = [x.strip() for x in ptds[3].get_text("|", strip=True).split("|") if x.strip()]
            if p3_parts:
                sire_by_hid[phid] = p3_parts[0]
            for p_col in ptds[5:8]:
                m_pw = re.search(r"\(\d{2}\.\d\)\s*(\d{3})\([+\-±]?\d+\)", p_col.get_text(" ", strip=True))
                if m_pw:
                    prev_wt_by_hid[phid] = m_pw.group(1)
                    break
    except Exception:
        pass

    # 地方競馬リアルタイム単勝オッズAPI取得
    win_odds_map: Dict[str, float] = {}
    win_pop_map: Dict[str, int] = {}
    is_real_odds = False
    try:
        o1_txt = _http_get_text(
            f"https://nar.netkeiba.com/api/api_get_nar_odds.html?race_id={id12}&type=1&action=init",
            ttl_sec=60,
            force_refresh=force_refresh,
        )
        o1_json = json.loads(o1_txt)
        is_real_odds = o1_json.get("odds_status") in ("real", "result", "middle")
        for k_uma, v_obj in (o1_json.get("ary_odds") or {}).items():
            try:
                win_odds_map[str(int(k_uma))] = float(str(v_obj.get("Odds", "")).replace(",", ""))
                if str(v_obj.get("Ninki", "")).isdigit():
                    win_pop_map[str(int(k_uma))] = int(v_obj["Ninki"])
            except ValueError:
                pass
    except Exception:
        pass

    meta_base = {
        "race_id": id12,
        "organizer": "地方競馬 (NAR)",
        "race_date": race_date,
        "post_time": post_time,
        "venue": venue,
        "race_no": race_no,
        "race_name": race_name,
        "race_class": race_class,
        "grade": grade,
        "grade_label": grade_label,
        "surface": surface,
        "distance": distance,
        "course_detail": course_detail,
        "weather": weather,
        "track_condition": track_condition,
        "raw_track_condition": raw_track_condition,
        "has_explicit_weather": bool(m_wth),
        "has_explicit_track_condition": has_exp_cond,
        "is_obstacle": False,
    }
    meta_clean = {
        k: meta_base[k]
        for k in ("race_id", "race_date", "post_time", "venue", "race_no", "race_name", "race_class", "grade", "surface", "distance", "track_condition")
    }

    rows: List[Dict[str, Any]] = []
    measured_weight_cnt = 0
    unconfirmed_jockey_cnt = 0
    numbered_found = any(
        len(tr.find_all("td")) >= 8 and tr.find_all("td")[1].get_text(strip=True).isdigit()
        for tr in horse_trs
    )
    is_pre_draw = not numbered_found

    for idx, tr in enumerate(horse_trs):
        if "Cancel" in (tr.get("class") or []):
            continue
        tds = tr.find_all("td")
        if len(tds) < 8:
            continue
        row_txt = tr.get_text(" ", strip=True)
        if any(tok in row_txt for tok in ("出走取消", "競走除外")):
            continue

        h_a = tr.select_one("span.HorseName a[href*='/horse/']") or tr.select_one("a[href*='/horse/']")
        if not h_a:
            continue
        m_hid = re.search(r"/horse/(\d+)", h_a.get("href", ""))
        hid = m_hid.group(1) if m_hid else h_a.get_text(strip=True)
        h_name = h_a.get_text(strip=True)

        b_txt = tds[0].get_text(strip=True)
        hno_txt = tds[1].get_text(strip=True)
        if numbered_found and hno_txt.isdigit():
            horse_no = int(hno_txt)
            bracket_no = int(b_txt) if b_txt.isdigit() else int(np.clip(np.ceil(horse_no * 8.0 / max(len(horse_trs), 1)), 1, 8))
        else:
            horse_no = idx + 1
            bracket_no = int(np.clip(np.ceil(horse_no * 8.0 / max(len(horse_trs), 1)), 1, 8))

        sa_txt = tds[4].get_text(strip=True)
        m_sa = re.search(r"(牡|牝|せん|セ)(\d+)", sa_txt)
        sex = "セ" if (m_sa and m_sa.group(1) in ("せん", "セ")) else (m_sa.group(1) if m_sa else "牡")
        age = int(m_sa.group(2)) if m_sa else 4

        m_imp = re.search(r"(\d{2}\.\d|\d{2})", tds[5].get_text(strip=True))
        impost = float(m_imp.group(1)) if m_imp else 57.0

        j_link_nar = tds[6].find("a", href=True)
        jockey_id_nar = ""
        if j_link_nar:
            m_jid_nar = re.search(r"/jockey/(?:result/recent/)?([A-Za-z0-9]+)", j_link_nar["href"])
            if m_jid_nar:
                jockey_id_nar = m_jid_nar.group(1)
        jockey = re.sub(r"[★☆▲△◇\s]+", "", tds[6].get_text(strip=True))
        if not jockey or "未定" in jockey:
            unconfirmed_jockey_cnt += 1
            jockey = "未定"

        trainer_raw = re.sub(r"\s+", "・", tds[7].get_text(" ", strip=True).strip())
        trainer_clean = re.sub(r"^(?:美浦|栗東|大井|川崎|船橋|浦和|門別|盛岡|水沢|金沢|笠松|名古屋|園田|姫路|高知|佐賀)[・\s]*", "", trainer_raw).strip() or trainer_raw

        hw_txt = tds[8].get_text(strip=True) if len(tds) > 8 else ""
        has_hw = bool(re.search(r"\d{3}", hw_txt))
        if has_hw:
            measured_weight_cnt += 1
            hw_for_model = hw_txt
            wt_disp = hw_txt
        else:
            pw = prev_wt_by_hid.get(hid)
            hw_for_model = f"{pw}(0)" if pw else "485(0)"
            wt_disp = f"未発表 (前走{pw}kg)" if pw else "未発表"

        w_odds = win_odds_map.get(str(horse_no), np.nan)
        if np.isnan(w_odds) and len(tds) > 9:
            m_od = re.search(r"(\d+\.\d+)", tds[9].get_text(strip=True))
            if m_od:
                w_odds = float(m_od.group(1))
        if np.isnan(w_odds) or w_odds <= 1.0:
            w_odds = 15.0

        rows.append(
            {
                **meta_clean,
                "bracket_no": bracket_no,
                "horse_no": horse_no,
                "horse_id": hid,
                "horse_name": h_name,
                "sex_age": f"{sex}{age}",
                "sex": sex,
                "age": age,
                "impost": impost,
                "jockey": jockey,
                "jockey_id": jockey_id_nar,
                "trainer": trainer_clean,
                "affiliation_trainer": trainer_raw,
                "sire": sire_by_hid.get(hid, "実在種牡馬"),
                "horse_weight": hw_for_model,
                "is_weight_measured": has_hw,
                "weight_display": wt_disp,
                "win_odds": float(w_odds),
                "current_pop": win_pop_map.get(str(horse_no)),
                "place_odds_low": np.nan,
            }
        )

    df_out = pd.DataFrame(rows)
    if "current_pop" not in df_out.columns or df_out["current_pop"].isna().all():
        df_out["current_pop"] = df_out["win_odds"].rank(method="min").astype(int)
    else:
        df_out["current_pop"] = df_out["current_pop"].fillna(df_out["win_odds"].rank(method="min")).astype(int)

    has_official_odds = (not is_pre_draw) and (is_real_odds or len(win_odds_map) >= max(1, len(df_out) // 2))
    meta_out = {
        **meta_base,
        "field_size": len(df_out),
        "is_entries_published": True,
        "is_pre_draw": is_pre_draw,
        "has_measured_weight": measured_weight_cnt >= max(1, len(df_out) // 2),
        "measured_weight_count": measured_weight_cnt,
        "unconfirmed_jockey_count": unconfirmed_jockey_cnt,
        "unconfirmed_impost_count": 0,
        "is_official_jra_odds": has_official_odds,
        "odds_source": "地方公式リアルタイムオッズ" if has_official_odds else "予想・暫定オッズ",
    }
    return df_out, meta_out


def fetch_target_shutsuba(
    race_id: str, force_refresh: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """指定レース（中央JRA / 地方NAR自動判別）の確定出馬表または特別登録一覧を自動取得する。"""
    id10, id12 = _to_id10_and_id12(race_id)
    if _is_nar_race_id(id12):
        return _fetch_nar_target_shutsuba(id12, force_refresh=force_refresh)
    nk_map = _fetch_netkeiba_shutuba_and_odds(id12, force_refresh=force_refresh)

    is_pre_draw = False
    denma_soup: Optional[BeautifulSoup] = None
    try:
        denma_html = _http_get_text(
            f"https://sports.yahoo.co.jp/keiba/race/denma/{id10}",
            ttl_sec=90,
            force_refresh=force_refresh,
        )
        cand_soup = BeautifulSoup(denma_html, "lxml")
        if cand_soup.select("table tr td a[href*='/directory/horse/']"):
            denma_soup = cand_soup
    except Exception:
        denma_soup = None

    rows: List[Dict[str, Any]] = []
    measured_weight_cnt = 0
    unconfirmed_jockey_cnt = 0
    unconfirmed_impost_cnt = 0
    parsed_yahoo_odds_cnt = 0
    parsed_official_nk_odds_cnt = 0
    meta: Dict[str, Any] = {}

    if denma_soup is not None:
        meta = _parse_race_header_meta(denma_soup, id10)
        meta_clean = {
            k: v
            for k, v in meta.items()
            if k
            in (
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
            )
        }
        tb = denma_soup.find("table")
        denma_trs = tb.find_all("tr")[1:] if tb else []
        numbered_found = any(
            len(tr.find_all("td")) >= 7 and tr.find_all("td")[1].get_text(strip=True).isdigit()
            for tr in denma_trs
        )
        if not numbered_found:
            # 出馬投票確定直後などで馬番がまだ未確定(枠順発表前)の場合は特別登録/仮番扱いへフォールバック
            is_pre_draw = True

        for idx, tr in enumerate(denma_trs):
            tds = tr.find_all("td")
            if len(tds) < 7:
                continue
            h_a = tr.select_one("a[href*='/directory/horse/']")
            if not h_a:
                continue
            m_hid = re.search(r"/horse/(\d+)", h_a.get("href", ""))
            hid = m_hid.group(1) if m_hid else h_a.get_text(strip=True)
            h_name = h_a.get_text(strip=True)

            b_txt = tds[0].get_text(strip=True)
            hno_txt = tds[1].get_text(strip=True)
            if numbered_found:
                if not hno_txt.isdigit():
                    continue
                bracket_no = int(b_txt) if b_txt.isdigit() else 1
                horse_no = int(hno_txt)
            else:
                horse_no = idx + 1
                bracket_no = int(np.clip(np.ceil(horse_no * 8.0 / max(len(denma_trs), 1)), 1, 8))

            col2_txt = tds[2].get_text(" ", strip=True)
            m_sa = re.search(r"(牡|牝|せん|セ)(\d+)", col2_txt)
            sex = "セ" if (m_sa and m_sa.group(1) in ("せん", "セ")) else (m_sa.group(1) if m_sa else "牡")
            age = int(m_sa.group(2)) if m_sa else 4

            col3_txt = tds[3].get_text(" ", strip=True)
            m_imp = re.search(r"(\d{2}\.\d)", col3_txt)
            if m_imp:
                impost = float(m_imp.group(1))
            else:
                impost = 56.0
                unconfirmed_impost_cnt += 1
            j_a = tds[3].find("a", href=True)
            jockey_id_jra = ""
            if j_a:
                m_jid_jra = re.search(r"/jockey/(?:result/recent/)?([A-Za-z0-9]+)", j_a.get("href", ""))
                if m_jid_jra:
                    jockey_id_jra = m_jid_jra.group(1)
            jockey = j_a.get_text(strip=True).replace(" ", "") if j_a else re.sub(r"[\d\.\s★☆▲△◇]+", "", col3_txt)

            tr_a = tds[4].find("a")
            trainer = tr_a.get_text(strip=True).replace(" ", "") if tr_a else tds[4].get_text(strip=True).split()[0]

            col5_txt = tds[5].get_text(" ", strip=True)
            m_sire = re.search(r"父：\s*([^\s母]+)", col5_txt)
            sire = m_sire.group(1).strip() if m_sire else col5_txt.split()[0]

            hw_txt = tds[6].get_text(strip=True)
            nk_extra_pre = nk_map.get(hid, {})
            if not re.search(r"\d{3}", hw_txt) and nk_extra_pre.get("horse_weight_raw"):
                hw_txt = str(nk_extra_pre["horse_weight_raw"])
            has_hw = bool(re.search(r"\d{3}", hw_txt))
            if has_hw:
                measured_weight_cnt += 1
            col7_txt = tds[7].get_text(" ", strip=True) if len(tds) > 7 else ""
            # 取消・除外馬はスキップ
            if any(k in col7_txt for k in ("取消", "除外")):
                continue
            m_odds = re.search(r"\(\s*(\d+\.\d+)\s*\)", col7_txt)
            win_odds = float(m_odds.group(1)) if m_odds else np.nan
            if not np.isnan(win_odds) and win_odds > 1.0:
                parsed_yahoo_odds_cnt += 1

            nk_extra = nk_map.get(hid, {})
            if (np.isnan(win_odds) or win_odds <= 1.0) and nk_extra:
                nk_w = nk_extra.get("win_odds", np.nan)
                if not np.isnan(nk_w) and nk_w > 1.0:
                    win_odds = nk_w
                    if "JRA公式" in str(nk_extra.get("odds_source", "")):
                        parsed_official_nk_odds_cnt += 1
            elif nk_extra and "JRA公式" in str(nk_extra.get("odds_source", "")):
                parsed_official_nk_odds_cnt += 1

            place_odds = nk_extra.get("place_odds_low", np.nan)
            final_jockey = jockey or nk_extra.get("jockey", "")
            final_jockey_id = jockey_id_jra or str(nk_extra.get("jockey_id", ""))
            if not final_jockey or "未定" in final_jockey:
                unconfirmed_jockey_cnt += 1
                final_jockey = "未定"
                final_jockey_id = ""

            rows.append(
                {
                    **meta_clean,
                    "bracket_no": bracket_no,
                    "horse_no": horse_no,
                    "horse_id": hid,
                    "horse_name": h_name,
                    "sex_age": f"{sex}{age}",
                    "sex": sex,
                    "age": age,
                    "impost": impost,
                    "jockey": final_jockey,
                    "jockey_id": final_jockey_id,
                    "trainer": trainer,
                    "affiliation_trainer": str(nk_extra.get("affiliation_trainer") or trainer),
                    "sire": sire,
                    "horse_weight": hw_txt if has_hw else "480(0)",
                    "is_weight_measured": has_hw,
                    "weight_display": hw_txt if has_hw else "未発表",
                    "win_odds": float(win_odds) if not np.isnan(win_odds) else 15.0,
                    "place_odds_low": place_odds,
                }
            )

    if not rows:
        is_pre_draw = True
        try:
            reg_html = _http_get_text(
                f"https://sports.yahoo.co.jp/keiba/race/regist/{id10}",
                ttl_sec=120,
                force_refresh=force_refresh,
            )
            reg_soup = BeautifulSoup(reg_html, "lxml")
            meta = _parse_race_header_meta(reg_soup, id10)
        except Exception:
            reg_soup = None

        if reg_soup is not None:
            meta_clean = {
                k: v
                for k, v in meta.items()
                if k not in ("weather", "is_obstacle", "has_explicit_weather", "has_explicit_track_condition")
            }
            tb = reg_soup.find("table")
            trs = tb.find_all("tr")[1:] if tb else []
            n_reg = max(len(trs), 1)

            for idx, tr in enumerate(trs):
                tds = tr.find_all("td")
                if len(tds) < 4:
                    continue
                h_a = tr.select_one("a[href*='/directory/horse/']")
                if not h_a:
                    continue
                m_hid = re.search(r"/horse/(\d+)", h_a.get("href", ""))
                hid = m_hid.group(1) if m_hid else h_a.get_text(strip=True)
                h_name = h_a.get_text(strip=True)

                col0_txt = tds[0].get_text(" ", strip=True)
                m_sa = re.search(r"(牡|牝|せん|セ)(\d+)", col0_txt)
                sex = "セ" if (m_sa and m_sa.group(1) in ("せん", "セ")) else (m_sa.group(1) if m_sa else "牡")
                age = int(m_sa.group(2)) if m_sa else 4

                imp_txt = tds[1].get_text(strip=True)
                m_imp = re.search(r"(\d{2}\.\d|\d{2})", imp_txt)
                nk_extra = nk_map.get(hid, {})
                if m_imp:
                    impost = float(m_imp.group(1))
                elif not np.isnan(nk_extra.get("impost", np.nan)):
                    impost = float(nk_extra["impost"])
                    unconfirmed_impost_cnt += 1
                else:
                    impost = 55.0 if sex == "牝" else 57.0
                    unconfirmed_impost_cnt += 1

                tr_a = tds[2].find("a")
                trainer = tr_a.get_text(strip=True).replace(" ", "") if tr_a else tds[2].get_text(strip=True).split()[0]
                sire = tds[3].get_text(" ", strip=True).strip()

                prov_hno = idx + 1
                prov_bracket = int(np.ceil(prov_hno * 8.0 / max(n_reg, 1)))
                w_odds = nk_extra.get("win_odds", np.nan)
                if np.isnan(w_odds) or w_odds <= 1.0:
                    w_odds = 15.0

                j_cand = nk_extra.get("jockey") or ""
                if not j_cand or "未定" in j_cand:
                    unconfirmed_jockey_cnt += 1
                    j_cand = "騎手未定"
                else:
                    # 特別登録段階ではすべて想定騎手扱い
                    unconfirmed_jockey_cnt += 1

                rows.append(
                    {
                        **meta_clean,
                        "bracket_no": int(np.clip(prov_bracket, 1, 8)),
                        "horse_no": prov_hno,
                        "horse_id": hid,
                        "horse_name": h_name,
                        "sex_age": f"{sex}{age}",
                        "sex": sex,
                        "age": age,
                        "impost": impost,
                        "jockey": j_cand,
                        "jockey_id": str(nk_extra.get("jockey_id", "")) if "未定" not in j_cand else "",
                        "trainer": trainer,
                        "affiliation_trainer": trainer,
                        "sire": sire,
                        "horse_weight": "482(0)",
                        "is_weight_measured": False,
                        "weight_display": "未発表",
                        "win_odds": float(w_odds),
                        "place_odds_low": nk_extra.get("place_odds_low", np.nan),
                    }
                )

    if not rows:
        raise RaceNotYetPublishedError(
            f"指定レース ({id12}) の出馬表・特別登録データがまだ公開されていません。",
            meta=meta,
        )

    df_out = pd.DataFrame(rows)
    df_out["current_pop"] = df_out["win_odds"].rank(method="min").astype(int)
    has_official_odds = (not is_pre_draw) and (
        parsed_yahoo_odds_cnt >= max(1, len(df_out) // 2)
        or parsed_official_nk_odds_cnt >= max(1, len(df_out) // 2)
    )
    if has_official_odds:
        effective_odds_src = "JRA公式オッズ" if parsed_official_nk_odds_cnt > 0 else "Yahoo公式オッズ"
    elif nk_map:
        effective_odds_src = "Netkeiba予想オッズ"
    else:
        effective_odds_src = "暫定デフォルトオッズ"

    meta_out = {
        **meta,
        "field_size": len(df_out),
        "is_entries_published": True,
        "is_pre_draw": is_pre_draw,
        "has_measured_weight": measured_weight_cnt >= max(1, len(df_out) // 2),
        "measured_weight_count": measured_weight_cnt,
        "unconfirmed_jockey_count": unconfirmed_jockey_cnt,
        "unconfirmed_impost_count": unconfirmed_impost_cnt,
        "is_official_jra_odds": has_official_odds,
        "odds_source": effective_odds_src,
    }
    return df_out, meta_out


def fetch_past5_from_shutuba_past_page(id12: str, cutoff_date: str) -> List[Dict[str, Any]]:
    """
    netkeiba (JRA / 地方NAR 両対応) の 5走馬柱ページ (shutuba_past.html) 1リクエストから、
    そのレースに出走する全馬の直近5走成績を一括高速抽出する（当日1R〜12R全レース一括予測用）。
    """
    records: List[Dict[str, Any]] = []
    domain = "nar.netkeiba.com" if _is_nar_race_id(id12) else "race.netkeiba.com"
    try:
        html = _http_get_text(
            f"https://{domain}/race/shutuba_past.html?race_id={id12}", ttl_sec=600
        )
    except Exception:
        return records

    soup = BeautifulSoup(html, "lxml")
    for tr in soup.select("tr.HorseList"):
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue

        h_a = tr.select_one("a[href*='/horse/']")
        if not h_a:
            continue
        m_hid = re.search(r"/horse/(\d+)", h_a.get("href", ""))
        hid = m_hid.group(1) if m_hid else h_a.get_text(strip=True)
        h_name = h_a.get_text(strip=True)

        # td[3]: 父名 | 馬名 | 母名 | ... | 美浦・奥村武 / 大井・宗形竹見
        td3_parts = [p.strip() for p in tds[3].get_text("|", strip=True).split("|") if p.strip()]
        sire = td3_parts[0] if td3_parts else "実在種牡馬"
        trainer = "不明厩舎"
        for p in td3_parts:
            if "・" in p and any(k in p for k in ("美浦", "栗東", "地方", "大井", "川崎", "船橋", "浦和", "門別", "盛岡", "水沢", "金沢", "笠松", "名古屋", "園田", "姫路", "高知", "佐賀")):
                trainer = p.split("・", 1)[-1].strip() or trainer
                break

        # td[4]: 性齢毛色 | 騎手 | 斤量
        td4_txt = tds[4].get_text(" ", strip=True)
        m_sa = re.search(r"(牡|牝|セ|せん)(\d+)", td4_txt)
        sex = "セ" if (m_sa and m_sa.group(1) in ("セ", "せん")) else (m_sa.group(1) if m_sa else "牡")
        cur_age = int(m_sa.group(2)) if m_sa else 3

        # td[5..9]: 前走〜5走
        for past_td in tds[5:10]:
            ptxt = past_td.get_text(" | ", strip=True).replace("\xa0", " ")
            m_dt_v = re.search(
                rf"(\d{{4}})\.(\d{{2}})\.(\d{{2}})\s+({ALL_VENUES_PATTERN})",
                ptxt,
            )
            if not m_dt_v:
                continue
            r_date = f"{m_dt_v.group(1)}-{m_dt_v.group(2)}-{m_dt_v.group(3)}"
            if r_date >= cutoff_date:
                continue
            venue = m_dt_v.group(4)

            segs = [sg.strip() for sg in ptxt.split("|") if sg.strip()]
            if len(segs) < 5 or not segs[1].isdigit():
                continue
            f_pos = int(segs[1])
            r_title = segs[2]
            r_cls, r_grd = _normalize_grade_and_class(ptxt, "", r_title)

            m_sd_t = re.search(r"(芝|ダ)(\d{3,4})\D*(\d:\d{2}\.\d)?", ptxt)
            surface = "ダート" if (m_sd_t and m_sd_t.group(1) == "ダ") else "芝"
            dist = int(m_sd_t.group(2)) if m_sd_t else 1600
            f_time = _parse_time_to_seconds(m_sd_t.group(3)) if (m_sd_t and m_sd_t.group(3)) else np.nan

            m_cond = re.search(r"\|\s*(良|稍|稍重|重|不|不良)\s*\|", ptxt)
            t_cond = _normalize_track_condition(m_cond.group(1) if m_cond else "良")

            m_hn = re.search(r"(\d{1,2})頭\s+(\d{1,2})番\s+(\d{1,2})人\s+([^\d\s]+)\s+(\d{2}\.\d)", ptxt)
            fsize = int(m_hn.group(1)) if m_hn else max(f_pos, 14)
            h_no = int(m_hn.group(2)) if m_hn else 1
            pop = int(m_hn.group(3)) if m_hn else 6
            jockey = m_hn.group(4) if m_hn else "不明騎手"
            impost = float(m_hn.group(5)) if m_hn else 56.0

            m_c4_3f = re.search(r"([\d\-]+)\s*\((\d{2}\.\d)\)\s*(\d{3}(?:\([+\-±]?\d+\))?)?", ptxt)
            c4_str = m_c4_3f.group(1) if m_c4_3f else str(min(f_pos, fsize))
            l3f = float(m_c4_3f.group(2)) if m_c4_3f else np.nan
            hw_str = m_c4_3f.group(3) if (m_c4_3f and m_c4_3f.group(3)) else "480(0)"

            m_mrg = re.search(r"\(([+\-]?\d+\.\d+)\)\s*$", ptxt)
            margin_sec = max(0.0, float(m_mrg.group(1))) if m_mrg else (0.0 if f_pos == 1 else 0.5)

            rid_synth = f"{r_date.replace('-', '')}_{venue}_{r_title[:6]}_{dist}"
            records.append(
                {
                    "race_id": rid_synth,
                    "race_date": r_date,
                    "post_time": "14:00",
                    "venue": venue,
                    "race_no": 10,
                    "race_name": r_title,
                    "race_class": r_cls,
                    "grade": r_grd,
                    "surface": surface,
                    "distance": dist,
                    "track_condition": t_cond,
                    "bracket_no": int(np.clip(np.ceil(h_no * 8.0 / max(fsize, 1)), 1, 8)),
                    "horse_no": h_no,
                    "horse_id": hid,
                    "horse_name": h_name,
                    "sex_age": f"{sex}{cur_age}",
                    "impost": impost,
                    "jockey": jockey,
                    "trainer": trainer,
                    "sire": sire,
                    "horse_weight": hw_str,
                    "win_odds": float(pop * 2.8),
                    "popularity": pop,
                    "finish_pos": f_pos,
                    "finish_time": f_time,
                    "margin_sec": margin_sec,
                    "corner4_pos": c4_str,
                    "running_style": _infer_running_style_from_c4(c4_str, fsize),
                    "last_3f": l3f,
                }
            )
    return records


def _infer_running_style_from_c4(c4_raw: Any, field_size: int) -> str:
    """通過順位と実頭数から脚質（逃げ/先行/差し/追込）を正確に判定する。"""
    c4_val = _parse_corner4(c4_raw)
    if np.isnan(c4_val):
        return "差し"
    fsz = max(int(field_size), int(c4_val), 8)
    ratio = c4_val / float(fsz)
    if c4_val <= 1.5:
        return "逃げ"
    if ratio <= 0.38:
        return "先行"
    if ratio <= 0.72:
        return "差し"
    return "追込"


def _fetch_single_horse_career(
    horse_id: str,
    horse_name: str,
    sex: str,
    birth_year_est: int,
    sire: str,
    trainer: str,
    cutoff_date: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """競走馬1頭のキャリア全過去走（cutoff_date より前）と直近走の10桁レースIDを取得する。"""
    url = f"https://sports.yahoo.co.jp/keiba/directory/horse/{horse_id}/"
    records: List[Dict[str, Any]] = []
    recent_race_ids_10: List[str] = []

    try:
        html = _http_get_text(url, ttl_sec=3600)
    except Exception:
        return records, recent_race_ids_10

    soup = BeautifulSoup(html, "lxml")
    target_tb = None
    for tb in soup.find_all("table"):
        ths = [th.get_text(" ", strip=True) for th in tb.find_all("th")]
        if ths and "日付" in ths[0]:
            target_tb = tb
            break
    if target_tb is None:
        return records, recent_race_ids_10

    for tr in target_tb.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < 9:
            continue
        raw_dt = tds[0].get_text(strip=True).replace("/", "-")
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_dt) or raw_dt >= cutoff_date:
            continue

        f_txt = tds[2].get_text(strip=True)
        if not f_txt.isdigit():
            continue
        finish_pos = int(f_txt)

        r_link = tds[1].select_one("a[href*='/keiba/race/']")
        past_id10 = ""
        if r_link:
            m_rid = re.search(r"(\d{10})", r_link.get("href", ""))
            if m_rid:
                past_id10 = m_rid.group(1)
                if len(recent_race_ids_10) < 3:
                    recent_race_ids_10.append(past_id10)

        r_info = tds[1].get_text(" ", strip=True)
        m_venue = re.search(r"(札幌|函館|福島|新潟|東京|中山|中京|京都|阪神|小倉)", r_info)
        venue = m_venue.group(1) if m_venue else "東京"

        m_sd = re.search(r"(芝|ダ)(\d{3,4})m", r_info)
        surface = "ダート" if (m_sd and m_sd.group(1) == "ダ") else "芝"
        distance = int(m_sd.group(2)) if m_sd else 1800

        g_tok = ""
        for gc in ("GIII", "GII", "GI", " L "):
            if gc in f" {r_info} ":
                g_tok = gc.strip()
                break
        r_name = r_info.split()[0] if r_info.split() else "過去戦"
        r_cls, r_grd = _normalize_grade_and_class(r_info, g_tok, r_name)

        race_no = int(past_id10[-2:]) if past_id10 else 11
        race_id_12 = ("20" + past_id10) if past_id10 else f"{raw_dt.replace('-', '')}_{venue}_{r_name}"

        hno_txt = tds[3].get_text(strip=True)
        horse_no = int(hno_txt) if hno_txt.isdigit() else 1
        m_fsize = re.search(r"(\d{1,2})頭", r_info)
        fsize = int(m_fsize.group(1)) if m_fsize else max(horse_no, finish_pos, 14)
        bracket_no = int(np.clip(np.ceil(horse_no * 8.0 / max(fsize, 1)), 1, 8))

        col4 = tds[4].get_text(" ", strip=True)
        m_imp = re.search(r"\((\d{2}\.\d|\d{2})\)", col4)
        impost = float(m_imp.group(1)) if m_imp else 56.0
        jockey = re.sub(r"\(.*?\)", "", col4).replace(" ", "").strip() or "不明騎手"

        col5 = tds[5].get_text(" ", strip=True)
        m_pop_odds = re.match(r"(\d+)\s*\(([\d\.]+)\)", col5)
        popularity = int(m_pop_odds.group(1)) if m_pop_odds else 5
        win_odds = float(m_pop_odds.group(2)) if m_pop_odds else 10.0

        hw_txt = tds[6].get_text(strip=True)
        col7 = tds[7].get_text(" ", strip=True)
        t_parts = col7.split()
        f_time = _parse_time_to_seconds(t_parts[0]) if t_parts else np.nan
        m_mrg = re.search(r"\(([+\-]?\d+\.\d+)\)", col7)
        margin_sec = max(0.0, float(m_mrg.group(1))) if m_mrg else (0.0 if finish_pos == 1 else 0.5)

        col8 = tds[8].get_text(" ", strip=True)
        c8_parts = col8.split()
        corner_str = c8_parts[0] if c8_parts and re.search(r"\d", c8_parts[0]) else str(min(finish_pos, fsize))
        l3f_val = np.nan
        if len(c8_parts) >= 2:
            try:
                l3f_val = float(c8_parts[-1])
            except ValueError:
                l3f_val = np.nan

        age_at_run = max(2, int(raw_dt[:4]) - birth_year_est)
        records.append(
            {
                "race_id": race_id_12,
                "race_date": raw_dt,
                "post_time": f"{9 + (race_no * 35)//60:02d}:{(race_no * 35)%60:02d}",
                "venue": venue,
                "race_no": race_no,
                "race_name": r_name,
                "race_class": r_cls,
                "grade": r_grd,
                "surface": surface,
                "distance": distance,
                "track_condition": "良",
                "bracket_no": bracket_no,
                "horse_no": horse_no,
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex_age": f"{sex}{age_at_run}",
                "impost": impost,
                "jockey": jockey,
                "trainer": trainer,
                "sire": sire,
                "horse_weight": hw_txt if re.search(r"\d{3}", hw_txt) else "480(0)",
                "win_odds": win_odds,
                "popularity": popularity,
                "finish_pos": finish_pos,
                "finish_time": f_time,
                "margin_sec": margin_sec,
                "corner4_pos": corner_str,
                "running_style": _infer_running_style_from_c4(corner_str, fsize),
                "last_3f": l3f_val,
            }
        )
    if not records:
        return _fetch_netkeiba_db_horse_career(
            horse_id=horse_id,
            horse_name=horse_name,
            sex=sex,
            birth_year_est=birth_year_est,
            sire=sire,
            trainer=trainer,
            cutoff_date=cutoff_date,
        )
    # 10桁の競走馬IDは db.netkeiba 側も照合し、Yahooに載らない海外G1（BCクラシック・サウジC等）や地方交流戦を補完統合
    if re.match(r"^\d{10}$", str(horse_id)):
        nk_recs, _ = _fetch_netkeiba_db_horse_career(
            horse_id=horse_id,
            horse_name=horse_name,
            sex=sex,
            birth_year_est=birth_year_est,
            sire=sire,
            trainer=trainer,
            cutoff_date=cutoff_date,
        )
        seen_dates = {str(r["race_date"]) for r in records}
        for nkr in nk_recs:
            if str(nkr["race_date"]) not in seen_dates:
                records.append(nkr)
                seen_dates.add(str(nkr["race_date"]))
    return records, recent_race_ids_10


def _fetch_netkeiba_db_horse_career(
    horse_id: str,
    horse_name: str,
    sex: str,
    birth_year_est: int,
    sire: str,
    trainer: str,
    cutoff_date: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """db.netkeiba.com から競走馬1頭の中央(JRA)＋地方(NAR)全キャリア過去走を取得する。"""
    records: List[Dict[str, Any]] = []
    recent_rids: List[str] = []
    if not re.match(r"^\d+$", str(horse_id)):
        return records, recent_rids
    try:
        html = _http_get_text(f"https://db.netkeiba.com/horse/result/{horse_id}/", ttl_sec=3600)
    except Exception:
        return records, recent_rids

    soup = BeautifulSoup(html, "lxml")
    for tr in soup.select("table.db_h_race_results tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 29:
            continue
        raw_dt = tds[0].get_text(strip=True).replace("/", "-")
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_dt) or raw_dt >= cutoff_date:
            continue
        f_txt = tds[11].get_text(strip=True)
        if not f_txt.isdigit():
            continue
        finish_pos = int(f_txt)

        v_raw = tds[1].get_text(strip=True)
        m_v = re.search(rf"({ALL_VENUES_PATTERN})", v_raw)
        venue = m_v.group(1) if m_v else (v_raw or "大井")

        rno_txt = tds[3].get_text(strip=True)
        race_no = int(rno_txt) if rno_txt.isdigit() else 11

        r_link = tds[4].find("a", href=True)
        r_name = tds[4].get_text(strip=True) or "過去戦"
        rid12 = ""
        if r_link:
            m_r = re.search(r"/race/(\d{12})", r_link["href"])
            if m_r:
                rid12 = m_r.group(1)
                if len(recent_rids) < 3:
                    recent_rids.append(rid12)
        if not rid12:
            rid12 = f"{raw_dt.replace('-', '')}_{venue}_{r_name[:8]}"

        r_cls, r_grd = _normalize_grade_and_class(r_name, "", r_name)
        fsize = int(tds[6].get_text(strip=True)) if tds[6].get_text(strip=True).isdigit() else max(finish_pos, 14)
        b_no = int(tds[7].get_text(strip=True)) if tds[7].get_text(strip=True).isdigit() else 1
        h_no = int(tds[8].get_text(strip=True)) if tds[8].get_text(strip=True).isdigit() else 1

        try:
            win_odds = float(tds[9].get_text(strip=True))
        except ValueError:
            win_odds = 10.0
        pop = int(tds[10].get_text(strip=True)) if tds[10].get_text(strip=True).isdigit() else 5
        jockey = tds[12].get_text(strip=True) or "不明騎手"
        try:
            impost = float(tds[13].get_text(strip=True))
        except ValueError:
            impost = 56.0

        sd_txt = tds[14].get_text(strip=True)
        surface = "芝" if "芝" in sd_txt else "ダート"
        m_d = re.search(r"(\d{3,4})", sd_txt)
        distance = int(m_d.group(1)) if m_d else 1800
        track_cond = _normalize_track_condition(tds[16].get_text(strip=True))

        f_time = _parse_time_to_seconds(tds[18].get_text(strip=True))
        try:
            margin_sec = max(0.0, float(tds[19].get_text(strip=True)))
        except ValueError:
            if finish_pos == 1:
                margin_sec = 0.0
            elif finish_pos == 2:
                margin_sec = 0.15
            elif finish_pos == 3:
                margin_sec = 0.35
            else:
                margin_sec = 0.6

        c4_str = tds[25].get_text(strip=True) or str(min(finish_pos, fsize))
        try:
            l3f_val = float(tds[27].get_text(strip=True))
        except ValueError:
            l3f_val = np.nan
        hw_txt = tds[28].get_text(strip=True)
        age_at_run = max(2, int(raw_dt[:4]) - birth_year_est)

        records.append(
            {
                "race_id": rid12,
                "race_date": raw_dt,
                "post_time": f"{9 + (race_no * 35)//60:02d}:{(race_no * 35)%60:02d}",
                "venue": venue,
                "race_no": race_no,
                "race_name": r_name,
                "race_class": r_cls,
                "grade": r_grd,
                "surface": surface,
                "distance": distance,
                "track_condition": track_cond,
                "bracket_no": b_no,
                "horse_no": h_no,
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex_age": f"{sex}{age_at_run}",
                "impost": impost,
                "jockey": jockey,
                "trainer": trainer,
                "sire": sire,
                "horse_weight": hw_txt if re.search(r"\d{3}", hw_txt) else "480(0)",
                "win_odds": win_odds,
                "popularity": pop,
                "finish_pos": finish_pos,
                "finish_time": f_time,
                "margin_sec": margin_sec,
                "corner4_pos": c4_str,
                "running_style": _infer_running_style_from_c4(c4_str, fsize),
                "last_3f": l3f_val,
            }
        )
    return records, recent_rids


def _fetch_single_jockey_past_rides(
    jockey_id: str,
    jockey_name: str,
    cutoff_date: str,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    騎手1名の過去騎乗履歴（db.netkeiba 直近全着順履歴 最大60鞍 ＋ Yahoo 主な重賞・特別勝鞍）を取得する。
    ※ 未来リークを防止するため、すべて厳密に race_date < cutoff_date のみ抽出する。
    戻り値: (正規化フル騎手名, 直近全着順レコード一覧[DB学習用・無バイアス], 主な1着勝鞍レコード一覧[勝ち馬タイプ詳細分析用])
    """
    recent_records: List[Dict[str, Any]] = []
    major_win_records: List[Dict[str, Any]] = []
    canonical_name = str(jockey_name).strip()
    jid_clean = str(jockey_id).strip()
    if not jid_clean or not re.match(r"^[A-Za-z0-9]+$", jid_clean):
        return canonical_name, recent_records, major_win_records

    # 1. db.netkeiba.com 直近騎乗成績（1〜2ページ・最大40鞍、JRA/地方NAR全騎手対応・全着順無バイアス）
    for page_no in (1, 2):
        url_nk = (
            f"https://db.netkeiba.com/jockey/result/recent/{jid_clean}/"
            if page_no == 1
            else f"https://db.netkeiba.com/jockey/result/recent/{jid_clean}/?page={page_no}"
        )
        try:
            html_nk = _http_get_text(url_nk, ttl_sec=3600)
        except Exception:
            break

        soup_nk = BeautifulSoup(html_nk, "lxml")
        if page_no == 1 and soup_nk.title:
            t_txt = soup_nk.title.get_text(strip=True)
            m_jn = re.match(r"^([^\s\|]+?)\s*の(?:直近|年度別|重賞)?成績", t_txt)
            if m_jn:
                cand_full = re.sub(r"\s+", "", m_jn.group(1))
                if cand_full and (not canonical_name or canonical_name in cand_full):
                    canonical_name = cand_full

        target_tb = None
        for tb in soup_nk.find_all("table"):
            ths = [th.get_text(strip=True) for th in tb.find_all("th")]
            if len(ths) >= 12 and "日付" in ths[0] and any("着順" in h for h in ths):
                target_tb = tb
                break
        if target_tb is None:
            break

        trs = target_tb.find_all("tr")[1:]
        parsed_on_page = 0
        for tr in trs:
            tds = tr.find_all("td")
            if len(tds) < 24:
                continue
            parsed_on_page += 1
            raw_dt = tds[0].get_text(strip=True).replace("/", "-")
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_dt) or raw_dt >= cutoff_date:
                continue

            sd_txt = tds[15].get_text(strip=True)
            if "障" in sd_txt:
                continue

            f_txt = tds[11].get_text(strip=True)
            if not f_txt.isdigit():
                continue
            finish_pos = int(f_txt)

            v_raw = tds[1].get_text(strip=True)
            m_v = re.search(rf"({ALL_VENUES_PATTERN})", v_raw)
            venue = m_v.group(1) if m_v else (re.sub(r"\d+", "", v_raw).strip() or "東京")

            rno_txt = tds[3].get_text(strip=True)
            race_no = int(rno_txt) if rno_txt.isdigit() else 11

            r_link = tds[4].find("a", href=True)
            r_name = tds[4].get_text(strip=True) or f"{race_no}R"
            rid12 = ""
            if r_link:
                m_r = re.search(r"/race/(\d{12})", r_link["href"])
                if m_r:
                    rid12 = m_r.group(1)
            if not rid12:
                rid12 = f"{raw_dt.replace('-', '')}_{venue}_{race_no:02d}"

            r_cls, r_grd = _normalize_grade_and_class(r_name, "", r_name)
            fsize = int(tds[6].get_text(strip=True)) if tds[6].get_text(strip=True).isdigit() else max(finish_pos, 14)
            b_no = int(tds[7].get_text(strip=True)) if tds[7].get_text(strip=True).isdigit() else 1
            h_no = int(tds[8].get_text(strip=True)) if tds[8].get_text(strip=True).isdigit() else 1

            try:
                win_odds = float(tds[9].get_text(strip=True).replace(",", ""))
            except ValueError:
                win_odds = 10.0
            pop = int(tds[10].get_text(strip=True)) if tds[10].get_text(strip=True).isdigit() else 5

            h_link = tds[12].find("a", href=True)
            h_name = tds[12].get_text(strip=True) or "不明馬"
            hid = ""
            if h_link:
                m_hid = re.search(r"/horse/([A-Za-z0-9]+)", h_link["href"])
                if m_hid:
                    hid = m_hid.group(1)
            if not hid:
                hid = "H_" + hashlib.md5(h_name.encode("utf-8")).hexdigest()[:8]

            try:
                impost = float(tds[14].get_text(strip=True))
            except ValueError:
                impost = 56.0

            surface = "芝" if "芝" in sd_txt else "ダート"
            m_d = re.search(r"(\d{3,4})", sd_txt)
            distance = int(m_d.group(1)) if m_d else 1600
            track_cond = _normalize_track_condition(tds[17].get_text(strip=True))

            f_time = _parse_time_to_seconds(tds[18].get_text(strip=True))
            try:
                margin_sec = max(0.0, float(tds[19].get_text(strip=True)))
            except ValueError:
                margin_sec = 0.0 if finish_pos == 1 else (0.2 if finish_pos <= 3 else 0.6)

            c4_str = tds[20].get_text(strip=True) or str(min(finish_pos, fsize))
            try:
                l3f_val = float(tds[22].get_text(strip=True))
            except ValueError:
                l3f_val = np.nan
            hw_txt = tds[23].get_text(strip=True)
            run_style = _infer_running_style_from_c4(c4_str, fsize)

            recent_records.append(
                {
                    "race_id": rid12,
                    "race_date": raw_dt,
                    "post_time": f"{9 + (race_no * 35)//60:02d}:{(race_no * 35)%60:02d}",
                    "venue": venue,
                    "race_no": race_no,
                    "race_name": r_name,
                    "race_class": r_cls,
                    "grade": r_grd,
                    "surface": surface,
                    "distance": distance,
                    "track_condition": track_cond,
                    "field_size": fsize,
                    "bracket_no": b_no,
                    "horse_no": h_no,
                    "horse_id": hid,
                    "horse_name": h_name,
                    "sex_age": "牡4",
                    "impost": impost,
                    "jockey": canonical_name,
                    "trainer": "実在厩舎",
                    "sire": "実在種牡馬",
                    "horse_weight": hw_txt if re.search(r"\d{3}", hw_txt) else "480(0)",
                    "win_odds": win_odds,
                    "popularity": pop,
                    "finish_pos": finish_pos,
                    "finish_time": f_time,
                    "margin_sec": margin_sec,
                    "corner4_pos": c4_str,
                    "passing_raw": c4_str,
                    "running_style": run_style,
                    "last_3f": l3f_val,
                }
            )
        if parsed_on_page < 15:
            break

    for rec in recent_records:
        rec["jockey"] = canonical_name

    # 2. Yahoo 騎手ディレクトリ（JRA 5桁騎手ID 00xxx/01xxx のみ: 主な重賞・特別1着勝鞍 最大30勝、勝ち馬タイプ分析専用）
    if re.match(r"^0[01]\d{3}$", jid_clean):
        try:
            html_y = _http_get_text(
                f"https://sports.yahoo.co.jp/keiba/directory/jockey/{jid_clean}/",
                ttl_sec=7200,
            )
            soup_y = BeautifulSoup(html_y, "lxml")
            win_tb = None
            for tb in soup_y.find_all("table"):
                ths = [th.get_text(" ", strip=True) for th in tb.find_all("th")]
                if len(ths) >= 6 and "日付" in ths[0] and any("馬名" in h for h in ths):
                    win_tb = tb
                    break
            if win_tb is not None:
                for tr in win_tb.find_all("tr")[1:]:
                    tds = tr.find_all("td")
                    if len(tds) < 7:
                        continue
                    raw_dt = tds[0].get_text(strip=True).replace("/", "-")
                    if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_dt) or raw_dt >= cutoff_date:
                        continue
                    r_info = tds[1].get_text(" ", strip=True)
                    if "障" in r_info:
                        continue

                    m_v = re.search(rf"({ALL_VENUES_PATTERN})", r_info)
                    venue = m_v.group(1) if m_v else "東京"
                    m_sd = re.search(r"(芝|ダ)(\d{3,4})m", r_info)
                    surface = "ダート" if (m_sd and m_sd.group(1) == "ダ") else "芝"
                    distance = int(m_sd.group(2)) if m_sd else 1800
                    m_fs = re.search(r"(\d{1,2})頭", r_info)
                    fsize = int(m_fs.group(1)) if m_fs else 15

                    g_tok = ""
                    for gc in ("GIII", "GII", "GI", " L "):
                        if gc in f" {r_info} ":
                            g_tok = gc.strip()
                            break
                    r_name = r_info.split()[0] if r_info.split() else "重賞・特別"
                    r_cls, r_grd = _normalize_grade_and_class(r_info, g_tok, r_name)

                    hno_txt = tds[2].get_text(strip=True)
                    h_no = int(hno_txt) if hno_txt.isdigit() else 1

                    col3 = tds[3].get_text(" ", strip=True)
                    h_a_y = tds[3].find("a")
                    h_name = h_a_y.get_text(strip=True) if h_a_y else (col3.split()[0] if col3 else "不明馬")
                    m_hw = re.search(r"(\d{3}\([+\-±]?\d+\)|\d{3})", col3)
                    hw_txt = m_hw.group(1) if m_hw else "484(0)"
                    m_imp = re.search(r"(\d{2}\.\d)$", col3)
                    impost = float(m_imp.group(1)) if m_imp else 57.0

                    col4 = tds[4].get_text(" ", strip=True)
                    m_po = re.match(r"(\d+)\s*\(([\d\.]+)\)", col4)
                    pop = int(m_po.group(1)) if m_po else 3
                    win_odds = float(m_po.group(2)) if m_po else 5.5

                    col5 = tds[5].get_text(" ", strip=True)
                    t_parts = col5.split()
                    f_time = _parse_time_to_seconds(t_parts[0]) if t_parts else np.nan

                    col6 = tds[6].get_text(" ", strip=True)
                    c6_parts = col6.split()
                    c4_str = c6_parts[0] if (c6_parts and re.search(r"\d", c6_parts[0])) else "3"
                    l3f_val = np.nan
                    if len(c6_parts) >= 2:
                        try:
                            l3f_val = float(c6_parts[-1])
                        except ValueError:
                            l3f_val = np.nan

                    major_win_records.append(
                        {
                            "race_date": raw_dt,
                            "venue": venue,
                            "race_name": r_name,
                            "race_class": r_cls,
                            "grade": r_grd,
                            "surface": surface,
                            "distance": distance,
                            "field_size": fsize,
                            "horse_no": h_no,
                            "horse_name": h_name,
                            "impost": impost,
                            "jockey": canonical_name,
                            "horse_weight": hw_txt,
                            "popularity": pop,
                            "win_odds": win_odds,
                            "finish_pos": 1,
                            "finish_time": f_time,
                            "passing_raw": c4_str,
                            "running_style": _infer_running_style_from_c4(c4_str, fsize),
                            "last_3f": l3f_val,
                        }
                    )
        except Exception:
            pass

    return canonical_name, recent_records, major_win_records


def _format_sec_to_mmss(sec_val: Any) -> str:
    """走破秒数を '1:59.8' 形式へ整形する。"""
    try:
        v = float(sec_val)
    except (TypeError, ValueError):
        return "-"
    if np.isnan(v) or v <= 0:
        return "-"
    mins = int(v // 60)
    rem = v - mins * 60
    return f"{mins}:{rem:04.1f}" if mins > 0 else f"{rem:.1f}"


def build_entrants_horse_and_jockey_profiles(
    shutsuba_raw_df: pd.DataFrame,
    integrated_horse_table: pd.DataFrame,
    past_history_df: pd.DataFrame,
    jockey_major_wins_by_name: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    jockey_recent_rides_by_name: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    target_date: str = "9999-12-31",
    target_surface: str = "芝",
) -> Dict[str, Any]:
    """
    予測対象レースの全出走馬について、
    1. 馬の過去戦績（どんなレースに出てどんな結果を残したか、得意条件・脚質・馬格）
    2. 騎手の過去勝鞍・騎乗履歴（勝ったレースでどんなタイプの馬に乗っていたか：脚質比率・人気傾向・平均馬体重・コース適性）
    3. 人馬コンビ過去成績 ＆ 馬の脚質×騎手の勝ち馬タイプ相性診断
    を一覧サマリ表と各馬ドリルダウン詳細データに構造化して返す（すべて race_date < target_date 厳守）。
    """
    jockey_major_wins_by_name = jockey_major_wins_by_name or {}
    jockey_recent_rides_by_name = jockey_recent_rides_by_name or {}

    if integrated_horse_table is None or integrated_horse_table.empty:
        return {"summary_df": pd.DataFrame(), "details_by_horse_no": {}}

    hist = past_history_df.copy() if (past_history_df is not None and not past_history_df.empty) else pd.DataFrame()
    if not hist.empty:
        hist["race_date_str"] = pd.to_datetime(hist["race_date"]).dt.strftime("%Y-%m-%d")
        hist = hist[hist["race_date_str"] < str(target_date)].copy()
        hist = hist[hist["finish_pos"].notna() & (hist["finish_pos"] >= 1)].copy()
        hist["finish_pos"] = hist["finish_pos"].astype(int)

    hid_by_hno: Dict[int, str] = {}
    if shutsuba_raw_df is not None and not shutsuba_raw_df.empty and "horse_id" in shutsuba_raw_df.columns:
        hid_by_hno = dict(zip(shutsuba_raw_df["horse_no"].astype(int), shutsuba_raw_df["horse_id"].astype(str)))

    ht_sorted = integrated_horse_table.sort_values("horse_no", ascending=True).copy()
    ai_rank_map = dict(
        zip(
            integrated_horse_table.sort_values("final_win_prob", ascending=False)["horse_no"].astype(int),
            range(1, len(integrated_horse_table) + 1),
        )
    )

    summary_rows: List[Dict[str, Any]] = []
    details_by_hno: Dict[int, Dict[str, Any]] = {}

    for _, hrow in ht_sorted.iterrows():
        hno = int(hrow["horse_no"])
        hname = str(hrow["horse_name"])
        hid = str(hrow.get("horse_id", "") or hid_by_hno.get(hno, ""))
        jname = str(hrow.get("jockey", "未定")).strip()

        # --- A. 馬の過去出走レース全履歴 ---
        if not hist.empty:
            if hid and "horse_id" in hist.columns:
                h_past = hist[(hist["horse_id"].astype(str) == hid) | (hist["horse_name"].astype(str) == hname)].copy()
            else:
                h_past = hist[hist["horse_name"].astype(str) == hname].copy()
        else:
            h_past = pd.DataFrame()

        if not h_past.empty:
            h_past = (
                h_past.sort_values(["race_date_str", "race_id"], ascending=[False, False])
                .drop_duplicates(subset=["race_date_str", "race_name"], keep="first")
                .reset_index(drop=True)
            )
            n_runs = len(h_past)
            n_w = int((h_past["finish_pos"] == 1).sum())
            n_2 = int((h_past["finish_pos"] == 2).sum())
            n_3 = int((h_past["finish_pos"] == 3).sum())
            n_out = n_runs - (n_w + n_2 + n_3)
            top3_pct = (n_w + n_2 + n_3) / max(n_runs, 1) * 100.0
            record_str = f"{n_runs}戦{n_w}勝 [{n_w}-{n_2}-{n_3}-{n_out}] (複勝{top3_pct:.0f}%)"

            g1_wins = h_past[(h_past["grade"] == "G1") & (h_past["finish_pos"] == 1)]["race_name"].tolist()
            graded_wins = h_past[h_past["grade"].isin(["G1", "G2", "G3"]) & (h_past["finish_pos"] == 1)]["race_name"].tolist()
            graded_top3 = int(h_past[h_past["grade"].isin(["G1", "G2", "G3"]) & (h_past["finish_pos"] <= 3)].shape[0])
            if g1_wins:
                major_ach = f"G1制覇({ '・'.join(g1_wins[:2]) })／重賞3着内{graded_top3}回"
            elif graded_wins:
                major_ach = f"重賞制覇({ '・'.join(graded_wins[:2]) })／重賞3着内{graded_top3}回"
            elif graded_top3 > 0:
                major_ach = f"重賞3着内{graded_top3}回"
            else:
                best_cls = str(h_past.iloc[0].get("race_class", "条件戦"))
                major_ach = f"主な実績: {best_cls}組"

            same_surf = h_past[h_past["surface"] == target_surface]
            if not same_surf.empty:
                ss_runs = len(same_surf)
                ss_w = int((same_surf["finish_pos"] == 1).sum())
                ss_t3 = int((same_surf["finish_pos"] <= 3).sum())
                surf_apt_str = f"{target_surface}{ss_runs}戦{ss_w}勝(3着内{ss_t3})"
            else:
                surf_apt_str = f"{target_surface}初挑戦"

            st_counts = h_past["running_style"].fillna("差し").value_counts()
            dom_style = str(st_counts.index[0]) if not st_counts.empty else "差し"
            front_cnt = int(h_past["running_style"].isin(["逃げ", "先行"]).sum())
            horse_front_pct = front_cnt / max(n_runs, 1) * 100.0
            avg_hw = float(pd.to_numeric(h_past["horse_weight"], errors="coerce").dropna().mean()) if h_past["horse_weight"].notna().any() else 480.0
            horse_style_summary = f"{dom_style}脚質 (先行率{horse_front_pct:.0f}%・平均{avg_hw:.0f}kg)"

            rec3_items: List[str] = []
            for _, rr in h_past.head(3).iterrows():
                g_b = f"({rr['grade']})" if rr.get("grade") in ("G1", "G2", "G3") else ""
                rec3_items.append(f"{rr['race_name'][:8]}{g_b} {int(rr['finish_pos'])}着")
            recent3_str = " → ".join(rec3_items)

            horse_runs_disp = pd.DataFrame(
                {
                    "日付": h_past["race_date_str"],
                    "開催": h_past["venue"],
                    "レース名": h_past["race_name"],
                    "格": h_past["grade"].where(h_past["grade"] != "NONE", h_past["race_class"]),
                    "コース": h_past["surface"] + h_past["distance"].astype(int).astype(str) + "m",
                    "馬場": h_past["track_condition"],
                    "馬番": h_past["horse_no"].astype(int),
                    "騎手": h_past["jockey"],
                    "斤量": h_past["impost"].round(1),
                    "馬体重": h_past["horse_weight"].round(0).astype(int).astype(str) + "kg",
                    "人気": h_past["popularity"].astype(int).astype(str) + "人気",
                    "オッズ": h_past["win_odds"].round(1),
                    "着順": h_past["finish_pos"].astype(int).astype(str) + "着",
                    "タイム": h_past["finish_time"].apply(_format_sec_to_mmss),
                    "着差(秒)": h_past["margin_sec"].round(2),
                    "脚質(4角)": h_past["running_style"].astype(str)
                    + "("
                    + h_past["corner4_pos"].fillna(0).round(0).astype(int).astype(str)
                    + "番手)",
                    "上り3F": h_past["last_3f"].round(1),
                }
            )
            is_horse_front = dom_style in ("逃げ", "先行") or horse_front_pct >= 50.0
        else:
            n_runs = 0
            record_str = "過去走データなし（初出走等）"
            major_ach = "-"
            surf_apt_str = "-"
            dom_style = "自在"
            horse_front_pct = 50.0
            horse_style_summary = "自在・標準タイプ"
            recent3_str = "-"
            horse_runs_disp = pd.DataFrame()
            is_horse_front = True

        # --- B. 人馬コンビ過去成績 ---
        if not h_past.empty and jname and "未定" not in jname:
            combo_df = h_past[h_past["jockey"].astype(str) == jname]
            if not combo_df.empty:
                c_runs = len(combo_df)
                c_wins = int((combo_df["finish_pos"] == 1).sum())
                c_top3 = int((combo_df["finish_pos"] <= 3).sum())
                combo_str = f"{c_runs}戦{c_wins}勝 (3着内{c_top3}回)"
            else:
                c_runs, c_wins, c_top3 = 0, 0, 0
                combo_str = "初コンビ"
        else:
            c_runs, c_wins, c_top3 = 0, 0, 0
            combo_str = "騎手未定" if "未定" in jname else "初コンビ"

        # --- C. 騎手の過去騎乗＆「勝ったレースではどんなタイプの馬に乗っていたか」分析 ---
        j_recent_raw = [
            r for r in jockey_recent_rides_by_name.get(jname, []) if str(r.get("race_date", "")) < str(target_date)
        ]
        j_major_wins_raw = [
            r for r in jockey_major_wins_by_name.get(jname, []) if str(r.get("race_date", "")) < str(target_date)
        ]

        # 直近騎乗成績（全着順・無バイアス）
        j_all_frames: List[pd.DataFrame] = []
        if not hist.empty and jname and "未定" not in jname:
            db_j = hist[hist["jockey"].astype(str) == jname].copy()
            if not db_j.empty:
                j_all_frames.append(
                    pd.DataFrame(
                        {
                            "race_date": db_j["race_date_str"],
                            "venue": db_j["venue"],
                            "race_name": db_j["race_name"],
                            "grade": db_j["grade"].where(db_j["grade"] != "NONE", db_j["race_class"]),
                            "surface": db_j["surface"],
                            "distance": db_j["distance"].astype(int),
                            "horse_name": db_j["horse_name"],
                            "horse_weight_num": pd.to_numeric(db_j["horse_weight"], errors="coerce"),
                            "horse_weight_disp": db_j["horse_weight"].round(0).astype(int).astype(str) + "kg",
                            "popularity": db_j["popularity"].astype(int),
                            "win_odds": db_j["win_odds"].astype(float),
                            "finish_pos": db_j["finish_pos"].astype(int),
                            "finish_time": db_j["finish_time"],
                            "running_style": db_j["running_style"].fillna("差し"),
                            "passing_disp": db_j["corner4_pos"].fillna(0).round(0).astype(int).astype(str) + "番手",
                            "last_3f": db_j["last_3f"],
                        }
                    )
                )
        if j_recent_raw:
            jr_df = pd.DataFrame(j_recent_raw)
            hw_nums = [
                _parse_horse_weight_pair(w)[0] for w in jr_df["horse_weight"]
            ]
            j_all_frames.append(
                pd.DataFrame(
                    {
                        "race_date": jr_df["race_date"].astype(str),
                        "venue": jr_df["venue"].astype(str),
                        "race_name": jr_df["race_name"].astype(str),
                        "grade": jr_df["grade"].where(jr_df["grade"] != "NONE", jr_df["race_class"]),
                        "surface": jr_df["surface"].astype(str),
                        "distance": jr_df["distance"].astype(int),
                        "horse_name": jr_df["horse_name"].astype(str),
                        "horse_weight_num": hw_nums,
                        "horse_weight_disp": jr_df["horse_weight"].astype(str),
                        "popularity": pd.to_numeric(jr_df["popularity"], errors="coerce").fillna(5).astype(int),
                        "win_odds": pd.to_numeric(jr_df["win_odds"], errors="coerce").fillna(10.0),
                        "finish_pos": pd.to_numeric(jr_df["finish_pos"], errors="coerce").fillna(8).astype(int),
                        "finish_time": jr_df["finish_time"],
                        "running_style": jr_df["running_style"].fillna("差し"),
                        "passing_disp": jr_df["passing_raw"].astype(str),
                        "last_3f": pd.to_numeric(jr_df["last_3f"], errors="coerce"),
                    }
                )
            )

        if j_all_frames:
            j_rides_merged = (
                pd.concat(j_all_frames, ignore_index=True)
                .sort_values("race_date", ascending=False)
                .drop_duplicates(subset=["race_date", "horse_name"], keep="last")
                .reset_index(drop=True)
            )
        else:
            j_rides_merged = pd.DataFrame()

        # 1着勝鞍テーブル（無バイアス履歴の1着 ＋ Yahoo主な重賞/特別1着勝鞍を統合して勝ち馬タイプを深掘り）
        win_frames: List[pd.DataFrame] = []
        if not j_rides_merged.empty:
            w_sub = j_rides_merged[j_rides_merged["finish_pos"] == 1].copy()
            if not w_sub.empty:
                win_frames.append(w_sub)
        if j_major_wins_raw:
            jm_df = pd.DataFrame(j_major_wins_raw)
            jm_hw_nums = [_parse_horse_weight_pair(w)[0] for w in jm_df["horse_weight"]]
            win_frames.append(
                pd.DataFrame(
                    {
                        "race_date": jm_df["race_date"].astype(str),
                        "venue": jm_df["venue"].astype(str),
                        "race_name": jm_df["race_name"].astype(str),
                        "grade": jm_df["grade"].where(jm_df["grade"] != "NONE", jm_df["race_class"]),
                        "surface": jm_df["surface"].astype(str),
                        "distance": jm_df["distance"].astype(int),
                        "horse_name": jm_df["horse_name"].astype(str),
                        "horse_weight_num": jm_hw_nums,
                        "horse_weight_disp": jm_df["horse_weight"].astype(str),
                        "popularity": pd.to_numeric(jm_df["popularity"], errors="coerce").fillna(3).astype(int),
                        "win_odds": pd.to_numeric(jm_df["win_odds"], errors="coerce").fillna(5.5),
                        "finish_pos": 1,
                        "finish_time": jm_df["finish_time"],
                        "running_style": jm_df["running_style"].fillna("先行"),
                        "passing_disp": jm_df["passing_raw"].astype(str),
                        "last_3f": pd.to_numeric(jm_df["last_3f"], errors="coerce"),
                    }
                )
            )

        if win_frames:
            j_wins_merged = (
                pd.concat(win_frames, ignore_index=True)
                .sort_values("race_date", ascending=False)
                .drop_duplicates(subset=["race_date", "horse_name"], keep="last")
                .reset_index(drop=True)
            )
        else:
            j_wins_merged = pd.DataFrame()

        # 騎手の勝ち馬タイプ集計
        if not j_wins_merged.empty:
            w_cnt = len(j_wins_merged)
            nige_w = int((j_wins_merged["running_style"] == "逃げ").sum())
            senko_w = int((j_wins_merged["running_style"] == "先行").sum())
            sashi_w = int((j_wins_merged["running_style"] == "差し").sum())
            oikomi_w = int((j_wins_merged["running_style"] == "追込").sum())
            front_w_pct = (nige_w + senko_w) / max(w_cnt, 1) * 100.0
            closer_w_pct = (sashi_w + oikomi_w) / max(w_cnt, 1) * 100.0

            avg_w_pop = float(j_wins_merged["popularity"].mean())
            fav12_pct = float((j_wins_merged["popularity"] <= 2).mean() * 100.0)
            ana4_pct = float((j_wins_merged["popularity"] >= 4).mean() * 100.0)
            valid_hws = j_wins_merged["horse_weight_num"].dropna()
            avg_w_hw = float(valid_hws.mean()) if not valid_hws.empty else 484.0
            dirt_w_pct = float((j_wins_merged["surface"] == "ダート").mean() * 100.0)

            if front_w_pct >= 62.0:
                style_tag = f"逃げ・先行押し切り型が得意(先行勝鞍{front_w_pct:.0f}%)"
            elif closer_w_pct >= 58.0:
                style_tag = f"差し・追込の末脚引き出し型(差し勝鞍{closer_w_pct:.0f}%)"
            else:
                style_tag = f"先行〜差し自在バランス型(先行{front_w_pct:.0f}%:差し{closer_w_pct:.0f}%)"

            if ana4_pct >= 38.0:
                pop_tag = f"中穴・伏兵も勝たせる(4人気以下勝鞍{ana4_pct:.0f}%)"
            elif fav12_pct >= 65.0:
                pop_tag = f"上位人気馬を確実に勝たせる(1〜2人気勝鞍{fav12_pct:.0f}%)"
            else:
                pop_tag = f"平均勝利{avg_w_pop:.1f}人気"

            if avg_w_hw >= 494.0:
                phys_tag = f"大型パワー馬好相性(勝馬平均{avg_w_hw:.0f}kg)"
            elif avg_w_hw <= 470.0:
                phys_tag = f"軽量切れ味馬好相性(勝馬平均{avg_w_hw:.0f}kg)"
            else:
                phys_tag = f"勝馬平均{avg_w_hw:.0f}kg"

            jockey_win_type_str = f"{style_tag} ／ {pop_tag}"

            jockey_wins_disp = pd.DataFrame(
                {
                    "日付": j_wins_merged["race_date"],
                    "開催": j_wins_merged["venue"],
                    "レース名": j_wins_merged["race_name"],
                    "格": j_wins_merged["grade"],
                    "コース": j_wins_merged["surface"] + j_wins_merged["distance"].astype(str) + "m",
                    "勝たせた馬": j_wins_merged["horse_name"],
                    "勝ち馬の脚質(通過)": j_wins_merged["running_style"] + " (" + j_wins_merged["passing_disp"] + ")",
                    "勝ち馬の馬体重": j_wins_merged["horse_weight_disp"],
                    "人気": j_wins_merged["popularity"].astype(str) + "人気",
                    "単勝オッズ": j_wins_merged["win_odds"].round(1),
                    "タイム": j_wins_merged["finish_time"].apply(_format_sec_to_mmss),
                    "上り3F": j_wins_merged["last_3f"].round(1),
                }
            )
        else:
            w_cnt = 0
            nige_w = senko_w = sashi_w = oikomi_w = 0
            front_w_pct = float(hrow.get("jockey_win_front_share", 0.50)) * 100.0
            closer_w_pct = 100.0 - front_w_pct
            avg_w_pop = 3.5
            fav12_pct = 50.0
            ana4_pct = 25.0
            avg_w_hw = 484.0
            dirt_w_pct = 50.0
            phys_tag = "標準馬格"
            jockey_win_type_str = "騎手未定" if "未定" in jname else "標準バランス型（勝鞍集計中）"
            jockey_wins_disp = pd.DataFrame()

        if not j_rides_merged.empty:
            jr_n = len(j_rides_merged)
            jr_w = int((j_rides_merged["finish_pos"] == 1).sum())
            jr_t3 = int((j_rides_merged["finish_pos"] <= 3).sum())
            jockey_recent_summary = f"直近・過去集計 {jr_n}騎乗 {jr_w}勝・3着内{jr_t3}回 (勝率{jr_w/jr_n*100:.1f}% / 複勝率{jr_t3/jr_n*100:.1f}%)"
            jockey_recent_disp = pd.DataFrame(
                {
                    "日付": j_rides_merged["race_date"],
                    "開催": j_rides_merged["venue"],
                    "レース名": j_rides_merged["race_name"],
                    "コース": j_rides_merged["surface"] + j_rides_merged["distance"].astype(str) + "m",
                    "騎乗馬": j_rides_merged["horse_name"],
                    "着順": j_rides_merged["finish_pos"].astype(str) + "着",
                    "脚質(通過)": j_rides_merged["running_style"] + " (" + j_rides_merged["passing_disp"] + ")",
                    "馬体重": j_rides_merged["horse_weight_disp"],
                    "人気": j_rides_merged["popularity"].astype(str) + "人気",
                    "オッズ": j_rides_merged["win_odds"].round(1),
                    "上り3F": j_rides_merged["last_3f"].round(1),
                }
            )
        else:
            jockey_recent_summary = "直近騎乗データなし"
            jockey_recent_disp = pd.DataFrame()

        # --- D. 馬の脚質 × 騎手の勝ち馬タイプ 相性判定 ---
        if "未定" in jname:
            compat_badge = "⏳ 騎手未定"
        else:
            emp_align = (front_w_pct / 100.0) if is_horse_front else (closer_w_pct / 100.0)
            if (c_wins >= 1 and c_top3 / max(c_runs, 1) >= 0.5) or (w_cnt >= 3 and emp_align >= 0.60):
                compat_badge = "◎ 高相性（勝ちパターン合致）"
            elif w_cnt >= 4 and emp_align <= 0.30 and c_top3 == 0:
                compat_badge = "△ 脚質ギャップ注意"
            else:
                compat_badge = "◯ 標準フィット"

        summary_rows.append(
            {
                "馬番": hno,
                "馬名": hname,
                "AI順位": f"{ai_rank_map.get(hno, hno)}位",
                "馬の過去戦績・主な実績": f"{record_str}｜{major_ach}",
                "馬の脚質・タイプ": horse_style_summary,
                "直近3走の結果": recent3_str,
                "騎手": jname,
                "騎手が勝った馬のタイプ傾向": jockey_win_type_str,
                "人馬コンビ実績": combo_str,
                "脚質×騎手相性": compat_badge,
            }
        )

        details_by_hno[hno] = {
            "horse_no": hno,
            "horse_name": hname,
            "jockey": jname,
            "ai_rank": ai_rank_map.get(hno, hno),
            "record_str": record_str,
            "major_ach": major_ach,
            "surf_apt_str": surf_apt_str,
            "horse_style_summary": horse_style_summary,
            "recent3_str": recent3_str,
            "combo_str": combo_str,
            "compat_badge": compat_badge,
            "jockey_win_type_str": jockey_win_type_str,
            "jockey_phys_tag": phys_tag,
            "jockey_recent_summary": jockey_recent_summary,
            "jockey_stats": {
                "wins_analyzed": w_cnt,
                "nige_wins": nige_w,
                "senko_wins": senko_w,
                "sashi_wins": sashi_w,
                "oikomi_wins": oikomi_w,
                "front_win_pct": round(front_w_pct, 1),
                "closer_win_pct": round(closer_w_pct, 1),
                "avg_win_pop": round(avg_w_pop, 1),
                "fav12_win_pct": round(fav12_pct, 1),
                "ana4_win_pct": round(ana4_pct, 1),
                "avg_win_weight": round(avg_w_hw, 0),
                "dirt_win_pct": round(dirt_w_pct, 1),
            },
            "horse_runs_df": horse_runs_disp,
            "jockey_wins_df": jockey_wins_disp,
            "jockey_recent_df": jockey_recent_disp,
        }

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "details_by_horse_no": details_by_hno,
    }


def _fetch_nar_full_race_result_by_id(
    id12: str,
    sire_lookup: Optional[Dict[str, str]] = None,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """nar.netkeiba.com から地方競馬レースの確定全着順・時計・4角通過順・公式払戻金を取得する。"""
    venue = NAR_CODE_TO_VENUE.get(id12[4:6], "大井")
    race_date = f"{id12[:4]}-{id12[6:8]}-{id12[8:10]}"
    race_no = int(id12[-2:])

    html = _http_get_text(
        f"https://nar.netkeiba.com/race/result.html?race_id={id12}",
        ttl_sec=120,
        force_refresh=force_refresh,
    )
    soup = BeautifulSoup(html, "lxml")

    title_txt = soup.title.get_text(strip=True) if soup.title else ""
    rname_el = soup.select_one(".RaceName")
    raw_rname = rname_el.get_text(" ", strip=True) if rname_el else title_txt.split("|")[0].replace("結果・払戻", "").strip()
    race_name = re.sub(r"\((?:GI|GII|GIII|G1|G2|G3|JpnI|JpnII|JpnIII|Jpn1|Jpn2|Jpn3|重賞|準重賞)\)", "", raw_rname, flags=re.IGNORECASE).strip() or f"{venue}{race_no}R"

    rd1_txt = soup.select_one(".RaceData01").get_text(" ", strip=True) if soup.select_one(".RaceData01") else ""
    rd2_txt = soup.select_one(".RaceData02").get_text(" ", strip=True) if soup.select_one(".RaceData02") else ""
    m_post = re.search(r"(\d{1,2}:\d{2})発走", rd1_txt)
    post_time = m_post.group(1) if m_post else "15:40"
    m_sd = re.search(r"(芝|ダ|ダート)\s*(\d{3,4})m", rd1_txt)
    surface = "芝" if (m_sd and m_sd.group(1) == "芝") else "ダート"
    distance = int(m_sd.group(2)) if m_sd else 2000
    m_wth = re.search(r"天候\s*[:：]\s*(晴|曇|雨|小雨|雪|小雪)", rd1_txt)
    weather = m_wth.group(1) if m_wth else "-"
    m_cnd = re.search(r"馬場\s*[:：]\s*(良|稍重|稍|重|不良|不)", rd1_txt)
    track_condition = _normalize_track_condition(m_cnd.group(1) if m_cnd else "良")

    g_hint = ""
    for gk in ("JpnIII", "Jpn3", "JpnII", "Jpn2", "JpnI", "Jpn1", "GIII", "GII", "GI"):
        if gk.upper() in title_txt.upper() or gk.upper() in raw_rname.upper():
            g_hint = gk
            break
    if not g_hint and "東京大賞典" in race_name:
        g_hint = "GI"
    race_class, grade = _normalize_grade_and_class(f"{raw_rname} {rd2_txt}", g_hint, race_name)

    meta = {
        "race_id": id12,
        "organizer": "地方競馬 (NAR)",
        "race_date": race_date,
        "post_time": post_time,
        "venue": venue,
        "race_no": race_no,
        "race_name": race_name,
        "race_class": race_class,
        "grade": grade,
        "surface": surface,
        "distance": distance,
        "weather": weather,
        "track_condition": track_condition,
        "is_obstacle": False,
    }
    meta_clean = {
        k: meta[k]
        for k in ("race_id", "race_date", "post_time", "venue", "race_no", "race_name", "race_class", "grade", "surface", "distance", "track_condition")
    }

    # 最終コーナー通過順マップ (Corner_Num の最終行から各馬番の出現順位を復元)
    c4_by_hno: Dict[int, str] = {}
    corner_trs = soup.select("table.Corner_Num tr")
    if corner_trs:
        last_c_td = corner_trs[-1].find("td")
        c_txt = last_c_td.get_text(" ", strip=True) if last_c_td else corner_trs[-1].get_text(" ", strip=True)
        ordered_hnos = [int(x) for x in re.findall(r"\d+", c_txt)]
        for rank_idx, hn_val in enumerate(ordered_hnos, start=1):
            if hn_val not in c4_by_hno:
                c4_by_hno[hn_val] = str(rank_idx)

    # 払戻金解析 (<br>区切り複数行対応)
    payouts: Dict[str, Any] = {"win": 0, "place": {}, "quinella": 0, "wide": {}, "trio": 0}
    for tb in soup.select("table.Payout_Detail_Table"):
        for tr in tb.find_all("tr"):
            th = tr.find("th")
            tds = tr.find_all("td")
            if not th or len(tds) < 2:
                continue
            btype = th.get_text(strip=True)
            res_lines = [s.strip() for s in tds[0].get_text("\n").splitlines() if s.strip()]
            num_tokens = [int(x) for x in re.findall(r"\d+", tds[0].get_text(" "))]
            pay_tokens = [int(re.sub(r"\D", "", x) or "0") for x in tds[1].get_text("\n").splitlines() if re.sub(r"\D", "", x)]

            if btype == "単勝" and pay_tokens:
                payouts["win"] = pay_tokens[0]
            elif btype == "複勝" and pay_tokens:
                for h_n, p_v in zip(num_tokens, pay_tokens):
                    if p_v > 0:
                        payouts["place"][str(h_n)] = p_v
            elif btype == "馬連" and pay_tokens:
                payouts["quinella"] = pay_tokens[0]
            elif btype == "ワイド" and pay_tokens:
                if len(res_lines) == len(pay_tokens):
                    for rl, p_v in zip(res_lines, pay_tokens):
                        ns = [int(x) for x in re.findall(r"\d+", rl)]
                        if len(ns) == 2 and p_v > 0:
                            payouts["wide"][f"{min(ns)}-{max(ns)}"] = p_v
                elif len(num_tokens) >= 2 * len(pay_tokens):
                    for i_p, p_v in enumerate(pay_tokens):
                        n_a, n_b = num_tokens[2 * i_p], num_tokens[2 * i_p + 1]
                        if p_v > 0:
                            payouts["wide"][f"{min(n_a, n_b)}-{max(n_a, n_b)}"] = p_v
            elif btype in ("3連複", "三連複") and pay_tokens:
                payouts["trio"] = pay_tokens[0]

    res_trs = soup.select("#All_Result_Table tbody tr") or soup.select("table.RaceTable01 tbody tr")
    rows: List[Dict[str, Any]] = []
    finish_order_map: Dict[int, int] = {}
    for tr in res_trs:
        tds = tr.find_all("td")
        if len(tds) < 14:
            continue
        f_txt = tds[0].get_text(strip=True)
        if not f_txt.isdigit():
            continue
        f_pos = int(f_txt)
        b_no = int(tds[1].get_text(strip=True) or "1")
        h_no = int(tds[2].get_text(strip=True) or "1")
        finish_order_map[h_no] = f_pos

        h_a = tds[3].select_one("a[href*='/horse/']")
        h_name = h_a.get_text(strip=True) if h_a else tds[3].get_text(strip=True)
        m_hid = re.search(r"/horse/(\d+)", h_a.get("href", "")) if h_a else None
        hid = m_hid.group(1) if m_hid else h_name

        sa_txt = tds[4].get_text(strip=True)
        m_sa = re.search(r"(牡|牝|せん|セ)(\d+)", sa_txt)
        sex = "セ" if (m_sa and m_sa.group(1) in ("せん", "セ")) else (m_sa.group(1) if m_sa else "牡")
        age = int(m_sa.group(2)) if m_sa else 4

        try:
            impost = float(tds[5].get_text(strip=True))
        except ValueError:
            impost = 57.0
        jockey = re.sub(r"[★☆▲△◇\s]+", "", tds[6].get_text(strip=True)) or "不明騎手"
        f_time = _parse_time_to_seconds(tds[7].get_text(strip=True))
        pop = int(tds[9].get_text(strip=True)) if tds[9].get_text(strip=True).isdigit() else f_pos
        try:
            w_odds = float(tds[10].get_text(strip=True))
        except ValueError:
            w_odds = 10.0
        try:
            l3f = float(tds[11].get_text(strip=True))
        except ValueError:
            l3f = np.nan

        tr_txt = tds[12].get_text(" ", strip=True).strip()
        trainer = tr_txt.split()[-1] if tr_txt else "不明厩舎"
        hw_raw = re.sub(r"\s+", "", tds[13].get_text(strip=True))
        hw_str = hw_raw if re.search(r"\d{3}", hw_raw) else "485(0)"
        sire = (sire_lookup or {}).get(hid, "実在種牡馬")

        rows.append(
            {
                **meta_clean,
                "bracket_no": b_no,
                "horse_no": h_no,
                "horse_id": hid,
                "horse_name": h_name,
                "sex_age": f"{sex}{age}",
                "impost": impost,
                "jockey": jockey,
                "trainer": trainer,
                "sire": sire,
                "horse_weight": hw_str,
                "win_odds": w_odds,
                "popularity": pop,
                "finish_pos": f_pos,
                "finish_time": f_time,
                "corner4_pos": c4_by_hno.get(h_no, str(f_pos)),
                "last_3f": l3f,
            }
        )

    return pd.DataFrame(rows), {
        "race_id": id12,
        "meta": meta,
        "finish_order_map": finish_order_map,
        "payouts_per_100": payouts,
    }


def fetch_full_race_result_by_id(
    race_id: str,
    sire_lookup: Optional[Dict[str, str]] = None,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    確定済みレース（中央JRA / 地方NAR自動判別）1件の全出走馬成績および公式払戻金辞書を取得する。
    未確定レースの場合は空DataFrameを返す。
    """
    id10, id12 = _to_id10_and_id12(race_id)
    if _is_nar_race_id(id12):
        return _fetch_nar_full_race_result_by_id(id12, sire_lookup=sire_lookup, force_refresh=force_refresh)
    html = _http_get_text(
        f"https://sports.yahoo.co.jp/keiba/race/result/{id10}",
        ttl_sec=120,
        force_refresh=force_refresh,
    )
    soup = BeautifulSoup(html, "lxml")
    meta = _parse_race_header_meta(soup, id10)
    meta_clean = {
        k: v
        for k, v in meta.items()
        if k
        in (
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
        )
    }

    tables = soup.find_all("table")
    payouts: Dict[str, Any] = {"win": 0, "place": {}, "quinella": 0, "wide": {}, "trio": 0}

    # 払戻金テーブル解析 (<br>区切りの複勝3頭・ワイド3組、および複数行分割テーブルの両方に厳密対応)
    valid_bet_headers = ("単勝", "複勝", "枠連", "馬連", "ワイド", "馬単", "3連複", "三連複", "3連単", "三連単")
    for tb in tables:
        tb_txt = tb.get_text(" ", strip=True)
        if "単勝" not in tb_txt and "ワイド" not in tb_txt and "三連複" not in tb_txt and "3連複" not in tb_txt:
            continue
        if "着順" in tb_txt and "馬名" in tb_txt:
            continue
        curr_type = ""
        for tr in tb.find_all("tr"):
            raw_cells = tr.find_all(["th", "td"])
            if len(raw_cells) < 2:
                continue
            first_lbl = raw_cells[0].get_text(" ", strip=True)
            if len(raw_cells) >= 3 and first_lbl in valid_bet_headers:
                curr_type = first_lbl
                num_cell, pay_cell = raw_cells[1], raw_cells[2]
            elif len(raw_cells) >= 2 and first_lbl not in valid_bet_headers and curr_type in ("複勝", "ワイド", "単勝", "馬連", "3連複", "三連複"):
                num_cell, pay_cell = raw_cells[0], raw_cells[1]
            else:
                if first_lbl in valid_bet_headers:
                    curr_type = first_lbl
                continue

            num_lines = [s.strip() for s in num_cell.get_text("\n").splitlines() if s.strip()]
            pay_lines = [
                int(re.sub(r"\D", "", s) or "0")
                for s in pay_cell.get_text("\n").splitlines()
                if re.sub(r"\D", "", s)
            ]
            if not pay_lines:
                continue

            if curr_type == "単勝" and payouts["win"] == 0 and pay_lines[0] > 0:
                payouts["win"] = pay_lines[0]
            elif curr_type == "複勝":
                num_toks = [int(x) for x in re.findall(r"\d+", " ".join(num_lines))]
                for h_n, p_v in zip(num_toks, pay_lines):
                    if p_v > 0:
                        payouts["place"][str(h_n)] = p_v
            elif curr_type == "馬連" and payouts["quinella"] == 0 and pay_lines[0] > 0:
                payouts["quinella"] = pay_lines[0]
            elif curr_type == "ワイド":
                if len(num_lines) == len(pay_lines):
                    for nl, p_v in zip(num_lines, pay_lines):
                        ns = [int(x) for x in re.findall(r"\d+", nl)]
                        if len(ns) == 2 and p_v > 0:
                            payouts["wide"][f"{min(ns)}-{max(ns)}"] = p_v
                else:
                    all_ns = [int(x) for x in re.findall(r"\d+", " ".join(num_lines))]
                    if len(all_ns) >= 2 * len(pay_lines):
                        for ip, p_v in enumerate(pay_lines):
                            na, nb = all_ns[2 * ip], all_ns[2 * ip + 1]
                            if p_v > 0:
                                payouts["wide"][f"{min(na, nb)}-{max(na, nb)}"] = p_v
            elif curr_type in ("3連複", "三連複") and payouts["trio"] == 0 and pay_lines[0] > 0:
                payouts["trio"] = pay_lines[0]

    # Yahoo側で複勝・ワイド等が未取得だった場合は Netkeiba 公式払戻表から自動補完
    if (payouts["win"] == 0 or not payouts["place"] or not payouts["wide"]):
        try:
            nk_res_html = _http_get_text(
                f"https://race.netkeiba.com/race/result.html?race_id={id12}",
                ttl_sec=120,
                force_refresh=force_refresh,
            )
            nk_res_soup = BeautifulSoup(nk_res_html, "lxml")
            for ptb in nk_res_soup.select("table.Payout_Detail_Table"):
                for ptr in ptb.find_all("tr"):
                    pth = ptr.find("th")
                    ptds = ptr.find_all("td")
                    if not pth or len(ptds) < 2:
                        continue
                    bt = pth.get_text(strip=True)
                    n_lines = [s.strip() for s in ptds[0].get_text("\n").splitlines() if s.strip()]
                    n_toks = [int(x) for x in re.findall(r"\d+", ptds[0].get_text(" "))]
                    p_toks = [int(re.sub(r"\D", "", x) or "0") for x in ptds[1].get_text("\n").splitlines() if re.sub(r"\D", "", x)]
                    if bt == "単勝" and p_toks and payouts["win"] == 0:
                        payouts["win"] = p_toks[0]
                    elif bt == "複勝" and p_toks:
                        for hn_i, pv_i in zip(n_toks, p_toks):
                            if pv_i > 0:
                                payouts["place"][str(hn_i)] = pv_i
                    elif bt == "馬連" and p_toks and payouts["quinella"] == 0:
                        payouts["quinella"] = p_toks[0]
                    elif bt == "ワイド" and p_toks:
                        if len(n_lines) == len(p_toks):
                            for rl, pv_i in zip(n_lines, p_toks):
                                ns = [int(x) for x in re.findall(r"\d+", rl)]
                                if len(ns) == 2 and pv_i > 0:
                                    payouts["wide"][f"{min(ns)}-{max(ns)}"] = pv_i
                        elif len(n_toks) >= 2 * len(p_toks):
                            for ip, pv_i in enumerate(p_toks):
                                na, nb = n_toks[2 * ip], n_toks[2 * ip + 1]
                                if pv_i > 0:
                                    payouts["wide"][f"{min(na, nb)}-{max(na, nb)}"] = pv_i
                    elif bt in ("3連複", "三連複") and p_toks and payouts["trio"] == 0:
                        payouts["trio"] = p_toks[0]
        except Exception:
            pass

    res_tb = None
    for tb in tables:
        ths = [c.get_text(" ", strip=True) for c in tb.find_all("th")]
        if ths and "着順" in ths[0]:
            res_tb = tb
            break

    rows: List[Dict[str, Any]] = []
    finish_order_map: Dict[int, int] = {}
    if res_tb is not None:
        for tr in res_tb.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) < 9:
                continue
            f_txt = tds[0].get_text(strip=True)
            if not f_txt.isdigit():
                continue
            f_pos = int(f_txt)
            b_no = int(tds[1].get_text(strip=True) or "1")
            h_no = int(tds[2].get_text(strip=True) or "1")
            finish_order_map[h_no] = f_pos

            h_a = tds[3].select_one("a[href*='/directory/horse/']")
            h_name = h_a.get_text(strip=True) if h_a else tds[3].get_text(" ", strip=True).split()[0]
            m_hid = re.search(r"/horse/(\d+)", h_a.get("href", "")) if h_a else None
            hid = m_hid.group(1) if m_hid else h_name

            col3 = tds[3].get_text(" ", strip=True)
            m_sa = re.search(r"(牡|牝|せん|セ)(\d+)", col3)
            sex = "セ" if (m_sa and m_sa.group(1) in ("せん", "セ")) else (m_sa.group(1) if m_sa else "牡")
            age = int(m_sa.group(2)) if m_sa else 4
            m_hw = re.search(r"(\d{3}(?:\([+\-±]?\d+\))?)", col3)
            hw_str = m_hw.group(1) if m_hw else "480(0)"

            t_txt = tds[4].get_text(" ", strip=True).split()[0] if tds[4].get_text(strip=True) else ""
            f_time = _parse_time_to_seconds(t_txt)

            c5_parts = tds[5].get_text(" ", strip=True).split()
            c4_str = c5_parts[0] if c5_parts else str(f_pos)
            l3f = np.nan
            if len(c5_parts) >= 2:
                try:
                    l3f = float(c5_parts[-1])
                except ValueError:
                    l3f = np.nan

            col6 = tds[6].get_text(" ", strip=True)
            j_a = tds[6].find("a")
            jockey = j_a.get_text(strip=True).replace(" ", "") if j_a else col6.split()[0]
            m_imp = re.search(r"(\d{2}\.\d)", col6)
            impost = float(m_imp.group(1)) if m_imp else 56.0

            col7 = tds[7].get_text(" ", strip=True)
            m_po = re.search(r"(\d+)\s*[（\(]([\d\.]+)[）\)]", col7)
            pop = int(m_po.group(1)) if m_po else f_pos
            w_odds = float(m_po.group(2)) if m_po else 10.0

            tr_a = tds[8].find("a")
            trainer = tr_a.get_text(strip=True).replace(" ", "") if tr_a else tds[8].get_text(strip=True).split()[0]
            sire = (sire_lookup or {}).get(hid, "実在種牡馬")

            rows.append(
                {
                    **meta_clean,
                    "bracket_no": b_no,
                    "horse_no": h_no,
                    "horse_id": hid,
                    "horse_name": h_name,
                    "sex_age": f"{sex}{age}",
                    "impost": impost,
                    "jockey": jockey,
                    "trainer": trainer,
                    "sire": sire,
                    "horse_weight": hw_str,
                    "win_odds": w_odds,
                    "popularity": pop,
                    "finish_pos": f_pos,
                    "finish_time": f_time,
                    "corner4_pos": c4_str,
                    "last_3f": l3f,
                }
            )

    res_df = pd.DataFrame(rows)
    return res_df, {
        "race_id": id12,
        "meta": meta,
        "finish_order_map": finish_order_map,
        "payouts_per_100": payouts,
    }


def fetch_sameday_preceding_races(
    kaisai_id_8: str,
    target_race_no: int,
    sire_lookup: Optional[Dict[str, str]] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """対象レースと同日・同競馬場で既に確定している先行レース結果を並列取得する。"""
    try:
        html = _http_get_text(
            f"https://sports.yahoo.co.jp/keiba/race/list/{kaisai_id_8}",
            ttl_sec=60,
            force_refresh=force_refresh,
        )
    except Exception:
        return pd.DataFrame()

    soup = BeautifulSoup(html, "lxml")
    finished_ids: List[str] = []
    for tr in soup.select("table tr"):
        txt = tr.get_text(" ", strip=True)
        if "1着" not in txt or not tr.select_one("a[href*='/directory/horse/']"):
            continue
        for a in tr.find_all("a", href=True):
            m = re.search(r"/keiba/race/(?:index|result)/(\d{10})", a["href"])
            if m:
                rid10 = m.group(1)
                r_no = int(rid10[-2:])
                if r_no < target_race_no and rid10 not in finished_ids:
                    finished_ids.append(rid10)

    if not finished_ids:
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(fetch_full_race_result_by_id, rid, sire_lookup, force_refresh)
            for rid in finished_ids
        ]
        for f in as_completed(futs):
            try:
                rdf, rinfo = f.result()
                if not rdf.empty and not rinfo["meta"].get("is_obstacle", False):
                    frames.append(rdf)
            except Exception:
                continue

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fmt_jp_date(d: date) -> str:
    wd = ("月", "火", "水", "木", "金", "土", "日")[d.weekday()]
    return f"{d.year}年{d.month}月{d.day}日({wd})"


def compute_data_release_and_repredict_schedule(
    main_meta: Dict[str, Any],
    day_race_cards: Optional[List[Dict[str, Any]]] = None,
    is_race_finished: bool = False,
) -> Dict[str, Any]:
    """
    対象レースの現在取得状況（特別登録・枠順・騎手・斤量・オッズ・当日馬体重・当日先行レース）を検査し、
    未解禁項目の一覧、JRA公式ルールに基づく各項目の解禁予定日時、および
    当日他レースの解析を踏まえた「おすすめの再予測ベスト時刻」を算出する。
    """
    r_date_str = str(main_meta.get("race_date", today_jst().strftime("%Y-%m-%d")))[:10]
    try:
        r_dt = datetime.strptime(r_date_str, "%Y-%m-%d").date()
    except ValueError:
        r_dt = today_jst()

    grade = str(main_meta.get("grade", "G1"))
    r_name = str(main_meta.get("race_name", ""))
    main_surface = str(main_meta.get("surface", "芝"))
    main_rno = int(main_meta.get("race_no", 11))
    post_str = str(main_meta.get("post_time", "15:40" if grade == "G1" else "15:35"))
    m_hm = re.match(r"^(\d{1,2}):(\d{2})$", post_str)
    post_h, post_m = (int(m_hm.group(1)), int(m_hm.group(2))) if m_hm else (15, 35)
    post_dt = datetime(r_dt.year, r_dt.month, r_dt.day, post_h, post_m)

    is_nar = _is_nar_race_id(str(main_meta.get("race_id", ""))) or "地方" in str(main_meta.get("organizer", ""))
    # 年始変則開催（1月4日〜6日開幕の金杯等）か通常週かの判定
    is_new_year_irregular = (not is_nar) and (r_dt.month == 1 and r_dt.day <= 6 and r_dt.weekday() not in (5, 6))

    # 特別登録（出走予定馬一覧）の解禁日目安
    days_to_prev_sun = (r_dt.weekday() - 6) % 7
    if days_to_prev_sun == 0:
        days_to_prev_sun = 7
    prev_sun_dt = r_dt - timedelta(days=days_to_prev_sun)
    if is_nar:
        special_entry_str = f"{_fmt_jp_date(r_dt - timedelta(days=10))}〜{_fmt_jp_date(r_dt - timedelta(days=4))}頃（選定馬・出走予定馬発表）"
        entry_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=3))} 12:00〜17:00頃（地方重賞・出走投票＆騎手確定）"
        draw_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=3))} 12:00〜17:00頃（地方交流重賞は3〜4日前に枠順確定）"
        training_wt_str = "地方競馬は当日パドック前発表"
        odds_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=1))} 夕方〜（前日発売対象GⅠ） / 当日朝 発売開始後"
        track_morning_str = f"{_fmt_jp_date(r_dt)} 第1R発走1〜2時間前（当日天候・馬場状態発表）"
    elif is_new_year_irregular:
        special_entry_str = f"{_fmt_jp_date(prev_sun_dt)} 17:00〜18:00頃（特別登録発表）"
        entry_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=2))} 12:00すぎ（年始変則・出馬投票確定）"
        draw_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=1))} 10:00すぎ（年始変則・前日枠順発表）"
        training_wt_str = f"{_fmt_jp_date(r_dt - timedelta(days=2))} 17:00頃"
        odds_release_str = f"{_fmt_jp_date(r_dt - timedelta(days=1))} 18:30〜 / 当日 07:00〜"
        track_morning_str = f"{_fmt_jp_date(r_dt)} 07:30〜08:30頃（JRA朝の馬場・クッション値・含水率発表）"
    else:
        special_entry_str = f"{_fmt_jp_date(prev_sun_dt)} 17:00〜18:00頃（特別登録発表）"
        if grade == "G1":
            special_entry_str = f"{_fmt_jp_date(prev_sun_dt)} 17:00頃（特別登録確定※2週前にも事前登録あり）"
        days_since_thu = (r_dt.weekday() - 3) % 7
        if days_since_thu == 0:
            days_since_thu = 7
        thu_dt = r_dt - timedelta(days=days_since_thu)
        fri_dt = thu_dt + timedelta(days=1)

        if grade == "G1":
            entry_release_str = f"{_fmt_jp_date(thu_dt)} 14:00〜16:00頃"
            if "有馬記念" in r_name:
                draw_release_str = f"{_fmt_jp_date(thu_dt)} 17:00〜18:30頃（公開枠順抽選会）"
            elif r_dt.weekday() == 6:
                draw_release_str = f"{_fmt_jp_date(thu_dt)} 14:00すぎ（一部GⅠは{_fmt_jp_date(fri_dt)} 09:00〜10:00すぎ）"
            else:
                draw_release_str = f"{_fmt_jp_date(fri_dt)} 10:00すぎ"
            training_wt_str = f"{_fmt_jp_date(thu_dt)} 17:00頃"
        else:
            entry_release_str = f"{_fmt_jp_date(thu_dt)} 16:00すぎ"
            draw_dt = r_dt - timedelta(days=1) if r_dt.weekday() in (5, 0) else fri_dt
            draw_release_str = f"{_fmt_jp_date(draw_dt)} 10:00すぎ（日曜重賞の一部は土曜10:00すぎ）"
            training_wt_str = f"{_fmt_jp_date(thu_dt)} 17:00頃（対象重賞のみ）"
        odds_release_str = (
            f"{_fmt_jp_date(r_dt - timedelta(days=1))} 18:30〜（金曜夜間発売GⅠは金曜18:30〜） / 当日 07:00〜"
        )
        track_morning_str = f"{_fmt_jp_date(r_dt)} 07:30〜08:30頃（JRA朝の馬場・クッション値・含水率発表）"

    wt_start = post_dt - timedelta(minutes=70)
    wt_end = post_dt - timedelta(minutes=60)
    weight_release_str = (
        f"{_fmt_jp_date(r_dt)} {wt_start.strftime('%H:%M')}〜{wt_end.strftime('%H:%M')}頃（発走約60〜70分前）"
    )

    prev_r_post_dt = post_dt - timedelta(minutes=35)
    total_other_same_day = max(11, 0)
    total_prec_flat = max(main_rno - 1, 0)
    finished_prec_flat = 0
    same_surf_prec_total = 0
    same_surf_prec_finished = 0
    if day_race_cards:
        other_cards = [c for c in day_race_cards if int(c["race_no"]) != main_rno]
        total_other_same_day = len(other_cards)
        prec_cards = [c for c in day_race_cards if not c.get("is_obstacle") and int(c["race_no"]) < main_rno]
        if prec_cards:
            total_prec_flat = len(prec_cards)
            finished_prec_flat = sum(1 for c in prec_cards if c.get("is_finished"))
            same_surf_prec = [c for c in prec_cards if c.get("surface") == main_surface]
            same_surf_prec_total = len(same_surf_prec)
            same_surf_prec_finished = sum(1 for c in same_surf_prec if c.get("is_finished"))
            last_prec_hm = str(prec_cards[-1].get("post_time", ""))
            m_lp = re.match(r"^(\d{1,2}):(\d{2})$", last_prec_hm)
            if m_lp:
                prev_r_post_dt = datetime(r_dt.year, r_dt.month, r_dt.day, int(m_lp.group(1)), int(m_lp.group(2)))

    prec_done_dt = prev_r_post_dt + timedelta(minutes=8)
    best_end_dt = post_dt - timedelta(minutes=12)
    if prec_done_dt >= best_end_dt:
        prec_done_dt = post_dt - timedelta(minutes=25)

    if main_rno > 1:
        preceding_release_str = (
            f"{_fmt_jp_date(r_dt)} 10:00頃（1R確定）〜 {prec_done_dt.strftime('%H:%M')}頃（直前{main_rno-1}R確定）"
        )
    else:
        preceding_release_str = f"{_fmt_jp_date(r_dt)} 1Rのため当日先行レースなし"

    is_entries_pub = bool(main_meta.get("is_entries_published", True))
    is_pre_draw = (not is_entries_pub) or bool(main_meta.get("is_pre_draw", False))
    unconf_j = int(main_meta.get("unconfirmed_jockey_count", 1 if not is_entries_pub else 0))
    unconf_imp = int(main_meta.get("unconfirmed_impost_count", 1 if not is_entries_pub else 0))
    has_wt = (is_entries_pub and bool(main_meta.get("has_measured_weight", False))) or is_race_finished
    is_jra_odds = (is_entries_pub and bool(main_meta.get("is_official_jra_odds", False))) or is_race_finished
    now_dt = now_jst()
    today_d = now_dt.date()
    is_track_announced = (
        is_race_finished
        or (today_d > r_dt)
        or (today_d == r_dt and (now_dt.hour >= 8 or bool(main_meta.get("has_explicit_track_condition", False))))
    )

    items: List[Dict[str, Any]] = []
    if not is_entries_pub:
        items.append(
            {
                "item": "出走予定馬（特別登録一覧）",
                "is_ready": False,
                "status": "❌ 未解禁（まだ出走登録馬が公開されていません）",
                "release_at": special_entry_str,
            }
        )

    items.extend(
        [
            {
                "item": "出馬する順番（枠順・馬番）",
                "is_ready": not is_pre_draw,
                "status": "✅ 解禁済" if not is_pre_draw else "❌ 未解禁（登録順の仮番号で計算中）" if is_entries_pub else "❌ 未解禁",
                "release_at": draw_release_str,
            },
            {
                "item": "騎手・負担重量（斤量）",
                "is_ready": (not is_pre_draw) and (unconf_j == 0) and (unconf_imp == 0),
                "status": (
                    "✅ 解禁済"
                    if ((not is_pre_draw) and unconf_j == 0 and unconf_imp == 0)
                    else ("⚠️ 未確定（想定騎手・推定斤量で計算中）" if is_entries_pub else "❌ 未解禁")
                ),
                "release_at": entry_release_str,
            },
            {
                "item": "JRA公式オッズ",
                "is_ready": is_jra_odds,
                "status": "✅ 解禁済" if is_jra_odds else ("⚠️ 未発売（予想オッズで代替計算中）" if is_entries_pub else "❌ 未解禁"),
                "release_at": odds_release_str,
            },
            {
                "item": "当日馬場発表（クッション値・含水率）",
                "is_ready": is_track_announced,
                "status": f"✅ 解禁済（{main_meta.get('track_condition', '良')}）" if is_track_announced else "❌ 未解禁（良馬場前提で計算中）",
                "release_at": track_morning_str,
            },
            {
                "item": "当日の馬体重測定・増減",
                "is_ready": has_wt,
                "status": (
                    "✅ 解禁済"
                    if has_wt
                    else (
                        f"❌ 未解禁（前走馬体重で計算中｜調教後体重は {training_wt_str}）"
                        if is_entries_pub
                        else f"❌ 未解禁（調教後体重は {training_wt_str}）"
                    )
                ),
                "release_at": weight_release_str,
            },
        ]
    )

    if main_rno > 1:
        same_surf_note = (
            f"・うち同コース{main_surface} {same_surf_prec_finished}/{same_surf_prec_total}R"
            if same_surf_prec_total > 0
            else ""
        )
        items.append(
            {
                "item": f"当日の他レース（1R〜{main_rno-1}R）予測＆結果解析",
                "is_ready": is_race_finished or (total_prec_flat > 0 and finished_prec_flat >= total_prec_flat),
                "status": (
                    f"✅ 全先行R解析済（{finished_prec_flat}/{total_prec_flat}R{same_surf_note}）"
                    if (is_race_finished or (total_prec_flat > 0 and finished_prec_flat >= total_prec_flat))
                    else (
                        f"🔄 進行中（{finished_prec_flat}/{total_prec_flat}R 反映済{same_surf_note}）"
                        if finished_prec_flat > 0
                        else f"❌ 未実施（当日先行{total_prec_flat}R発走前）"
                    )
                ),
                "release_at": preceding_release_str,
            }
        )

    unreleased = [it for it in items if not it["is_ready"]]
    auto_trigger_dt = post_dt - timedelta(minutes=20)
    best_window_str = (
        f"{_fmt_jp_date(r_dt)} {prec_done_dt.strftime('%H:%M')} 〜 {best_end_dt.strftime('%H:%M')}頃"
        f"（本レース {post_dt.strftime('%H:%M')} 発走の直前）"
    )

    # ステップ別の再予測おすすめタイミング（枠順確定後 → 午前レース終了後 → 直前ベスト時刻）
    repredict_milestones: List[Dict[str, str]] = [
        {
            "timing": draw_release_str,
            "label": "① 枠順・確定騎手の反映（事前予測）",
            "reason": "出走順（枠番・馬番）と確定騎手・斤量が揃った段階のベース予測",
        },
    ]
    if main_rno >= 6:
        repredict_milestones.append(
            {
                "timing": f"{_fmt_jp_date(r_dt)} 12:30〜13:00頃（午前レース終了後）",
                "label": "② 午前レース馬場傾向の反映（中間予測）",
                "reason": "当日1R〜5Rの予測vs実結果から内外有利・高速/タフ馬場傾向を中間チェック",
            }
        )
    repredict_milestones.append(
        {
            "timing": best_window_str,
            "label": "③ 【最推奨】最終予測ベスト時刻",
            "reason": (
                f"当日先行レース（1R〜{main_rno-1}R）の予測＆結果解析 ＋ 発走約60分前発表の当日馬体重 ＋ 直前JRA公式オッズがすべて揃うベストタイミング"
                if main_rno > 1
                else "発走約60分前発表の当日馬体重 ＋ 直前JRA公式オッズがすべて揃うベストタイミング"
            ),
        }
    )

    return {
        "is_entries_published": is_entries_pub,
        "is_all_ready": len(unreleased) == 0,
        "is_race_finished": is_race_finished,
        "unreleased_count": len(unreleased),
        "unreleased_items": unreleased,
        "all_items": items,
        "total_other_same_day": total_other_same_day,
        "total_prec_flat": total_prec_flat,
        "finished_prec_flat": finished_prec_flat,
        "same_surf_prec_total": same_surf_prec_total,
        "same_surf_prec_finished": same_surf_prec_finished,
        "best_repredict_window": best_window_str,
        "repredict_milestones": repredict_milestones,
        "weight_ready_window": f"{_fmt_jp_date(r_dt)} {wt_end.strftime('%H:%M')}頃",
        "draw_ready_window": draw_release_str,
        "autopilot_predict_at": auto_trigger_dt.strftime("%Y-%m-%d %H:%M"),
        "post_datetime_str": post_dt.strftime("%Y-%m-%d %H:%M"),
    }


def fetch_web_track_and_race_intel(
    venue: str, race_name: str, force_refresh: bool = False
) -> Dict[str, Any]:
    """
    ネット（ニュースRSS等）から当日の馬場状態・クッション値・含水率・トラックバイアス・現地記事を自動収集し、
    馬場異変キーワードシグナルを抽出する。
    """
    clean_rname = re.sub(r"\(.*?\)", "", str(race_name)).strip()
    queries = [
        f'"{venue}競馬場" 馬場 OR クッション値 OR 含水率',
        f'"{clean_rname}" 馬場 OR トラックバイアス OR 枠順',
    ]
    relevant_tokens = (
        "馬場", "芝", "ダート", "クッション", "含水率", "枠", "内", "外", "雨", "重", "不良", "稍重", "良", "時計", clean_rname[:4]
    )

    articles: List[Dict[str, str]] = []
    seen_titles: set[str] = set()

    for q in queries:
        encoded = urllib.parse.quote(q)
        rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=ja&gl=JP&ceid=JP:ja"
        try:
            xml_txt = _http_get_text(rss_url, ttl_sec=180, force_refresh=force_refresh)
            soup = BeautifulSoup(xml_txt, "xml")
            for item in soup.find_all("item")[:12]:
                raw_title = html_lib.unescape(item.title.get_text(strip=True)) if item.title else ""
                if not raw_title or raw_title in seen_titles:
                    continue
                if not any(tok in raw_title for tok in relevant_tokens if tok):
                    continue
                seen_titles.add(raw_title)

                # "記事タイトル - メディア名" の分離
                source = ""
                title_body = raw_title
                if " - " in raw_title:
                    parts = raw_title.rsplit(" - ", 1)
                    title_body, source = parts[0].strip(), parts[1].strip()

                link = item.link.get_text(strip=True) if item.link else ""
                pub = item.pubDate.get_text(strip=True) if item.pubDate else ""
                try:
                    dt_parsed = pd.to_datetime(pub).tz_convert("Asia/Tokyo").strftime("%Y-%m-%d %H:%M")
                except Exception:
                    dt_parsed = pub[:16]

                articles.append(
                    {
                        "title": title_body,
                        "source": source,
                        "published": dt_parsed,
                        "url": link,
                    }
                )
        except Exception:
            continue

    articles.sort(key=lambda x: x["published"], reverse=True)
    articles = articles[:12]

    # 記事見出し群から馬場キーワード・クッション値等の自動タグ抽出
    joined_titles = " / ".join(a["title"] for a in articles)
    keyword_signals: List[str] = []

    m_cush = re.search(r"クッション値[^\d]{0,4}(\d{1,2}\.\d)", joined_titles)
    if m_cush:
        keyword_signals.append(f"📏 クッション値言及: {m_cush.group(1)}")
    m_moist = re.search(r"含水率[^\d]{0,4}(\d{1,2}\.\d%?)", joined_titles)
    if m_moist:
        keyword_signals.append(f"💧 含水率言及: {m_moist.group(1)}")

    kw_rules = [
        (["内荒れ", "内柵沿い", "内ラチ", "馬場ひどい", "路盤", "荒れ馬場"], "⚠️ 内ラチ沿い荒れ・馬場傷み報道あり"),
        (["外伸び", "外差し", "外枠有利"], "↗️ 外伸び・外差し傾向の報道あり"),
        (["前残り", "イン有利", "内枠有利", "開幕週", "高速馬場"], "⚡ イン・前残り・高速馬場関連の報道あり"),
        (["雨", "道悪", "重馬場", "不良", "稍重", "悪化", "回復遅め"], "🌧️ 雨天・道悪・水分残留に関する報道あり"),
    ]
    for words, label in kw_rules:
        if any(w in joined_titles for w in words):
            keyword_signals.append(label)

    return {
        "keyword_signals": keyword_signals,
        "articles": articles,
    }


def fetch_prerace_weights_and_condition_intel(
    race_id_12: str,
    race_name: str,
    horse_names: List[str],
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    レース前の第1回馬体重計測（JRA木曜発表の『調教後馬体重』）および当日の追い切り・パドック・気配報道をWebから自動収集する。
    ※ 厳格に発走前情報（調教後体重・追い切り・パドック・陣営気配）のみを抽出し、着順や払戻などの結果情報は一切参照しない。
    戻り値:
      {
        "training_weights_by_name": { "クロワデュノール": {"weight": 504, "diff_prev": 8, "raw": "504kg(+8)"}, ... },
        "condition_notes_by_name": { "クロワデュノール": {"pos": ["好調教", "気配良好"], "neg": []}, ... },
        "source_articles_count": int,
      }
    """
    from db import _clean_horse_name_for_match

    clean_rname = re.sub(r"\(.*?\)", "", str(race_name)).strip()
    clean_hnames = [(_clean_horse_name_for_match(h), h) for h in horse_names if _clean_horse_name_for_match(h)]

    training_weights: Dict[str, Dict[str, Any]] = {}
    cond_notes: Dict[str, Dict[str, List[str]]] = {
        cn: {"pos": [], "neg": []} for cn, _ in clean_hnames
    }
    corpus_texts: List[str] = []

    # 1. Google News RSS から『レース名 調教後馬体重』『レース名 追い切り OR パドック OR 気配』の見出し・要約を取得
    rss_queries = [
        f'"{clean_rname}" 調教後馬体重',
        f'"{clean_rname}" 追い切り OR パドック OR 気配 OR 状態',
    ]
    art_cnt = 0
    for rq in rss_queries:
        enc_q = urllib.parse.quote(rq)
        rss_url = f"https://news.google.com/rss/search?q={enc_q}&hl=ja&gl=JP&ceid=JP:ja"
        try:
            xml_txt = _http_get_text(rss_url, ttl_sec=300, force_refresh=force_refresh)
            soup = BeautifulSoup(xml_txt, "xml")
            for it in soup.find_all("item")[:15]:
                t_s = html_lib.unescape(it.title.get_text(" ", strip=True)) if it.title else ""
                d_s = html_lib.unescape(BeautifulSoup(it.description.get_text(" ", strip=True), "lxml").get_text(" ", strip=True)) if it.description else ""
                # 結果記事（「結果」「払戻」「1着」）はリーク防止のため除外
                if any(res_kw in t_s for res_kw in ("結果・払戻", "払戻金", "優勝は", "制覇！")):
                    continue
                combined = f"{t_s} {d_s}".strip()
                if combined:
                    corpus_texts.append(combined)
                    art_cnt += 1
        except Exception:
            continue

    # 2. Netkeiba 追い切り・直前情報ページ（公開範囲の評価・コメントテキスト）も確認
    if not _is_nar_race_id(race_id_12):
        for sub_ep in ("oikiri.html", "shutuba.html"):
            try:
                nk_txt = _http_get_text(
                    f"https://race.netkeiba.com/race/{sub_ep}?race_id={race_id_12}",
                    ttl_sec=300,
                    force_refresh=False,
                )
                nk_sp = BeautifulSoup(nk_txt, "lxml")
                corpus_texts.append(nk_sp.get_text(" ", strip=True)[:12000])
            except Exception:
                continue

    full_blob = "\n".join(corpus_texts)
    pos_keywords = [
        ("抜群", "動き抜群"),
        ("絶好", "絶好気配"),
        ("好気配", "好気配"),
        ("好調教", "好調教"),
        ("好仕上", "好仕上がり"),
        ("順調", "調整順調"),
        ("パドック推奨", "パドック推奨"),
        ("A評価", "追い切り高評価"),
        ("S評価", "追い切り最高評価"),
        ("力強", "踏み込み力強い"),
    ]
    neg_keywords = [
        ("太め", "太め残り懸念"),
        ("重め", "馬体重め指摘"),
        ("入れ込", "入れ込み注意"),
        ("発汗", "発汗目立つ"),
        ("テンション", "テンション高め"),
        ("割引", "状態面割引指摘"),
        ("不安", "仕上がり不安言及"),
        ("細め", "馬体細化懸念"),
    ]

    for cn, orig_nm in clean_hnames:
        if len(cn) < 2 or cn not in full_blob:
            continue
        # 馬名近傍から調教後馬体重 (例: "クロワデュノール 504キロ(+8)" / "クロワデュノールは502kg（前走比+6）") を抽出
        pat_tw = re.compile(
            rf"{re.escape(cn)}[^\d\n]{{0,24}}?([3-6]\d{{2}})\s*(?:kg|キロ)?\s*(?:[\(（](?:前走比)?\s*([+\-±]?\d+)\s*(?:kg|キロ)?[\)）])?"
        )
        for m_tw in pat_tw.finditer(full_blob):
            # オッズや距離(1600, 2000等)と誤認しないよう 380〜600kg の範囲に限定
            w_cand = int(m_tw.group(1))
            if 380 <= w_cand <= 600:
                ctx_around = full_blob[max(0, m_tw.start() - 35) : min(len(full_blob), m_tw.end() + 35)]
                if any(w_tok in ctx_around for w_tok in ("体重", "kg", "キロ", "調教後", "計量", "前走")):
                    d_raw = m_tw.group(2)
                    d_val = int(d_raw.replace("±", "0").replace("+", "")) if d_raw else None
                    disp_tw = f"{w_cand}kg({d_val:+d})" if d_val is not None else f"{w_cand}kg"
                    training_weights[cn] = {"weight": w_cand, "diff_prev": d_val, "raw": disp_tw}
                    break

        # 馬名周辺45文字の文脈から当日の好調・懸念シグナルを抽出
        for m_occ in re.finditer(re.escape(cn), full_blob):
            snippet = full_blob[max(0, m_occ.start() - 20) : min(len(full_blob), m_occ.end() + 55)]
            for kw_p, lbl_p in pos_keywords:
                if kw_p in snippet and lbl_p not in cond_notes[cn]["pos"]:
                    cond_notes[cn]["pos"].append(lbl_p)
            for kw_n, lbl_n in neg_keywords:
                if kw_n in snippet and lbl_n not in cond_notes[cn]["neg"]:
                    cond_notes[cn]["neg"].append(lbl_n)

    return {
        "training_weights_by_name": training_weights,
        "condition_notes_by_name": cond_notes,
        "source_articles_count": art_cnt,
    }


def evaluate_and_apply_sameday_condition(
    pure_df: pd.DataFrame,
    raw_shutsuba_df: pd.DataFrame,
    past_history_df: pd.DataFrame,
    main_meta: Dict[str, Any],
    prerace_cond_intel: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    【馬体重3層チェック（①事前第1回:調教後馬体重 ＋ ②事前第2回:当日発走前馬体重 ＋ ③過去全レース馬体重推移）】
    および【当日の馬コンディション（輸送距離・ローテ間隔・当日馬場＆天候＆先行Rバイアス適合・直前気配報道）】を統合評価し、
    1. 出馬表・詳細画面で確認できるコンディション列（condition_badge, weight_check_detail, condition_reason 等）を付与
    2. 発走前に確定している情報のみから純モデル勝率 pure_win_prob を対数オッズ空間で微調整（最大±0.16 logit、合計1.0再正規化）
    を行う。
    """
    from db import _clean_horse_name_for_match
    from scipy.special import expit, logit

    if pure_df.empty:
        return pure_df

    work = pure_df.copy()
    intel = prerace_cond_intel or {}
    tw_map: Dict[str, Dict[str, Any]] = intel.get("training_weights_by_name") or {}
    notes_map: Dict[str, Dict[str, List[str]]] = intel.get("condition_notes_by_name") or {}

    venue = str(main_meta.get("venue") or "")
    track_cond = str(main_meta.get("track_condition") or "良")
    is_heavy = track_cond in ("稍重", "重", "不良")

    east_venues = {"東京", "中山", "福島", "新潟", "大井", "川崎", "船橋", "浦和"}
    west_venues = {"京都", "阪神", "中京", "小倉", "園田", "姫路"}

    raw_by_hno: Dict[int, pd.Series] = {}
    if raw_shutsuba_df is not None and not raw_shutsuba_df.empty and "horse_no" in raw_shutsuba_df.columns:
        for _, r_sh in raw_shutsuba_df.iterrows():
            raw_by_hno[int(r_sh["horse_no"])] = r_sh

    # 過去レース馬体重履歴の集計（馬IDおよび馬名キー両対応）
    past_wt_by_hid: Dict[str, List[Tuple[str, float, float, int]]] = {}
    past_wt_by_name: Dict[str, List[Tuple[str, float, float, int]]] = {}
    if past_history_df is not None and not past_history_df.empty:
        p_sorted = past_history_df.sort_values("race_date")
        for _, pr in p_sorted.iterrows():
            hw_v = pr.get("horse_weight")
            wd_v = pr.get("weight_diff", 0.0)
            fp_v = pr.get("finish_pos", 99)
            try:
                hw_f = float(hw_v)
            except (TypeError, ValueError):
                hw_f, wd_p = _parse_horse_weight_pair(hw_v)
                if np.isnan(wd_p):
                    wd_p = 0.0
                wd_v = wd_p
            if np.isnan(hw_f) or hw_f < 350.0:
                continue
            try:
                wd_f = float(wd_v) if pd.notna(wd_v) else 0.0
            except (TypeError, ValueError):
                wd_f = 0.0
            fp_i = int(fp_v) if pd.notna(fp_v) else 99
            entry_t = (str(pr.get("race_date", ""))[:10], hw_f, wd_f, fp_i)
            hid_k = str(pr.get("horse_id", "")).strip()
            nm_k = _clean_horse_name_for_match(pr.get("horse_name", ""))
            if hid_k:
                past_wt_by_hid.setdefault(hid_k, []).append(entry_t)
            if nm_k:
                past_wt_by_name.setdefault(nm_k, []).append(entry_t)

    tw_disps: List[str] = []
    rd_disps: List[str] = []
    past_wt_disps: List[str] = []
    cond_grades: List[str] = []
    cond_badges: List[str] = []
    cond_reasons: List[str] = []
    logit_shifts = np.zeros(len(work), dtype=float)

    for row_idx, (_, hrow) in enumerate(work.iterrows()):
        hno = int(hrow["horse_no"])
        hid = str(hrow.get("horse_id", "")).strip()
        hname = str(hrow.get("horse_name", ""))
        cn = _clean_horse_name_for_match(hname)
        r_sh = raw_by_hno.get(hno)

        aff_str = str((r_sh.get("affiliation_trainer") if r_sh is not None else None) or hrow.get("trainer", ""))
        is_measured = bool(
            (r_sh.get("is_weight_measured") if r_sh is not None else None)
            if (r_sh is not None and "is_weight_measured" in r_sh)
            else main_meta.get("has_measured_weight", False)
        )

        cur_hw = float(hrow.get("horse_weight", 484.0) or 484.0)
        cur_wd = float(hrow.get("weight_diff", 0.0) or 0.0)

        # 過去馬体重リスト取得
        p_list = past_wt_by_hid.get(hid) or past_wt_by_name.get(cn) or []
        if p_list:
            all_p_wts = [x[1] for x in p_list]
            good_p_wts = [x[1] for x in p_list if x[3] <= 3]
            best_wt = float(np.mean(good_p_wts)) if good_p_wts else float(np.mean(all_p_wts))
            prev1_wt = float(p_list[-1][1])
            prev1_wd = float(p_list[-1][2])
            rec3_wts = [f"{int(round(x[1]))}" for x in p_list[-3:]]
            past_disp = f"好走ベスト{int(round(best_wt))}kg (近走:{'→'.join(rec3_wts)}kg)"
            # 当日計測済で増減が0仮置きだった場合は前走実測比で再補正
            if is_measured and cur_wd == 0.0 and abs(cur_hw - prev1_wt) >= 1.0 and r_sh is not None:
                raw_w_str = str(r_sh.get("weight_display") or r_sh.get("horse_weight") or "")
                if "(" not in raw_w_str and "（" not in raw_w_str:
                    cur_wd = cur_hw - prev1_wt
        else:
            best_wt = cur_hw
            prev1_wt = cur_hw
            prev1_wd = 0.0
            past_disp = "過去走体重記録なし（初出走/海外等）"

        # ① 第1回計測: 調教後馬体重（木曜計量）
        tw_info = tw_map.get(cn)
        if tw_info:
            tw_val = float(tw_info["weight"])
            tw_diff_p = tw_info.get("diff_prev")
            if tw_diff_p is None and p_list:
                tw_diff_p = int(round(tw_val - prev1_wt))
            tw_disp = f"{int(round(tw_val))}kg({int(tw_diff_p):+d})" if tw_diff_p is not None else f"{int(round(tw_val))}kg"
        else:
            tw_val = np.nan
            tw_disp = "未発表/対象外"

        # ② 第2回計測: 当日発走前馬体重
        if is_measured:
            rd_disp = f"{int(round(cur_hw))}kg({int(round(cur_wd)):+d})"
        else:
            rd_disp = f"未発表(前走{int(round(prev1_wt))}kg)" if p_list else "未発表"

        # --- 当日コンディション総合スコア (-0.16 〜 +0.16 logit) ＆ 根拠メモ生成 ---
        c_score = 0.0
        reasons: List[str] = []

        # 長距離輸送チェック（栗東→関東 / 美浦→関西）
        is_long_transport = bool(
            ("栗東" in aff_str and venue in east_venues)
            or ("美浦" in aff_str and venue in west_venues)
        )

        # (A) 事前2回計測（調教後→当日）および過去好走ベスト体重との照合
        if not np.isnan(tw_val) and is_measured:
            trans_delta = cur_hw - tw_val
            if trans_delta <= -14.0:
                c_score -= 0.07
                reasons.append(f"調教後{int(tw_val)}kg→当日{int(cur_hw)}kg({int(trans_delta):+d}kg)と輸送・直前減り大きめ")
            elif -10.0 <= trans_delta <= -2.0 and abs(cur_hw - best_wt) <= 6.0:
                c_score += 0.05
                reasons.append(f"調教後{int(tw_val)}kg→当日{int(cur_hw)}kgと理想的に引き締まりベスト体重圏内")
            elif trans_delta >= 4.0 and (cur_hw - best_wt) >= 10.0:
                c_score -= 0.05
                reasons.append(f"調教後からも減らず好走ベスト比+{int(round(cur_hw - best_wt))}kgで太め残り注意")
        elif not np.isnan(tw_val) and not is_measured:
            # 当日体重発表前は調教後体重＋輸送想定から事前診断
            est_raceday_wt = tw_val - (6.0 if is_long_transport else 2.0)
            if abs(est_raceday_wt - best_wt) <= 5.0:
                c_score += 0.03
                reasons.append(f"調教後{tw_disp}（輸送後想定{int(round(est_raceday_wt))}kgで好走ベスト{int(round(best_wt))}kg圏内）")
            elif (est_raceday_wt - best_wt) >= 12.0:
                c_score -= 0.04
                reasons.append(f"調教後{tw_disp}と余裕残し（当日馬体重の絞り具合に注目）")

        if is_measured and p_list:
            diff_best = cur_hw - best_wt
            if abs(diff_best) <= 4.0 and abs(cur_wd) <= 6.0:
                c_score += 0.04
                reasons.append(f"好走ベスト体重({int(round(best_wt))}kg)とほぼ一致し馬体充実")
            elif cur_wd <= -10.0 and is_long_transport:
                c_score -= 0.07
                reasons.append(f"長距離輸送で前走比{int(round(cur_wd)):+d}kgの大幅馬体減")
            elif cur_wd <= -12.0:
                c_score -= 0.05
                reasons.append(f"前走比{int(round(cur_wd)):+d}kgの大幅減で細化注意")
            elif float(hrow.get("is_layoff_over_90d", 0.0)) > 0.5 and cur_wd >= 12.0 and diff_best >= 10.0:
                c_score -= 0.06
                reasons.append(f"休養明け前走比+{int(round(cur_wd))}kg（ベスト比+{int(round(diff_best))}kg）で太め残り懸念")
            elif prev1_wd <= -6.0 and 2.0 <= cur_wd <= 10.0:
                c_score += 0.04
                reasons.append(f"前走({int(round(prev1_wd)):+d}kg)の馬体減から+{int(round(cur_wd))}kg回復")

        # (B) ローテーション（叩き2〜3戦目の良化 vs 長期休養明け）
        days_prev = float(hrow.get("days_since_prev_race", 45.0) or 45.0)
        if 18.0 <= days_prev <= 49.0 and float(hrow.get("career_runs", 0.0)) >= 2:
            c_score += 0.025
            reasons.append(f"中{max(1, int(round(days_prev / 7.0)) - 1)}週の好ローテで状態安定")
        elif days_prev >= 120.0 and not reasons:
            c_score -= 0.02
            reasons.append(f"約{int(round(days_prev / 30.0))}ヶ月ぶり休養明け初戦")

        # (C) 当日の馬場状態・先行Rトラックバイアスとの適合度
        tb_fit = float(hrow.get("tb_bracket_fit", 0.0) or 0.0) + float(hrow.get("tb_style_fit", 0.0) or 0.0)
        if int(hrow.get("tb_sample_races", 0) or 0) >= 2:
            if tb_fit >= 0.045:
                c_score += 0.04
                reasons.append("本日の先行R馬場バイアス（枠・脚質）に好適合")
            elif tb_fit <= -0.045:
                c_score -= 0.035
                reasons.append("本日の先行R馬場バイアス（枠・脚質）が逆風")

        if is_heavy:
            hv_rate = float(hrow.get("heavy_track_top3_rate", 0.20) or 0.20)
            if hv_rate >= 0.36 and cur_hw >= 486.0:
                c_score += 0.04
                reasons.append(f"当日{track_cond}馬場×大型パワー馬・道悪巧者でプラス")
            elif hv_rate <= 0.13 and float(hrow.get("heavy_track_runs", 0.0) or 0.0) >= 2:
                c_score -= 0.035
                reasons.append(f"当日{track_cond}馬場に対する道悪実績に課題")

        # (D) 当日追い切り・パドック・気配報道シグナル
        h_notes = notes_map.get(cn) or {"pos": [], "neg": []}
        if h_notes["pos"]:
            c_score += min(0.05, 0.025 * len(h_notes["pos"]))
            reasons.append("直前情報: " + "・".join(h_notes["pos"][:2]))
        if h_notes["neg"]:
            c_score -= min(0.06, 0.03 * len(h_notes["neg"]))
            reasons.append("直前注意: " + "・".join(h_notes["neg"][:2]))

        c_score = float(np.clip(c_score, -0.16, 0.16))
        logit_shifts[row_idx] = c_score

        if c_score >= 0.065:
            c_grade = "S"
            c_badge = "🟢 S (絶好調)"
        elif c_score >= 0.020:
            c_grade = "A"
            c_badge = "🟢 A (好調・順調)"
        elif c_score <= -0.045:
            c_grade = "C"
            c_badge = "🟠 C (馬体・当日割引)"
        else:
            c_grade = "B"
            c_badge = "⚪ B (標準・平行線)"

        if not reasons:
            reasons.append("大きな割引材料なく標準的な出走態勢")

        tw_disps.append(tw_disp)
        rd_disps.append(rd_disp)
        past_wt_disps.append(past_disp)
        cond_grades.append(c_grade)
        cond_badges.append(c_badge)
        cond_reasons.append(" ／ ".join(reasons))

    # 純モデル勝率・3着内率へ発走前コンディション対数オッズ微調整を反映（レース内合計=1.0厳密維持）
    p_orig = np.clip(work["pure_win_prob"].astype(float).to_numpy(), 1e-5, 1.0 - 1e-5)
    adj_raw = expit(logit(p_orig) + logit_shifts)
    adj_win = adj_raw / max(float(np.sum(adj_raw)), 1e-9)
    work["pure_win_prob"] = adj_win

    if "pure_top3_prob" in work.columns:
        p3_orig = np.clip(work["pure_top3_prob"].astype(float).to_numpy(), 1e-4, 1.0 - 1e-4)
        adj3_raw = expit(logit(p3_orig) + 0.75 * logit_shifts)
        t3_target_sum = float(np.sum(p3_orig))
        if np.sum(adj3_raw) > 0:
            adj3 = np.clip(adj3_raw * (t3_target_sum / float(np.sum(adj3_raw))), adj_win, 0.96)
            work["pure_top3_prob"] = adj3

    work["training_weight_disp"] = tw_disps
    work["raceday_weight_disp"] = rd_disps
    work["past_weight_profile_disp"] = past_wt_disps
    work["condition_grade"] = cond_grades
    work["condition_badge"] = cond_badges
    work["condition_reason"] = cond_reasons
    work["condition_logit_shift"] = np.round(logit_shifts, 4)
    return work


def detect_sameday_track_anomalies(
    day_race_cards: List[Dict[str, Any]],
    main_surface: str = "芝",
) -> Dict[str, Any]:
    """
    当日の1R〜12Rのうち確定済みレースの予測vs実結果・枠順・通過順・走破時計を時系列解析し、
    「馬場にあれ？という異変がないか」を自動検知する。
    """
    finished_cards = [c for c in day_race_cards if c.get("is_finished") and not c.get("is_obstacle")]
    same_surf_cards = [c for c in finished_cards if c.get("surface") == main_surface]

    alerts: List[str] = []
    timeline_rows: List[Dict[str, Any]] = []

    for c in finished_cards:
        timeline_rows.append(
            {
                "race_no": c["race_no"],
                "race_label": f"{c['race_no']}R({c['surface'][0]}{c['distance']})",
                "surface": c["surface"],
                "track_condition": c["track_condition"],
                "weather": c.get("weather", "-"),
                "winner_bracket": c.get("win_bracket", 4),
                "winner_c4_ratio": c.get("win_c4_ratio", 0.5),
                "inner_top3_cnt": c.get("inner_top3_cnt", 1),
                "outer_top3_cnt": c.get("outer_top3_cnt", 1),
                "front_top3_cnt": c.get("front_top3_cnt", 1),
                "closer_top3_cnt": c.get("closer_top3_cnt", 1),
                "time_diff_per_km": c.get("time_diff_per_km", 0.0),
                "winner_pred_rank": c.get("winner_pred_rank", 1),
                "winner_pop": c.get("win_pop", 1),
            }
        )

    if not same_surf_cards:
        return {
            "alerts": [f"⏳ 本日の{main_surface}コース確定レースはまだありません（発走・確定次第リアルタイム検知します）。"],
            "has_anomaly": False,
            "timeline_df": pd.DataFrame(timeline_rows),
        }

    # 1. 馬場状態の変化検知 (例: 重 -> 稍重, 良 -> 重)
    conds = [c["track_condition"] for c in same_surf_cards]
    if len(set(conds)) >= 2:
        alerts.append(
            f"🔄 【馬場状態変化】本日の{main_surface}コースは『{conds[0]} → {conds[-1]}』へ途中で馬場状態が変化しています！"
        )

    # 2. 内外枠の極端な偏り検知
    tot_in = sum(c.get("inner_top3_cnt", 0) for c in same_surf_cards)
    tot_out = sum(c.get("outer_top3_cnt", 0) for c in same_surf_cards)
    tot_slots = max(tot_in + tot_out, 1)
    in_share = tot_in / tot_slots
    out_share = tot_out / tot_slots

    if len(same_surf_cards) >= 2 and out_share >= 0.67:
        alerts.append(
            f"🚨 【馬場異変：外枠・外伸び顕著】{main_surface}{len(same_surf_cards)}Rで3着内の {out_share*100:.0f}% ({tot_out}/{tot_slots}頭) が外枠(5〜8枠)！内ラチ沿いの傷み・外差し有利に警戒。"
        )
    elif len(same_surf_cards) >= 2 and in_share >= 0.67:
        alerts.append(
            f"🚨 【馬場異変：イン枠圧倒的有利】{main_surface}{len(same_surf_cards)}Rで3着内の {in_share*100:.0f}% ({tot_in}/{tot_slots}頭) が内枠(1〜4枠)！外を回す馬のロス大。"
        )

    # 3. 脚質（前残り vs 差し決着）の偏り検知
    tot_fr = sum(c.get("front_top3_cnt", 0) for c in same_surf_cards)
    tot_cl = sum(c.get("closer_top3_cnt", 0) for c in same_surf_cards)
    tot_st = max(tot_fr + tot_cl, 1)
    fr_share = tot_fr / tot_st
    cl_share = tot_cl / tot_st

    if len(same_surf_cards) >= 2 and fr_share >= 0.68:
        alerts.append(
            f"⚡ 【展開異変：前残り警報】{main_surface}で4角先行勢が3着内の {fr_share*100:.0f}% を独占中！後方待機馬の届かずリスク大。"
        )
    elif len(same_surf_cards) >= 2 and cl_share >= 0.65:
        alerts.append(
            f"⚡ 【展開異変：差し・追込台頭】{main_surface}で先行勢が苦戦し差し・追込が3着内の {cl_share*100:.0f}% を占有中！タフ馬場・差し決着に注意。"
        )

    # 4. 走破時計（高速馬場 vs タフ馬場 ＆ 午前→午後シフト）検知
    td_list = [c.get("time_diff_per_km", 0.0) for c in same_surf_cards if c.get("time_diff_per_km") is not None]
    if td_list:
        mean_td = float(np.mean(td_list))
        if mean_td >= 0.45:
            alerts.append(
                f"⏱️ 【時計異変：タフ・消耗馬場】{main_surface}の平均時計が基準より +{mean_td:.2f}秒/km 掛かっています。パワー・道悪適性血統が浮上。"
            )
        elif mean_td <= -0.45:
            alerts.append(
                f"⏱️ 【時計異変：超高速馬場】{main_surface}の平均時計が基準より {mean_td:.2f}秒/km 速い高速決着！持ち時計・スピード優先。"
            )

        if len(td_list) >= 4:
            early_td = float(np.mean(td_list[: len(td_list) // 2]))
            late_td = float(np.mean(td_list[len(td_list) // 2 :]))
            if late_td - early_td >= 0.40:
                alerts.append(
                    f"📉 【馬場悪化トレンド】前半レース({early_td:+.2f}秒/km)から後半レース({late_td:+.2f}秒/km)にかけて時計が急に掛かり始めています！"
                )

    # 5. AI予測1位馬の連続凡走・波乱傾向チェック
    upset_cnt = sum(1 for c in same_surf_cards if c.get("winner_pred_rank", 1) >= 5 or c.get("win_pop", 1) >= 6)
    if len(same_surf_cards) >= 3 and upset_cnt / len(same_surf_cards) >= 0.55:
        alerts.append(
            f"🌪️ 【波乱傾向アラート】本日の{main_surface}コースは {len(same_surf_cards)}R中 {upset_cnt}R で中穴〜大穴が勝利中。能力上位人気馬の過信禁物・高EV穴馬狙い好機！"
        )

    has_anom = len(alerts) > 0
    if not alerts:
        alerts.append(
            f"✅ 本日の{main_surface}コース（確定{len(same_surf_cards)}R）は大きな内外・脚質の極端な偏りはなく、実力通りフラットに近い馬場状態です。"
        )

    return {
        "alerts": alerts,
        "has_anomaly": has_anom,
        "timeline_df": pd.DataFrame(timeline_rows),
    }


def fetch_complete_prediction_dataset(
    race_id: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    force_refresh: bool = False,
    known_horse_ids: Optional[set[str]] = None,
    known_past_race_ids: Optional[set[str]] = None,
    known_jockey_names: Optional[set[str]] = None,
    existing_past_history_df: Optional[pd.DataFrame] = None,
    skip_sameday_prec: bool = False,
) -> Dict[str, Any]:
    """単一重賞レースの予測用フルデータセットを取得する（蓄積済みの過去走・騎手データは自動で再取得スキップ可能）。"""
    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(p, msg)

    id10, id12 = _to_id10_and_id12(race_id)
    is_nar = _is_nar_race_id(id12)
    _report(0.10, "出馬表・特別登録馬・血統・最新オッズを取得しています...")
    shutsuba_raw_df, meta = fetch_target_shutsuba(id12, force_refresh=force_refresh)

    target_date = str(meta["race_date"])
    target_year = int(target_date[:4])
    sire_lookup = dict(zip(shutsuba_raw_df["horse_id"].astype(str), shutsuba_raw_df["sire"].astype(str)))

    known_h_set = known_horse_ids or set()
    known_r_set = known_past_race_ids or set()
    known_j_set = known_jockey_names or set()

    horses_to_fetch = [
        hrow for _, hrow in shutsuba_raw_df.iterrows() if str(hrow["horse_id"]) not in known_h_set
    ]
    career_rows: List[Dict[str, Any]] = []
    recent_full_race_ids: set[str] = set()
    career_fn = _fetch_netkeiba_db_horse_career if is_nar else _fetch_single_horse_career

    if horses_to_fetch:
        _report(0.35, f"未蓄積 {len(horses_to_fetch)}/{len(shutsuba_raw_df)} 頭の過去キャリア戦績を並列取得しています...")
        with ThreadPoolExecutor(max_workers=6) as ex:
            fut_map = {}
            for hrow in horses_to_fetch:
                hid = str(hrow["horse_id"])
                byear = target_year - int(hrow["age"])
                fut = ex.submit(
                    career_fn,
                    hid,
                    str(hrow["horse_name"]),
                    str(hrow["sex"]),
                    byear,
                    str(hrow["sire"]),
                    str(hrow["trainer"]),
                    target_date,
                )
                fut_map[fut] = hid

            for fut in as_completed(fut_map):
                try:
                    recs, rec_rids = fut.result()
                    career_rows.extend(recs)
                    for r_code in rec_rids[:2]:
                        recent_full_race_ids.add(r_code)
                except Exception:
                    continue
    else:
        _report(0.45, "出走馬の過去キャリア戦績はすべて蓄積DBから再利用します...")

    full_past_frames: List[pd.DataFrame] = []
    capped_rids = [
        r_c for r_c in sorted(recent_full_race_ids, reverse=True)[:16] if str(r_c) not in known_r_set
    ]
    if capped_rids:
        _report(0.58, f"未蓄積の直近主要 {len(capped_rids)} レースのフル成績・馬場状態を補完取得しています...")
        with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as ex:
            futs = [ex.submit(fetch_full_race_result_by_id, r_c, sire_lookup, False) for r_c in capped_rids]
            for f in as_completed(futs):
                try:
                    rdf, rinfo = f.result()
                    if not rdf.empty and str(rinfo["meta"]["race_date"]) < target_date:
                        full_past_frames.append(rdf)
                except Exception:
                    continue

    # 出走全騎手の過去騎乗履歴・主な勝鞍を並列取得（DB蓄積済み騎手はスキップ）
    jockey_recent_rows: List[Dict[str, Any]] = []
    jockey_major_wins_by_name: Dict[str, List[Dict[str, Any]]] = {}
    jockey_recent_rides_by_name: Dict[str, List[Dict[str, Any]]] = {}
    unique_jockeys: List[Tuple[str, str]] = []
    seen_jids: set[str] = set()
    if "jockey_id" in shutsuba_raw_df.columns:
        for _, jrow in shutsuba_raw_df.iterrows():
            jid_v = str(jrow.get("jockey_id", "")).strip()
            jnm_v = str(jrow.get("jockey", "")).strip()
            if jid_v and jnm_v and "未定" not in jnm_v and jid_v not in seen_jids:
                seen_jids.add(jid_v)
                if jnm_v not in known_j_set or len(jnm_v) <= 3:
                    unique_jockeys.append((jid_v, jnm_v))

    if unique_jockeys:
        _report(0.74, f"未蓄積 {len(unique_jockeys)} 騎手の過去レース・勝ち馬タイプ履歴を並列取得しています...")
        canonical_by_jid: Dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as ex:
            j_futs = {
                ex.submit(_fetch_single_jockey_past_rides, jid_v, jnm_v, target_date): (jid_v, jnm_v)
                for jid_v, jnm_v in unique_jockeys
            }
            for jf in as_completed(j_futs):
                jid_v, orig_jnm = j_futs[jf]
                try:
                    canon_jnm, j_rec_list, j_maj_list = jf.result()
                    # 地方出馬表などの3文字略称（例: 坂井瑠→坂井瑠星、和田譲→和田譲治）をフルネームへ統一して過去走DBと完全一致させる
                    if canon_jnm and (len(orig_jnm) <= 3 and canon_jnm.startswith(orig_jnm)):
                        effective_jnm = canon_jnm
                        canonical_by_jid[jid_v] = canon_jnm
                    else:
                        effective_jnm = orig_jnm
                        for r_item in j_rec_list:
                            r_item["jockey"] = effective_jnm
                        for r_item in j_maj_list:
                            r_item["jockey"] = effective_jnm
                    jockey_recent_rows.extend(j_rec_list)
                    jockey_recent_rides_by_name[effective_jnm] = j_rec_list
                    jockey_major_wins_by_name[effective_jnm] = j_maj_list
                except Exception:
                    continue

        if canonical_by_jid and "jockey_id" in shutsuba_raw_df.columns:
            shutsuba_raw_df["jockey"] = [
                canonical_by_jid.get(str(jid_s).strip(), str(jnm_s))
                for jid_s, jnm_s in zip(shutsuba_raw_df["jockey_id"], shutsuba_raw_df["jockey"])
            ]

    hist_parts: List[pd.DataFrame] = []
    if jockey_recent_rows:
        hist_parts.append(pd.DataFrame(jockey_recent_rows))
    if career_rows:
        hist_parts.append(pd.DataFrame(career_rows))
    if full_past_frames:
        full_concat = pd.concat(full_past_frames, ignore_index=True)
        full_concat["sire"] = full_concat["horse_id"].map(sire_lookup).fillna(full_concat["sire"])
        hist_parts.append(full_concat)

    if hist_parts:
        past_history_raw_df = pd.concat(hist_parts, ignore_index=True)
        # 同一馬・同一日の重複レコードは血統・調教師情報が揃う後半（競走馬キャリア／フル結果）を優先
        if "horse_id" in past_history_raw_df.columns and "race_date" in past_history_raw_df.columns:
            past_history_raw_df = past_history_raw_df.drop_duplicates(
                subset=["race_date", "horse_id"], keep="last"
            ).reset_index(drop=True)
    else:
        past_history_raw_df = pd.DataFrame()

    # 当日馬体重が未発表の場合、各馬自身の直近走馬体重（新規取得＋蓄積DB）で仮置きし、表示には「未発表(前走XXXkg)」を明示
    if not meta.get("has_measured_weight", False):
        wt_ref_frames: List[pd.DataFrame] = []
        if existing_past_history_df is not None and not existing_past_history_df.empty:
            sub_exist = existing_past_history_df[
                existing_past_history_df["horse_id"].astype(str).isin(shutsuba_raw_df["horse_id"].astype(str))
                & (pd.to_datetime(existing_past_history_df["race_date"]).dt.strftime("%Y-%m-%d") < target_date)
            ][["race_date", "horse_id", "horse_weight"]].copy()
            if not sub_exist.empty:
                wt_ref_frames.append(sub_exist)
        if not past_history_raw_df.empty and {"race_date", "horse_id", "horse_weight"}.issubset(past_history_raw_df.columns):
            wt_ref_frames.append(past_history_raw_df[["race_date", "horse_id", "horse_weight"]].copy())

        if wt_ref_frames:
            wt_ref_df = pd.concat(wt_ref_frames, ignore_index=True)
            wt_ref_df["race_date_s"] = pd.to_datetime(wt_ref_df["race_date"]).dt.strftime("%Y-%m-%d")
            latest_wt_num_map: Dict[str, str] = {}
            for _, pr in wt_ref_df.sort_values("race_date_s").iterrows():
                m_w = re.search(r"(\d{3})", str(pr.get("horse_weight", "")))
                if m_w:
                    latest_wt_num_map[str(pr["horse_id"])] = m_w.group(1)
            if latest_wt_num_map:
                new_hw: List[str] = []
                new_wdisp: List[str] = []
                for _, sr in shutsuba_raw_df.iterrows():
                    hid_s = str(sr["horse_id"])
                    if bool(sr.get("is_weight_measured", False)):
                        new_hw.append(str(sr["horse_weight"]))
                        new_wdisp.append(str(sr.get("weight_display", sr["horse_weight"])))
                    elif hid_s in latest_wt_num_map:
                        pw = latest_wt_num_map[hid_s]
                        new_hw.append(f"{pw}(0)")
                        new_wdisp.append(f"未発表 (前走{pw}kg)")
                    else:
                        new_hw.append(str(sr["horse_weight"]))
                        new_wdisp.append(str(sr.get("weight_display", "未発表")))
                shutsuba_raw_df["horse_weight"] = new_hw
                shutsuba_raw_df["weight_display"] = new_wdisp

    if is_nar or skip_sameday_prec:
        sameday_prec_raw_df = pd.DataFrame()
    else:
        _report(0.88, "同日・同競馬場の先行レース結果（トラックバイアス用）を確認しています...")
        sameday_prec_raw_df = fetch_sameday_preceding_races(
            kaisai_id_8=id10[:8],
            target_race_no=int(meta["race_no"]),
            sire_lookup=sire_lookup,
            force_refresh=force_refresh,
        )

    _report(1.0, "Webデータ自動収集完了！")
    return {
        "meta": meta,
        "shutsuba_raw_df": shutsuba_raw_df,
        "past_history_raw_df": past_history_raw_df,
        "sameday_prec_raw_df": sameday_prec_raw_df,
        "jockey_major_wins_by_name": jockey_major_wins_by_name,
        "jockey_recent_rides_by_name": jockey_recent_rides_by_name,
        "reused_horses_count": len(shutsuba_raw_df) - len(horses_to_fetch),
    }


def sync_full_gameday_pipeline(
    main_race_id: str,
    db: Any,
    mdl: Any,
    pure_weight: float = 0.45,
    odds_mode: str = "integrated",
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
    allowed_ticket_types: Optional[List[str]] = None,
    force_refresh: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    race_meta_hint: Optional[Dict[str, Any]] = None,
    existing_snapshot: Optional[Dict[str, Any]] = None,
    bet_conditions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    【ワンクリック最新同期オーケストレーター（差分補完対応）】
    1. メイン重賞と同日・同競馬場の1R〜12Rについて、DB蓄積済みの過去走・騎手履歴・確定済先行Rを再利用しつつ不足分・最新情報のみを高速取得
    2. 1R〜12Rすべてを時系列順に予測し、確定済レースは実結果と照合して馬場状態・馬場異変（「あれ？」）を検知
    3. ネットから会場馬場情報・クッション値・レース最新ニュースを自動収集
    4. メイン重賞の予測＆推奨買い目を保存し、既に結果が確定していれば自動で払戻精算・外れ要因分析・学習DB登録まで完了！
    ※ まだ特別登録すら解禁されていない先のレースの場合はエラーにせず、未解禁項目と解禁予定日・おすすめ再予測時間を構造化返却する。
    """
    from model import analyze_race_prediction_errors

    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(p, msg)

    main_id10, main_id12 = _to_id10_and_id12(main_race_id)
    is_nar = _is_nar_race_id(main_id12)
    if is_nar:
        main_id12 = _resolve_nar_race_id(
            main_id12,
            race_name_hint=str((race_meta_hint or {}).get("race_name", "")),
            force_refresh=force_refresh,
        )
        main_id10 = main_id12[2:]
    kaisai_8 = main_id10[:8]
    main_rno = int(main_id12[-2:])

    if existing_snapshot is None:
        existing_snapshot = db.get_race_shutsuba_snapshot(main_id12)
    is_incremental = existing_snapshot is not None and not existing_snapshot["shutsuba_raw_df"].empty

    pre_db_history = db.load_all_results()
    pre_jockey_wins = db.get_jockey_major_wins_map()

    known_past_race_ids: set[str] = set()
    known_horse_ids: set[str] = set()
    known_jockey_names: set[str] = set()
    if not pre_db_history.empty:
        fin_sub = pre_db_history[pre_db_history["finish_pos"].notna()]
        if not fin_sub.empty:
            r_cnts = fin_sub.groupby("race_id")["horse_no"].count()
            for rk_v, cnt_v in r_cnts.items():
                if int(cnt_v) >= 5:
                    rk_s = str(rk_v)
                    known_past_race_ids.add(rk_s)
                    if len(rk_s) == 10 and rk_s.isdigit():
                        known_past_race_ids.add("20" + rk_s)
                    elif len(rk_s) == 12 and rk_s.startswith("20"):
                        known_past_race_ids.add(rk_s[2:])

            if is_incremental and "horse_id" in existing_snapshot["shutsuba_raw_df"].columns:
                prev_hids = set(existing_snapshot["shutsuba_raw_df"]["horse_id"].astype(str))
                db_hids = set(fin_sub["horse_id"].astype(str))
                known_horse_ids = prev_hids & db_hids

            j_cnts = fin_sub.groupby("jockey")["horse_no"].count()
            for jn_k, j_c in j_cnts.items():
                if int(j_c) >= 3 and str(jn_k) in pre_jockey_wins:
                    known_jockey_names.add(str(jn_k))

    # 1. メインレースの詳細データセット取得（蓄積済み過去走・騎手は自動再利用、未解禁なら案内レスポンス返却）
    _report(
        0.12,
        "最新オッズ・馬体重・馬場状態を確認し差分データを補完中..."
        if is_incremental
        else "出馬表・最新オッズ・未蓄積の出走馬過去走を取得中...",
    )
    try:
        main_pkg = fetch_complete_prediction_dataset(
            main_id12,
            force_refresh=force_refresh,
            known_horse_ids=known_horse_ids,
            known_past_race_ids=known_past_race_ids,
            known_jockey_names=known_jockey_names,
            existing_past_history_df=pre_db_history,
            skip_sameday_prec=True,
        )
    except RaceNotYetPublishedError as unpub_err:
        hint = race_meta_hint or {}
        fallback_meta = {
            "race_id": main_id12,
            "race_date": hint.get("race_date") or unpub_err.meta.get("race_date") or date.today().strftime("%Y-%m-%d"),
            "post_time": unpub_err.meta.get("post_time") or ("15:40" if hint.get("grade") == "G1" else "15:35"),
            "venue": hint.get("venue") or unpub_err.meta.get("venue") or CODE_TO_VENUE.get(main_id10[2:4], "中山"),
            "race_no": int(hint.get("race_no") or main_rno),
            "race_name": hint.get("race_name") or unpub_err.meta.get("race_name") or f"指定レース({main_id12})",
            "grade": hint.get("grade") or unpub_err.meta.get("grade") or "G1",
            "surface": hint.get("surface") or unpub_err.meta.get("surface") or "芝",
            "distance": int(hint.get("distance") or unpub_err.meta.get("distance") or 2000),
            "track_condition": "未発表",
            "is_entries_published": False,
            "is_pre_draw": True,
            "has_measured_weight": False,
            "unconfirmed_jockey_count": 1,
            "unconfirmed_impost_count": 1,
            "is_official_jra_odds": False,
            "odds_source": "未発売",
        }
        rel_sched = compute_data_release_and_repredict_schedule(
            main_meta=fallback_meta, day_race_cards=None, is_race_finished=False
        )
        web_intel = fetch_web_track_and_race_intel(
            venue=str(fallback_meta["venue"]),
            race_name=str(fallback_meta["race_name"]),
            force_refresh=force_refresh,
        )
        _report(1.0, "未解禁レースの解禁スケジュールを確認しました")
        return {
            "synced_at": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
            "data_origin": "unreleased_schedule",
            "sync_mode": "unreleased",
            "sync_status_summary": "⏳ 特別登録・出馬表が未解禁のため解禁スケジュールを表示しています",
            "is_unreleased_entry": True,
            "main_meta": fallback_meta,
            "main_bundle": None,
            "day_race_cards": [],
            "anomaly_report": {
                "alerts": ["⏳ 開催前（特別登録未解禁）のため、出走予定馬の公開後に予測を開始できます。"],
                "has_anomaly": False,
                "timeline_df": pd.DataFrame(),
            },
            "web_intel": web_intel,
            "release_schedule": rel_sched,
            "auto_review_result": None,
            "horse_jockey_profiles": None,
        }

    main_meta = main_pkg["meta"]
    target_date = str(main_meta["race_date"])
    venue = str(main_meta["venue"])
    main_surface = str(main_meta["surface"])

    # 2. 当日同会場の 1R〜12R 一覧を確認し、DB未収録分のみを差分取得
    _report(0.35, f"{venue}競馬場 当日レース状況を確認し不足分・最新結果を取得中...")
    day_rnos: List[int] = [main_rno]
    finished_rnos: set[int] = set()
    if is_nar:
        ymd8 = main_id12[:4] + main_id12[6:10]
        nar_day_list = _fetch_nar_day_racelist(ymd8, force_refresh=force_refresh)
        same_venue_list = [x for x in nar_day_list if x["race_id_12"][:10] == main_id12[:10]]
        if same_venue_list:
            day_rnos = sorted({int(x["race_no"]) for x in same_venue_list} | {main_rno})
            finished_rnos = {int(x["race_no"]) for x in same_venue_list if x["is_finished"]}
    else:
        try:
            list_html = _http_get_text(
                f"https://sports.yahoo.co.jp/keiba/race/list/{kaisai_8}",
                ttl_sec=60,
                force_refresh=force_refresh,
            )
            lsoup = BeautifulSoup(list_html, "lxml")
            discovered_rnos: List[int] = []
            for tr in lsoup.select("table tr"):
                t_row = tr.get_text(" ", strip=True)
                for a in tr.find_all("a", href=True):
                    m_r = re.search(r"/keiba/race/(?:index|result|denma)/(\d{10})", a["href"])
                    if m_r and m_r.group(1).startswith(kaisai_8):
                        rn = int(m_r.group(1)[-2:])
                        if rn not in discovered_rnos:
                            discovered_rnos.append(rn)
                        if "1着" in t_row and tr.select_one("a[href*='/directory/horse/']"):
                            finished_rnos.add(rn)
            if discovered_rnos:
                day_rnos = sorted(discovered_rnos)
        except Exception:
            pass

    def _make_day_rid12(rn_val: int) -> str:
        return f"{main_id12[:10]}{rn_val:02d}" if is_nar else f"20{kaisai_8}{rn_val:02d}"

    undercard_shutsuba: Dict[int, Tuple[pd.DataFrame, Dict[str, Any]]] = {
        main_rno: (main_pkg["shutsuba_raw_df"], main_meta)
    }
    undercard_results: Dict[int, Tuple[pd.DataFrame, Dict[str, Any]]] = {}
    past5_records: List[Dict[str, Any]] = []

    # すでにDBに確定結果が蓄積済みの当日他レースはDBから即座に復元し、再スクレイピングを回避
    reused_sameday_rnos: set[int] = set()
    if not pre_db_history.empty:
        for rn in day_rnos:
            if rn == main_rno:
                continue
            rid12_rn = _make_day_rid12(rn)
            rid10_rn = rid12_rn[2:] if rid12_rn.startswith("20") else rid12_rn
            sub_db = pre_db_history[
                pre_db_history["race_id"].astype(str).isin([rid12_rn, rid10_rn])
                & pre_db_history["finish_pos"].notna()
            ].copy()
            if len(sub_db) >= 5:
                sub_db["race_id"] = rid12_rn
                r0_u = sub_db.iloc[0]
                u_meta = {
                    "race_id": rid12_rn,
                    "race_date": str(r0_u["race_date"])[:10],
                    "post_time": str(r0_u.get("post_time") or ""),
                    "venue": str(r0_u["venue"]),
                    "race_no": int(rn),
                    "race_name": str(r0_u["race_name"]),
                    "grade": str(r0_u["grade"]),
                    "surface": str(r0_u["surface"]),
                    "distance": int(r0_u["distance"]),
                    "track_condition": str(r0_u["track_condition"] or "良"),
                    "weather": "-",
                    "is_obstacle": str(r0_u["surface"]) == "障害",
                }
                f_ord = dict(zip(sub_db["horse_no"].astype(int), sub_db["finish_pos"].astype(int)))
                undercard_shutsuba[rn] = (sub_db.copy(), u_meta)
                undercard_results[rn] = (
                    sub_db.copy(),
                    {"meta": u_meta, "finish_order_map": f_ord, "payouts_per_100": {}},
                )
                reused_sameday_rnos.add(rn)

    other_rnos_to_fetch = [rn for rn in day_rnos if rn != main_rno and rn not in reused_sameday_rnos]
    res_rnos_to_fetch = [
        rn for rn in day_rnos if (rn in finished_rnos or rn == main_rno) and rn not in reused_sameday_rnos
    ]

    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_sh = {
            ex.submit(fetch_target_shutsuba, _make_day_rid12(rn), force_refresh): rn
            for rn in other_rnos_to_fetch
        }
        # 初回同期時のみ他レースの5走馬柱を取得（差分更新時は既にDB蓄積済みのためスキップして高速化）
        fut_p5 = (
            {}
            if is_incremental
            else {
                ex.submit(fetch_past5_from_shutuba_past_page, _make_day_rid12(rn), target_date): rn
                for rn in other_rnos_to_fetch
            }
        )
        fut_res = {
            ex.submit(fetch_full_race_result_by_id, _make_day_rid12(rn), None, force_refresh): rn
            for rn in res_rnos_to_fetch
        }

        for f, rn in fut_sh.items():
            try:
                undercard_shutsuba[rn] = f.result()
            except Exception:
                continue
        for f in fut_p5:
            try:
                past5_records.extend(f.result())
            except Exception:
                continue
        for f, rn in fut_res.items():
            try:
                rdf, rinfo = f.result()
                if not rdf.empty and len(rinfo.get("finish_order_map", {})) >= 3:
                    undercard_results[rn] = (rdf, rinfo)
            except Exception:
                continue

    # 3. 過去履歴データをDuckDBへ登録して推論ベースを構築
    _report(0.62, "過去履歴・当日確定結果をDBに同期し、1R〜12Rの全レース時系列予測を実行中...")
    hist_frames_to_save: List[pd.DataFrame] = []
    if not main_pkg["past_history_raw_df"].empty:
        hist_frames_to_save.append(
            db.normalize_dataframe(main_pkg["past_history_raw_df"], require_finish_pos=True)
        )
    if past5_records:
        hist_frames_to_save.append(
            db.normalize_dataframe(pd.DataFrame(past5_records), require_finish_pos=True)
        )
    for rn, (rdf, rinfo) in undercard_results.items():
        if not rinfo["meta"].get("is_obstacle", False):
            hist_frames_to_save.append(db.normalize_dataframe(rdf, require_finish_pos=True))

    if hist_frames_to_save:
        merged_to_save = pd.concat(hist_frames_to_save, ignore_index=True)
        db.upsert_race_results(merged_to_save)

    full_db_history = db.load_all_results()

    # 当日の確定フラットレース群（各レース r の推論時には race_no < r のみ自動でフィルタされる）
    sameday_finished_frames = [
        db.normalize_dataframe(rdf, require_finish_pos=True)
        for rn, (rdf, rinfo) in sorted(undercard_results.items())
        if not rinfo["meta"].get("is_obstacle", False)
    ]
    all_sameday_finished_df = (
        pd.concat(sameday_finished_frames, ignore_index=True)
        if sameday_finished_frames
        else pd.DataFrame()
    )

    # 4. 1R〜12R を1回のベクトル化特徴量バッチで超高速一括予測＆確定結果と照合
    from ev_optimizer import build_ev_and_portfolio
    from features import build_features, extract_track_bias_summary

    past_only_history = full_db_history[
        pd.to_datetime(full_db_history["race_date"]).dt.strftime("%Y-%m-%d") < target_date
    ].copy()

    # 当日確定レースはトラックバイアス集計専用コピーとして渡す（同一馬の同日自己shiftリークを100%遮断）
    if not all_sameday_finished_df.empty:
        tb_feed_df = all_sameday_finished_df.copy()
        tb_feed_df["race_id"] = tb_feed_df["race_id"].astype(str) + "__DONE"
        tb_feed_df["horse_id"] = "__TB__" + tb_feed_df["horse_id"].astype(str)
    else:
        tb_feed_df = None

    flat_shutsuba_frames: List[pd.DataFrame] = []
    norm_sh_by_rn: Dict[int, pd.DataFrame] = {}
    for rn in sorted(undercard_shutsuba.keys()):
        raw_sh, r_meta = undercard_shutsuba[rn]
        if r_meta.get("is_obstacle", False):
            continue
        n_sh = db.normalize_dataframe(raw_sh, require_finish_pos=False)
        norm_sh_by_rn[rn] = n_sh
        flat_shutsuba_frames.append(n_sh)

    batch_target_df = pd.concat(flat_shutsuba_frames, ignore_index=True)
    batch_featured = build_features(
        history_df=past_only_history,
        target_df=batch_target_df,
        sameday_preceding_df=tb_feed_df,
    )
    batch_pure = mdl.predict_pure_probabilities(batch_featured)

    # メインレース出走馬の事前2回馬体重（調教後＋当日）＆過去走馬体重＆当日コンディション情報を取得・反映
    main_rid_norm = str(norm_sh_by_rn[main_rno]["race_id"].iloc[0]) if main_rno in norm_sh_by_rn else main_id12
    prerace_cond_intel = fetch_prerace_weights_and_condition_intel(
        race_id_12=main_id12,
        race_name=str(main_meta.get("race_name", "")),
        horse_names=main_pkg["shutsuba_raw_df"]["horse_name"].astype(str).tolist(),
        force_refresh=force_refresh,
    )
    main_mask = batch_pure["race_id"] == main_rid_norm
    if main_mask.any():
        cond_main_pure = evaluate_and_apply_sameday_condition(
            pure_df=batch_pure[main_mask].copy(),
            raw_shutsuba_df=main_pkg["shutsuba_raw_df"],
            past_history_df=past_only_history,
            main_meta=main_meta,
            prerace_cond_intel=prerace_cond_intel,
        )
        for col_c in cond_main_pure.columns:
            if col_c not in batch_pure.columns:
                batch_pure[col_c] = None
        batch_pure.loc[main_mask, cond_main_pure.columns] = cond_main_pure.values

    batch_integrated = mdl.integrate_with_shin_market(
        batch_pure, pure_weight=pure_weight, odds_mode=odds_mode
    )

    day_race_cards: List[Dict[str, Any]] = []
    main_bundle: Optional[Dict[str, Any]] = None

    for rn in sorted(undercard_shutsuba.keys()):
        raw_sh, r_meta = undercard_shutsuba[rn]
        if r_meta.get("is_obstacle", False):
            day_race_cards.append(
                {
                    "race_no": rn,
                    "post_time": r_meta.get("post_time", ""),
                    "race_name": r_meta.get("race_name", f"{rn}R"),
                    "surface": "障害",
                    "distance": r_meta.get("distance", 3000),
                    "track_condition": r_meta.get("track_condition", "良"),
                    "weather": r_meta.get("weather", "-"),
                    "is_obstacle": True,
                    "is_finished": rn in undercard_results,
                    "pred_top1": "（障害戦対象外）",
                    "pred_top2": "-",
                    "actual_1st": "-",
                    "actual_2nd": "-",
                    "actual_3rd": "-",
                    "race_note": "障害競走のため平地バイアス集計から除外",
                }
            )
            continue

        rid_this = str(norm_sh_by_rn[rn]["race_id"].iloc[0])
        sub_int = batch_integrated[batch_integrated["race_id"] == rid_this].copy()
        r_bundle = build_ev_and_portfolio(
            sub_int,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            bet_conditions=(bet_conditions if rn == main_rno else None),
        )
        r_bundle["track_bias_summary"] = extract_track_bias_summary(sub_int)
        if rn == main_rno:
            main_bundle = r_bundle

        ht_sorted = r_bundle["horse_table"].sort_values("final_win_prob", ascending=False).reset_index(drop=True)
        ht_sorted["pred_rank"] = ht_sorted.index + 1
        p1_row = ht_sorted.iloc[0]
        p2_row = ht_sorted.iloc[1] if len(ht_sorted) > 1 else p1_row

        card: Dict[str, Any] = {
            "race_no": rn,
            "race_id": str(p1_row["race_id"]),
            "post_time": r_meta.get("post_time", ""),
            "race_name": str(r_meta.get("race_name", f"{rn}R")),
            "grade": str(r_meta.get("grade", "NONE")),
            "surface": str(r_meta.get("surface", "芝")),
            "distance": int(r_meta.get("distance", 1600)),
            "track_condition": str(r_meta.get("track_condition", "良")),
            "weather": str(r_meta.get("weather", "-")),
            "is_obstacle": False,
            "is_finished": rn in undercard_results,
            "pred_top1": f"{int(p1_row['horse_no'])}番 {p1_row['horse_name']} ({p1_row['final_win_prob']*100:.1f}%)",
            "pred_top2": f"{int(p2_row['horse_no'])}番 {p2_row['horse_name']} ({p2_row['final_win_prob']*100:.1f}%)",
            "horse_table": ht_sorted,
        }

        if rn in undercard_results:
            res_raw, res_info = undercard_results[rn]
            norm_res = db.normalize_dataframe(res_raw, require_finish_pos=True).sort_values("finish_pos")
            card["track_condition"] = str(res_info["meta"].get("track_condition", card["track_condition"]))
            card["weather"] = str(res_info["meta"].get("weather", card["weather"]))

            fsize = max(len(norm_res), 1)
            top3_res = norm_res[norm_res["finish_pos"] <= 3]
            w_row = norm_res.iloc[0]
            r2_row = norm_res.iloc[1] if len(norm_res) > 1 else w_row
            r3_row = norm_res.iloc[2] if len(norm_res) > 2 else w_row

            pred_rk_map = dict(zip(ht_sorted["horse_no"].astype(int), ht_sorted["pred_rank"].astype(int)))
            w_pred_rk = pred_rk_map.get(int(w_row["horse_no"]), fsize)

            # 基準時計差 (秒/1000m)
            std_spd = 59.5 if card["surface"] == "芝" else 61.8
            win_t = float(w_row["finish_time"]) if pd.notna(w_row["finish_time"]) else (card["distance"] / 1000.0 * std_spd)
            td_km = (win_t - (card["distance"] / 1000.0 * std_spd)) / (card["distance"] / 1000.0)

            in_cnt = int((top3_res["bracket_no"] <= 4).sum())
            out_cnt = int((top3_res["bracket_no"] >= 5).sum())
            c4_ratios = top3_res["corner4_pos"].fillna(fsize * 0.5) / fsize
            fr_cnt = int((c4_ratios <= 0.40).sum())
            cl_cnt = int((c4_ratios > 0.40).sum())

            hit_mark = "🎯AI1位1着" if w_pred_rk == 1 else (f"◯AI{w_pred_rk}位1着" if w_pred_rk <= 3 else f"⚡波乱(AI{w_pred_rk}位)")
            bias_memo = (
                f"{hit_mark}｜{'内優勢' if in_cnt>=2 else '外優勢'}({in_cnt}:{out_cnt})・"
                f"{'先行勢' if fr_cnt>=2 else '差し勢'}・時計{td_km:+.2f}s/km"
            )

            card.update(
                {
                    "actual_1st": f"{int(w_row['horse_no'])}番 {w_row['horse_name']} ({int(w_row['bracket_no'])}枠/{w_row['running_style']}/{int(w_row['popularity'])}人気)",
                    "actual_2nd": f"{int(r2_row['horse_no'])}番 {r2_row['horse_name']} ({int(r2_row['bracket_no'])}枠/{r2_row['running_style']})",
                    "actual_3rd": f"{int(r3_row['horse_no'])}番 {r3_row['horse_name']} ({int(r3_row['bracket_no'])}枠/{r3_row['running_style']})",
                    "win_bracket": int(w_row["bracket_no"]),
                    "win_c4_ratio": float((w_row["corner4_pos"] or fsize * 0.5) / fsize),
                    "win_pop": int(w_row["popularity"]),
                    "winner_pred_rank": int(w_pred_rk),
                    "inner_top3_cnt": in_cnt,
                    "outer_top3_cnt": out_cnt,
                    "front_top3_cnt": fr_cnt,
                    "closer_top3_cnt": cl_cnt,
                    "time_diff_per_km": round(float(td_km), 2),
                    "race_note": bias_memo,
                }
            )
        else:
            card.update(
                {
                    "actual_1st": "⏳ 未発走",
                    "actual_2nd": "-",
                    "actual_3rd": "-",
                    "race_note": f"発走前予測済（買い目候補 {len(r_bundle['bets_df'])} 点）",
                }
            )
        day_race_cards.append(card)

    # 5. 馬場異変（「あれ？」検知）とWeb馬場・ニュース情報収集
    _report(0.84, "当日の馬場異変（内外・脚質・時計シフト）検知とWeb最新ニュースを収集中...")
    anomaly_report = detect_sameday_track_anomalies(day_race_cards, main_surface=main_surface)
    web_intel = fetch_web_track_and_race_intel(venue=venue, race_name=main_meta["race_name"], force_refresh=force_refresh)

    # 6. メインレースの予測保存 ＆ 結果確定済みなら自動で収支精算・外れ要因分析まで一括実行！
    assert main_bundle is not None
    raw_main_sh = main_pkg["shutsuba_raw_df"]
    if not raw_main_sh.empty:
        extra_cols_map = {}
        for col_extra in ("weight_display", "is_weight_measured", "affiliation_trainer", "current_pop"):
            if col_extra in raw_main_sh.columns:
                extra_cols_map[col_extra] = dict(
                    zip(raw_main_sh["horse_no"].astype(int), raw_main_sh[col_extra])
                )
        for col_extra, mp in extra_cols_map.items():
            main_bundle["horse_table"][col_extra] = (
                main_bundle["horse_table"]["horse_no"].astype(int).map(mp)
            )
    # 差分更新か新規取得かに応じて具体的な更新項目ステータスを構成
    updated_items: List[str] = []
    if is_incremental and existing_snapshot is not None:
        prev_meta = existing_snapshot.get("meta") or {}
        prev_sh = existing_snapshot.get("shutsuba_raw_df")
        if bool(prev_meta.get("is_pre_draw")) and not bool(main_meta.get("is_pre_draw")):
            updated_items.append("確定枠順")
        if not bool(prev_meta.get("has_measured_weight")) and bool(main_meta.get("has_measured_weight")):
            updated_items.append("当日馬体重")
        if (
            str(prev_meta.get("raw_track_condition", "")) != str(main_meta.get("raw_track_condition", ""))
            or str(prev_meta.get("weather", "")) != str(main_meta.get("weather", ""))
        ):
            updated_items.append("馬場状態・天候")
        odds_changed = str(prev_meta.get("odds_source", "")) != str(main_meta.get("odds_source", ""))
        if not odds_changed and isinstance(prev_sh, pd.DataFrame) and not prev_sh.empty:
            if "win_odds" in prev_sh.columns and "win_odds" in raw_main_sh.columns and len(prev_sh) == len(raw_main_sh):
                p_od = pd.to_numeric(prev_sh.sort_values("horse_no")["win_odds"], errors="coerce").fillna(0.0).to_numpy()
                n_od = pd.to_numeric(raw_main_sh.sort_values("horse_no")["win_odds"], errors="coerce").fillna(0.0).to_numpy()
                if float(np.max(np.abs(p_od - n_od))) >= 0.1:
                    odds_changed = True
        if odds_changed:
            updated_items.append("最新オッズ")
        prev_done_prec = sum(
            1
            for c_prev in (existing_snapshot.get("day_race_cards") or [])
            if c_prev.get("is_finished") and int(c_prev.get("race_no", 99)) < main_rno
        )
        now_done_prec = len([c for c in day_race_cards if c["is_finished"] and c["race_no"] < main_rno])
        if now_done_prec > prev_done_prec:
            updated_items.append(f"先行R結果({now_done_prec}R)")
        if main_rno in undercard_results:
            updated_items.append("確定着順")
        if not updated_items:
            updated_items.append("最新オッズ・出馬表状態")

        sync_mode = "incremental_updated"
        upd_joined = "・".join(updated_items)
        origin_label = f"🔄 最新データ（{upd_joined}）を自動取得・更新（過去走は蓄積DBを再利用）"
        sync_status_summary = f"最新データ（{upd_joined}）を自動取得・DB更新しました（過去走履歴は蓄積DBを再利用）"
    else:
        sync_mode = "full_fetched"
        origin_label = "🌐 未取得データをWebから自動取得 ＆ ローカルDBへ永続蓄積済"
        sync_status_summary = "未取得レースのデータを自動取得してDBに補完・蓄積しました"

    main_bundle["web_fetch_meta"] = {
        "is_pre_draw": main_meta.get("is_pre_draw", False),
        "odds_source": main_meta.get("odds_source", ""),
        "past_runs_fetched": len(main_pkg["past_history_raw_df"]),
        "past_races_fetched": int(main_pkg["past_history_raw_df"]["race_id"].nunique()) if not main_pkg["past_history_raw_df"].empty else 0,
        "sameday_races_fetched": len([c for c in day_race_cards if c["is_finished"] and c["race_no"] < main_rno]),
        "data_origin": origin_label,
    }

    # 取得した騎手の主な1着勝鞍および出馬表スナップショットをローカルDBへ永続蓄積（次回以降の即時呼び起こし用）
    synced_ts = now_jst().strftime("%Y-%m-%d %H:%M:%S")
    try:
        db.upsert_jockey_major_wins(main_pkg.get("jockey_major_wins_by_name", {}))
    except Exception:
        pass
    try:
        db.save_race_shutsuba_snapshot(
            race_id=main_id12,
            meta=main_meta,
            shutsuba_df=raw_main_sh,
            day_race_cards=day_race_cards,
            anomaly_report=anomaly_report,
            web_intel=web_intel,
            synced_at=synced_ts,
        )
    except Exception:
        pass

    db.save_prediction_and_bets(
        pred_df=main_bundle["horse_table"],
        bets_df=main_bundle["bets_df"],
        is_pass=main_bundle["is_pass"],
    )
    try:
        db.log_pipeline_step(
            step_name="DATA_FETCH",
            status="SUCCESS",
            processed_count=len(raw_main_sh),
            leak_guard_status="PASS",
            pipeline_source="gameday_sync",
            target_ref=main_id12,
            message=f"{main_meta['race_name']}: 出馬表 {len(raw_main_sh)}頭・過去走 {len(main_pkg['past_history_raw_df'])}走を取得・DB蓄積",
        )
        db.log_pipeline_step(
            step_name="PRE_RACE_PREDICT",
            status="SUCCESS",
            processed_count=1,
            leak_guard_status="PASS",
            pipeline_source="gameday_sync",
            target_ref=main_id12,
            message=f"{main_meta['race_name']} ({target_date}): 前日以前履歴のみでAI予測＆買い目生成完了",
        )
    except Exception:
        pass

    auto_review_result: Optional[Dict[str, Any]] = None
    if main_rno in undercard_results:
        _report(0.94, "メイン重賞の確定結果を検出！自動で払戻精算・外れ要因分析・DB学習反映を実行中...")
        main_res_raw, main_res_info = undercard_results[main_rno]
        f_map = {int(k): int(v) for k, v in main_res_info["finish_order_map"].items()}
        saved_pred_df = db.get_race_prediction(main_id12)
        ll_v, bs_v, err_sum, err_fac = analyze_race_prediction_errors(
            saved_pred_df, f_map, confirmed_results_df=main_res_raw
        )
        settle_summary = db.settle_and_register_review(
            race_id=main_id12,
            finish_order_map=f_map,
            payouts_per_100=main_res_info["payouts_per_100"],
            error_summary=err_sum,
            error_factors=err_fac,
            logloss_val=ll_v,
            brier_val=bs_v,
            confirmed_results_df=main_res_raw,
        )
        # autopilot_tasks 側も未学習(SETTLED)状態へ連携して次回の自動再学習対象にする
        try:
            t_df = db.get_autopilot_tasks()
            t_hit = t_df[t_df["race_id"] == main_id12] if not t_df.empty else t_df
            if not t_hit.empty and str(t_hit.iloc[0]["stage"]) != "LEARNED":
                db.mark_autopilot_stage(main_id12, "SETTLED")
        except Exception:
            pass
        auto_review_result = {
            "settlement": settle_summary,
            "review": db.get_race_review(main_id12),
            "settled_bets": db.get_race_bets(main_id12),
            "payouts_per_100": main_res_info["payouts_per_100"],
        }
        try:
            db.log_pipeline_step(
                step_name="RESULT_SETTLE",
                status="SUCCESS",
                processed_count=1,
                leak_guard_status="PASS",
                pipeline_source="gameday_sync",
                target_ref=main_id12,
                message=f"{main_meta['race_name']}: 確定結果と自動照合・精算完了 (ROI {settle_summary.get('roi_pct', 0):.1f}%)",
            )
        except Exception:
            pass

    release_schedule = compute_data_release_and_repredict_schedule(
        main_meta=main_meta,
        day_race_cards=day_race_cards,
        is_race_finished=(main_rno in undercard_results),
    )

    merged_jockey_major_wins: Dict[str, List[Dict[str, Any]]] = db.get_jockey_major_wins_map()
    for j_k, j_v in (main_pkg.get("jockey_major_wins_by_name", {}) or {}).items():
        merged_jockey_major_wins[j_k] = j_v

    horse_jockey_profiles = build_entrants_horse_and_jockey_profiles(
        shutsuba_raw_df=raw_main_sh,
        integrated_horse_table=main_bundle["horse_table"],
        past_history_df=past_only_history,
        jockey_major_wins_by_name=merged_jockey_major_wins,
        jockey_recent_rides_by_name=main_pkg.get("jockey_recent_rides_by_name", {}),
        target_date=target_date,
        target_surface=main_surface,
    )

    _report(1.0, "最新状態への自動更新・DB蓄積が完了しました！")
    return {
        "synced_at": synced_ts,
        "data_origin": "incremental_updated" if is_incremental else "web_synced_and_saved",
        "sync_mode": sync_mode,
        "sync_status_summary": sync_status_summary,
        "is_unreleased_entry": False,
        "main_meta": main_meta,
        "main_bundle": main_bundle,
        "day_race_cards": day_race_cards,
        "anomaly_report": anomaly_report,
        "web_intel": web_intel,
        "release_schedule": release_schedule,
        "auto_review_result": auto_review_result,
        "horse_jockey_profiles": horse_jockey_profiles,
    }


def recall_and_predict_from_local_db(
    main_race_id: str,
    db: Any,
    mdl: Any,
    pure_weight: float = 0.45,
    odds_mode: str = "integrated",
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
    allowed_ticket_types: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    bet_conditions: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    外部Webへ一切アクセスせず、過去に予測・学習して自身のDuckDBに蓄積済みの出馬表・過去走・騎手勝鞍データから
    即座（約0.5〜1秒）にデータを呼び起こし、現在の最新学習済みAIモデルと予算設定で推論を実行する。
    ローカルDBに該当レースのデータがまだ存在しない場合は None を返す。
    """
    from ev_optimizer import build_ev_and_portfolio
    from features import build_features, extract_track_bias_summary

    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(p, msg)

    _, main_id12 = _to_id10_and_id12(main_race_id)
    _report(0.15, "自身のローカル蓄積DBから出馬表・過去走・騎手データを呼び起こしています...")

    snap = db.get_race_shutsuba_snapshot(main_id12)
    full_db_history = db.load_all_results()

    raw_main_sh = pd.DataFrame()
    main_meta: Dict[str, Any] = {}
    day_race_cards: List[Dict[str, Any]] = []
    anomaly_report: Dict[str, Any] = {
        "alerts": ["💾 ローカル蓄積DBから呼び出し済（Web再通信なし）"],
        "has_anomaly": False,
        "timeline_df": pd.DataFrame(),
    }
    web_intel: Dict[str, Any] = {"articles": [], "keyword_signals": []}
    orig_synced_at = now_jst().strftime("%Y-%m-%d %H:%M:%S")

    if snap is not None and not snap["shutsuba_raw_df"].empty:
        raw_main_sh = snap["shutsuba_raw_df"].copy()
        main_meta = dict(snap["meta"])
        day_race_cards = list(snap.get("day_race_cards") or [])
        if snap.get("anomaly_report") and snap["anomaly_report"].get("alerts"):
            anomaly_report = snap["anomaly_report"]
        web_intel = snap.get("web_intel") or web_intel
        orig_synced_at = snap.get("synced_at") or orig_synced_at
    else:
        # スナップショット導入前に予測保存されたレース、または race_results に蓄積済みの実在レースから発走前情報のみで復元
        saved_pred = db.get_race_prediction(main_id12)
        if not saved_pred.empty:
            r0 = saved_pred.iloc[0]
            is_nar = _is_nar_race_id(main_id12)
            raw_main_sh = saved_pred[
                [
                    c
                    for c in (
                        "race_id",
                        "race_date",
                        "venue",
                        "race_no",
                        "race_name",
                        "grade",
                        "surface",
                        "distance",
                        "track_condition",
                        "bracket_no",
                        "horse_no",
                        "horse_name",
                        "sex",
                        "age",
                        "impost",
                        "jockey",
                        "trainer",
                        "sire",
                        "horse_weight",
                        "weight_diff",
                        "win_odds",
                    )
                    if c in saved_pred.columns
                ]
            ].copy()
            raw_main_sh["race_date"] = pd.to_datetime(raw_main_sh["race_date"]).dt.strftime("%Y-%m-%d")
            raw_main_sh["race_class"] = raw_main_sh["grade"]
            raw_main_sh["is_weight_measured"] = True
            raw_main_sh["weight_display"] = [
                f"{int(round(w))}({int(round(d)):+d})" if pd.notna(w) else "480(0)"
                for w, d in zip(raw_main_sh["horse_weight"], raw_main_sh.get("weight_diff", pd.Series([0]*len(raw_main_sh))))
            ]
            main_meta = {
                "race_id": str(r0["race_id"]),
                "organizer": "地方競馬 (NAR)" if is_nar else "中央競馬 (JRA)",
                "race_date": str(r0["race_date"])[:10],
                "post_time": "15:40",
                "venue": str(r0["venue"]),
                "race_no": int(r0["race_no"]),
                "race_name": str(r0["race_name"]),
                "race_class": str(r0["grade"]),
                "grade": str(r0["grade"]),
                "grade_label": str(r0["grade"]),
                "surface": str(r0["surface"]),
                "distance": int(r0["distance"]),
                "track_condition": str(r0["track_condition"] or "良"),
                "raw_track_condition": str(r0["track_condition"] or "良"),
                "weather": "記録済",
                "field_size": len(raw_main_sh),
                "is_entries_published": True,
                "is_pre_draw": False,
                "has_measured_weight": True,
                "measured_weight_count": len(raw_main_sh),
                "unconfirmed_jockey_count": 0,
                "unconfirmed_impost_count": 0,
                "is_official_jra_odds": True,
                "odds_source": "DB蓄積オッズ",
            }
        elif not full_db_history.empty:
            id10 = main_id12[2:] if main_id12.startswith("20") else main_id12
            hit_res = full_db_history[full_db_history["race_id"].astype(str).isin([main_id12, id10])].copy()
            if len(hit_res) >= 5:
                r0 = hit_res.iloc[0]
                is_nar = _is_nar_race_id(main_id12)
                # 結果系カラム（finish_pos, finish_time, last_3f, corner4_pos 等）を完全に除外し発走前情報のみ抽出
                pre_cols = [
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
                    "bracket_no",
                    "horse_no",
                    "horse_id",
                    "horse_name",
                    "sex",
                    "age",
                    "impost",
                    "jockey",
                    "trainer",
                    "sire",
                    "horse_weight",
                    "weight_diff",
                    "win_odds",
                ]
                raw_main_sh = hit_res[[c for c in pre_cols if c in hit_res.columns]].copy()
                raw_main_sh["race_id"] = main_id12
                raw_main_sh["race_date"] = pd.to_datetime(raw_main_sh["race_date"]).dt.strftime("%Y-%m-%d")
                raw_main_sh["is_weight_measured"] = True
                raw_main_sh["weight_display"] = [
                    f"{int(round(w))}({int(round(d)):+d})" if pd.notna(w) else "480(0)"
                    for w, d in zip(raw_main_sh["horse_weight"], raw_main_sh.get("weight_diff", pd.Series([0]*len(raw_main_sh))))
                ]
                main_meta = {
                    "race_id": main_id12,
                    "organizer": "地方競馬 (NAR)" if is_nar else "中央競馬 (JRA)",
                    "race_date": str(r0["race_date"])[:10],
                    "post_time": str(r0.get("post_time") or "15:40"),
                    "venue": str(r0["venue"]),
                    "race_no": int(r0["race_no"]),
                    "race_name": str(r0["race_name"]),
                    "race_class": str(r0["race_class"]),
                    "grade": str(r0["grade"]),
                    "grade_label": str(r0["grade"]),
                    "surface": str(r0["surface"]),
                    "distance": int(r0["distance"]),
                    "track_condition": str(r0["track_condition"] or "良"),
                    "raw_track_condition": str(r0["track_condition"] or "良"),
                    "weather": "記録済",
                    "field_size": len(raw_main_sh),
                    "is_entries_published": True,
                    "is_pre_draw": False,
                    "has_measured_weight": True,
                    "measured_weight_count": len(raw_main_sh),
                    "unconfirmed_jockey_count": 0,
                    "unconfirmed_impost_count": 0,
                    "is_official_jra_odds": True,
                    "odds_source": "DB蓄積確定オッズ",
                }

    if raw_main_sh.empty:
        return None

    target_date = str(main_meta["race_date"])[:10]
    venue = str(main_meta["venue"])
    main_rno = int(main_meta["race_no"])
    main_surface = str(main_meta["surface"])

    _report(0.55, "蓄積済み過去レース履歴（前日以前のみ）と最新AIモデルで再推論中...")
    if not full_db_history.empty:
        h_dates = pd.to_datetime(full_db_history["race_date"]).dt.strftime("%Y-%m-%d")
        past_only_history = full_db_history[h_dates < target_date].copy()
        sameday_done = full_db_history[
            (h_dates == target_date)
            & (full_db_history["venue"].astype(str) == venue)
            & (full_db_history["race_no"].astype(int) < main_rno)
            & full_db_history["finish_pos"].notna()
        ].copy()
    else:
        past_only_history = pd.DataFrame()
        sameday_done = pd.DataFrame()

    if not sameday_done.empty:
        tb_feed_df = sameday_done.copy()
        tb_feed_df["race_id"] = tb_feed_df["race_id"].astype(str) + "__DONE"
        tb_feed_df["horse_id"] = "__TB__" + tb_feed_df["horse_id"].astype(str)
    else:
        tb_feed_df = None

    norm_main_sh = db.normalize_dataframe(raw_main_sh, require_finish_pos=False)
    norm_main_sh["race_id"] = main_id12
    featured_df = build_features(
        history_df=past_only_history,
        target_df=norm_main_sh,
        sameday_preceding_df=tb_feed_df,
    )
    pure_df = mdl.predict_pure_probabilities(featured_df)
    # DB再利用時も過去全走の馬体重推移・当日測定状況・馬場バイアス適合度からコンディション評価を付与（外部通信なし）
    cached_cond_intel = fetch_prerace_weights_and_condition_intel(
        race_id_12=main_id12,
        race_name=str(main_meta.get("race_name", "")),
        horse_names=raw_main_sh["horse_name"].astype(str).tolist(),
        force_refresh=False,
    ) if snap is not None else None
    pure_df = evaluate_and_apply_sameday_condition(
        pure_df=pure_df,
        raw_shutsuba_df=raw_main_sh,
        past_history_df=past_only_history,
        main_meta=main_meta,
        prerace_cond_intel=cached_cond_intel,
    )
    integrated_df = mdl.integrate_with_shin_market(
        pure_df, pure_weight=pure_weight, odds_mode=odds_mode
    )
    main_bundle = build_ev_and_portfolio(
        integrated_df,
        total_budget=total_budget,
        min_ev_pct=min_ev_pct,
        max_horse_share=max_horse_share,
        allowed_ticket_types=allowed_ticket_types,
        bet_conditions=bet_conditions,
    )
    main_bundle["track_bias_summary"] = extract_track_bias_summary(integrated_df)

    for col_extra in ("weight_display", "is_weight_measured", "affiliation_trainer", "current_pop"):
        if col_extra in raw_main_sh.columns:
            mp = dict(zip(raw_main_sh["horse_no"].astype(int), raw_main_sh[col_extra]))
            main_bundle["horse_table"][col_extra] = main_bundle["horse_table"]["horse_no"].astype(int).map(mp)

    main_bundle["web_fetch_meta"] = {
        "is_pre_draw": bool(main_meta.get("is_pre_draw", False)),
        "odds_source": f"{main_meta.get('odds_source', 'DB保存オッズ')}（DB即時呼出）",
        "past_runs_fetched": len(past_only_history),
        "past_races_fetched": int(past_only_history["race_id"].nunique()) if not past_only_history.empty else 0,
        "sameday_races_fetched": int(sameday_done["race_id"].nunique()) if not sameday_done.empty else 0,
        "data_origin": f"💾 自身の蓄積DBから即時呼び起こし（初回保存: {orig_synced_at} ／ 最新AIモデル反映）",
    }

    db.save_prediction_and_bets(
        pred_df=main_bundle["horse_table"],
        bets_df=main_bundle["bets_df"],
        is_pass=main_bundle["is_pass"],
    )
    try:
        db.log_pipeline_step(
            step_name="PRE_RACE_PREDICT",
            status="SUCCESS",
            processed_count=1,
            leak_guard_status="PASS",
            pipeline_source="local_db_recall",
            target_ref=main_id12,
            message=f"{main_meta['race_name']} ({target_date}): 蓄積DB ({len(past_only_history)}走) から即時呼び起こし＆最新AI推論完了",
        )
    except Exception:
        pass

    existing_rev = db.get_race_review(main_id12)
    id10_chk = main_id12[2:] if main_id12.startswith("20") else main_id12
    confirmed_db_rows = (
        full_db_history[
            full_db_history["race_id"].astype(str).isin([main_id12, id10_chk])
            & full_db_history["finish_pos"].notna()
        ].copy()
        if not full_db_history.empty
        else pd.DataFrame()
    )
    is_finished = (existing_rev is not None) or (len(confirmed_db_rows) >= 3)

    # 重要修正: 確定済みレースを再予測・予算変更・条件変更した際は、必ず「今回の新しい推奨買い目」に対して再精算を実行し、
    # 古い買い目の払戻額や投資額が残って誤表示されるバグを完全に防止する！
    auto_review_result: Optional[Dict[str, Any]] = None
    if is_finished:
        from model import analyze_race_prediction_errors

        payouts_for_settle: Dict[str, Any] = {}
        if existing_rev is not None and existing_rev.get("payouts_json"):
            try:
                payouts_for_settle = json.loads(str(existing_rev["payouts_json"]))
            except Exception:
                payouts_for_settle = {}

        f_map_settle: Dict[int, int] = {}
        if len(confirmed_db_rows) >= 3:
            f_map_settle = dict(
                zip(
                    confirmed_db_rows["horse_no"].astype(int),
                    confirmed_db_rows["finish_pos"].astype(int),
                )
            )
        elif existing_rev is not None:
            for pos_i, col_no in ((1, "first_no"), (2, "second_no"), (3, "third_no")):
                if int(existing_rev.get(col_no) or 0) > 0:
                    f_map_settle[int(existing_rev[col_no])] = pos_i

        if f_map_settle:
            saved_pred_now = db.get_race_prediction(main_id12)
            ll_v, bs_v, err_sum, err_fac = analyze_race_prediction_errors(
                saved_pred_now,
                f_map_settle,
                confirmed_results_df=(confirmed_db_rows if not confirmed_db_rows.empty else None),
            )
            settle_summary = db.settle_and_register_review(
                race_id=main_id12,
                finish_order_map=f_map_settle,
                payouts_per_100=payouts_for_settle,
                error_summary=err_sum,
                error_factors=err_fac,
                logloss_val=ll_v,
                brier_val=bs_v,
                confirmed_results_df=(confirmed_db_rows if not confirmed_db_rows.empty else None),
            )
            updated_rev = db.get_race_review(main_id12)
            auto_review_result = {
                "settlement": settle_summary,
                "review": updated_rev,
                "settled_bets": db.get_race_bets(main_id12),
                "payouts_per_100": (
                    json.loads(updated_rev["payouts_json"])
                    if (updated_rev and updated_rev.get("payouts_json"))
                    else payouts_for_settle
                ),
            }
    release_schedule = compute_data_release_and_repredict_schedule(
        main_meta=main_meta,
        day_race_cards=day_race_cards,
        is_race_finished=bool(is_finished),
    )

    jockey_list = [str(x) for x in main_bundle["horse_table"]["jockey"].dropna().unique().tolist()]
    jockey_major_map = db.get_jockey_major_wins_map(jockey_list)
    horse_jockey_profiles = build_entrants_horse_and_jockey_profiles(
        shutsuba_raw_df=raw_main_sh,
        integrated_horse_table=main_bundle["horse_table"],
        past_history_df=past_only_history,
        jockey_major_wins_by_name=jockey_major_map,
        jockey_recent_rides_by_name={},
        target_date=target_date,
        target_surface=main_surface,
    )

    _report(1.0, "ローカル蓄積DBからの呼び起こし＆最新AI予測が完了しました！")
    return {
        "synced_at": f"{orig_synced_at} (DB即時呼出)",
        "data_origin": "local_db_recalled",
        "sync_mode": "db_reused",
        "sync_status_summary": f"蓄積DBを使用しました（Web再取得なし ／ 保存日時: {str(orig_synced_at)[:16]}）",
        "is_unreleased_entry": False,
        "main_meta": main_meta,
        "main_bundle": main_bundle,
        "day_race_cards": day_race_cards,
        "anomaly_report": anomaly_report,
        "web_intel": web_intel,
        "release_schedule": release_schedule,
        "auto_review_result": auto_review_result,
        "horse_jockey_profiles": horse_jockey_profiles,
    }


def smart_sync_or_recall_and_predict(
    main_race_id: str,
    db: Any,
    mdl: Any,
    pure_weight: float = 0.45,
    odds_mode: str = "integrated",
    total_budget: int = 10000,
    min_ev_pct: float = 105.0,
    max_horse_share: float = 0.55,
    allowed_ticket_types: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    race_meta_hint: Optional[Dict[str, Any]] = None,
    prefer_db_only: bool = False,
    bet_conditions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    「予測する」ボタン一本化用のスマート自動判定パイプライン。
      - 蓄積DBに確定済みデータまたは直近の最新出馬表がある場合: 無駄な再スクレイピングをせず蓄積DBを即座に再利用して推論。
      - 未登録レース、または発走前の最新オッズ・馬体重・枠順・馬場状態・先行レース結果等の更新が必要な場合:
        不足分・更新分だけを自動で差分取得してDBに補完したうえで予測を実行。
    """
    main_id10, main_id12 = _to_id10_and_id12(main_race_id)
    if _is_nar_race_id(main_id12) and not db.has_saved_race_data(main_id12):
        try:
            main_id12 = _resolve_nar_race_id(
                main_id12,
                race_name_hint=str((race_meta_hint or {}).get("race_name", "")),
                force_refresh=False,
            )
            main_id10 = main_id12[2:]
        except Exception:
            pass

    snap = db.get_race_shutsuba_snapshot(main_id12)
    existing_rev = db.get_race_review(main_id12)
    has_saved = (snap is not None and not snap["shutsuba_raw_df"].empty) or db.has_saved_race_data(main_id12)

    # 1. パラメータ（予算・期待値基準・モデル比重・オッズモード・必須条件）変更のみの即時再計算はDB再利用を最優先
    if prefer_db_only and has_saved:
        recalled = recall_and_predict_from_local_db(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            progress_callback=progress_callback,
            bet_conditions=bet_conditions,
        )
        if recalled is not None:
            return recalled

    # 2. DBにまだ該当レースが存在しない場合は自動でフル取得＆DB蓄積して予測
    if not has_saved:
        return sync_full_gameday_pipeline(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            force_refresh=True,
            progress_callback=progress_callback,
            race_meta_hint=race_meta_hint,
            existing_snapshot=None,
            bet_conditions=bet_conditions,
        )

    # 3. DBに既にデータがある場合: 確定済みの過去レースか、または最新化（オッズ・馬体重・馬場等）が不要かを判定
    is_confirmed_in_db = existing_rev is not None
    if not is_confirmed_in_db:
        try:
            with db._lock, db._connect() as conn:
                c_fin = conn.execute(
                    "SELECT COUNT(*) FROM race_results WHERE race_id IN (?, ?) AND finish_pos IS NOT NULL",
                    [main_id12, main_id10],
                ).fetchone()[0]
                is_confirmed_in_db = int(c_fin or 0) >= 5
        except Exception:
            pass

    if is_confirmed_in_db:
        recalled = recall_and_predict_from_local_db(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            progress_callback=progress_callback,
            bet_conditions=bet_conditions,
        )
        if recalled is not None:
            return recalled

    # 未確定レースでスナップショットがある場合、最新オッズ・馬体重・枠順・馬場状態・結果確定の更新要否を判定
    needs_refresh = True
    if snap is not None and not snap["shutsuba_raw_df"].empty:
        meta = snap.get("meta") or {}
        now_dt = now_jst()
        synced_str = str(snap.get("synced_at") or "")[:19]
        try:
            synced_dt = datetime.strptime(synced_str, "%Y-%m-%d %H:%M:%S")
            age_sec = max(0.0, (now_dt - synced_dt).total_seconds())
        except Exception:
            age_sec = 999999.0

        r_date_s = str(meta.get("race_date") or (race_meta_hint or {}).get("race_date") or "")[:10]
        post_hm = str(meta.get("post_time") or "15:40")[:5]
        try:
            post_dt = datetime.strptime(f"{r_date_s} {post_hm}", "%Y-%m-%d %H:%M")
        except Exception:
            post_dt = now_dt + timedelta(hours=3)

        days_until = (post_dt.date() - now_dt.date()).days
        needs_refresh = False

        if now_dt >= post_dt:
            # 発走時刻経過後で結果がDB未登録なら結果確定・最終オッズ確認のため更新（直近2分以内取得済なら再利用）
            if age_sec >= 120.0:
                needs_refresh = True
        elif days_until <= 0:
            # レース当日（発走前）: 馬体重未測定（発走75分前以降）、馬場未発表、またはオッズ・先行R更新時間経過時のみ差分更新
            if now_dt >= post_dt - timedelta(minutes=75) and not bool(meta.get("has_measured_weight")) and age_sec >= 60.0:
                needs_refresh = True
            elif str(meta.get("raw_track_condition") or "未発表") in ("未発表", "", "-") and now_dt.hour >= 8 and age_sec >= 120.0:
                needs_refresh = True
            elif now_dt >= post_dt - timedelta(hours=2) and age_sec >= 180.0:
                needs_refresh = True
            elif age_sec >= 600.0:
                needs_refresh = True
        elif days_until == 1:
            # 前日: 枠順未確定／オッズ未発売（5分経過）または前日発売オッズ更新（30分経過）
            if (bool(meta.get("is_pre_draw")) or "未発売" in str(meta.get("odds_source", ""))) and age_sec >= 300.0:
                needs_refresh = True
            elif age_sec >= 1800.0:
                needs_refresh = True
        else:
            # 2日以上前: 枠順未確定で1時間以上経過、または前回取得から2時間以上経過した場合のみ確認
            if bool(meta.get("is_pre_draw")) and age_sec >= 3600.0:
                needs_refresh = True
            elif age_sec >= 7200.0:
                needs_refresh = True

    if not needs_refresh:
        recalled = recall_and_predict_from_local_db(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            progress_callback=progress_callback,
            bet_conditions=bet_conditions,
        )
        if recalled is not None:
            return recalled

    # 4. 差分・最新データの自動取得を実行（万一オフライン等でWeb接続失敗時は既存DBデータへ安全にフォールバック）
    try:
        return sync_full_gameday_pipeline(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            force_refresh=True,
            progress_callback=progress_callback,
            race_meta_hint=race_meta_hint,
            existing_snapshot=snap,
            bet_conditions=bet_conditions,
        )
    except Exception:
        recalled_fb = recall_and_predict_from_local_db(
            main_race_id=main_id12,
            db=db,
            mdl=mdl,
            pure_weight=pure_weight,
            odds_mode=odds_mode,
            total_budget=total_budget,
            min_ev_pct=min_ev_pct,
            max_horse_share=max_horse_share,
            allowed_ticket_types=allowed_ticket_types,
            progress_callback=progress_callback,
            bet_conditions=bet_conditions,
        )
        if recalled_fb is not None:
            recalled_fb["sync_status_summary"] = "蓄積DBを使用しました（Web最新確認スキップ・保存済みデータを再利用）"
            return recalled_fb
        raise


def collect_and_learn_unpredicted_races(
    db: Any,
    max_races: int = 12,
    include_undercard: bool = True,
    retrain_after: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    使用者が個別には予測させなかった直近開催済みの過去レース（JRA重賞・特別・平場および地方ダートグレード）を
    Webから自動探索してフル結果を取得・DBへ蓄積し、ウォークフォワード評価＆モデル学習を実行する。
    """
    from walk_forward import run_walk_forward_update

    def _report(p: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(p, msg)

    _report(0.08, "予測させていない直近の終了済みレース日程を探索しています...")
    sched_pool = fetch_recent_and_upcoming_jra_races(
        include_non_graded_main=True,
        full_year_g1=True,
        force_refresh=False,
    )
    try:
        db.save_race_schedule_cache(sched_pool)
    except Exception:
        pass

    pred_list_df = db.get_predicted_races_list()
    user_predicted_ids: set[str] = (
        set(pred_list_df["race_id"].astype(str).tolist()) if not pred_list_df.empty else set()
    )

    all_db_res = db.load_all_results()
    already_full_ids: set[str] = set()
    if not all_db_res.empty:
        rcnts = all_db_res.groupby("race_id")["horse_no"].count()
        for r_k, cnt_v in rcnts.items():
            if int(cnt_v) >= 6:
                rk_s = str(r_k)
                already_full_ids.add(rk_s)
                if len(rk_s) == 10 and rk_s.isdigit():
                    already_full_ids.add("20" + rk_s)

    # すでに開催日を過ぎていて（days_from_today <= 0）、使用者が予測しておらず、かつフル結果未収録のレースを優先抽出
    past_sched = [
        c
        for c in sched_pool
        if int(c.get("days_from_today", 99)) <= 0
    ]
    past_sched.sort(key=lambda x: (abs(int(x.get("days_from_today", 0))), 0 if x.get("grade") in ("G1", "G2", "G3") else 1))

    candidate_ids: List[Tuple[str, str]] = []
    seen_cands: set[str] = set()
    holding_prefixes_jra: List[str] = []
    holding_dates_nar: List[Tuple[str, str]] = []

    for c in past_sched:
        rid12 = str(c["race_id_12"])
        if _is_nar_race_id(rid12):
            ymd8 = rid12[:4] + rid12[6:10]
            vc = rid12[4:6]
            if (ymd8, vc) not in holding_dates_nar and len(holding_dates_nar) < 4:
                holding_dates_nar.append((ymd8, vc))
        else:
            k8 = rid12[2:10]
            if k8 not in holding_prefixes_jra and len(holding_prefixes_jra) < 5:
                holding_prefixes_jra.append(k8)

        if rid12 not in user_predicted_ids and rid12 not in already_full_ids and rid12 not in seen_cands:
            seen_cands.add(rid12)
            candidate_ids.append((rid12, f"{c['race_date']} {c['venue']}{c['race_no']}R {c['race_name']}"))

    # メイン重賞だけでなく同開催日の未予測平場・特別戦（7R〜12R）も展開して幅広くノウハウを収集
    if include_undercard and len(candidate_ids) < max_races * 2:
        for k8 in holding_prefixes_jra:
            for rno in (11, 10, 12, 9, 8, 7):
                cand12 = f"20{k8}{rno:02d}"
                if cand12 not in user_predicted_ids and cand12 not in already_full_ids and cand12 not in seen_cands:
                    seen_cands.add(cand12)
                    v_nm = CODE_TO_VENUE.get(k8[2:4], "中央")
                    candidate_ids.append((cand12, f"{v_nm}{rno}R ({cand12})"))
        for ymd8, vc in holding_dates_nar:
            nar_list = _fetch_nar_day_racelist(ymd8, force_refresh=False)
            for n_it in sorted(nar_list, key=lambda x: x["race_no"], reverse=True):
                if n_it["venue_code"] != vc or not n_it.get("is_finished"):
                    continue
                cand12 = str(n_it["race_id_12"])
                if cand12 not in user_predicted_ids and cand12 not in already_full_ids and cand12 not in seen_cands:
                    seen_cands.add(cand12)
                    candidate_ids.append((cand12, f"{n_it['venue']}{n_it['race_no']}R {n_it['race_name']}"))

    target_batch = candidate_ids[: max(int(max_races) * 2, int(max_races))]
    collected_frames: List[pd.DataFrame] = []
    collected_titles: List[str] = []

    if target_batch:
        _report(0.30, f"未予測の過去レース候補から最大 {max_races} レースの確定結果を並列取得しています...")
        with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as ex:
            fut_map = {
                ex.submit(fetch_full_race_result_by_id, rid_c, None, False): (rid_c, lbl_c)
                for rid_c, lbl_c in target_batch[: int(max_races) + 6]
            }
            for fut in as_completed(fut_map):
                rid_c, lbl_c = fut_map[fut]
                if len(collected_frames) >= int(max_races):
                    continue
                try:
                    rdf, rinfo = fut.result()
                    if rdf is None or rdf.empty or rinfo.get("meta", {}).get("is_obstacle", False):
                        continue
                    if len(rinfo.get("finish_order_map", {})) < 3:
                        continue
                    norm_df = db.normalize_dataframe(rdf, require_finish_pos=True)
                    if len(norm_df) >= 5:
                        collected_frames.append(norm_df)
                        m_inf = rinfo.get("meta", {})
                        collected_titles.append(
                            f"{m_inf.get('race_date', '')} {m_inf.get('venue', '')}{m_inf.get('race_no', '')}R {m_inf.get('race_name', lbl_c)}"
                        )
                except Exception:
                    continue

    inserted_rows = 0
    if collected_frames:
        _report(0.65, f"新規取得した {len(collected_frames)} レースの確定結果を学習DBへ蓄積中...")
        merged_new = pd.concat(collected_frames, ignore_index=True)
        inserted_rows = db.upsert_race_results(merged_new)
        try:
            db.log_pipeline_step(
                step_name="DATA_FETCH",
                status="SUCCESS",
                processed_count=len(collected_frames),
                leak_guard_status="PASS",
                pipeline_source="unpredicted_collector",
                target_ref=f"{len(collected_frames)}races",
                message=f"未予測の過去レース {len(collected_frames)}R ({inserted_rows}頭) を自動収集して学習DBへ追加",
            )
        except Exception:
            pass
    else:
        try:
            db.log_pipeline_step(
                step_name="DATA_FETCH",
                status="SKIPPED",
                processed_count=0,
                leak_guard_status="PASS",
                pipeline_source="unpredicted_collector",
                target_ref="-",
                message="未予測の新規終了レースはありませんでした（すべてDB取込済）",
            )
        except Exception:
            pass

    wf_summary: Dict[str, Any] = {}
    if retrain_after:
        _report(0.80, "結果隠しウォークフォワード検証＆モデルへのノウハウ学習を実行中...")
        wf_summary = run_walk_forward_update(
            db=db,
            odds_mode="integrated",
            retrain_frequency="daily" if collected_frames else "weekly",
            real_full_races_only=True,
            promote_production_model=True,
        )

    db_sum_after = db.get_db_summary()
    _report(1.0, "未予測レースの収集・蓄積・学習が完了しました！")
    return {
        "collected_races": len(collected_frames),
        "collected_rows": int(inserted_rows),
        "collected_titles": sorted(collected_titles, reverse=True),
        "walk_forward_result": wf_summary,
        "total_db_races": int(db_sum_after["total_races"]),
        "total_db_rows": int(db_sum_after["total_rows"]),
    }
