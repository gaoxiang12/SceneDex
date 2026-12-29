"""Online retail price lookup for SceneDex 3D objects.

Uses clean, structured public Chinese retail JSON endpoints (zero CAPTCHA / zero anti-bot evasion):
  1. SMZDM Official Good-Price JSON API (`api.smzdm.com/v1/list`) -> live JD / Tmall / Amazon CN / Suning deals
  2. Suning Official Product & Price API (`search.suning.com` + `ds.suning.cn`) -> live 3C / appliances / electronics
  3. IKEA China Official Search API (`sik.search.blue.cdtapps.com/cn/zh`) -> live CNY furniture & home decor prices

Filters out accessory noise (e.g. laptop sleeves/mice when searching laptops) and statistical outliers,
returning grounded CNY price ranges + clickable product links for Web Studio adoption.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import html as htmllib
import json
import math
import re
import statistics
from typing import Any
from urllib.parse import quote

import requests

from scenedex.pipeline.stage3_profiler import obb_world_wdh_cm
from scenedex.schema import ObjectInstance, PriceMatchCandidate

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_FURNITURE_HOME_HINTS = (
    "table", "desk", "chair", "sofa", "couch", "bed", "cabinet", "shelf", "bookshelf",
    "wardrobe", "mirror", "curtain", "rug", "mat", "lamp", "pot", "plant", "blanket",
    "pillow", "frame", "rack", "stool", "bench", "dresser", "nightstand",
    "桌", "椅", "沙发", "床", "柜", "架", "镜", "帘", "垫", "毯", "枕", "盆", "灯", "框", "收纳",
)

_BRAND_ZH_ALIASES: dict[str, tuple[str, ...]] = {
    "dell": ("戴尔",),
    "bambu lab": ("拓竹",),
    "cuisinart": ("美膳雅",),
    "apple": ("苹果",),
    "sony": ("索尼",),
    "samsung": ("三星",),
    "ikea": ("宜家",),
    "xiaomi": ("小米",),
    "lenovo": ("联想",),
    "huawei": ("华为",),
    "philips": ("飞利浦",),
    "midea": ("美的",),
    "haier": ("海尔",),
    "hisense": ("海信",),
    "lg": ("乐金",),
}

# Discount / coupon / savings phrases to strip BEFORE extracting retail prices
_DISCOUNT_PHRASE_RE = re.compile(
    r"(?:【[^】]*(?:省|减|券|补贴|折)[^】]*】|"
    r"(?:立省|直降|立减|狂省|可省|省|降价|优惠|领券|补贴|满\s*\d[\d,]*(?:\.\d{1,2})?\s*元?\s*减|减|赠价值|定金|月供|月付)\s*"
    r"(?:¥|￥|RMB|CNY)?\s*\d[\d,]*(?:\.\d{1,2})?\s*元?)",
    flags=re.IGNORECASE,
)

_PRIMARY_PRICE_RE = re.compile(
    r"(?:最终到手价|到手价|实付低至|实付|活动售价|活动价|促销价|首发价|售价|现价|特价|报价|参考价|仅售|仅需|低至|折合|¥|￥|RMB|CNY)\s*"
    r"[:：]?\s*(\d[\d,]*(?:\.\d{1,2})?)\s*(?:元|块)?",
    flags=re.IGNORECASE,
)

_FALLBACK_YUAN_RE = re.compile(r"(\d[\d,]*(?:\.\d{1,2})?)\s*元(?:/件|/台|/个|/套|起|包邮)?")

_ACCESSORY_NOISE_RE = re.compile(
    r"电脑包|内胆包|收纳包|手提包|双肩包|保护套|保护壳|键盘膜|防尘罩|贴膜|钢化膜|散热器|散热架|"
    r"挂架|墙架|支架|底座|遥控器|数据线|电源线|充电线|适配器|维修|零件|配件|耗材|灯带|清洁剂|"
    r"硒鼓|墨盒|碳粉|标贴|色带|打印纸|相纸|"
    r"适用.{0,12}(?:苹果|华为|联想|戴尔|笔记本|电视|显示器|拓竹|打印机|HP|惠普|佳能)"
)

_QUERY_ACCESSORY_RE = re.compile(r"包|套|壳|膜|罩|支架|遥控|线|配件|耗材|插排|插线板|鼠标|键盘|架")


def extract_cny_price_from_text(title: str, snippet: str) -> float | None:
    """Extract a realistic retail CNY price from a search title+snippet, ignoring coupons/discounts."""
    cleaned_snippet = _DISCOUNT_PHRASE_RE.sub(" ", snippet or "")
    cleaned_title = _DISCOUNT_PHRASE_RE.sub(" ", title or "")
    combined = f"{cleaned_title} {cleaned_snippet}"

    def _parse_num(raw: str) -> float | None:
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            return None
        if not math.isfinite(v) or v < 5.0 or v > 300000.0:
            return None
        return round(v, 2)

    primary_hits = [_parse_num(m.group(1)) for m in _PRIMARY_PRICE_RE.finditer(combined)]
    primary_vals = [v for v in primary_hits if v is not None]
    if primary_vals:
        return primary_vals[-1]

    fallback_hits = [_parse_num(m.group(1)) for m in _FALLBACK_YUAN_RE.finditer(combined)]
    fallback_vals = [v for v in fallback_hits if v is not None]
    if fallback_vals:
        return fallback_vals[-1]
    return None


def _extract_smzdm_article_price(price_str: str) -> float | None:
    """Parse SMZDM's structured `article_price` field (e.g. '7521.65元（需用券）' or '过期 | 6374.15元')."""
    if not price_str:
        return None
    # Remove parenthetical coupon/bundle notes so we always capture the unit deal price first
    head = re.sub(r"[（(][^）)]*[）)]", " ", price_str)
    m = re.search(r"(\d[\d,]*(?:\.\d{1,2})?)\s*元", head)
    if not m:
        m = re.search(r"(?:¥|￥|RMB|CNY)\s*(\d[\d,]*(?:\.\d{1,2})?)", head, flags=re.I)
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(v) or v < 5.0 or v > 300000.0:
        return None
    return round(v, 2)


def _is_accessory_mismatch(query: str, title: str) -> bool:
    """Return True if candidate title looks like an accessory while query asks for a main device."""
    if _QUERY_ACCESSORY_RE.search(query):
        return False
    if _ACCESSORY_NOISE_RE.search(title):
        return True
    # Extra guard: searching laptop/TV/monitor shouldn't pull mice/keyboards
    if any(k in query for k in ("笔记本", "电视", "显示器", "打印机")):
        if any(bad in title for bad in ("鼠标", "键盘", "线材", "打印耗材", "PLA", "PETG", "喷嘴", "热端")):
            return True
    return False


def _simplify_zh_query(query: str) -> str:
    """Strip overly specific visual/mounting adjectives to improve retail search recall."""
    q = re.sub(
        r"(?:壁挂式|台式|桌面式|桌面|落地式|闭合的|打开的|折叠式|紧凑型|全尺寸|哑光|光面|透明|半透明|"
        r"浅木色|深木色|深棕色|深蓝色|浅灰色|米白色|银黑配色|黑白|黑色|白色|灰色|棕色|红色|蓝色|绿色|橙色|"
        r"大型|小型|超薄|复古|人造|铺有[^的]{1,8}的)",
        "",
        query,
    )
    q = re.sub(r"\s+", " ", q).strip(" -_/·")
    return q


def _derive_short_size_token(obj: ObjectInstance) -> str:
    w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
    ext = sorted([w_cm, d_cm, h_cm], reverse=True)
    blob = " ".join(
        [obj.profile.category or "", obj.profile.fine_grained_name or "", str((obj.extra or {}).get("name_zh", ""))]
    ).lower()

    if any(k in blob for k in ("tv", "television", "电视")):
        diag = min(math.hypot(ext[0], ext[1]) / 2.54, (ext[0] / 0.8716) / 2.54 * 1.15)
        if 24 <= diag <= 98:
            snapped = min((32, 43, 50, 55, 65, 75, 85), key=lambda s: abs(s - diag))
            return f"{snapped}英寸"
    if any(k in blob for k in ("monitor", "显示器")):
        diag = min(math.hypot(ext[0], ext[1]) / 2.54, (ext[0] / 0.8716) / 2.54 * 1.15)
        if 18 <= diag <= 49:
            snapped = min((22, 24, 27, 32, 34, 40), key=lambda s: abs(s - diag))
            return f"{snapped}英寸"
    if any(k in blob for k in ("laptop", "notebook", "macbook", "笔记本")):
        diag = math.hypot(ext[0], ext[1]) / 2.54
        if 11 <= diag <= 18:
            snapped = min((13, 14, 15.6, 16), key=lambda s: abs(s - diag))
            return f"{snapped}寸"
    return ""


def build_price_search_query(obj: ObjectInstance) -> str:
    """Build a crisp, high-recall retail search query from an object's 3D profile & valuation hints."""
    p = obj.profile
    pe = p.price_estimate
    ex = obj.extra or {}
    name_zh = str(ex.get("name_zh") or "").strip()
    fg = (p.fine_grained_name or "").strip()

    brand = (pe.brand_verified if pe and pe.brand_verified else None) or (p.brand or None)
    model = pe.model_hint if pe and pe.model_hint else None
    size_tok = _derive_short_size_token(obj)

    parts: list[str] = []
    if brand:
        parts.append(brand.strip())
    if model and (not brand or model.lower() not in brand.lower()):
        parts.append(model.strip())

    core_name = _simplify_zh_query(name_zh) if name_zh else (fg or p.category)
    if brand:
        # Remove duplicate English/Chinese brand prefix from core_name
        b_low = brand.strip().lower()
        if core_name.lower().startswith(b_low):
            core_name = core_name[len(brand.strip()):].strip(" -_/·")
        for zh_alias in _BRAND_ZH_ALIASES.get(b_low, ()):
            core_name = core_name.replace(zh_alias, "").strip(" -_/·")
    if model and core_name.lower().startswith(model.lower()):
        core_name = core_name[len(model):].strip(" -_/·")

    if brand and model and len(core_name) > 12:
        for kw in ("3D打印机", "打印机", "笔记本电脑", "笔记本", "显示器", "电视", "微波炉", "烤面包机", "音箱", "咖啡机"):
            if kw in core_name:
                core_name = kw
                break

    if size_tok and size_tok.replace("英", "") not in core_name:
        parts.append(size_tok)
    if core_name:
        parts.append(core_name)

    query = " ".join(tok for tok in parts if tok).strip()
    return query or (p.category or "室内物品")


def _extract_ikea_keyword(query: str, category: str = "") -> str:
    """Extract a short 2-6 char Chinese home-furnishing noun for IKEA China search."""
    for kw in (
        "玻璃门展示柜", "展示柜", "抽屉柜", "玄关柜", "书架", "搁板", "储物架", "办公椅", "转椅",
        "电脑桌", "工作台", "餐桌", "茶几", "单人床", "双人床", "沙发", "落地镜", "壁挂镜",
        "纱帘", "窗帘", "地垫", "地毯", "花盆", "盆栽", "毛毯", "晾衣架", "储物盒", "收纳盒", "相框",
    ):
        if kw in query:
            return kw
    zh_chunks = re.findall(r"[\u4e00-\u9fff]{2,8}", query)
    if zh_chunks:
        return zh_chunks[-1]
    return category or query


def _looks_like_home_furnishing(query: str, asset_class: str = "", category: str = "") -> bool:
    if asset_class in {"furniture", "decor"}:
        return True
    blob = f"{query} {category}".lower()
    return any(k in blob for k in _FURNITURE_HOME_HINTS)


def search_smzdm_prices(query: str, *, max_results: int = 8, timeout_s: float = 8.0) -> list[dict[str, Any]]:
    """Query SMZDM's official good-price JSON API (`api.smzdm.com/v1/list`)."""
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": _USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"})

    def _fetch(q_str: str) -> list[dict[str, Any]]:
        try:
            r = s.get(
                "https://api.smzdm.com/v1/list",
                params={"keyword": q_str, "type": "good_price", "limit": 16},
                timeout=timeout_s,
            )
            if r.status_code != 200:
                return []
            rows = r.json().get("data", {}).get("rows", [])
        except Exception:
            return []

        out: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            title = str(row.get("article_title") or "").strip()
            if not title or _is_accessory_mismatch(query, title):
                continue
            price_raw = str(row.get("article_price") or "").strip()
            price = _extract_smzdm_article_price(price_raw)
            if price is None:
                continue
            mall = str(row.get("article_mall") or "").strip()
            source = f"什么值得买·{mall}" if mall else "什么值得买"
            url = str(row.get("article_url") or "").strip() or None
            out.append(
                {
                    "title": title[:120],
                    "price": price,
                    "currency": "CNY",
                    "url": url,
                    "source": source,
                    "snippet": price_raw[:120],
                }
            )
            if len(out) >= max_results:
                break
        return out

    hits = _fetch(query)
    if len(hits) < 2:
        # Try concise brand+model ASCII prefix (e.g. 'Bambu Lab H2S 3D打印机' -> 'Bambu Lab H2S')
        m_bm = re.match(r"^([A-Za-z0-9][A-Za-z0-9\-\s]{2,28})\s+[\u4e00-\u9fff]", query)
        if m_bm:
            bm = m_bm.group(1).strip()
            if len(bm) >= 4:
                hits.extend(_fetch(bm))
    if len(hits) < 2:
        # Try removing redundant size token or simplifying adjectives (e.g. 'Dell 15.6寸 笔记本电脑' -> '戴尔 笔记本电脑')
        alt = _simplify_zh_query(re.sub(r"\b\d+(?:\.\d+)?\s*(?:英?寸|cm|mm|L)\b", "", query, flags=re.I)).strip()
        for en_b, zh_aliases in _BRAND_ZH_ALIASES.items():
            if alt.lower().startswith(en_b) and zh_aliases:
                alt_zh = zh_aliases[0] + alt[len(en_b):]
                hits.extend(_fetch(alt_zh.strip()))
                break
        if len(hits) < 2 and alt and alt != query:
            hits.extend(_fetch(alt))
    return hits[:max_results]


def search_suning_prices(query: str, *, max_results: int = 6, timeout_s: float = 8.0) -> list[dict[str, Any]]:
    """Query Suning's public product search + live JSONP price endpoint (`ds.suning.cn`)."""
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": _USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"})

    # Prefer Chinese brand alias for Suning recall (e.g. Dell -> 戴尔)
    sn_q = query
    for en_b, zh_aliases in _BRAND_ZH_ALIASES.items():
        if sn_q.lower().startswith(en_b) and zh_aliases:
            sn_q = zh_aliases[0] + sn_q[len(en_b):]
            break

    try:
        r = s.get("https://search.suning.com/" + quote(sn_q) + "/", timeout=timeout_s)
        if r.status_code != 200 or len(r.text) < 2000:
            return []
    except Exception:
        return []

    items: list[tuple[str, str, str, str]] = []
    seen_skus: set[tuple[str, str]] = set()
    for m in re.finditer(r'<li[^>]+id="(\d{10})-(\d{9,18})"[^>]*>(.*?)</li>', r.text, re.S):
        vend, sku, blk = m.group(1), m.group(2), m.group(3)
        if (vend, sku) in seen_skus:
            continue
        seen_skus.add((vend, sku))
        m_t = re.search(r'class="title-selling-point"[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not m_t:
            continue
        href = htmllib.unescape(m_t.group(1))
        if href.startswith("//"):
            href = "https:" + href
        title = re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", "", m_t.group(2)))).strip()
        if not title or _is_accessory_mismatch(query, title):
            continue
        items.append((vend, sku, title, href))
        if len(items) >= max_results + 2:
            break

    if not items:
        return []

    # Suning ds API format: self-operated (0000000000) uses `__0000000000`, 3P vendors use `__2_<vend>`
    parts = [
        f"{sku.zfill(18)}__{vend}" if vend == "0000000000" else f"{sku.zfill(18)}__2_{vend}"
        for vend, sku, _, _ in items
    ]
    prices_map: dict[str, tuple[float, str]] = {}
    try:
        r_p = s.get(
            f"https://ds.suning.cn/ds/generalForTile/{','.join(parts)}-025-2-0000000000-1--ds0000000000000.jsonp",
            timeout=timeout_s,
        )
        m_j = re.search(r"ds0000000000000\((.*)\)", r_p.text, re.S)
        if m_j:
            for rec in json.loads(m_j.group(1)).get("rs", []):
                code = str(rec.get("cmmdtyCode") or "").lstrip("0")
                pr_raw = rec.get("price") or rec.get("singlePrice")
                if not pr_raw:
                    continue
                try:
                    pr = round(float(pr_raw), 2)
                except (TypeError, ValueError):
                    continue
                if pr >= 5.0:
                    vname = str(rec.get("vendorName") or "").strip() or "苏宁易购"
                    prices_map[code] = (pr, vname)
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for _, sku, title, href in items:
        rec = prices_map.get(sku.lstrip("0"))
        if rec is None:
            continue
        pr, vname = rec
        out.append(
            {
                "title": title[:120],
                "price": pr,
                "currency": "CNY",
                "url": href,
                "source": vname,
                "snippet": f"{vname} 实时在售价",
            }
        )
        if len(out) >= max_results:
            break
    return out


def search_ikea_cn_prices(query: str, *, category: str = "", max_results: int = 5, timeout_s: float = 8.0) -> list[dict[str, Any]]:
    """Query IKEA China's public product search JSON endpoint for home/furniture reference prices."""
    kw = _extract_ikea_keyword(query, category=category)
    if not kw:
        return []
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": _USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"})
    url = f"https://sik.search.blue.cdtapps.com/cn/zh/search-result-page?q={quote(kw)}&size={max_results}&types=PRODUCT"
    try:
        r = s.get(url, timeout=timeout_s)
        if r.status_code != 200:
            return []
        data = r.json()
    except Exception:
        return []

    items = (
        data.get("searchResultPage", {})
        .get("products", {})
        .get("main", {})
        .get("items", [])
    )
    out: list[dict[str, Any]] = []
    for it in items:
        prod = it.get("product") if isinstance(it, dict) else None
        if not isinstance(prod, dict):
            continue
        price_raw = (prod.get("salesPrice") or {}).get("numeral")
        try:
            price = round(float(price_raw), 2)
        except (TypeError, ValueError):
            continue
        if price < 5.0:
            continue
        name = str(prod.get("name") or "").strip()
        tname = str(prod.get("typeName") or "").strip()
        meas = str(prod.get("itemMeasureReferenceText") or "").strip()
        title = " ".join(x for x in (name, tname, meas) if x).strip()
        pip_url = str(prod.get("pipUrl") or "").strip()
        out.append(
            {
                "title": f"IKEA {title}"[:120],
                "price": price,
                "currency": "CNY",
                "url": pip_url or None,
                "source": "宜家中国",
                "snippet": f"宜家官方在售价 · {tname} {meas}".strip(),
            }
        )
        if len(out) >= max_results:
            break
    return out


def _filter_brand_relevance(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """When query names a known brand, prefer candidates whose title actually matches that brand."""
    q_low = query.lower()
    expected_tokens: list[str] = []
    for en_b, zh_aliases in _BRAND_ZH_ALIASES.items():
        if en_b in q_low or any(z in query for z in zh_aliases):
            expected_tokens.append(en_b)
            expected_tokens.extend(z.lower() for z in zh_aliases)
    if not expected_tokens:
        return candidates
    matched = [
        c for c in candidates
        if any(tok in str(c.get("title") or "").lower() for tok in expected_tokens)
    ]
    return matched if matched else candidates


def _filter_price_outliers(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject extreme accessory/typo outliers when >= 3 candidates exist."""
    if len(candidates) < 3:
        return candidates
    prices = [float(c["price"]) for c in candidates]
    med = statistics.median(prices)
    if med <= 0:
        return candidates
    filtered = [c for c in candidates if 0.18 * med <= float(c["price"]) <= 4.0 * med]
    return filtered if len(filtered) >= 2 else candidates


def search_online_prices(
    query: str,
    *,
    asset_class: str = "",
    category: str = "",
    max_results: int = 10,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Run live multi-source online price lookup and aggregate into a grounded CNY range."""
    q = query.strip()
    if not q:
        raise ValueError("Search query cannot be empty")

    use_ikea = _looks_like_home_furnishing(q, asset_class=asset_class, category=category)
    raw_candidates: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_smzdm = pool.submit(search_smzdm_prices, q, max_results=6, timeout_s=timeout_s)
        f_suning = pool.submit(search_suning_prices, q, max_results=5, timeout_s=timeout_s)
        f_ikea = pool.submit(search_ikea_cn_prices, q, category=category, max_results=5, timeout_s=timeout_s) if use_ikea else None

        # Order: for furniture prefer IKEA first then SMZDM/Suning; otherwise SMZDM + Suning first
        if use_ikea and f_ikea is not None:
            raw_candidates.extend(f_ikea.result())
            raw_candidates.extend(f_smzdm.result())
            raw_candidates.extend(f_suning.result())
        else:
            raw_candidates.extend(f_smzdm.result())
            raw_candidates.extend(f_suning.result())

    # Deduplicate by (url or title, price)
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    for c in raw_candidates:
        key = (str(c.get("url") or c.get("title") or "").strip(), float(c["price"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)

    brand_filtered = _filter_brand_relevance(q, deduped)
    cleaned = _filter_price_outliers(brand_filtered)[:max_results]
    prices_sorted = sorted(float(c["price"]) for c in cleaned)

    summary: dict[str, Any] | None = None
    if prices_sorted:
        n = len(prices_sorted)
        med = round(statistics.median(prices_sorted), 2)
        if n >= 4:
            lo = round(prices_sorted[max(0, int(0.2 * (n - 1)))], 2)
            hi = round(prices_sorted[min(n - 1, int(math.ceil(0.8 * (n - 1))))], 2)
        else:
            lo = round(prices_sorted[0], 2)
            hi = round(prices_sorted[-1], 2)
        summary = {
            "count": n,
            "low": lo,
            "median": med,
            "high": hi,
            "resale_low": round(lo * 0.40, 2),
            "resale_high": round(hi * 0.65, 2),
            "sources": sorted({str(c.get("source") or "") for c in cleaned if c.get("source")}),
        }

    validated_cands = []
    for c in cleaned:
        pmc = PriceMatchCandidate(
            title=str(c["title"]),
            price=float(c["price"]),
            currency=str(c.get("currency") or "CNY"),
            url=c.get("url"),
            source=c.get("source"),
        )
        item = pmc.model_dump(mode="json")
        item["snippet"] = c.get("snippet") or ""
        validated_cands.append(item)

    return {
        "ok": True,
        "query": q,
        "currency": "CNY",
        "candidates": validated_cands,
        "summary": summary,
        "quick_links": {
            "jd": f"https://search.jd.com/Search?keyword={quote(q)}",
            "smzdm": f"https://search.smzdm.com/?c=home&s={quote(q)}",
            "taobao": f"https://s.taobao.com/search?q={quote(q)}",
        },
    }
