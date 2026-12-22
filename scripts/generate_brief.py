import calendar
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser
import requests
import yaml
from bs4 import BeautifulSoup
from openai import OpenAI

BEIJING_TZ = timezone(timedelta(hours=8))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AIDailyBriefBot/1.0; +https://github.com)"
}


def clean_html(raw_html: str, max_len: int = 420) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len] + ("..." if len(text) > max_len else "")


def fetch_candidates(feeds_path: Path, lookback_hours: int = 36) -> list[dict]:
    config = yaml.safe_load(feeds_path.read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc).timestamp()
    cutoff_ts = now_utc - lookback_hours * 3600

    recent_items = []
    fallback_items = []
    seen_urls = set()

    for feed_cfg in config.get("feeds", []):
        name = feed_cfg["name"]
        url = feed_cfg["url"]
        lang = feed_cfg.get("lang", "EN")
        limit = int(feed_cfg.get("limit", 5))

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as e:
            print(f"[WARN] 拉取失败 {name}: {e}")
            continue

        count = 0
        for entry in parsed.entries:
            link = (entry.get("link") or entry.get("id") or "").strip()
            title = (entry.get("title") or "").strip()
            if not link or not title or link in seen_urls:
                continue
            if not link.startswith(("http://", "https://")):
                continue

            time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
            ts = calendar.timegm(time_struct) if time_struct else now_utc

            raw_summary = entry.get("summary") or ""
            if not raw_summary and entry.get("content"):
                raw_summary = entry["content"][0].get("value", "")
            summary = clean_html(raw_summary)

            item = {
                "source": name,
                "lang": lang,
                "title": title,
                "url": link,
                "summary": summary,
                "ts": ts,
            }

            seen_urls.add(link)
            if ts >= cutoff_ts:
                recent_items.append(item)
                count += 1
            elif len(fallback_items) < 30:
                fallback_items.append(item)

            if count >= limit:
                break

    # 如果过去 36 小时内容偏少（比如周末），自动用较新的条目补足
    candidates = recent_items if len(recent_items) >= 10 else (recent_items + fallback_items)
    candidates.sort(key=lambda x: x["ts"], reverse=True)
    return candidates[:45]


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型未返回有效 JSON：\n{text[:500]}")
    return json.loads(cleaned[start : end + 1])


def generate_brief(candidates: list[dict], today_str: str) -> dict:
    api_key = os.environ["OPENAI_API_KEY"].strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    base_url = re.sub(r"/chat/completions/?$", "", base_url)
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()

    client = OpenAI(api_key=api_key, base_url=base_url)

    numbered_lines = []
    id_map = {}
    for idx, item in enumerate(candidates, start=1):
        id_map[idx] = item
        numbered_lines.append(
            f"[{idx}] 来源:{item['source']}({item['lang']}) | 标题:{item['title']} | 摘要:{item['summary']}"
        )
    news_blob = "\n".join(numbered_lines)

    system_prompt = (
        "你是一位专业、克制的 AI 与科技前沿早报主编。"
        "你的任务是从候选资讯中去重、剔除广告软文和低价值水文，提炼出高信噪比的中文早报。"
        "硬性约束：只能依据给定候选项的事实总结，严禁编造任何数据、版本号或细节；"
        "如果多个候选项报道的是同一事件，必须合并为一条，并在 source_ids 中列出所有对应编号。"
    )

    user_prompt = f"""今天是 {today_str}。请从以下 {len(candidates)} 条候选资讯中，精选 8 到 12 条最具价值的 AI 与科技前沿动态，并严格按照下方 JSON 结构输出（不要输出任何额外说明文字）：

{{
  "top3": [
    "今日最值得关注的 3 件事之一（一句话，35字以内）",
    "今日最值得关注的 3 件事之二（一句话，35字以内）",
    "今日最值得关注的 3 件事之三（一句话，35字以内）"
  ],
  "items": [
    {{
      "category": "模型发布 | 开源与工具 | 行业与商业 | 深度观察 四选一",
      "title": "精准的中文标题（客观凝练，拒绝标题党）",
      "summary": "80-120字中文客观摘要，说清楚发生了什么及其意义",
      "highlights": [
        "关键事实或核心参数 1",
        "关键事实或核心参数 2"
      ],
      "source_ids": [1, 4]
    }}
  ]
}}

候选资讯列表：
{news_blob}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        print(f"[INFO] 接口不支持 response_format，自动降级重试: {e}")
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
        )

    raw_content = resp.choices[0].message.content or ""
    parsed = extract_json(raw_content)

    # 用原始真实链接回填 source_ids，彻底杜绝幻觉链接
    verified_items = []
    for entry in parsed.get("items", []):
        sources = []
        seen = set()
        for sid in entry.get("source_ids", []):
            try:
                src = id_map.get(int(sid))
            except (TypeError, ValueError):
                src = None
            if src and src["url"] not in seen:
                seen.add(src["url"])
                sources.append(
                    {
                        "name": src["source"],
                        "url": src["url"],
                        "lang": src["lang"],
                    }
                )
        if not sources:
            continue
        verified_items.append(
            {
                "category": entry.get("category", "行业与商业"),
                "title": entry.get("title", "").strip(),
                "summary": entry.get("summary", "").strip(),
                "highlights": [h.strip() for h in entry.get("highlights", []) if str(h).strip()][:3],
                "sources": sources,
            }
        )

    return {
        "date": today_str,
        "generated_at": datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M"),
        "scanned_count": len(candidates),
        "top3": parsed.get("top3", [])[:3],
        "items": verified_items,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    today_str = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")
    candidates = fetch_candidates(root / "feeds.yaml")
    if not candidates:
        raise RuntimeError("未能抓取到任何候选资讯，请检查网络或 feeds.yaml")

    print(f"[INFO] 抓取完成，共 {len(candidates)} 条候选资讯，开始调用模型总结...")
    brief = generate_brief(candidates, today_str)
    if not brief["items"]:
        raise RuntimeError("模型未生成有效早报条目")

    daily_file = data_dir / f"{today_str}.json"
    daily_file.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    index_file = data_dir / "index.json"
    dates = []
    if index_file.exists():
        try:
            dates = json.loads(index_file.read_text(encoding="utf-8"))
        except Exception:
            dates = []
    if today_str not in dates:
        dates.append(today_str)
    dates = sorted(set(dates), reverse=True)
    index_file.write_text(
        json.dumps(dates, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] 早报已生成：{daily_file}（共 {len(brief['items'])} 条）")


if __name__ == "__main__":
    main()
