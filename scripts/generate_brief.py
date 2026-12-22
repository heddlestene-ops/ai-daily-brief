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
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def clean_html(raw_html: str, max_len: int = 380) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len] + ("..." if len(text) > max_len else "")


def fetch_channel_candidates(channel_cfg: dict) -> list[dict]:
    lookback_hours = int(channel_cfg.get("lookback_hours", 36))
    now_utc = datetime.now(timezone.utc).timestamp()
    cutoff_ts = now_utc - lookback_hours * 3600

    recent_items = []
    fallback_items = []
    seen_urls = set()

    for feed_cfg in channel_cfg.get("feeds", []):
        feed_name = feed_cfg["name"]
        url = feed_cfg["url"]
        lang = feed_cfg.get("lang", "EN")
        limit = int(feed_cfg.get("limit", 5))

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as e:
            print(f"[WARN] [{channel_cfg['id']}] 拉取失败 {feed_name}: {e}")
            continue

        count = 0
        for entry in parsed.entries:
            link = (entry.get("link") or entry.get("id") or "").strip()
            title = (entry.get("title") or "").strip()
            if not link or not title or link in seen_urls:
                continue
            if not link.startswith(("http://", "https://")):
                continue

            # Google News 条目自动提取原始媒体名称
            source_name = feed_name
            raw_source = entry.get("source")
            if feed_name.startswith("Google News") and isinstance(raw_source, dict):
                real_src = (raw_source.get("title") or "").strip()
                if real_src:
                    source_name = real_src

            time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
            ts = calendar.timegm(time_struct) if time_struct else now_utc

            raw_summary = entry.get("summary") or ""
            if not raw_summary and entry.get("content"):
                raw_summary = entry["content"][0].get("value", "")
            summary = clean_html(raw_summary)

            item = {
                "source": source_name,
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
            elif len(fallback_items) < 25:
                fallback_items.append(item)

            if count >= limit:
                break

    min_needed = int(channel_cfg.get("min_items", 5)) + 3
    candidates = (
        recent_items
        if len(recent_items) >= min_needed
        else (recent_items + fallback_items)
    )
    candidates.sort(key=lambda x: x["ts"], reverse=True)
    return candidates[:40]


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型未返回有效 JSON：\n{text[:500]}")
    return json.loads(cleaned[start : end + 1])


def summarize_channel(
    client: OpenAI, model: str, channel_cfg: dict, candidates: list[dict], today_str: str
) -> dict:
    categories = channel_cfg.get("categories", ["综合动态"])
    cat_str = " | ".join(categories)
    min_items = int(channel_cfg.get("min_items", 5))
    max_items = int(channel_cfg.get("max_items", 8))
    editor_note = channel_cfg.get("editor_note", "你是一位专业、克制的中文早报主编。")

    numbered_lines = []
    id_map = {}
    for idx, item in enumerate(candidates, start=1):
        id_map[idx] = item
        numbered_lines.append(
            f"[{idx}] 来源:{item['source']}({item['lang']}) | 标题:{item['title']} | 摘要:{item['summary']}"
        )
    news_blob = "\n".join(numbered_lines)

    system_prompt = (
        f"{editor_note}\n"
        "硬性约束：\n"
        "1. 只能依据给定候选项的事实进行中文总结，严禁编造任何数据、比分、选手、版本号或未提及的细节。\n"
        "2. 如果多个候选项报道的是同一事件，必须合并为一条，并在 source_ids 中列出所有对应编号。\n"
        "3. 如果候选列表中符合本频道定位的高质量条目不足，宁缺毋滥，不要强行凑数。"
    )

    user_prompt = f"""今天是 {today_str}，当前频道为【{channel_cfg['name']}】。
请从以下 {len(candidates)} 条候选资讯中，精选 {min_items} 到 {max_items} 条最具价值的动态，并严格按下方 JSON 结构输出（不要输出任何额外解释文字）：

{{
  "top3": [
    "本频道今日最值得关注的动态 1（一句话，35字以内）",
    "本频道今日最值得关注的动态 2（一句话，35字以内）",
    "本频道今日最值得关注的动态 3（一句话，35字以内）"
  ],
  "items": [
    {{
      "category": "必须从 {cat_str} 中精确选一个",
      "title": "精准的中文标题（客观凝练，拒绝标题党）",
      "summary": "70-120字中文客观摘要，说清楚发生了什么及其看点",
      "highlights": [
        "关键事实、数据或细节 1",
        "关键事实、数据或细节 2"
      ],
      "source_ids": [1, 3]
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
        print(f"[INFO] [{channel_cfg['id']}] 自动降级（不使用 response_format）: {e}")
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
        )

    raw_content = resp.choices[0].message.content or ""
    parsed = extract_json(raw_content)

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

        cat = str(entry.get("category", "")).strip()
        if cat not in categories:
            cat = categories[0]

        verified_items.append(
            {
                "category": cat,
                "title": str(entry.get("title", "")).strip(),
                "summary": str(entry.get("summary", "")).strip(),
                "highlights": [
                    str(h).strip()
                    for h in entry.get("highlights", [])
                    if str(h).strip()
                ][:3],
                "sources": sources,
            }
        )

    return {
        "id": channel_cfg["id"],
        "name": channel_cfg["name"],
        "icon": channel_cfg.get("icon", "📰"),
        "scanned_count": len(candidates),
        "top3": [str(t).strip() for t in parsed.get("top3", []) if str(t).strip()][:3],
        "items": verified_items,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    config = yaml.safe_load((root / "feeds.yaml").read_text(encoding="utf-8"))
    channels_cfg = config.get("channels", [])
    if not channels_cfg:
        raise RuntimeError("feeds.yaml 中未找到 channels 配置")

    api_key = os.environ["OPENAI_API_KEY"].strip()
    base_url = (
        os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    ).strip()
    base_url = re.sub(r"/chat/completions/?$", "", base_url)
    model = (os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()

    client = OpenAI(api_key=api_key, base_url=base_url)
    today_str = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")

    channels_out = []
    for ch_cfg in channels_cfg:
        ch_id = ch_cfg["id"]
        print(f"\n[INFO] 开始处理频道：{ch_cfg['name']} ({ch_id})")
        candidates = fetch_channel_candidates(ch_cfg)
        if not candidates:
            print(f"[WARN] 频道 {ch_id} 未抓取到候选条目，跳过")
            continue

        print(f"[INFO] [{ch_id}] 抓取完成，共 {len(candidates)} 条候选，调用模型总结中...")
        try:
            ch_result = summarize_channel(client, model, ch_cfg, candidates, today_str)
            if ch_result["items"]:
                channels_out.append(ch_result)
                print(f"[OK] [{ch_id}] 生成完成，共 {len(ch_result['items'])} 条")
            else:
                print(f"[WARN] [{ch_id}] 模型未输出有效条目")
        except Exception as e:
            print(f"[ERROR] [{ch_id}] 总结失败（不影响其他频道）: {e}")

    if not channels_out:
        raise RuntimeError("所有频道均未生成有效内容，请检查 API 配置或日志")

    brief = {
        "date": today_str,
        "generated_at": datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M"),
        "channels": channels_out,
    }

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
    print(f"\n[DONE] 多频道早报已写入：{daily_file}（共 {len(channels_out)} 个频道）")


if __name__ == "__main__":
    main()
