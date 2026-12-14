"""Prize Scout: an AI agent that reads a contest page and its rules, then
decides whether an AI-assisted entry is allowed, free, and open worldwide.

Every model call, tool call and token count is traced with Sentry Agent Tracing.

Usage:
  export GEMINI_API_KEY=...  SENTRY_DSN=...
  python prize_scout.py URL [URL ...]            # v2 (improved) agent
  python prize_scout.py --v1 URL [URL ...]       # v1 (naive) agent, for comparison
"""
from __future__ import annotations

import argparse
import logging
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
from html.parser import HTMLParser

import httpx
import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration
from google import genai
from google.genai import errors, types

MODEL = os.environ.get("PRIZE_SCOUT_MODEL", "")  # empty = pick the newest Flash model the key can use
AGENT_NAME = "prize-scout"
UA = "Mozilla/5.0 (compatible; PrizeScout/1.0; contest-rules research agent)"

# ---------------------------------------------------------------- HTML -> text
class _TextAndLinks(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self, base: str):
        super().__init__()
        self.base, self.parts, self.links, self._skip, self._href = base, [], [], 0, None
        self._atext = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._atext = []
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "a" and self._href:
            url = urllib.parse.urljoin(self.base, self._href)
            if url.startswith("http"):
                self.links.append((" ".join(self._atext).strip(), url))
            self._href = None

    def handle_data(self, data):
        if self._skip:
            return
        self.parts.append(data)
        if self._href is not None:
            self._atext.append(data.strip())

    def text(self):
        t = re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts))
        return re.sub(r"\n\s*\n+", "\n", t).strip()


_CACHE: dict[str, tuple[str, list]] = {}


def _get(url: str) -> tuple[int, str, list]:
    if url in _CACHE:
        return 200, *_CACHE[url]
    r = httpx.get(url, headers={"User-Agent": UA}, follow_redirects=True, timeout=25)
    p = _TextAndLinks(str(r.url))
    p.feed(r.text)
    if r.status_code == 200:
        _CACHE[url] = (p.text(), p.links)
    return r.status_code, p.text(), p.links


# ---------------------------------------------------------------- tools
RULE_WORDS = re.compile(r"rule|terms|eligib|faq|official|legal|conditions", re.I)


def fetch_page(url: str, mode: str) -> dict:
    status, text, links = _get(url)
    out = {"url": url, "http_status": status, "chars": len(text)}
    if mode == "v1":
        out["text"] = text  # naive: the whole page, every time
        return out
    # v2: the page text is trimmed to the parts that matter for eligibility
    keep = []
    for para in text.split("\n"):
        if re.search(r"prize|\$|usd|€|deadline|due|eligib|countr|resident|age|"
                     r"18|ai\b|artificial|generat|llm|tool|fee|free|rule|team|"
                     r"original|incorporat|void|submit|judg", para, re.I):
            keep.append(para.strip())
    trimmed = "\n".join(keep)[:9000]
    out["text"] = trimmed
    out["trimmed_from_chars"] = len(text)
    if len(text) < 600:
        out["warning"] = ("Very little text. The page is probably rendered by "
                          "JavaScript; try its rules/FAQ page or an API instead.")
    if re.search(r"incorporated by reference|official rules|govern", text, re.I):
        out["hint"] = ("This page defers to separate official rules. "
                       "Call find_rule_links and fetch them before deciding.")
    return out


def find_rule_links(url: str, mode: str) -> dict:
    _, _, links = _get(url)
    seen, hits = set(), []
    for label, href in links:
        if (RULE_WORDS.search(label) or RULE_WORDS.search(href)) and href not in seen:
            seen.add(href)
            hits.append({"label": label[:80], "url": href})
    return {"url": url, "rule_links": hits[:15]}


VERDICT_FIELDS = {
    "contest": "string", "prize_summary": "string", "deadline": "string",
    "free_to_enter": "string", "open_worldwide": "string",
    "excluded_regions": "string", "ai_assistance_allowed": "string",
    "ai_rule_quote": "string", "verdict": "string", "reason": "string",
}


def submit_verdict(**kw) -> dict:
    return {"accepted": True, **kw}


TOOL_DECLS = [
    types.FunctionDeclaration(
        name="fetch_page",
        description="Download a web page and return its readable text.",
        parameters=types.Schema(type="OBJECT", properties={
            "url": types.Schema(type="STRING")}, required=["url"])),
    types.FunctionDeclaration(
        name="find_rule_links",
        description="List links on a page that look like official rules, terms, FAQ or eligibility pages.",
        parameters=types.Schema(type="OBJECT", properties={
            "url": types.Schema(type="STRING")}, required=["url"])),
    types.FunctionDeclaration(
        name="submit_verdict",
        description="Submit the final verdict. Use yes/no/unclear for the yes-no fields, "
                    "and verdict = ENTER, SKIP or NEEDS_HUMAN.",
        parameters=types.Schema(type="OBJECT", properties={
            k: types.Schema(type="STRING") for k in VERDICT_FIELDS},
            required=list(VERDICT_FIELDS))),
]

SYSTEM_V1 = """You are Prize Scout. Given a contest URL, decide whether a solo
entrant can enter it online for free with an AI-assisted entry. Use the tools,
then call submit_verdict."""

SYSTEM_V2 = SYSTEM_V1 + """

Rules of thumb you learned the hard way:
- Challenge pages often say the official rules are "incorporated by reference".
  If so, find and read those rules before deciding eligibility.
- If a page returns almost no text it is JavaScript-rendered; do not guess from it.
- Only say AI assistance is allowed if you can quote text that says so.
  Silence in the rules is "unclear", never "yes".
- Stop as soon as you have quotes for: prize, deadline, fee, regions, AI use.
  Never fetch the same URL twice.
- verdict ENTER only if free, online, open to most countries and AI explicitly allowed."""


# ---------------------------------------------------------------- model helpers
def pick_model(client: genai.Client) -> str:
    """Use PRIZE_SCOUT_MODEL if set, else the newest stable 'flash' model."""
    if MODEL:
        return MODEL
    names = [m.name.split("/")[-1] for m in client.models.list()
             if "generateContent" in (m.supported_actions or [])]
    flash = sorted(n for n in names if "flash" in n and "lite" not in n
                   and "preview" not in n and "exp" not in n and "image" not in n
                   and "tts" not in n and "live" not in n and "audio" not in n)
    if not flash:
        raise SystemExit(f"No Flash model available to this key. Models: {names[:20]}")
    return flash[-1]


def generate_with_retry(client, model, contents, cfg, stats, attempts=4):
    """Free-tier keys hit 429/503 often. Each retry is visible in Sentry."""
    for i in range(attempts):
        try:
            return client.models.generate_content(model=model, contents=contents, config=cfg)
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code not in (429, 500, 503) or i == attempts - 1:
                raise
            wait = min(60, 5 * 2 ** i)
            stats["retries"] += 1
            with sentry_sdk.start_span(
                name=f"retry after {code}",
                attributes={"sentry.op": "prize_scout.backoff",
                            "http.response.status_code": code, "backoff.seconds": wait},
            ):
                time.sleep(wait)


# ---------------------------------------------------------------- agent loop
def run_agent(client: genai.Client, url: str, mode: str, model: str, max_steps: int = 8) -> dict:
    system = SYSTEM_V2 if mode == "v2" else SYSTEM_V1
    tools = [types.Tool(function_declarations=TOOL_DECLS)]
    cfg = types.GenerateContentConfig(system_instruction=system, tools=tools,
                                      temperature=0.2)
    if mode == "v2":
        # v1 traces: ~95% of each run was the model "thinking" (15-70s per chat span),
        # while all tools together took under 6s. LOW thinking halved latency in a test.
        try:
            cfg.thinking_config = types.ThinkingConfig(thinking_level="LOW")
        except Exception:  # older google-genai without thinking_level
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=512)
    contents = [types.Content(role="user", parts=[types.Part(text=f"Contest URL: {url}")])]
    stats = {"url": url, "mode": mode, "model_calls": 0, "tool_calls": 0,
             "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "retries": 0, "fetches": [], "errors": [],
             "model": model}
    t0 = time.time()
    verdict = None
    # one conversation id per contest, so all spans of a run group together in Sentry
    sentry_sdk.get_current_scope().set_conversation_id(
        f"{mode}-{hashlib.sha1(url.encode()).hexdigest()[:10]}")

    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": model,
            "gen_ai.provider.name": "gcp.gemini",
            "prize_scout.mode": mode,
            "prize_scout.contest_url": url,
        },
    ) as agent_span:
        for step in range(max_steps):
            resp = generate_with_retry(client, model, contents, cfg, stats)
            stats["model_calls"] += 1
            um = resp.usage_metadata
            if um:
                stats["input_tokens"] += um.prompt_token_count or 0
                stats["output_tokens"] += um.candidates_token_count or 0
                # thinking tokens are billed as output but are not in candidates_token_count
                stats["thinking_tokens"] += um.thoughts_token_count or 0
            cand = resp.candidates[0].content if resp.candidates else None
            if cand is None:
                stats["errors"].append("empty model response")
                break
            contents.append(cand)
            calls = [p.function_call for p in cand.parts or [] if p.function_call]
            if not calls:
                stats["errors"].append("model answered without calling submit_verdict")
                break
            replies = []
            for fc in calls:
                args = dict(fc.args or {})
                with sentry_sdk.start_span(
                    name=f"execute_tool {fc.name}",
                    attributes={
                        "sentry.op": "gen_ai.execute_tool",
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.agent.name": AGENT_NAME,
                        "gen_ai.tool.name": fc.name,
                        "gen_ai.tool.type": "function",
                        "gen_ai.tool.call.arguments": json.dumps(args)[:2000],
                    },
                ) as tool_span:
                    stats["tool_calls"] += 1
                    try:
                        if fc.name == "fetch_page":
                            if args["url"] in stats["fetches"]:
                                tool_span.set_attribute("prize_scout.duplicate_fetch", True)
                            stats["fetches"].append(args["url"])
                            result = fetch_page(args["url"], mode)
                        elif fc.name == "find_rule_links":
                            result = find_rule_links(args["url"], mode)
                        elif fc.name == "submit_verdict":
                            result = submit_verdict(**args)
                            verdict = args
                        else:
                            result = {"error": f"unknown tool {fc.name}"}
                    except Exception as e:  # tool failures go to the model and Sentry
                        sentry_sdk.capture_exception(e)
                        stats["errors"].append(f"{fc.name}: {type(e).__name__}: {e}")
                        result = {"error": f"{type(e).__name__}: {e}"}
                    payload = json.dumps(result)
                    tool_span.set_attribute("gen_ai.tool.call.result", payload[:2000])
                    tool_span.set_attribute("prize_scout.result_chars", len(payload))
                replies.append(types.Part.from_function_response(name=fc.name, response=result))
            contents.append(types.Content(role="user", parts=replies))
            if verdict:
                break
        else:
            stats["errors"].append(f"hit max_steps={max_steps} without a verdict")

        stats["seconds"] = round(time.time() - t0, 1)
        stats["verdict"] = verdict
        agent_span.set_attribute("gen_ai.usage.input_tokens", stats["input_tokens"])
        agent_span.set_attribute("gen_ai.usage.output_tokens",
                                 stats["output_tokens"] + stats["thinking_tokens"])
        agent_span.set_attribute("gen_ai.usage.output_tokens.reasoning", stats["thinking_tokens"])
        agent_span.set_attribute("gen_ai.usage.total_tokens",
                                 stats["input_tokens"] + stats["output_tokens"] + stats["thinking_tokens"])
        agent_span.set_attribute("prize_scout.verdict", (verdict or {}).get("verdict", "NONE"))
        agent_span.set_attribute("prize_scout.duplicate_fetches",
                                 len(stats["fetches"]) - len(set(stats["fetches"])))
    return stats


def score(stats: dict, expected: dict) -> None:
    """Compare the agent's verdict with answers I checked by hand (expected.json)."""
    exp = expected.get(stats["url"])
    v = stats.get("verdict") or {}
    if not exp:
        return
    checks = {k: str(v.get(k, "")).strip().lower().startswith(str(want).lower())
              for k, want in exp.items()}
    stats["correct_fields"] = sum(checks.values())
    stats["checked_fields"] = len(checks)
    stats["wrong"] = [k for k, ok in checks.items() if not ok]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--v1", action="store_true", help="run the naive first version")
    ap.add_argument("--log", default="runs.jsonl")
    ap.add_argument("--expected", default=os.path.join(os.path.dirname(__file__), "expected.json"))
    a = ap.parse_args(argv)
    mode = "v1" if a.v1 else "v2"
    sentry_sdk.init(
        dsn=os.environ.get("SENTRY_DSN"),
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},  # lets Sentry show prompts and tool outputs (public web pages only)
        release=f"prize-scout@{mode}",
        environment="contest-demo",
        integrations=[LoggingIntegration(level=logging.WARNING)],
        _experiments={"agent_setup_complete": True},
    )
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = pick_model(client)
    print(f"model: {model}")
    expected = json.load(open(a.expected)) if os.path.exists(a.expected) else {}
    for url in a.urls:
        _CACHE.clear()
        sentry_sdk.new_trace()  # one trace per contest, not one giant trace per batch
        try:
            s = run_agent(client, url, mode, model)
            score(s, expected)
        except Exception as e:
            sentry_sdk.capture_exception(e)
            s = {"url": url, "mode": mode, "fatal": f"{type(e).__name__}: {e}"}
        s["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(a.log, "a") as f:
            f.write(json.dumps(s) + "\n")
        v = (s.get("verdict") or {})
        print(f"[{mode}] {v.get('verdict', 'NO VERDICT'):11} {url}\n"
              f"      tokens in/out {s.get('input_tokens')}/{s.get('output_tokens')}  "
              f"model calls {s.get('model_calls')}  tools {s.get('tool_calls')}  "
              f"{s.get('seconds')}s  retries {s.get('retries')}  "
              f"correct {s.get('correct_fields', '-')}/{s.get('checked_fields', '-')} {s.get('wrong', '')}  "
              f"errors {s.get('errors') or s.get('fatal') or 'none'}\n"
              f"      AI allowed: {v.get('ai_assistance_allowed')}  quote: {str(v.get('ai_rule_quote'))[:120]}")
    sentry_sdk.flush(timeout=10)


if __name__ == "__main__":
    main()
