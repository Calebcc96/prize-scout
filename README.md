# Prize Scout

An AI agent that reads a contest page (and the official rules it points to) and answers one question:
**can a solo builder enter this for free, from anywhere, with an AI-assisted entry?**

Every model call, tool call and token count is traced with **Sentry Agent Tracing**.

## Run it
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...   # free key from Google AI Studio
export SENTRY_DSN=...       # from your Sentry project settings
python prize_scout.py --v1 $(cat contests.txt)   # the naive first version
python prize_scout.py      $(cat contests.txt)   # the improved version
```
Each run appends a line to `runs.jsonl` and sends a trace to Sentry.

## How it works
- `fetch_page` downloads a page and turns it into readable text.
- `find_rule_links` lists links that look like official rules, terms or FAQ pages.
- `submit_verdict` records the answer, with a direct quote of the AI-use rule.

The Gemini calls are traced automatically by Sentry's Google GenAI integration. The agent run and each
tool call are wrapped in `gen_ai.invoke_agent` and `gen_ai.execute_tool` spans.

Built with help from Claude (Anthropic).

## Results (real runs, gemini-3.8-flash, free tier)

Same three contests, naive v1 vs improved v2:

| Contest | v1 time | v2 time | v1 input tokens | v2 input tokens | v1 correct | v2 correct |
|---|---|---|---|---|---|---|
| DEV x Sentry challenge | 192.1s | 41.6s | 16,651 | 12,866 | 3/3 | 3/3 |
| DEV x Presage challenge | 240.8s | 77.4s | 19,656 | 15,212 | 3/3 | 3/3 |
| Twilio Voice AI hackathon | 191.4s | 89.0s | 24,029 | 8,251 | 0/2 | 1/2 |
| **Total** | **624s** | **208s** | **60,336** | **36,329** | **6/8** | **7/8** |

`expected.json` holds the answers I checked by hand. The free tier allows 20 requests a day per model, so each version could only check 3 to 4 contests a day.
