
*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

> **Disclosure:** this project, including the code and this write-up, was built with help from Claude, an AI assistant. That's allowed under this challenge's rules, and it fits the topic: the whole project is about which contests allow AI-assisted entries.

## What I Built

**Prize Scout** is a small Python agent that answers one question about any online contest:

> *Can a solo builder enter this for free, from anywhere, with an AI-assisted entry?*

You give it a contest URL. It reads the page, finds the official rules (which are usually on another page), and calls `submit_verdict` with:
- the prize, the deadline and the excluded regions
- whether AI assistance is allowed, **with a direct quote** from the rules
- a verdict: `ENTER`, `SKIP` or `NEEDS_HUMAN`

It has three tools (`fetch_page`, `find_rule_links`, `submit_verdict`) and runs on Gemini (`gemini-3.8-flash`, free tier) through the `google-genai` SDK.

I built it because I really was looking for contests to enter. Reading twenty rules pages by hand, each with "the Official Rules are incorporated by reference" somewhere at the bottom, gets old fast.

## Demo

A replay of the real console output from both runs:

![Prize Scout v1 and v2 runs](https://raw.githubusercontent.com/Calebcc96/prize-scout/main/docs/demo-runs.gif)

Try it yourself (you need a free Gemini key and a Sentry DSN):

```bash
git clone https://github.com/Calebcc96/prize-scout && cd prize-scout
pip install -r requirements.txt
export GEMINI_API_KEY=...  SENTRY_DSN=...
python prize_scout.py https://dev.to/challenges/sentry-2026-12-02
```

## Code

{% github Calebcc96/prize-scout %}

The core loop is about 100 lines. Each contest run is one `gen_ai.invoke_agent` span, and each tool call is a `gen_ai.execute_tool` span:

```python
with sentry_sdk.start_span(
    name=f"invoke_agent {AGENT_NAME}",
    attributes={
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.request.model": model,
    },
) as agent_span:
    for step in range(max_steps):
        resp = generate_with_retry(client, model, contents, cfg, stats)  # auto-traced chat span
        ...
        for fc in calls:
            with sentry_sdk.start_span(
                name=f"execute_tool {fc.name}",
                attributes={
                    "sentry.op": "gen_ai.execute_tool",
                    "gen_ai.tool.name": fc.name,
                    "gen_ai.tool.call.arguments": json.dumps(args)[:2000],
                },
            ) as tool_span:
                result = run_tool(fc.name, args)
                tool_span.set_attribute("gen_ai.tool.call.result", json.dumps(result)[:2000])
```

## How I Traced My Agent with Sentry

- **Model calls**: `sentry_sdk.init()` turns on the Google GenAI integration automatically, so every `generate_content` call becomes a `gen_ai.chat` span with the model, tokens, input and output. I wrote no code for this part.
- **Agent and tool spans**: added by hand, as shown above, using the `gen_ai.*` span conventions.
- **Backoff spans**: when Gemini returns 429 or 503, the retry wait becomes its own `prize_scout.backoff` span, so waiting shows up on the timeline.
- **Accuracy**: I checked five contests' rules by hand and saved the answers in `expected.json`. Every run records how many fields the agent got right.
- **One trace and one conversation id per contest**, so each run is easy to open on its own.

One gotcha: in `sentry-sdk` 3.x, `send_default_pii=True` raises `TypeError: Unknown option`. To record prompts and outputs, use `data_collection={"gen_ai": {"inputs": True, "outputs": True}}`.

## What the Traces Showed

I first ran a deliberately naive **v1** (a short system prompt, whole pages sent to the model) on real contest pages.

### 1. The model was the bottleneck, not my code

Checking the Sentry challenge alone took **3.2 minutes**. In the timeline, each `chat` span took **15 to 70 seconds**. All the tool calls together (three page fetches plus link extraction) took **under 6 seconds**.

![v1 trace timeline](https://raw.githubusercontent.com/Calebcc96/prize-scout/main/docs/v1-trace-timeline.jpg)

So caching or parallel fetching wouldn't have helped. Nearly all the time went to the model thinking.

### 2. Sentry saw failures my code never counted

My own stats for the v1 batch said **14 model calls**. The AI Agents dashboard said **30 LLM calls, with 17 errors**. Each 429 or 503 from Gemini ("This model is currently experiencing high demand") was a real failed `chat` span. My counter only counted the calls that succeeded.

![v1 agents dashboard](https://raw.githubusercontent.com/Calebcc96/prize-scout/main/docs/v1-agents-dashboard.jpg)

v1 also ran all five contests inside **one 13-minute trace**, which made them hard to compare.

### 3. Five contests used up the free daily quota

`gemini-3.8-flash` allows 20 requests a day on the free tier. v1 needed 4 to 5 calls per contest, plus the failed ones, and hit `429 RESOURCE_EXHAUSTED` on the fourth contest. The traces showed exactly where the budget went.

### 4. The scariest bug: "silence means yes"

On the two DEV challenges, whose rules plainly say "Use of AI is allowed", v1 scored **3/3**. On the Twilio hackathon it said **AI allowed: yes** and gave this as its quote:

> "Bring your own LLM. Twilio handles the voice..."

That line is about what you *build* with, not about using AI to *build* it. The rules don't say either way, so the right answer is "unclear". v1 scored **0/2** on that contest. The verdict sounded confident, and I only caught the mistake because the `submit_verdict` span shows the quote right next to it.

## The fixes (v2)

| What the traces showed | Fix in v2 |
|---|---|
| 15 to 70s chat spans | `thinking_level="LOW"` |
| Whole pages sent every time | trim each page to lines about prizes, eligibility, AI, fees and deadlines |
| "Silence means yes" | a system rule: answer "yes" only with a quote about *using AI*, otherwise "unclear" |
| Rules on another page | `fetch_page` adds a hint when a page says its rules are "incorporated by reference" |
| One 13-minute trace | `sentry_sdk.new_trace()` for each contest |

### v1 vs v2, same model, same three contests

| Contest | v1 time | v2 time | v1 input tokens | v2 input tokens | v1 correct | v2 correct |
|---|---|---|---|---|---|---|
| DEV x Sentry | 192.1s | **41.6s** | 16,651 | **12,866** | 3/3 | 3/3 |
| DEV x Presage | 240.8s | **77.4s** | 19,656 | **15,212** | 3/3 | 3/3 |
| Twilio Voice AI | 191.4s | **89.0s** | 24,029 | **8,251** | 0/2 | **1/2** |
| **Total** | 624s | **208s (-67%)** | 60,336 | **36,329 (-40%)** | 6/8 | **7/8** |

In the trace for the Sentry challenge, the successful `chat` spans dropped from 15 to 70 seconds each to **1.7 to 9.3 seconds**, and each contest now has its own trace:

![v2 trace timeline](https://raw.githubusercontent.com/Calebcc96/prize-scout/main/docs/v2-trace-timeline.jpg)

![v2 agents dashboard](https://raw.githubusercontent.com/Calebcc96/prize-scout/main/docs/v2-agents-dashboard.jpg)

## What's still wrong (honestly)

- **Twilio is still "yes".** v2 found a better quote: "Use the AI you already like. Starter kits are ready for OpenAI, Anthropic, and Google Gemini". It's still about which LLM your project uses, though, not about AI-assisted coding. You could argue either way, so v2 got the region field right but not this one.
- **Syntax Hacks came back `NEEDS_HUMAN`.** My hand-checked answer was `SKIP`, because the event is for students only. The agent noticed the student rule but wasn't sure enough to skip. That's a cautious miss, and I'll take it over a confident wrong answer.
- **Thinking tokens showed up as 0.** I added a `thoughts_token_count` counter, reported as `gen_ai.usage.output_tokens.reasoning`, but with `thinking_level="LOW"` this model reported none. I can't tell from here whether it skipped thinking or just didn't report it.
- The free quota ran out on contest 5 again (Kaggle). In that trace Sentry shows **8 failed chat spans** before the agent gave up.

## Bonus

The most useful thing Sentry showed me wasn't speed. It was **the gap between what my code thought happened and what really happened**: 14 calls versus 30, and an "AI allowed: yes" sitting next to a quote that didn't back it up. For an agent whose whole job is reading fine print, that gap is the bug.
