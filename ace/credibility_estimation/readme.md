# credibility_estimation

Async agent framework and the rating methods built on it. Plug in a provider
(Gemini, Anthropic or OpenAI), register your `Tool`s, point it at the prompt
folder, and `await agent.run(...)`. Every run gets its own JSONL log.

## Layout

```
credibility_estimation/
├── agent.py           # Agent + AgentResult — the loop
├── messages.py        # Message / ToolCall / ToolResult / Usage / Role
├── providers/
│   ├── base.py        # LLMProvider ABC + ProviderConfig + ProviderResponse
│   ├── gemini.py      # GeminiProvider (google-genai async client)
│   ├── anthropic.py   # AnthropicProvider (anthropic async client, Messages API)
│   ├── openai.py      # OpenAIProvider (openai async client, Responses API)
│   └── registry.py    # ProviderName + build_provider(name, config)
├── tools/
│   ├── base.py        # Tool ABC + ToolRegistry
│   ├── adapters.py    # canonical schema → Gemini / Anthropic / OpenAI tool schemas
│   ├── web_search.py  # WebSearchTool: Google via Serper, through scrapeMM
│   └── url_fetch.py   # UrlFetchTool: a page's main content, through scrapeMM
├── methods/
│   ├── registry.py    # MethodName + build_method: the config keys of every method
│   ├── multistage/    # five sub-agents per target, aggregated (mean or regression)
│   └── baselines/     # ad-hoc and prompt-only agents
├── prompts/
│   ├── loader.py      # PromptLoader (Jinja2, StrictUndefined)
│   └── templates/*.md # every sub-agent's and baseline's system / user prompt
├── telemetry.py       # Telemetry: tokens, cost, tool calls per run
├── logging.py         # AgentLogger + RunLog (per-run JSONL)
└── errors.py
```

## Quickstart

```python
import asyncio
from pydantic import BaseModel
from ace.credibility_estimation import (
    Agent, AgentLogger, GeminiProvider, ProviderConfig,
    PromptLoader, Tool,
)


class SearchArgs(BaseModel):
    query: str


class WebSearch(Tool):
    name = "web_search"
    description = "Look up information on the public web."
    Args = SearchArgs

    async def _run(self, args: SearchArgs):
        return {"results": [...]}   # call your search backend here


async def main():
    loader = PromptLoader("my_prompts")      # a folder of Jinja2 *.md templates
    system = loader.render("credibility_estimator", claim="The earth is flat.")

    agent = Agent(
        provider=GeminiProvider(ProviderConfig(model="gemini-2.5-pro")),
        system_prompt=system,
        tools=[WebSearch()],
        logger=AgentLogger("./logs"),
        max_iterations=5,
    )
    result = await agent.run("Estimate the credibility of the claim above.")
    print(result.final_text)
    print("log:", result.log_path)


asyncio.run(main())
```

## Providers

| key         | class               | SDK / API                       | API key env        |
|-------------|---------------------|---------------------------------|--------------------|
| `gemini`    | `GeminiProvider`    | `google-genai`, generate_content| `GEMINI_API_KEY`   |
| `anthropic` | `AnthropicProvider` | `anthropic`, Messages API       | `ANTHROPIC_API_KEY`|
| `openai`    | `OpenAIProvider`    | `openai`, Responses API         | `OPENAI_API_KEY`   |

Pick one by key from a config (`provider.name` in the experiment / rating
apps) or directly:

```python
from ace.credibility_estimation import ProviderConfig, build_provider

provider = build_provider(
    name="anthropic",
    config=ProviderConfig(
        model="claude-sonnet-5",
        temperature=None,                       # Claude 4.7+ / Sonnet 5 and OpenAI
                                                # reasoning models reject sampling params
        max_output_tokens=16000,                # Anthropic requires max_tokens; default 16000
        extra={"thinking": {"type": "adaptive"}},  # forwarded verbatim to the SDK
    ),
)
```

Every provider also exposes factories for its server-side tools, passed as
`builtin_tools=[...]` to the constructor: `GeminiProvider.google_search()`,
`AnthropicProvider.web_search()` / `web_fetch()`, `OpenAIProvider.web_search()`.
Search queries and cited URLs from these show up in
`ProviderResponse.grounding`.

Usage accounting is normalised across providers: `Usage.input_tokens` is the
whole prompt (`cached_tokens` is the cache-read subset), `output_tokens`
excludes reasoning where the API breaks it out (Gemini, OpenAI →
`thinking_tokens`); Anthropic bills thinking inside `output_tokens`.

## Adding a provider

Drop a new file under `providers/` that subclasses `LLMProvider`, register its
tool-schema adapter under `tools/adapters.py`, add it to `providers/registry.py`
and export it from `__init__.py`. No other module changes.

## Logging

`AgentLogger(log_dir)` creates `<log_dir>/<YYYY-MM-DD>/<run_id>.jsonl`. Each
line is one event: `iteration_start`, `request`, `response`, `tool_call`,
`tool_result`, `finish`, `error`. The file flushes after every write so it is
safe to tail.
