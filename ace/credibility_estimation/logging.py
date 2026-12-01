from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from ace.credibility_estimation.messages import ToolCall, ToolResult, Usage
from ace.credibility_estimation.providers.base import ProviderResponse
from ace.credibility_estimation.serialization import to_jsonable

PROMPT_PREVIEW_LEN = 20


def shorten_prompt(text: Any) -> Any:
    if isinstance(text, str) and len(text) > PROMPT_PREVIEW_LEN:
        return text[:PROMPT_PREVIEW_LEN] + "..."
    return text


def shorten_prompts_in_messages(messages: Any) -> Any:
    if not isinstance(messages, list):
        return messages
    result = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            m = {**m, "content": shorten_prompt(m.get("content"))}
        result.append(m)
    return result


class RunLog:
    def __init__(self, run_id: str, path: Path) -> None:
        self.run_id = run_id
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def log(self, event: str, /, **fields: Any) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **{k: to_jsonable(v) for k, v in fields.items()},
        }
        with self._lock:
            self._file.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n\n")
            self._file.flush()

    def run_start(self, *, prompt: str | None, system: str | None) -> None:
        self.log("run_start", prompt=prompt, system=system)

    def iteration_start(self, *, iteration: int) -> None:
        self.log("iteration_start", iteration=iteration)

    def request(
        self,
        *,
        iteration: int,
        provider: str,
        model: str,
        system: str | None,
        messages: Any,
        tools: list[str],
    ) -> None:
        self.log(
            "request",
            iteration=iteration,
            provider=provider,
            model=model,
            system=shorten_prompt(system),
            messages=shorten_prompts_in_messages(to_jsonable(messages)),
            tools=tools,
        )

    def response(
        self,
        *,
        iteration: int,
        response: ProviderResponse,
        latency_ms: float | None = None,
    ) -> None:
        self.log(
            "response",
            iteration=iteration,
            response=response,
            latency_ms=latency_ms,
        )

    def tool_call(
        self,
        *,
        iteration: int,
        call: ToolCall,
    ) -> None:
        self.log("tool_call", iteration=iteration, call=call)

    def tool_result(
        self,
        *,
        iteration: int,
        result: ToolResult,
        duration_ms: float,
    ) -> None:
        self.log(
            "tool_result",
            iteration=iteration,
            result=result,
            duration_ms=duration_ms,
        )

    def finish(self, *, iterations: int, final_text: str | None, usage: Usage) -> None:
        self.log(
            "finish",
            iterations=iterations,
            final_text=final_text,
            usage=usage,
        )

    def telemetry(self, *, telemetry: Any) -> None:
        self.log("telemetry", telemetry=telemetry)

    def error(self, *, message: str, where: str) -> None:
        self.log("error", message=message, where=where)

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AgentLogger:
    """Factory for :class:`RunLog`s rooted at a directory.

    Layout:: ``<log_dir>/<YYYY-MM-DD>/<run_id>.jsonl``.
    """

    def __init__(self, log_dir: Path | str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def open_run(self, run_id: str | None = None) -> RunLog:
        run_id = run_id or uuid.uuid4().hex
        day_dir = self.log_dir / date.today().isoformat()
        return RunLog(run_id=run_id, path=day_dir / f"{run_id}.jsonl")


def read_log(path: Path | str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    decoder = json.JSONDecoder()
    records: list[dict] = []
    pos = 0
    while pos < len(text):
        obj, end = decoder.raw_decode(text, pos)
        records.append(obj)
        pos = end
        while pos < len(text) and text[pos] in " \t\n\r":
            pos += 1
    return records
