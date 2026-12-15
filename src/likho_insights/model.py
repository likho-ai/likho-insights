"""The language model behind one interface: Anthropic's Claude, a local model (Ollama or any
OpenAI-compatible server), a fake in tests. Nothing here decides *whether* text may leave; that is
the settings (a key, a URL) and the company's yes."""

import asyncio
import http.client
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Answer:
    """What a model said, as JSON already parsed, with what it cost."""

    data: dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0


class ModelError(Exception):
    """The model did not answer, or not with JSON. retryable: worth another try later."""

    def __init__(self, code: str, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class Model(Protocol):
    @property
    def name(self) -> str:
        """The registry name, e.g. anthropic/claude-sonnet-5-5."""
        ...

    async def ask(self, system: str, user: str, max_output_tokens: int) -> Answer: ...


class AnthropicModel:
    """Claude, through the Anthropic API, asked for a JSON object and nothing else."""

    def __init__(self, api_key: str, model: str, timeout_seconds: float, max_concurrent: int = 4) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=2)
        self._model = model
        self._slots = asyncio.Semaphore(max(max_concurrent, 1))

    @property
    def name(self) -> str:
        return f"anthropic/{self._model}"

    async def ask(self, system: str, user: str, max_output_tokens: int) -> Answer:
        from anthropic import APIConnectionError, APIStatusError, RateLimitError

        try:
            async with self._slots:
                response = await self._client.messages.create(
                    model=self._model,
                    max_tokens=max_output_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
        except RateLimitError as error:
            raise ModelError("model_error", f"The model is rate limited: {error}", retryable=True) from error
        except APIConnectionError as error:
            raise ModelError("model_error", f"The model could not be reached: {error}", retryable=True) from error
        except APIStatusError as error:
            retryable = error.status_code >= 500
            raise ModelError(
                "model_error", f"The model answered {error.status_code}: {error.message}", retryable
            ) from error
        text = "".join(str(getattr(block, "text", "")) for block in response.content if block.type == "text")
        return Answer(
            data=parse_json(text),
            input_tokens=int(response.usage.input_tokens),
            output_tokens=int(response.usage.output_tokens),
        )


class LocalModel:
    """A model served on this machine (or this network) through the OpenAI-compatible chat API:
    Ollama, llama.cpp's server and vLLM speak it. On a CPU an answer takes minutes and nothing comes
    back until it is done, so MODEL_TIMEOUT_SECONDS must cover the whole answer (900 s locally). Ollama
    reads at most its context length (OLLAMA_CONTEXT_LENGTH, 16384 here) and silently drops the rest.
    No text leaves for the cloud unless the URL points there. One answer at a time by default: a CPU
    answering two at once answers both slower, and the second waits here rather than timing out there."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        api_key: str = "",
        max_concurrent: int = 1,
        label: str = "local",
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._timeout = timeout_seconds
        self._api_key = api_key
        self._label = label
        self._slots = asyncio.Semaphore(max(max_concurrent, 1))

    @property
    def name(self) -> str:
        # "openai/<model>" when the text goes to OpenAI, so a report never calls a cloud model "local".
        return f"{self._label}/{self._model}"

    async def ask(self, system: str, user: str, max_output_tokens: int) -> Answer:
        body = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_output_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        async with self._slots:
            reply = await asyncio.to_thread(self._post, body)
        try:
            text = str(reply["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as error:
            raise ModelError("bad_answer", "The local model's answer had no message", retryable=False) from error
        usage = reply.get("usage") or {}
        return Answer(
            data=parse_json(text),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(self._url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            raise ModelError(
                "model_error",
                f"The local model answered {error.code}: {detail}",
                retryable=error.code >= 500 or error.code == 429,
            ) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
            raise ModelError("model_error", f"The local model could not be reached: {error}", retryable=True) from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ModelError("bad_answer", "The local model did not answer with JSON", retryable=False) from error
        if not isinstance(reply, dict):
            raise ModelError("bad_answer", "The local model's answer had no message", retryable=False)
        return reply


@dataclass
class FakeModel:
    """Answers what a test puts in, and remembers what it was asked."""

    answers: list[dict[str, Any]] = field(default_factory=list)
    asked: list[tuple[str, str]] = field(default_factory=list)
    error: ModelError | None = None
    model: str = "fake/one"

    @property
    def name(self) -> str:
        return self.model

    async def ask(self, system: str, user: str, max_output_tokens: int) -> Answer:
        self.asked.append((system, user))
        if self.error is not None:
            raise self.error
        if not self.answers:
            raise ModelError("bad_answer", "The fake model has nothing to say", retryable=False)
        data = self.answers.pop(0)
        return Answer(data=data, input_tokens=100, output_tokens=50)


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a model's answer, with or without a code fence around it."""
    candidate = text.strip()
    fenced = _FENCE.match(candidate)
    if fenced:
        candidate = fenced.group(1)
    if not candidate.startswith("{"):
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ModelError("bad_answer", "The model did not answer with a JSON object", retryable=False)
        candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ModelError("bad_answer", f"The model's JSON could not be read: {error}", retryable=False) from error
    if not isinstance(data, dict):
        raise ModelError("bad_answer", "The model did not answer with a JSON object", retryable=False)
    return data
