"""Which model writes the summaries: the workspace's choice, read from likho-api for every call.

The admin app saves the choice as the workspace setting `insights.model` (empty, "local",
"anthropic", "openai:gpt-4o", "openai:gpt-4o-mini"). Empty means the service's own default (what
MODEL_PROVIDER says). A choice that this service is not set up for (no key, no URL) is an error
for that call: it is never swapped for another model, because the models differ in where the
text goes. If likho-api cannot be reached, the last choice read is kept; before any was read, the
default is used.
"""

import asyncio
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from likho_insights.model import Model, ModelError

log = logging.getLogger(__name__)

Fetch = Callable[[], str]


def fetch_from_api(api_url: str, api_key: str, timeout: float) -> Fetch:
    """A function that reads `insights.model` from GET /api/v1/settings with the service's API key."""
    url = api_url.rstrip("/") + "/api/v1/settings"

    def fetch() -> str:
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str(((data or {}).get("insights") or {}).get("model") or "")

    return fetch


class ModelChoice:
    def __init__(self, models: dict[str, Model], fetch: Fetch, ttl_seconds: float = 10.0) -> None:
        self._models = models
        self._fetch = fetch
        self._ttl = ttl_seconds
        self._value: str | None = None
        self._read_at = 0.0

    @property
    def names(self) -> list[str]:
        """The choices this service is set up for."""
        return sorted(self._models)

    async def _current(self) -> str | None:
        if self._value is None or time.monotonic() - self._read_at > self._ttl:
            try:
                self._value = await asyncio.to_thread(self._fetch)
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, OSError) as error:
                log.warning("could not read the model choice from likho-api (%s); keeping the last one", error)
            self._read_at = time.monotonic()
        return self._value

    async def pick(self, default: Model | None) -> Model | None:
        """The model for the next call: the workspace's choice, or the default when it has none."""
        choice = await self._current()
        if not choice:
            return default
        model = self._models.get(choice)
        if model is None:
            raise ModelError(
                "no_model",
                f"The workspace chose the model '{choice}', but this service is not set up for it "
                f"(set up: {', '.join(self.names) or 'none'}). Choose another in Admin, or add its key to the service.",
                retryable=False,
            )
        return model
