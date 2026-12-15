"""Configuration, read from environment variables and the .env files of the current environment.

LIKHO_ENV (development, staging or production; default development) picks the files. They are
read in this order, each one overriding the one before, and a real environment variable wins
over all of them:

    .env  .env.local  .env.<LIKHO_ENV>  .env.<LIKHO_ENV>.local

The .env.<LIKHO_ENV> files are committed and hold no secrets; the .local files are ignored by
git and hold the secrets of that environment on this machine - here above all the model's key.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict

LIKHO_ENV = os.environ.get("LIKHO_ENV", "development")
ENV_FILES = (".env", ".env.local", f".env.{LIKHO_ENV}", f".env.{LIKHO_ENV}.local")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILES, extra="ignore")

    likho_env: str = LIKHO_ENV
    log_level: str = "INFO"

    grpc_port: int = 5050
    http_port: int = 4050  # /healthz, /readyz and /metrics

    # Defaults match the likho-infra local stack.
    mongo_url: str = "mongodb://localhost:27017"
    mongo_database: str = "likho_insights"
    nats_url: str = "nats://localhost:4222"
    nats_connect_timeout_seconds: float = 120.0
    otel_exporter_otlp_endpoint: str = ""

    # Where transcripts are fetched from.
    transcription_grpc_addr: str = "localhost:5020"
    rpc_timeout_seconds: float = 10.0

    # The model. "anthropic" needs ANTHROPIC_API_KEY (text goes to Anthropic's API); "local" needs
    # LOCAL_MODEL_URL (an OpenAI-compatible server such as Ollama's http://localhost:11434/v1).
    # Empty picks Anthropic when its key is set, else the local model when its URL is set, else none:
    # without either nothing is analysed. "openai" must be asked for by name.
    model_provider: str = ""
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    local_model_url: str = ""
    local_model: str = "qwen2.5:7b-instruct"
    local_model_api_key: str = ""
    # "openai" is used only when MODEL_PROVIDER=openai (text goes to OpenAI's API); the key belongs in
    # .env.<env>.local, never in a committed file.
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    model_timeout_seconds: float = 120.0
    # The admin app picks the model for the workspace (setting insights.model); it is read from likho-api
    # with this API key for every call (a few seconds old at most). Without a key the choice is not read
    # and MODEL_PROVIDER decides. The key belongs in .env.<env>.local.
    likho_api_url: str = "http://localhost:4000"
    likho_api_key: str = ""
    model_choice_ttl_seconds: float = 10.0
    # How many answers may be asked for at once; 0 picks the provider's: 1 for a local model, 4 for Anthropic.
    model_max_concurrent: int = 0
    model_max_output_tokens: int = 2000
    # The longest transcript sent, in characters of its Hinglish layer; longer ones are cut with a note.
    max_transcript_chars: int = 24000
    # The language the summary and the reasons are written in.
    report_language: str = "English"

    # The auditor's form: the checks and the scored points. The company's own lives in
    # config/qa.local.json (ignored by git); the example is what the repository ships.
    qa_form_file: str = "config/qa.example.json"

    # Take likho.transcription.completed from the bus and analyse every transcript (when a model is configured).
    consumers_enabled: bool = True
    consumer_group: str = "likho-insights"
    # "new" starts at the transcripts completed from now on; "all" takes the stream from its start.
    consumer_start: str = "new"
