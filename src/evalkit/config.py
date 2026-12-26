"""Process configuration, read once from the environment at start-up.

Every variable is optional; the defaults run a local, single-user setup on
SQLite. Secrets can be given directly or as a path in ``<NAME>_FILE`` (the
Docker and Kubernetes secret convention); setting both is an error rather than
a silent precedence rule.

    EVALKIT_DATABASE_URL        SQLAlchemy URL (default sqlite:///evalkit.db)
    EVALKIT_HOST, EVALKIT_PORT  API listen address (default 127.0.0.1:8080)
    EVALKIT_API_TOKENS          comma-separated operator bearer tokens, 16+ chars each (secret)
    EVALKIT_REQUIRE_AUTH        1 to require a token or an API key on every request even
                                without EVALKIT_API_TOKENS, for a server that only takes
                                users' API keys (default 0; on when tokens are set)
    EVALKIT_MAX_BODY_BYTES      request body cap for the API (default 16 MiB)
    EVALKIT_MAX_ACTIVE_RUNS     runs the API or a worker executes at once (default 2; 0: the
                                API only queues runs, for worker daemons to execute)
    EVALKIT_WORKER_POLL_SECONDS how often an idle worker looks for queued runs (default 5)
    EVALKIT_DRAIN_SECONDS       on SIGTERM, how long in-flight cases may take to finish (default 25)
    EVALKIT_LOG_LEVEL           DEBUG, INFO, WARNING or ERROR (default INFO)
    EVALKIT_LEASE_SECONDS       seconds before a dead runner's run can be resumed (default 30)
    EVALKIT_REDACTION_FILE      TOML file with a [redaction] table (default: all built-ins on)
    EVALKIT_PRICES_FILE         TOML [prices.<model>] tables (every provider) and
                                [prices.<provider>.<model>] tables over the built-in price lists
    EVALKIT_HTTP_TARGETS_FILE   TOML [endpoints.<name>] tables: the only URLs HTTP targets may call
    EVALKIT_CACHE_MAX_AGE       sweep cache entries unused for this long, e.g. 30d (default: never)
    EVALKIT_CACHE_MAX_BYTES     sweep least recently used entries above this size, e.g. 20GiB
    EVALKIT_CACHE_SWEEP_SECONDS how often worker daemons sweep when a limit is set (default 3600)
    EVALKIT_BLOB_URL            blob store for long cached outputs: file:///path or
                                s3+https://host[:port]/bucket[/prefix] (default: none)
    EVALKIT_BLOB_ACCESS_KEY,    S3 credentials for the blob store (secrets)
    EVALKIT_BLOB_SECRET_KEY
    EVALKIT_BLOB_REGION         S3 signing region (default us-east-1)
    EVALKIT_BLOB_MIN_BYTES      cached outputs this long go to the blob store (default 64 KiB)
    EVALKIT_BLOB_GRACE          garbage collection keeps unreferenced blobs this new (default 1h)
    EVALKIT_TRACES_FILE         TOML [traces] table: sampling, dropped attributes, accepted age
    EVALKIT_ONLINE_FILE         TOML [online] table: evaluators that score stored spans, each
                                with a filter, a sample rate, a daily budget and a scorer
    EVALKIT_DRIFT_FILE          TOML [drift] table: drift monitors on online scores and span
                                inputs, and the signed webhooks their alerts go to (each
                                webhook's secret_env names the variable holding its secret)
    EVALKIT_PROVIDERS_FILE      TOML [providers.<name>] tables: OpenAI-compatible and Gemini
                                servers judges may call (see ``evalkit.providers.registry``)
    EVALKIT_OIDC_FILE           TOML [oidc] table: sign-in with an OpenID Connect provider
                                (issuer, client, redirect_uri, groups-to-roles mapping); its
                                client_secret_env names the variable holding the client secret
                                (see ``evalkit.oidc``). Turns authentication on.
    ANTHROPIC_API_KEY           Claude API key (secret)
    OPENAI_API_KEY              key for the built-in ``openai`` provider (secret)
    GEMINI_API_KEY              key for the built-in ``gemini`` provider (secret)

Gate rules (``GateRules``) are not process configuration: they come from the
``[gate]`` table of the file given to ``evalkit gate --rules``, or from the API's
compare request, and say which slices of a dataset must not regress.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from evalkit.blobs import BlobStore, open_store
from evalkit.drift import DriftConfig, ScoreMonitor
from evalkit.oidc import OidcConfig
from evalkit.online import OnlineConfig
from evalkit.pricing import ModelPrice, PriceBook
from evalkit.providers.registry import PROVIDER_NAME, ProviderConfig, builtin_providers
from evalkit.redaction import RedactionConfig
from evalkit.targets.http import HttpEndpoint
from evalkit.traces import TraceConfig

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

MIN_TOKEN_LENGTH = 16
ENDPOINT_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_SECRET_FILE_BYTES = 64 * 1024


class ConfigError(Exception):
    """Raised when the environment does not describe a valid configuration."""


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    database_url: str = "sqlite:///evalkit.db"
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    api_token_digests: tuple[bytes, ...] = ()
    require_auth: bool = False
    max_body_bytes: int = Field(default=16 * 1024 * 1024, ge=1024, le=256 * 1024 * 1024)
    max_active_runs: int = Field(default=2, ge=0, le=64)
    worker_poll_seconds: float = Field(default=5.0, ge=0.05, le=300)
    drain_seconds: float = Field(default=25.0, ge=0, le=3600)
    log_level: LogLevel = "INFO"
    lease_seconds: float = Field(default=30.0, ge=2, le=3600)
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    redaction: RedactionConfig = RedactionConfig()
    traces: TraceConfig = TraceConfig()
    online: OnlineConfig = OnlineConfig()
    drift: DriftConfig = DriftConfig()
    # A model's price for every provider, or a provider's own {model: price} table.
    prices: dict[str, ModelPrice | dict[str, ModelPrice]] = Field(default_factory=dict)
    http_endpoints: dict[str, HttpEndpoint] = Field(default_factory=dict)
    cache_max_age_seconds: float | None = Field(default=None, gt=0)
    cache_max_bytes: int | None = Field(default=None, ge=0)
    cache_sweep_seconds: float = Field(default=3600.0, ge=1, le=7 * 86400)
    blob_url: str | None = None
    blob_access_key: SecretStr | None = None
    blob_secret_key: SecretStr | None = None
    blob_region: str = Field(default="us-east-1", pattern=r"^[a-z0-9-]{1,64}$")
    blob_min_bytes: int = Field(default=64 * 1024, ge=0)
    blob_grace_seconds: float = Field(default=3600.0, ge=0)
    oidc: OidcConfig | None = None

    @model_validator(mode="after")
    def _drift_evaluators(self) -> Settings:
        known = {e.name for e in self.online.evaluators}
        for m in self.drift.monitors:
            if isinstance(m, ScoreMonitor) and m.evaluator not in known:
                raise ValueError(
                    f"drift monitor {m.name} watches {m.evaluator}, which is not an online "
                    "evaluator (EVALKIT_ONLINE_FILE)"
                )
        return self

    @property
    def cache_limited(self) -> bool:
        return self.cache_max_age_seconds is not None or self.cache_max_bytes is not None

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_token_digests) or self.require_auth or self.oidc is not None

    @property
    def host_is_loopback(self) -> bool:
        if self.host == "localhost":
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False

    def provider_configs(self) -> dict[str, ProviderConfig]:
        """The built-in providers, overridden or extended by ``EVALKIT_PROVIDERS_FILE``."""
        return {**builtin_providers(self.openai_api_key, self.gemini_api_key), **self.providers}

    def price_book(self) -> PriceBook:
        """Every provider's price table: the built-in lists with ``EVALKIT_PRICES_FILE`` on top."""
        return PriceBook(self.prices)

    def secret_values(self) -> list[str]:
        """Raw secret strings the log scrubber must never let through."""
        keys = (self.anthropic_api_key, self.openai_api_key, self.gemini_api_key)
        values = [k.get_secret_value() for k in keys if k]
        values.extend(p.api_key.get_secret_value() for p in self.providers.values() if p.api_key)
        for endpoint in self.http_endpoints.values():
            values.extend(v.get_secret_value() for v in endpoint.secret_headers.values())
        values.extend(
            s.get_secret_value() for s in (self.blob_access_key, self.blob_secret_key) if s
        )
        if self.oidc is not None and self.oidc.client_secret is not None:
            values.append(self.oidc.client_secret.get_secret_value())
        return values

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        values: dict[str, object] = {}
        plain = {
            "EVALKIT_DATABASE_URL": "database_url",
            "EVALKIT_HOST": "host",
            "EVALKIT_PORT": "port",
            "EVALKIT_MAX_BODY_BYTES": "max_body_bytes",
            "EVALKIT_MAX_ACTIVE_RUNS": "max_active_runs",
            "EVALKIT_LOG_LEVEL": "log_level",
            "EVALKIT_LEASE_SECONDS": "lease_seconds",
            "EVALKIT_WORKER_POLL_SECONDS": "worker_poll_seconds",
            "EVALKIT_DRAIN_SECONDS": "drain_seconds",
            "EVALKIT_CACHE_SWEEP_SECONDS": "cache_sweep_seconds",
            "EVALKIT_BLOB_URL": "blob_url",
            "EVALKIT_BLOB_REGION": "blob_region",
        }
        for var, field in plain.items():
            raw = env.get(var, "").strip()
            if raw:
                values[field] = raw.upper() if field == "log_level" else raw

        for var, field, parse in (
            ("EVALKIT_CACHE_MAX_AGE", "cache_max_age_seconds", parse_duration),
            ("EVALKIT_CACHE_MAX_BYTES", "cache_max_bytes", parse_size),
            ("EVALKIT_BLOB_MIN_BYTES", "blob_min_bytes", parse_size),
            ("EVALKIT_BLOB_GRACE", "blob_grace_seconds", parse_duration),
        ):
            raw = env.get(var, "").strip()
            if raw:
                try:
                    values[field] = parse(raw)
                except ValueError as exc:
                    raise ConfigError(f"{var}: {exc}") from None
        for var, field in (
            ("EVALKIT_BLOB_ACCESS_KEY", "blob_access_key"),
            ("EVALKIT_BLOB_SECRET_KEY", "blob_secret_key"),
        ):
            secret = read_secret(env, var)
            if secret is not None:
                values[field] = SecretStr(secret)

        raw_require = env.get("EVALKIT_REQUIRE_AUTH", "").strip().lower()
        if raw_require:
            if raw_require not in _BOOLEANS:
                raise ConfigError("EVALKIT_REQUIRE_AUTH: 1 or 0 (also true/false, yes/no, on/off)")
            values["require_auth"] = _BOOLEANS[raw_require]
        tokens = read_secret(env, "EVALKIT_API_TOKENS")
        if tokens is not None:
            values["api_token_digests"] = _token_digests(tokens)
        for var, field in (
            ("ANTHROPIC_API_KEY", "anthropic_api_key"),
            ("OPENAI_API_KEY", "openai_api_key"),
            ("GEMINI_API_KEY", "gemini_api_key"),
        ):
            key = read_secret(env, var)
            if key is not None:
                values[field] = SecretStr(key)

        for var, table in (
            ("EVALKIT_REDACTION_FILE", "redaction"),
            ("EVALKIT_TRACES_FILE", "traces"),
            ("EVALKIT_ONLINE_FILE", "online"),
            ("EVALKIT_PRICES_FILE", "prices"),
        ):
            path = env.get(var, "").strip()
            if path:
                values[table] = load_toml_table(path, table)
        values.update(_tables_with_secrets(env))

        try:
            settings = cls.model_validate(values)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ConfigError(f"invalid configuration: {problems}") from None
        if settings.blob_url is not None:
            # Fail at start-up, not at the first long output.
            try:
                store = settings.open_blob_store()
                if store is not None:
                    store.close()
            except ValueError as exc:
                raise ConfigError(f"EVALKIT_BLOB_URL: {exc}") from None
        return settings

    def open_blob_store(self) -> BlobStore | None:
        if self.blob_url is None:
            return None
        return open_store(
            self.blob_url,
            access_key=self.blob_access_key.get_secret_value() if self.blob_access_key else None,
            secret_key=self.blob_secret_key.get_secret_value() if self.blob_secret_key else None,
            region=self.blob_region,
        )


_SIZE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT]i?B|B)?$", re.IGNORECASE)
_SIZE_UNITS = {"": 1, "b": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12}
_SIZE_UNITS.update({"kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40})
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhdw]?)$", re.IGNORECASE)
_DURATION_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}


def parse_size(raw: str) -> int:
    """Bytes from ``1048576``, ``500MB`` or ``20GiB``."""
    match = _SIZE.fullmatch(raw.strip())
    if not match:
        raise ValueError(f"{raw!r} is not a size such as 500MB or 20GiB")
    return int(float(match.group(1)) * _SIZE_UNITS[(match.group(2) or "").lower()])


def parse_duration(raw: str) -> float:
    """Seconds from ``90``, ``45m``, ``12h``, ``30d`` or ``2w``."""
    match = _DURATION.fullmatch(raw.strip())
    if not match or float(match.group(1)) <= 0:
        raise ValueError(f"{raw!r} is not a duration such as 45m, 12h or 30d")
    return float(match.group(1)) * _DURATION_UNITS[match.group(2).lower()]


def load_toml_table(path: str, table: str) -> dict[str, object]:
    try:
        with Path(path).open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from None
    section = data.get(table)
    if not isinstance(section, dict):
        raise ConfigError(f"{path} has no [{table}] table")
    return section


def read_secret(env: Mapping[str, str], name: str) -> str | None:
    """Return the secret ``name`` from the variable itself or from ``name_FILE``."""
    direct = env.get(name, "").strip()
    path = env.get(f"{name}_FILE", "").strip()
    if direct and path:
        raise ConfigError(f"set {name} or {name}_FILE, not both")
    if path:
        file = Path(path)
        try:
            size = file.stat().st_size
            if size > MAX_SECRET_FILE_BYTES:
                raise ConfigError(f"{name}_FILE is larger than {MAX_SECRET_FILE_BYTES} bytes")
            content = file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            # The path is configuration, not a secret, so it is safe to name.
            raise ConfigError(f"cannot read {name}_FILE {path}: {exc.strerror}") from None
        if not content:
            raise ConfigError(f"{name}_FILE {path} is empty")
        return content
    return direct or None


def _endpoints(env: Mapping[str, str], table: dict[str, object]) -> dict[str, object]:
    """Endpoint configs with ``secret_headers`` resolved from the variables they name."""
    out: dict[str, object] = {}
    for name, raw in table.items():
        if not ENDPOINT_NAME.fullmatch(name):
            raise ConfigError(f"endpoint name {name!r} must match {ENDPOINT_NAME.pattern}")
        if not isinstance(raw, dict):
            raise ConfigError(f"endpoints.{name} must be a table")
        endpoint = dict(raw)
        secret_vars = endpoint.get("secret_headers", {})
        if not isinstance(secret_vars, dict):
            raise ConfigError(f"endpoints.{name}.secret_headers must map header names to variables")
        resolved = {}
        for header, var in secret_vars.items():
            value = read_secret(env, str(var))
            if value is None:
                raise ConfigError(f"endpoints.{name}: header {header} needs {var} or {var}_FILE")
            resolved[header] = value
        endpoint["secret_headers"] = resolved
        out[name] = endpoint
    return out


def _drift(env: Mapping[str, str], table: dict[str, object]) -> dict[str, object]:
    """The drift table with each webhook's ``secret_env`` resolved to its secret."""
    out = dict(table)
    hooks = out.get("webhooks", {})
    if not isinstance(hooks, dict):
        raise ConfigError("drift.webhooks must be a table of webhook tables")
    resolved: dict[str, object] = {}
    for name, raw in hooks.items():
        if not isinstance(raw, dict):
            raise ConfigError(f"drift.webhooks.{name} must be a table")
        hook = dict(raw)
        if "secret" in hook:
            raise ConfigError(
                f"drift.webhooks.{name}: give the secret with secret_env, "
                "the variable that holds it"
            )
        var = hook.pop("secret_env", None)
        if not isinstance(var, str) or not var:
            raise ConfigError(f"drift.webhooks.{name}: secret_env is required")
        secret = read_secret(env, var)
        if secret is None:
            raise ConfigError(f"drift.webhooks.{name}: set {var} or {var}_FILE")
        hook["secret"] = secret
        resolved[name] = hook
    out["webhooks"] = resolved
    return out


def _providers(env: Mapping[str, str], table: dict[str, object]) -> dict[str, object]:
    """Provider configs with ``api_key_env`` resolved to the key it names."""
    out: dict[str, object] = {}
    for name, raw in table.items():
        if not re.fullmatch(PROVIDER_NAME, name) or name == "anthropic":
            raise ConfigError(
                f"provider name {name!r} must match {PROVIDER_NAME} and not be 'anthropic'"
            )
        if not isinstance(raw, dict):
            raise ConfigError(f"providers.{name} must be a table")
        provider = dict(raw)
        if "api_key" in provider or "key_required" in provider:
            raise ConfigError(
                f"providers.{name}: give the key with api_key_env, the variable that holds it"
            )
        var = provider.get("api_key_env")
        if var is not None:
            key = read_secret(env, str(var))
            if key is None:
                raise ConfigError(f"providers.{name}: the key needs {var} or {var}_FILE")
            provider["api_key"] = key
            provider["key_required"] = True
        out[name] = provider
    return out


def _tables_with_secrets(env: Mapping[str, str]) -> dict[str, object]:
    """The TOML files whose tables name the variables that hold their secrets."""
    values: dict[str, object] = {}
    for var, table, field, resolve in (
        ("EVALKIT_HTTP_TARGETS_FILE", "endpoints", "http_endpoints", _endpoints),
        ("EVALKIT_DRIFT_FILE", "drift", "drift", _drift),
        ("EVALKIT_PROVIDERS_FILE", "providers", "providers", _providers),
        ("EVALKIT_OIDC_FILE", "oidc", "oidc", _oidc),
    ):
        path = env.get(var, "").strip()
        if path:
            values[field] = resolve(env, load_toml_table(path, table))
    return values


def _oidc(env: Mapping[str, str], table: dict[str, object]) -> dict[str, object]:
    """The oidc table with ``client_secret_env`` resolved to the secret it names."""
    out = dict(table)
    if "client_secret" in out:
        raise ConfigError(
            "oidc: give the client secret with client_secret_env, the variable that holds it"
        )
    var = out.pop("client_secret_env", None)
    if var is not None:
        secret = read_secret(env, str(var))
        if secret is None:
            raise ConfigError(f"oidc: the client secret needs {var} or {var}_FILE")
        out["client_secret"] = secret
    return out


_BOOLEANS = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
}


def _token_digests(raw: str) -> tuple[bytes, ...]:
    tokens = [t.strip() for t in raw.replace("\n", ",").split(",") if t.strip()]
    if not tokens:
        raise ConfigError("EVALKIT_API_TOKENS is set but contains no tokens")
    for token in tokens:
        if len(token) < MIN_TOKEN_LENGTH:
            raise ConfigError(f"every API token must be at least {MIN_TOKEN_LENGTH} characters")
    return tuple(hashlib.sha256(t.encode()).digest() for t in tokens)


# Gate rules -----------------------------------------------------------------

# How cases are grouped into slices: by each of their tags, by their split, or by
# the value of one metadata key (``metadata.region``). See ``evalkit.slices``.
SLICE_BY = r"^(tag|split|metadata\.[^\x00-\x1f\x7f]{1,128})$"
# Below this many paired cases a slice is reported but not tested: a test on a
# handful of cases can only show an effect far larger than any gate cares about,
# and each test it adds to the Holm family costs every other slice power.
DEFAULT_MIN_SLICE_SIZE = 20
MAX_SLICE_RULES = 256


class SliceRule(BaseModel):
    """A slice that must not regress: on every metric compared, or on ``metrics``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slice: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")
    metrics: tuple[str, ...] = Field(default=(), max_length=32)


class GateRules(BaseModel):
    """Per-slice gating: how to slice the cases, the smallest slice that is tested,
    and which slices fail the gate when they regress. A named slice that is missing
    from the compared cases is an error; one too small to test fails the gate, since
    it cannot show that it did not regress. ``any_slice`` fails the gate on a
    regression in any tested slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    by: str | None = Field(default=None, pattern=SLICE_BY)
    min_slice_size: int = Field(default=DEFAULT_MIN_SLICE_SIZE, ge=2, le=100_000)
    require: tuple[SliceRule, ...] = Field(default=(), max_length=MAX_SLICE_RULES)
    any_slice: bool = False

    @field_validator("require", mode="before")
    @classmethod
    def _names(cls, value: Any) -> Any:
        # ``require = ["billing", {slice = "refunds", metrics = ["exact"]}]``
        if isinstance(value, list | tuple):
            return [{"slice": v} if isinstance(v, str) else v for v in value]
        return value

    @model_validator(mode="after")
    def _consistent(self) -> GateRules:
        if (self.require or self.any_slice) and self.by is None:
            raise ValueError('slice rules need by = "tag", "split" or "metadata.KEY"')
        names = [r.slice for r in self.require]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"slice(s) required more than once: {', '.join(repeated)}")
        return self

    @property
    def gating(self) -> bool:
        return bool(self.require) or self.any_slice


def load_gate_rules(path: str) -> GateRules:
    """The ``[gate]`` table of a TOML file. Raises ConfigError naming the file."""
    table = load_toml_table(path, "gate")
    try:
        return GateRules.model_validate(table)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'gate'}: {e['msg']}" for e in exc.errors()
        )
        raise ConfigError(f"{path}: [gate] {problems}") from None
