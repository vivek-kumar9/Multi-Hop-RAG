"""Cached, rate-limited Gemini wrapper.

Built for a 15 RPM / 250K TPM / 500 RPD free tier:

1. Batching. RPD counts requests, not questions, so several questions share one
   request and the response is an array tagged with question IDs.
2. Per-question caching. The cache key covers a single question's prompt block,
   not the batch it travelled in, so re-running with a different batch size
   still hits cache and an interrupted run resumes where it stopped.
3. Quota handling. Per-minute 429s are retried after a wait. Per-day 429s stop
   the run, since that quota will not clear for hours.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

from . import schemas

PROVIDER = "google"
MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 8192

# Free-tier limits for this model.
RPM_LIMIT = 15
TPM_LIMIT = 250_000
RPD_LIMIT = 500
RPD_WARN_AT = 400

# 250K TPM / 15 RPM leaves ~16.6K tokens per request. Stay under it with headroom
# so a large batch can never trip the token limit instead of the request limit.
MAX_REQUEST_TOKENS = 14_000

# Google's free-tier daily quota resets at midnight Pacific.
QUOTA_TZ = ZoneInfo("America/Los_Angeles")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(_ROOT, "cache", "llm")
USAGE_PATH = os.path.join(_ROOT, "cache", "daily_usage.json")

_client = None
_client_lock = threading.Lock()


class RpdExceeded(RuntimeError):
    """Daily request quota is gone. Stop cleanly; it will not clear today."""


class BatchParseError(RuntimeError):
    """A batch response could not be parsed into an array at all."""


# --------------------------------------------------------------------- config


def _load_dotenv() -> None:
    path = os.path.join(_ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


def get_client():
    global _client
    with _client_lock:
        if _client is None:
            _load_dotenv()
            from google import genai

            if not os.environ.get("GEMINI_API_KEY"):
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Put it in a .env file at the project root "
                    "as GEMINI_API_KEY=... or export it in your shell."
                )
            _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def estimate_tokens(text: str) -> int:
    """Cheap character-based token estimate, used only for batch sizing."""
    return len(text) // 4 + 1


# --------------------------------------------------------------- rate limiting


class RateLimiter:
    """Sliding-window limiter: at most `limit` acquisitions per `window` seconds."""

    def __init__(self, limit: int = RPM_LIMIT, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._times and now - self._times[0] >= self.window:
                    self._times.popleft()
                if len(self._times) < self.limit:
                    self._times.append(now)
                    return waited
                sleep_for = self.window - (now - self._times[0]) + 0.05
            time.sleep(max(sleep_for, 0.01))
            waited += max(sleep_for, 0.01)


class DailyQuota:
    """Persisted count of requests made today, in Google's quota timezone."""

    def __init__(self, path: str = USAGE_PATH, limit: int = RPD_LIMIT, warn_at: int = RPD_WARN_AT):
        self.path = path
        self.limit = limit
        self.warn_at = warn_at
        self._lock = threading.Lock()
        self._warned = False
        self._state = self._read()

    @staticmethod
    def _today() -> str:
        return datetime.datetime.now(QUOTA_TZ).date().isoformat()

    def _read(self) -> dict[str, Any]:
        today = self._today()
        if os.path.exists(self.path):
            try:
                with open(self.path) as fh:
                    state = json.load(fh)
                if state.get("date") == today:
                    return state
            except (json.JSONDecodeError, OSError):
                pass
        return {"date": today, "count": 0}

    def _write(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as fh:
            json.dump(self._state, fh)
        os.replace(tmp, self.path)

    @property
    def count(self) -> int:
        with self._lock:
            if self._state.get("date") != self._today():
                self._state = {"date": self._today(), "count": 0}
            return self._state["count"]

    @property
    def remaining(self) -> int:
        return max(self.limit - self.count, 0)

    def record(self, n: int = 1) -> int:
        with self._lock:
            if self._state.get("date") != self._today():
                self._state = {"date": self._today(), "count": 0}
                self._warned = False
            self._state["count"] += n
            count = self._state["count"]
            self._write()
        if count >= self.warn_at and not self._warned:
            self._warned = True
            print(
                f"\n  !! DAILY QUOTA WARNING: {count}/{self.limit} requests used today "
                f"({self.limit - count} left). Runs are resumable from cache - if the quota "
                f"runs out, re-run the same command tomorrow and it will skip everything "
                f"already completed.\n",
                flush=True,
            )
        return count


LIMITER = RateLimiter()
QUOTA = DailyQuota()


# ------------------------------------------------------------------- accounting


@dataclass
class Usage:
    requests: int = 0
    cache_hits: int = 0
    questions_served: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    parse_failures: int = 0
    repair_attempts: int = 0
    repair_successes: int = 0
    missing_id_retries: int = 0
    rpm_429s: int = 0
    api_errors: int = 0
    rate_limit_wait_s: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **kwargs: float) -> None:
        with self._lock:
            for key, value in kwargs.items():
                setattr(self, key, getattr(self, key) + value)

    def as_dict(self) -> dict[str, Any]:
        return {
            "api_requests": self.requests,
            "questions_served_from_cache": self.cache_hits,
            "questions_served_by_api": self.questions_served,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "parse_failures": self.parse_failures,
            "repair_attempts": self.repair_attempts,
            "repair_successes": self.repair_successes,
            "missing_id_retries": self.missing_id_retries,
            "rpm_429s": self.rpm_429s,
            "api_errors": self.api_errors,
            "rate_limit_wait_s": round(self.rate_limit_wait_s, 1),
            "daily_requests_used": QUOTA.count,
            "daily_requests_remaining": QUOTA.remaining,
        }


USAGE = Usage()


# ------------------------------------------------------------------------ cache


def _cache_key(
    question_id: str,
    prompt_version: str,
    hop: int,
    system: str,
    question_block: str,
    schema_key: str,
    attempt: int = 0,
) -> str:
    """Key one question's result.

    Excludes the other questions in the batch so a cached result stays valid
    when the same question is sent in a different grouping.
    """
    payload = json.dumps(
        {
            "provider": PROVIDER,
            "model": MODEL,
            "question_id": question_id,
            "prompt_version": prompt_version,
            "hop": hop,
            "system": system,
            "question_block": question_block,
            "schema": schema_key,
            "temperature": TEMPERATURE,
            "attempt": attempt,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, key[:2], f"{key}.json")


def _cache_read(key: str) -> dict[str, Any] | None:
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def _cache_write(key: str, value: dict[str, Any]) -> None:
    path = _cache_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(value, fh)
    os.replace(tmp, path)


# ------------------------------------------------------------------- API calls

_PER_DAY_MARKERS = ("perday", "per day", "requests_per_day", "requestsperday", "daily")


def classify_quota_error(exc: Exception) -> str:
    """Return 'rpd', 'rpm', or 'other' for an API exception."""
    text = f"{type(exc).__name__} {exc}".lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    is_429 = code == 429 or "429" in text or "resource_exhausted" in text or "resourceexhausted" in text
    if not is_429:
        return "other"
    if any(marker in text.replace("-", "").replace("_", "") for marker in
           (m.replace("-", "").replace("_", "").replace(" ", "") for m in _PER_DAY_MARKERS)):
        return "rpd"
    if any(marker in text for marker in _PER_DAY_MARKERS):
        return "rpd"
    return "rpm"


_RETRY_DELAY_RE = re.compile(r"retry[_ ]?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s?", re.I)


def _suggested_delay(exc: Exception, attempt: int) -> float:
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        try:
            return min(float(match.group(1)) + 1.0, 90.0)
        except ValueError:
            pass
    return min(2**attempt + random.random() * 2, 90.0)


def _generate(system: str, user: str, schema: dict, max_retries: int = 6) -> dict[str, Any]:
    """One rate-limited, quota-aware API request."""
    from google.genai import types

    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=TEMPERATURE,
        response_mime_type="application/json",
        response_schema=schema,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        if QUOTA.remaining <= 0:
            raise RpdExceeded(
                f"Local daily counter reached {QUOTA.count}/{QUOTA.limit} requests. "
                f"Stopping before spending the rest of the quota."
            )

        waited = LIMITER.acquire()
        if waited:
            USAGE.add(rate_limit_wait_s=waited)

        try:
            QUOTA.record(1)
            response = client.models.generate_content(model=MODEL, contents=user, config=config)
            usage = getattr(response, "usage_metadata", None)
            USAGE.add(
                requests=1,
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            )
            return {"text": response.text or ""}
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            kind = classify_quota_error(exc)
            if kind == "rpd":
                raise RpdExceeded(
                    f"Daily request quota exhausted ({QUOTA.count} counted locally). "
                    f"Re-run the same command after the quota resets at midnight "
                    f"America/Los_Angeles; completed work is cached and will be skipped. "
                    f"Original error: {exc}"
                ) from exc
            if kind == "rpm":
                USAGE.add(rpm_429s=1)
                time.sleep(_suggested_delay(exc, attempt))
                continue
            USAGE.add(api_errors=1)
            if attempt == max_retries - 1:
                break
            time.sleep(_suggested_delay(exc, attempt))

    raise RuntimeError(f"API request failed after {max_retries} attempts: {last_error}")


# ------------------------------------------------------------------- batching


def _parse_array(text: str) -> list[dict[str, Any]] | None:
    """Parse a JSON array of per-question objects, defensively."""
    if not text:
        return None
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.MULTILINE).strip()
    for candidate in (cleaned, cleaned[cleaned.find("[") :] if "[" in cleaned else ""):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            for key in ("results", "answers", "items", "questions"):
                if isinstance(parsed.get(key), list):
                    return [item for item in parsed[key] if isinstance(item, dict)]
            return [parsed]
    return None


def plan_batches(
    items: Sequence[tuple[str, str]],
    system: str,
    max_batch: int,
    max_tokens: int = MAX_REQUEST_TOKENS,
) -> list[list[tuple[str, str]]]:
    """Group (question_id, block) pairs into token-aware batches.

    Greedy over the input order, so grouping is a stable function of the prefix:
    the first 20 questions form the same batches at n=20 and at n=200, which
    keeps earlier work reusable from cache.
    """
    overhead = estimate_tokens(system) + 200
    batches: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    current_tokens = overhead

    for qid, block in items:
        block_tokens = estimate_tokens(block) + 40
        too_many = len(current) >= max_batch
        too_big = current and (current_tokens + block_tokens) > max_tokens
        if too_many or too_big:
            batches.append(current)
            current, current_tokens = [], overhead
        current.append((qid, block))
        current_tokens += block_tokens

    if current:
        batches.append(current)
    return batches


BATCH_HEADER = """You are given {n} INDEPENDENT questions in one message.

Treat each question completely separately. Use only the context supplied under that question. Never let one question's context or answer influence another's.

Return a JSON array with exactly {n} elements, one per question, each tagged with its exact question_id as given. Do not merge, skip, or reorder questions."""


def build_batch_prompt(batch: Sequence[tuple[str, str]]) -> str:
    parts = [BATCH_HEADER.format(n=len(batch))]
    for qid, block in batch:
        parts.append(f"\n===== BEGIN question_id={qid} =====\n{block}\n===== END question_id={qid} =====")
    return "\n".join(parts)


def call_batch_json(
    items: Sequence[tuple[str, str]],
    system: str,
    schema: dict,
    hop: int = 0,
    prompt_version: str = "v1",
    max_batch: int = 5,
    max_missing_rounds: int = 3,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run a batched structured-output call over many questions.

    Returns {question_id: {"data", "parse_ok", "parse_error", "cached"}}.

    The cache is consulted per question first, so only misses cost requests.
    Every requested ID is checked against the response; missing ones are retried
    in smaller batches, down to singletons, rather than dropped.
    """
    schema_key = schemas.schema_name(schema)
    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, str]] = []

    for qid, block in items:
        key = _cache_key(qid, prompt_version, hop, system, block, schema_key)
        cached = _cache_read(key)
        if cached is not None:
            USAGE.add(cache_hits=1)
            results[qid] = {
                "data": cached.get("data"),
                "parse_ok": cached.get("parse_ok", True),
                "parse_error": cached.get("parse_error"),
                "cached": True,
            }
        else:
            pending.append((qid, block))

    if on_progress:
        on_progress(len(results), len(items))

    round_index = 0
    current_batch_size = max_batch
    while pending and round_index <= max_missing_rounds:
        batches = plan_batches(pending, system, current_batch_size)
        still_missing: list[tuple[str, str]] = []

        for batch in batches:
            wanted = {qid for qid, _ in batch}
            user = build_batch_prompt(batch)

            elements: list[dict[str, Any]] | None = None
            try:
                response = _generate(system, user, schema)
                elements = _parse_array(response["text"])
                if elements is None:
                    # Structured output should make this near-impossible; retry once.
                    USAGE.add(repair_attempts=1)
                    retry = _generate(
                        system,
                        user
                        + "\n\nYour previous response was not valid JSON. Return ONLY a JSON array "
                        "with one element per question_id above.",
                        schema,
                    )
                    elements = _parse_array(retry["text"])
                    if elements is not None:
                        USAGE.add(repair_successes=1)
            except RpdExceeded:
                # Persist whatever this round already produced, then stop.
                raise

            by_id: dict[str, dict[str, Any]] = {}
            for element in elements or []:
                qid = str(element.get("question_id", "")).strip()
                if qid in wanted and qid not in by_id:
                    by_id[qid] = element

            for qid, block in batch:
                if qid in by_id:
                    key = _cache_key(qid, prompt_version, hop, system, block, schema_key)
                    payload = {"data": by_id[qid], "parse_ok": True, "parse_error": None}
                    _cache_write(key, payload)
                    results[qid] = payload | {"cached": False}
                    USAGE.add(questions_served=1)
                else:
                    still_missing.append((qid, block))

            if on_progress:
                on_progress(len(results), len(items))

        if still_missing:
            USAGE.add(missing_id_retries=len(still_missing))
        pending = still_missing
        round_index += 1
        # Shrink toward singletons so a question that keeps getting dropped in a
        # crowd eventually gets a request to itself.
        current_batch_size = max(1, current_batch_size // 2)

    # Anything still missing after the retry rounds is a genuine failure. Record it
    # as such rather than scoring it as a wrong answer.
    for qid, block in pending:
        USAGE.add(parse_failures=1)
        results[qid] = {
            "data": None,
            "parse_ok": False,
            "parse_error": "missing_from_batch_response_after_retries",
            "cached": False,
        }

    return results


# ------------------------------------------------------------------- coercion


def coerce_answer(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def coerce_supporting_sentences(value: Any) -> list[tuple[str, int]]:
    """Normalize supporting sentences into (title, sent_id) tuples.

    Accepts the schema's object form, the pair form, and a few variants models
    emit. Unusable entries are dropped rather than raising.
    """
    if not isinstance(value, list):
        return []

    out: list[tuple[str, int]] = []
    for item in value:
        title: Any = None
        sent_id: Any = None

        if isinstance(item, dict):
            for tkey in ("title", "paragraph_title", "paragraph", "doc"):
                if tkey in item:
                    title = item[tkey]
                    break
            for skey in ("sent_id", "sentence_number", "sentence_id", "sentence", "idx", "index"):
                if skey in item:
                    sent_id = item[skey]
                    break
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sent_id = item[0], item[1]
        else:
            continue

        if title is None or sent_id is None:
            continue
        try:
            sent_id = int(str(sent_id).strip())
        except (TypeError, ValueError):
            continue
        title = str(title).strip()
        if title and (title, sent_id) not in out:
            out.append((title, sent_id))

    return out
