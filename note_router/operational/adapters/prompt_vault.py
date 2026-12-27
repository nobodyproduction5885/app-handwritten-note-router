"""Authenticated, redirect-free, loopback-only Prompt Vault adapter."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit
import http.client
import json
import os
import re
import socket
import ssl
import time
import uuid

from .base import DeliveryResult, DestinationDeliveryError
from ..destinations import (
    DestinationProfile,
    DestinationProfileError,
    resolve_loopback_addresses,
    validate_loopback_url,
)
from ..providers.base import safe_metadata


_PROMPT_NAMESPACE = uuid.UUID("d9f4af15-b4af-5d1e-92ce-ccef3384a2fe")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_MAX_RESPONSE_BYTES = 256 * 1024
_MAX_REQUEST_BYTES = 256 * 1024
_MAX_JSON_NESTING = 64
_MAX_PROMPT_TAGS = 10
_MAX_TAG_LABEL = 100
_MAX_PROMPT_BODY = 100_000
_MAX_PROMPT_TITLE = 200
_MAX_SLUG = 200
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,160}$")
_SAFE_CREDENTIAL = re.compile(r"^[\x21-\x7e]{1,16384}$")
_VALID_SLUG = re.compile(r"^[a-z0-9-]+$")
_SEMANTIC_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_PROMPT_FORMATS = frozenset({"markdown", "yaml", "json"})
_RESPONSE_ROOT_FIELDS = frozenset({"data"})
_RESPONSE_DATA_FIELDS = frozenset({"prompt"})
_RESPONSE_PROMPT_FIELDS = frozenset(
    {
        "id",
        "slug",
        "title",
        "description",
        "category",
        "isFavorite",
        "rating",
        "body",
        "tags",
        "latestVersion",
        "createdAt",
        "updatedAt",
    }
)
_RESPONSE_PROMPT_FIELDS_WITH_DELETED_AT = _RESPONSE_PROMPT_FIELDS | {"deletedAt"}
_RESPONSE_VERSION_FIELDS = frozenset(
    {"id", "semanticVersion", "body", "format", "changelog", "createdAt", "updatedAt"}
)
_RESPONSE_TAG_FIELDS = frozenset({"id", "label"})
_REQUEST_FIELDS = frozenset(
    {
        "id",
        "slug",
        "title",
        "description",
        "category",
        "body",
        "format",
        "semanticVersion",
        "tags",
        "changelog",
        "isFavorite",
        "rating",
    }
)
_MATERIAL_FIELDS = (
    "id",
    "slug",
    "title",
    "description",
    "category",
    "body",
    "format",
    "semanticVersion",
    "tags",
    "changelog",
    "isFavorite",
    "rating",
)


class _PinnedHTTPSConnection(http.client.HTTPConnection):
    """TLS over a numeric, previously validated loopback address.

    ``HTTPSConnection`` normally resolves its host internally.  This small connection keeps
    the socket pinned to a validated address while preserving the configured hostname for TLS
    SNI/certificate verification.
    """

    def __init__(self, address: str, port: int, *, server_hostname: str, timeout: float) -> None:
        super().__init__(address, port, timeout=timeout)
        self._server_hostname = server_hostname
        self._context = ssl.create_default_context()

    def connect(self) -> None:
        self.sock = self._create_connection((self.host, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self._server_hostname)


def prompt_identity(delivery_id: str) -> uuid.UUID:
    return uuid.uuid5(_PROMPT_NAMESPACE, str(delivery_id))


def prompt_slug(delivery_id: str) -> str:
    stable = prompt_identity(delivery_id).hex
    slug = _SLUG_RE.sub("-", f"note-router-{stable}".lower()).strip("-")
    return slug[:96] if len(slug) >= 3 else "note-router-prompt"


def _bounded_text(
    value: object,
    field: str,
    maximum: int,
    *,
    minimum: int = 1,
    strip: bool = True,
    code: str = "mapping_invalid",
) -> str:
    if not isinstance(value, str):
        raise DestinationDeliveryError(f"Prompt Vault {field} must be text", code=code)
    value = value.strip() if strip else value
    if not minimum <= len(value) <= maximum:
        raise DestinationDeliveryError(f"Prompt Vault {field} exceeds a reviewed bound", code=code)
    return value


def _uuid_text(value: object, field: str, *, code: str) -> str:
    text = _bounded_text(value, field, 36, strip=False, code=code)
    try:
        parsed = uuid.UUID(text)
    except (ValueError, AttributeError) as exc:
        raise DestinationDeliveryError(f"Prompt Vault {field} is not a UUID", code=code) from exc
    if str(parsed) != text:
        raise DestinationDeliveryError(f"Prompt Vault {field} is not canonical", code=code)
    return text


def _timestamp_or_null(value: object, field: str, *, allow_null: bool = False) -> str | None:
    if allow_null and value is None:
        return None
    text = _bounded_text(value, field, 160, strip=False, code="incompatible_response")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DestinationDeliveryError(f"Prompt Vault {field} is invalid", code="incompatible_response") from exc
    if parsed.tzinfo is None:
        raise DestinationDeliveryError(f"Prompt Vault {field} is invalid", code="incompatible_response")
    return text


def normalize_tag_identity(
    value: object,
    *,
    code: str = "mapping_invalid",
    field: str = "tag label",
) -> str:
    """Return the pinned Prompt Vault semantic tag identity.

    Prompt Vault resolves tags by ``label.trim().toLowerCase()``.  Comparing or
    deduplicating display labels directly would therefore reject a successful
    response merely because Prompt Vault preserved an existing label's casing.
    """
    return _bounded_text(
        value,
        field,
        _MAX_TAG_LABEL,
        code=code,
    ).lower()


def _normalize_request(value: object) -> dict[str, Any]:
    """Validate the exact request shape emitted for the pinned Prompt Vault router."""
    if not isinstance(value, dict) or set(value) != _REQUEST_FIELDS:
        raise DestinationDeliveryError("Prompt Vault mapping does not match the pinned request contract", code="mapping_invalid")

    prompt_id = _uuid_text(value.get("id"), "id", code="mapping_invalid")
    slug = _bounded_text(value.get("slug"), "slug", _MAX_SLUG, minimum=3)
    if not _VALID_SLUG.fullmatch(slug):
        raise DestinationDeliveryError("Prompt Vault slug is invalid", code="mapping_invalid")
    title = _bounded_text(value.get("title"), "title", _MAX_PROMPT_TITLE, minimum=3)
    description = _bounded_text(value.get("description"), "description", 2_000, minimum=0, strip=False)
    category = _bounded_text(value.get("category"), "category", 100, minimum=0, strip=False)
    body = _bounded_text(value.get("body"), "body", _MAX_PROMPT_BODY, strip=False)
    prompt_format = _bounded_text(value.get("format"), "format", 16)
    if prompt_format not in _PROMPT_FORMATS:
        raise DestinationDeliveryError("Prompt Vault format is invalid", code="mapping_invalid")
    semantic_version = _bounded_text(value.get("semanticVersion"), "semanticVersion", 64)
    if not _SEMANTIC_VERSION.fullmatch(semantic_version):
        raise DestinationDeliveryError("Prompt Vault semanticVersion is invalid", code="mapping_invalid")
    changelog = _bounded_text(value.get("changelog"), "changelog", 2_000, minimum=0, strip=False)

    raw_tags = value.get("tags")
    if not isinstance(raw_tags, list):
        raise DestinationDeliveryError("Prompt Vault tags are invalid", code="mapping_invalid")
    tags = sorted({normalize_tag_identity(tag) for tag in raw_tags})
    if len(tags) > _MAX_PROMPT_TAGS:
        raise DestinationDeliveryError("Prompt Vault tags exceed a reviewed bound", code="mapping_invalid")

    is_favorite = value.get("isFavorite")
    if not isinstance(is_favorite, bool):
        raise DestinationDeliveryError("Prompt Vault isFavorite must be boolean", code="mapping_invalid")
    rating = value.get("rating")
    if rating is not None and (isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5):
        raise DestinationDeliveryError("Prompt Vault rating is invalid", code="mapping_invalid")

    return {
        "id": prompt_id,
        "slug": slug,
        "title": title,
        "description": description,
        "category": category,
        "body": body,
        "format": prompt_format,
        "semanticVersion": semantic_version,
        "tags": tags,
        "changelog": changelog,
        "isFavorite": is_favorite,
        "rating": rating,
    }


def _validate_bounded_response_structure(value: object) -> None:
    """Apply the wire response bound even when helpers receive an already-parsed value."""
    stack: list[tuple[object, int]] = [(value, 0)]
    seen: set[int] = set()
    nodes = 0
    text_bytes = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > 512 or depth > 8:
            raise DestinationDeliveryError(
                "Prompt Vault response structure exceeds the contract", code="incompatible_response"
            )
        if isinstance(item, str):
            text_bytes += len(item.encode("utf-8"))
        elif isinstance(item, dict):
            identity = id(item)
            if identity in seen:
                raise DestinationDeliveryError(
                    "Prompt Vault response structure is invalid", code="incompatible_response"
                )
            seen.add(identity)
            for key, nested in item.items():
                if not isinstance(key, str):
                    raise DestinationDeliveryError(
                        "Prompt Vault response keys must be text", code="incompatible_response"
                    )
                text_bytes += len(key.encode("utf-8"))
                stack.append((nested, depth + 1))
        elif isinstance(item, list):
            identity = id(item)
            if identity in seen:
                raise DestinationDeliveryError(
                    "Prompt Vault response structure is invalid", code="incompatible_response"
                )
            seen.add(identity)
            stack.extend((nested, depth + 1) for nested in item)
        elif item is not None and not isinstance(item, (bool, int, float)):
            raise DestinationDeliveryError(
                "Prompt Vault response contains an unsupported value", code="incompatible_response"
            )
        if text_bytes > _MAX_RESPONSE_BYTES:
            raise DestinationDeliveryError(
                "Prompt Vault response exceeded its limit", code="incompatible_response"
            )


def unwrap_prompt_response(value: object) -> dict[str, Any]:
    """Return the prompt from the pinned ``data.prompt`` response envelope."""
    _validate_bounded_response_structure(value)
    if not isinstance(value, dict) or set(value) != _RESPONSE_ROOT_FIELDS:
        raise DestinationDeliveryError("Prompt Vault response must be an object", code="incompatible_response")
    data = value.get("data")
    if not isinstance(data, dict) or set(data) != _RESPONSE_DATA_FIELDS:
        raise DestinationDeliveryError("Prompt Vault response is missing data", code="incompatible_response")
    prompt = data.get("prompt")
    if not isinstance(prompt, dict) or frozenset(prompt) not in {
        _RESPONSE_PROMPT_FIELDS,
        _RESPONSE_PROMPT_FIELDS_WITH_DELETED_AT,
    }:
        raise DestinationDeliveryError("Prompt Vault response is missing data.prompt", code="incompatible_response")
    return prompt


def normalize_prompt_response(value: object) -> dict[str, Any]:
    """Normalize a bounded pinned response into material prompt equality fields."""
    prompt = unwrap_prompt_response(value)
    prompt_id = _uuid_text(prompt.get("id"), "response prompt id", code="incompatible_response")
    slug = _bounded_text(
        prompt.get("slug"), "response prompt slug", _MAX_SLUG,
        minimum=3, strip=False, code="incompatible_response",
    )
    if not _VALID_SLUG.fullmatch(slug):
        raise DestinationDeliveryError("Prompt Vault response prompt slug is invalid", code="incompatible_response")
    title = _bounded_text(
        prompt.get("title"), "response prompt title", _MAX_PROMPT_TITLE,
        minimum=3, strip=False, code="incompatible_response",
    )
    description = _bounded_text(
        prompt.get("description"), "response prompt description", 2_000,
        minimum=0, strip=False, code="incompatible_response",
    )
    category = _bounded_text(
        prompt.get("category"), "response prompt category", 100,
        minimum=0, strip=False, code="incompatible_response",
    )
    body = _bounded_text(
        prompt.get("body"), "response prompt body", _MAX_PROMPT_BODY,
        strip=False, code="incompatible_response",
    )

    is_favorite = prompt.get("isFavorite")
    if not isinstance(is_favorite, bool):
        raise DestinationDeliveryError("Prompt Vault response isFavorite must be boolean", code="incompatible_response")
    rating = prompt.get("rating")
    if rating is not None and (isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5):
        raise DestinationDeliveryError("Prompt Vault response rating is invalid", code="incompatible_response")

    raw_tags = prompt.get("tags")
    if not isinstance(raw_tags, list) or len(raw_tags) > _MAX_PROMPT_TAGS:
        raise DestinationDeliveryError("Prompt Vault response tags exceed a reviewed bound", code="incompatible_response")
    labels: list[str] = []
    for raw_tag in raw_tags:
        if not isinstance(raw_tag, dict) or set(raw_tag) != _RESPONSE_TAG_FIELDS:
            raise DestinationDeliveryError("Prompt Vault response tag is malformed", code="incompatible_response")
        _uuid_text(raw_tag.get("id"), "response tag id", code="incompatible_response")
        labels.append(normalize_tag_identity(
            raw_tag.get("label"),
            field="response tag label",
            code="incompatible_response",
        ))

    latest = prompt.get("latestVersion")
    if not isinstance(latest, dict) or set(latest) != _RESPONSE_VERSION_FIELDS:
        raise DestinationDeliveryError("Prompt Vault response latestVersion is malformed", code="incompatible_response")
    _uuid_text(latest.get("id"), "response version id", code="incompatible_response")
    semantic_version = _bounded_text(
        latest.get("semanticVersion"), "response semanticVersion", 64,
        strip=False, code="incompatible_response",
    )
    if not _SEMANTIC_VERSION.fullmatch(semantic_version):
        raise DestinationDeliveryError("Prompt Vault response semanticVersion is invalid", code="incompatible_response")
    version_body = _bounded_text(
        latest.get("body"), "response version body", _MAX_PROMPT_BODY,
        strip=False, code="incompatible_response",
    )
    prompt_format = _bounded_text(
        latest.get("format"), "response format", 16,
        strip=False, code="incompatible_response",
    )
    if prompt_format not in _PROMPT_FORMATS:
        raise DestinationDeliveryError("Prompt Vault response format is invalid", code="incompatible_response")
    changelog = _bounded_text(
        latest.get("changelog"), "response changelog", 2_000,
        minimum=0, strip=False, code="incompatible_response",
    )
    if body != version_body:
        raise DestinationDeliveryError("Prompt Vault response bodies are inconsistent", code="incompatible_response")

    _timestamp_or_null(prompt.get("createdAt"), "response createdAt")
    _timestamp_or_null(prompt.get("updatedAt"), "response updatedAt")
    if "deletedAt" in prompt and prompt["deletedAt"] is not None:
        raise DestinationDeliveryError("Prompt Vault response deletedAt must be null", code="incompatible_response")
    _timestamp_or_null(latest.get("createdAt"), "response version createdAt")
    _timestamp_or_null(latest.get("updatedAt"), "response version updatedAt")

    return {
        "id": prompt_id,
        "slug": slug,
        "title": title,
        "description": description,
        "category": category,
        "body": body,
        "format": prompt_format,
        "semanticVersion": semantic_version,
        "tags": sorted(set(labels)),
        "changelog": changelog,
        "isFavorite": is_favorite,
        "rating": rating,
    }


def _validate_material_prompt(value: object, expected: object, *, code: str) -> dict[str, Any]:
    actual = normalize_prompt_response(value)
    normalized_expected = _normalize_request(expected)
    if any(actual[field] != normalized_expected[field] for field in _MATERIAL_FIELDS):
        raise DestinationDeliveryError("Prompt Vault response conflicts with the mapped prompt", code=code)
    return actual


def validate_created_prompt(value: object, expected: object) -> dict[str, Any]:
    """Require the pinned create envelope, expected identity, and material equality."""
    return _validate_material_prompt(value, expected, code="incompatible_response")


def validate_existing_prompt(value: object, expected: object) -> dict[str, Any]:
    """Require a pinned GET envelope materially equal to the deterministic request."""
    return _validate_material_prompt(value, expected, code="duplicate_conflict")


def _json_nesting_within_limit(raw: bytes) -> bool:
    """Bound JSON parser work without mistaking brackets inside string values for structure."""
    depth = 0
    quoted = False
    escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # double quote
                quoted = False
            continue
        if byte == 0x22:
            quoted = True
        elif byte in (0x5B, 0x7B):  # [ {
            depth += 1
            if depth > _MAX_JSON_NESTING:
                return False
        elif byte in (0x5D, 0x7D):  # ] }
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not quoted


def map_prompt(route: dict[str, Any]) -> dict[str, Any]:
    """Deterministically map a route without exposing a machine path."""
    delivery_id = _bounded_text(route.get("delivery_id"), "delivery identity", 160)
    title = _bounded_text(route.get("title"), "title", _MAX_PROMPT_TITLE, minimum=3)
    body = _bounded_text(route.get("content", ""), "body", _MAX_PROMPT_BODY, strip=False)
    category = _bounded_text(route.get("route_key", "Inbox"), "category", 100)
    route_payload = route.get("payload", {})
    if not isinstance(route_payload, dict):
        raise DestinationDeliveryError("Prompt Vault route payload is invalid", code="mapping_invalid")
    raw_tags = route_payload.get("tags", [])
    if not isinstance(raw_tags, list):
        raise DestinationDeliveryError("Prompt Vault tags are invalid", code="mapping_invalid")
    tags = sorted({normalize_tag_identity(raw) for raw in raw_tags})
    if len(tags) > _MAX_PROMPT_TAGS:
        raise DestinationDeliveryError("Prompt Vault tags exceed a reviewed bound", code="mapping_invalid")
    stable_id = str(prompt_identity(delivery_id))
    description = f"Imported by Handwritten Note Router for delivery {delivery_id}."
    changelog = f"Created from deterministic delivery identity {delivery_id}."
    return _normalize_request({
        "id": stable_id,
        "slug": prompt_slug(delivery_id),
        "title": title,
        "description": description[:500],
        "category": category,
        "body": body,
        "format": "markdown",
        "semanticVersion": "1.0.0",
        "tags": tags,
        "changelog": changelog[:500],
        "isFavorite": False,
        "rating": None,
    })


class PromptVaultAdapter:
    def __init__(self, profile: DestinationProfile) -> None:
        if profile.adapter != "prompt_vault":
            raise DestinationDeliveryError("Prompt Vault adapter requires a Prompt Vault profile", code="invalid_profile")
        self.profile = profile

    def _endpoint(self) -> str:
        if not self.profile.endpoint:
            raise DestinationDeliveryError("Prompt Vault endpoint is not configured", code="endpoint_unavailable")
        try:
            return validate_loopback_url(self.profile.endpoint, resolve=True)
        except DestinationProfileError as exc:
            raise DestinationDeliveryError(str(exc), code="endpoint_unsafe") from exc

    def _credential(self) -> str:
        if self.profile.credential_type == "none":
            return ""
        assert self.profile.credential_env is not None
        value = os.environ.get(self.profile.credential_env)
        if not value:
            raise DestinationDeliveryError("Prompt Vault credential is unavailable", code="credential_unavailable")
        # Header values are deliberately narrower than http.client's permissive string input.
        # Never pass controls, whitespace, or non-ASCII data to a layer whose exception could
        # echo the rejected credential into durable route diagnostics.
        if not _SAFE_CREDENTIAL.fullmatch(value):
            raise DestinationDeliveryError("Prompt Vault credential is invalid", code="credential_invalid")
        return value

    def _headers(self, body: bytes | None = None, *, host: str | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": "handwritten-note-router/0.3"}
        if host:
            headers["Host"] = host
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        credential = self._credential()
        if self.profile.credential_type == "x-api-key":
            headers["X-API-Key"] = credential
        elif self.profile.credential_type == "bearer":
            headers["Authorization"] = f"Bearer {credential}"
        return headers

    @staticmethod
    def _request_id(headers: http.client.HTTPMessage) -> str | None:
        candidate = headers.get("X-Request-Id") or headers.get("X-Correlation-Id")
        return candidate if candidate and _SAFE_REQUEST_ID.fullmatch(candidate) else None

    @staticmethod
    def _read_response(
        response: http.client.HTTPResponse,
        connection: http.client.HTTPConnection,
        deadline: float,
    ) -> bytes:
        declared = response.getheader("Content-Length")
        if declared is not None:
            try:
                declared_bytes = int(declared)
            except ValueError as exc:
                raise DestinationDeliveryError(
                    "Prompt Vault response has an invalid length", code="incompatible_response",
                    http_status=response.status,
                ) from exc
            if declared_bytes < 0 or declared_bytes > _MAX_RESPONSE_BYTES:
                raise DestinationDeliveryError(
                    "Prompt Vault response exceeded its limit", code="response_too_large",
                    http_status=response.status,
                )
        chunks = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DestinationDeliveryError("Prompt Vault request timed out", code="timeout")
            if connection.sock is not None:
                connection.sock.settimeout(remaining)
            chunk = response.read1(min(64 * 1024, _MAX_RESPONSE_BYTES + 1 - len(chunks)))
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > _MAX_RESPONSE_BYTES:
                raise DestinationDeliveryError(
                    "Prompt Vault response exceeded its limit", code="response_too_large",
                    http_status=response.status,
                )
        return bytes(chunks)

    def _request(self, method: str, suffix: str, *, body: bytes | None = None) -> tuple[int, dict[str, Any], str | None]:
        endpoint = self._endpoint()
        parsed = urlsplit(endpoint)
        prefix = parsed.path.rstrip("/")
        target = f"{prefix}{suffix}" or "/"
        assert parsed.hostname is not None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            addresses = resolve_loopback_addresses(parsed.hostname.rstrip("."), port)
        except DestinationProfileError as exc:
            raise DestinationDeliveryError(str(exc), code="endpoint_unsafe") from exc
        # The request URL is reconstructed from an already validated base.  http.client does
        # not follow 3xx responses, every connection uses a concrete validated loopback address,
        # and Host/TLS identity remains the reviewed configured endpoint.
        started = time.monotonic()
        deadline = started + self.profile.total_timeout_seconds
        last_unavailable: DestinationDeliveryError | None = None
        for address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DestinationDeliveryError("Prompt Vault request timed out", code="timeout")
            timeout = min(self.profile.connect_timeout_seconds, remaining)
            connection: http.client.HTTPConnection
            if parsed.scheme == "https":
                connection = _PinnedHTTPSConnection(address, port, server_hostname=parsed.hostname, timeout=timeout)
            else:
                connection = http.client.HTTPConnection(address, port, timeout=timeout)
            try:
                connection.request(method, target, body=body, headers=self._headers(body, host=parsed.netloc))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise socket.timeout("total timeout")
                assert connection.sock is not None
                connection.sock.settimeout(remaining)
                response = connection.getresponse()
                raw = self._read_response(response, connection, deadline)
                if 300 <= response.status < 400:
                    raise DestinationDeliveryError("Prompt Vault redirects are rejected", code="redirect_rejected", http_status=response.status)
                value: dict[str, Any] = {}
                if raw:
                    if not _json_nesting_within_limit(raw):
                        raise DestinationDeliveryError(
                            "Prompt Vault response structure exceeds the contract",
                            code="incompatible_response",
                            http_status=response.status,
                        )
                    try:
                        parsed_value = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed_value, dict):
                            value = parsed_value
                    except RecursionError as exc:
                        raise DestinationDeliveryError(
                            "Prompt Vault response nesting exceeds the contract",
                            code="incompatible_response",
                            http_status=response.status,
                        ) from exc
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        # A non-JSON response is never persisted.  It remains a bounded status-only
                        # result and is a visible incompatibility for successful/duplicate paths.
                        value = {"non_json": True}
                return response.status, value, self._request_id(response.headers)
            except DestinationDeliveryError:
                raise
            except socket.timeout as exc:
                raise DestinationDeliveryError("Prompt Vault request timed out", code="timeout") from exc
            except (ValueError, UnicodeError) as exc:
                # Request/header construction failures are classified without including the
                # offending input; configured fallback and durable evidence must still apply.
                raise DestinationDeliveryError(
                    "Prompt Vault request could not be constructed safely", code="request_invalid"
                ) from exc
            except (OSError, http.client.HTTPException) as exc:
                last_unavailable = DestinationDeliveryError("Prompt Vault is unavailable", code="unavailable")
            finally:
                connection.close()
        assert last_unavailable is not None
        raise last_unavailable

    @staticmethod
    def _response_metadata(value: dict[str, Any], expected: dict[str, Any] | None = None) -> dict[str, Any]:
        # Response bodies can contain arbitrary destination data. Persist only validated nested
        # identities that exactly match our deterministic mapping; request IDs remain headers.
        try:
            actual = normalize_prompt_response(value)
            normalized_expected = _normalize_request(expected) if expected is not None else None
        except DestinationDeliveryError:
            return {}
        if normalized_expected is not None and (
            actual["id"] != normalized_expected["id"] or actual["slug"] != normalized_expected["slug"]
        ):
            return {}
        return safe_metadata({"id": actual["id"], "slug": actual["slug"]}, maximum_bytes=2048)

    @staticmethod
    def _request_body(mapped: dict[str, Any]) -> bytes:
        normalized = _normalize_request(mapped)
        body = json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > _MAX_REQUEST_BYTES:
            raise DestinationDeliveryError("Prompt Vault request exceeded its limit", code="mapping_invalid")
        return body

    def _verify_duplicate(self, expected: dict[str, Any]) -> DeliveryResult:
        status, value, request_id = self._request("GET", f"/prompts/{quote(expected['id'], safe='')}")
        if status != 200:
            raise DestinationDeliveryError("Prompt Vault duplicate could not be verified", code="duplicate_unverified", http_status=status, request_id=request_id)
        metadata = self._response_metadata(value, expected)
        try:
            validate_existing_prompt(value, expected)
        except DestinationDeliveryError as exc:
            raise DestinationDeliveryError(
                str(exc), code=exc.code, http_status=status, request_id=request_id,
                response_metadata=metadata,
            ) from exc
        return DeliveryResult(
            "delivered", "direct", external_ref=f"prompt-vault:{expected['id']}",
            destination_object_id=expected["id"], request_id=request_id, http_status=status,
            response_metadata={**metadata, "duplicate_verified": True},
        )

    def health(self) -> dict[str, Any]:
        if self.profile.delivery_mode != "direct":
            return {"status": "ready", "detail": "Local staging outbox is available"}
        if not self.profile.credential_available:
            # Validate URL syntax even when a credential is intentionally absent; do not disclose
            # the expected credential or inspect its value.
            self._endpoint()
            return {"status": "credential-unavailable", "credential_available": False}
        try:
            status, _value, _request_id = self._request("GET", f"/prompts/{prompt_identity('health-check')}")
        except DestinationDeliveryError as exc:
            return {"status": exc.code, "credential_available": True}
        if status in {200, 404}:
            health_status = "ready"
        elif status == 401:
            health_status = "authentication_failed"
        elif status == 403:
            health_status = "authorization_failed"
        else:
            health_status = "unavailable"
        return {"status": health_status, "http_status": status, "credential_available": True}

    def dry_run(self, route: dict[str, Any]) -> dict[str, Any]:
        mapped = map_prompt(route)
        body = self._request_body(mapped)
        endpoint = self._endpoint()
        health = self.health()
        return {
            "ok": health.get("status") == "ready",
            "profile": self.profile.id,
            "actual_delivery_mode": "direct",
            "endpoint": endpoint,
            "credential_available": self.profile.credential_available,
            "prompt_id": mapped["id"],
            "slug": mapped["slug"],
            "body_bytes": len(mapped["body"].encode("utf-8")),
            "request_bytes": len(body),
            "health": health,
        }

    def deliver(self, route: dict[str, Any], *, aggregate_routes: list[dict[str, Any]] | None = None) -> DeliveryResult:
        if self.profile.delivery_mode != "direct":
            raise DestinationDeliveryError("Prompt Vault direct adapter requires direct mode", code="invalid_mode")
        mapped = map_prompt(route)
        body = self._request_body(mapped)
        last_error: DestinationDeliveryError | None = None
        for attempt in range(1, self.profile.retry.max_attempts + 1):
            try:
                status, value, request_id = self._request("POST", "/prompts", body=body)
                metadata = self._response_metadata(value, mapped)
                if status == 201:
                    try:
                        validate_created_prompt(value, mapped)
                    except DestinationDeliveryError as exc:
                        raise DestinationDeliveryError(
                            str(exc), code=exc.code, http_status=status,
                            request_id=request_id, response_metadata=metadata,
                        ) from exc
                    return DeliveryResult(
                        "delivered", "direct", external_ref=f"prompt-vault:{mapped['id']}",
                        destination_object_id=mapped["id"], request_id=request_id, http_status=status,
                        response_metadata=metadata,
                    )
                if status == 409:
                    return self._verify_duplicate(mapped)
                codes = {
                    400: ("destination_validation", "Prompt Vault rejected the mapped prompt"),
                    401: ("authentication_failed", "Prompt Vault authentication failed"),
                    403: ("authorization_failed", "Prompt Vault authorization failed"),
                    404: ("incompatible_endpoint", "Prompt Vault endpoint is incompatible"),
                    429: ("rate_limited", "Prompt Vault rate limited delivery"),
                }
                if status in codes:
                    code, message = codes[status]
                    raise DestinationDeliveryError(message, code=code, http_status=status, request_id=request_id, response_metadata=metadata)
                if status >= 500:
                    raise DestinationDeliveryError("Prompt Vault is unavailable", code="unavailable", http_status=status, request_id=request_id, response_metadata=metadata)
                raise DestinationDeliveryError("Prompt Vault returned an unexpected response", code="unexpected_response", http_status=status, request_id=request_id, response_metadata=metadata)
            except DestinationDeliveryError as exc:
                last_error = exc
                if exc.code not in {"rate_limited", "unavailable", "timeout"} or attempt >= self.profile.retry.max_attempts:
                    raise
                delay = min(self.profile.retry.initial_backoff_seconds * (2 ** (attempt - 1)), self.profile.retry.max_backoff_seconds)
                if delay:
                    time.sleep(delay)
        assert last_error is not None
        raise last_error
