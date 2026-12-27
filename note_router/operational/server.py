from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import socket
import stat

from .config import ConfigurationError, is_loopback_host
from .pipeline import OperationalRouter


_CAPTURE_RE = re.compile(r"^/api/captures/([^/]+)$")
_CAPTURE_IMAGE_RE = re.compile(r"^/api/captures/([^/]+)/image$")
_CAPTURE_RETRY_RE = re.compile(r"^/api/captures/([^/]+)/retry$")
_REVIEW_RE = re.compile(r"^/api/review/([^/]+)/(approve|reroute|dismiss)$")
_ROUTE_RETRY_RE = re.compile(r"^/api/routes/(\d+)/retry$")
_DESTINATION_HEALTH_RE = re.compile(r"^/api/destinations/([a-z][a-z0-9-]{2,63})/health$")
_DESTINATION_DRY_RUN_RE = re.compile(r"^/api/destinations/([a-z][a-z0-9-]{2,63})/dry-run$")

_DASHBOARD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Handwritten Note Router</title>
<style>
:root{font-family:Inter,system-ui,sans-serif;color-scheme:light dark;background:#111827;color:#f9fafb}
body{margin:0}.shell{max-width:1180px;margin:auto;padding:24px}.top{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1{margin:0;font-size:clamp(1.7rem,4vw,2.6rem)}.muted{color:#9ca3af}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:22px 0}.card,.item{background:#1f2937;border:1px solid #374151;border-radius:14px;padding:16px}.metric{font-size:1.8rem;font-weight:750}.items{display:grid;gap:12px}.item h3{margin:.1rem 0 .5rem}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,select,input{border:1px solid #4b5563;border-radius:9px;background:#111827;color:#fff;padding:9px 12px}button{cursor:pointer}button:hover{background:#374151}.danger{border-color:#b91c1c}.error{white-space:pre-wrap;color:#fca5a5}.ok{color:#86efac}pre{overflow:auto;background:#111827;padding:12px;border-radius:10px}a{color:#93c5fd}@media(max-width:600px){.shell{padding:15px}.row>*{flex:1}}
</style>
</head>
<body><main class="shell">
<div class="top"><div><h1>Handwritten Note Router</h1><div class="muted">Local review and recovery workspace</div></div><div class="row"><button id="scan">Scan inbox</button><button id="recover">Recover routes</button><button id="refresh">Refresh</button></div></div>
<div id="error" class="error"></div><section id="metrics" class="grid"></section>
<h2>Destination and provider status</h2><section id="integrations" class="items"></section>
<h2>Needs attention</h2><section id="review" class="items"></section>
<h2>Recent captures</h2><section id="captures" class="items"></section>
</main>
<script>
const $=s=>document.querySelector(s);const esc=s=>String(s??'').replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[c]));
async function api(path,options={}){const response=await fetch(path,{headers:{'Content-Type':'application/json'},...options});const data=await response.json();if(!response.ok)throw new Error(data.error||response.statusText);return data}
function total(v){return Object.values(v||{}).reduce((a,b)=>a+Number(b),0)}
async function refresh(){try{$('#error').textContent='';const [status,review,captures]=await Promise.all([api('/api/status'),api('/api/review'),api('/api/captures')]);const cards=[['Captures',total(status.captures)],['Routed',status.objects?.routed||0],['Review',review.length],['Failed routes',status.routes?.failed||0],['Integrity',status.integrity?.ok?'OK':'CHECK']];$('#metrics').innerHTML=cards.map(([a,b])=>`<article class="card"><div class="muted">${esc(a)}</div><div class="metric">${esc(b)}</div></article>`).join('');$('#review').innerHTML=review.length?review.map(o=>`<article class="item"><h3>${esc(o.title)}</h3><div class="muted">${esc(o.kind)} · confidence ${Number(o.confidence).toFixed(2)} · route ${esc(o.destination||'unassigned')}/${esc(o.route_key||'')}</div><p>${esc(o.content)}</p><div class="row"><button data-action="approve" data-id="${esc(o.id)}">Approve</button><select data-destination="${esc(o.id)}"><option value="planner_buckets">Planner Buckets</option><option value="prompt_vault">Prompt Vault</option><option value="knowledge">Knowledge</option><option value="unrouted">Unrouted</option></select><input data-route-key="${esc(o.id)}" value="${esc(o.route_key||'Inbox')}" aria-label="Route key"><button data-action="reroute" data-id="${esc(o.id)}">Reroute</button>${o.route_id?`<button data-action="retry" data-route="${o.route_id}">Retry delivery</button>`:''}<button class="danger" data-action="dismiss" data-id="${esc(o.id)}">Dismiss</button></div>${o.route_error?`<pre class="error">${esc(o.route_error)}</pre>`:''}</article>`).join(''):'<div class="card ok">Nothing currently needs review.</div>';$('#captures').innerHTML=captures.map(c=>`<article class="item"><h3>${esc(c.id)}</h3><div class="muted">${esc(c.status)} · ${esc(c.media_type)} · ${esc(c.updated_at)}</div>${c.error?`<pre class="error">${esc(c.error)}</pre>`:''}<a href="/api/captures/${encodeURIComponent(c.id)}">Inspect JSON</a> · <a href="/api/captures/${encodeURIComponent(c.id)}/image">Open source</a> · <button data-action="retry-capture" data-capture="${esc(c.id)}">Retry capture</button></article>`).join('')}catch(error){$('#error').textContent=error.stack||error.message}}
async function post(path,body={}){await api(path,{method:'POST',body:JSON.stringify(body)});await refresh()}
document.addEventListener('click',async event=>{const button=event.target.closest('button');if(!button)return;try{if(button.id==='scan')return post('/api/scan',{force:true});if(button.id==='recover')return post('/api/recover');if(button.id==='refresh')return refresh();const action=button.dataset.action;if(!action)return;const id=button.dataset.id;if(action==='retry')return post(`/api/routes/${button.dataset.route}/retry`);if(action==='retry-capture')return post(`/api/captures/${encodeURIComponent(button.dataset.capture)}/retry`);if(action==='reroute'){const destination=document.querySelector(`[data-destination="${CSS.escape(id)}"]`).value;const route_key=document.querySelector(`[data-route-key="${CSS.escape(id)}"]`).value;return post(`/api/review/${encodeURIComponent(id)}/reroute`,{destination,route_key})}return post(`/api/review/${encodeURIComponent(id)}/${action}`)}catch(error){$('#error').textContent=error.stack||error.message}});refresh();setInterval(refresh,15000);
async function refreshIntegrations(){try{const [destinations,providers,acceptance,benchmarks]=await Promise.all([api('/api/destinations'),api('/api/providers'),api('/api/acceptance'),api('/api/benchmarks')]);const destinationRows=destinations.map(d=>`<article class="item"><h3>${esc(d.display_name||d.id)}</h3><div class="muted">${esc(d.adapter)} · requested ${esc(d.delivery_mode)} · ${d.enabled?'enabled':'disabled'} · credential ${d.credential_available?'available':'unavailable'}</div><div>${esc(d.health?.status||'not checked')}${d.last_delivery?` · actual ${esc(d.last_delivery.actual_delivery_mode)} · ${esc(d.last_delivery.status)}`:''}</div>${d.handoff_display?`<div class="muted">Planner handoff: ${esc(d.handoff_display)}</div>`:''}</article>`).join('');const providerRows=providers.map(p=>`<article class="item"><h3>${esc(p.id)}</h3><div class="muted">${p.available?'available':'unavailable'} · ${esc(p.version||'unknown')}</div></article>`).join('');const acceptanceText=acceptance?.report?.metrics?`Latest acceptance: CER ${esc(acceptance.report.metrics.character_error_rate??'not measured')} · WER ${esc(acceptance.report.metrics.word_error_rate??'not measured')}`:'No acceptance report yet.';const benchmarkText=benchmarks.length?`Latest benchmark: ${esc(benchmarks[0].run_id)}`:'No benchmark report yet.';$('#integrations').innerHTML=destinationRows+providerRows+`<article class="item"><h3>Quality evidence</h3><div>${esc(acceptanceText)}</div><div>${esc(benchmarkText)}</div></article>`}catch(error){$('#error').textContent=error.stack||error.message}}refreshIntegrations();setInterval(refreshIntegrations,15000);
</script></body></html>"""


def _host_from_header(value: str | None) -> str:
    if not value:
        return ""
    value = value.strip()
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end >= 0 else value
    if value.count(":") == 1:
        return value.rsplit(":", 1)[0]
    return value


def _safe_origin(value: str | None) -> bool:
    if value is None:
        return True
    try:
        parsed = urlsplit(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and is_loopback_host(parsed.hostname)
    except ValueError:
        return False


class _CaptureImageError(RuntimeError):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def _path_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    # Windows reports different ``st_ctime_ns`` values for a pathname and an open handle to the
    # same file, so use the stable identity fields shared by both views. Checksum verification
    # below still detects same-size/same-timestamp content tampering.
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _link_or_reparse(value: os.stat_result) -> bool:
    attributes = getattr(value, "st_file_attributes", 0)
    return stat.S_ISLNK(value.st_mode) or bool(
        attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _safe_managed_source(path: Path, root: Path) -> tuple[Path, os.stat_result]:
    """Validate the lexical managed path without following a link/reparse component."""

    if not path.is_absolute() or not root.is_absolute():
        raise _CaptureImageError(HTTPStatus.CONFLICT, "Managed source failed safety validation")
    source = Path(os.path.abspath(path))
    managed_root = Path(os.path.abspath(root))
    try:
        relative = source.relative_to(managed_root)
    except ValueError:
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source failed containment validation"
        ) from None
    if not relative.parts or (os.name == "nt" and any(":" in part for part in relative.parts)):
        raise _CaptureImageError(HTTPStatus.CONFLICT, "Managed source failed safety validation")

    cursor = managed_root
    for index, part in enumerate(relative.parts):
        if index == 0:
            try:
                root_info = cursor.lstat()
            except FileNotFoundError:
                raise _CaptureImageError(
                    HTTPStatus.NOT_FOUND, "Managed source is unavailable"
                ) from None
            except OSError:
                raise _CaptureImageError(
                    HTTPStatus.CONFLICT, "Managed source failed safety validation"
                ) from None
            if _link_or_reparse(root_info) or not stat.S_ISDIR(root_info.st_mode):
                raise _CaptureImageError(
                    HTTPStatus.CONFLICT, "Managed source failed safety validation"
                )
        cursor = cursor / part
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            raise _CaptureImageError(
                HTTPStatus.NOT_FOUND, "Managed source is unavailable"
            ) from None
        except OSError:
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source failed safety validation"
            ) from None
        if _link_or_reparse(info):
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source failed safety validation"
            )
        if index < len(relative.parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source failed safety validation"
            )

    if not stat.S_ISREG(info.st_mode):
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source is not a safe regular file"
        )
    return source, info


def _read_capture_image(
    capture: dict[str, Any], root: Path, maximum: int
) -> tuple[Path, bytes]:
    """Read one managed original with bounded, stable, checksum-verified semantics."""

    raw_path = capture.get("managed_path")
    expected_sha256 = capture.get("sha256")
    if (
        not isinstance(raw_path, str)
        or not raw_path
        or not isinstance(expected_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
    ):
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source evidence failed validation"
        )
    try:
        candidate = Path(raw_path)
    except (OSError, TypeError, ValueError):
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source evidence failed validation"
        ) from None
    source, path_before = _safe_managed_source(candidate, root)
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source size policy is invalid"
        )
    if path_before.st_size > maximum:
        raise _CaptureImageError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Managed source exceeds the configured size limit"
        )

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    try:
        try:
            descriptor = os.open(source, flags)
        except FileNotFoundError:
            raise _CaptureImageError(
                HTTPStatus.NOT_FOUND, "Managed source is unavailable"
            ) from None
        except OSError:
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source failed safety validation"
            ) from None
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _path_identity(opened) != _path_identity(path_before):
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source changed before it could be read"
            )
        if opened.st_size > maximum:
            raise _CaptureImageError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "Managed source exceeds the configured size limit",
            )

        digest = hashlib.sha256()
        chunks: list[bytes] = []
        total = 0
        while True:
            try:
                chunk = os.read(descriptor, min(1024 * 1024, maximum + 1 - total))
            except InterruptedError:
                continue
            except OSError:
                raise _CaptureImageError(
                    HTTPStatus.CONFLICT, "Managed source could not be read safely"
                ) from None
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise _CaptureImageError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "Managed source exceeds the configured size limit",
                )
            digest.update(chunk)
            chunks.append(chunk)
        handle_after = os.fstat(descriptor)
        source_after, path_after = _safe_managed_source(source, root)
        if (
            source_after != source
            or _path_identity(opened) != _path_identity(handle_after)
            or _path_identity(path_before) != _path_identity(path_after)
            or total != opened.st_size
        ):
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source changed while it was being read"
            )
        if digest.hexdigest() != expected_sha256:
            raise _CaptureImageError(
                HTTPStatus.CONFLICT, "Managed source checksum failed verification"
            )
        return source, b"".join(chunks)
    except _CaptureImageError:
        raise
    except OSError:
        raise _CaptureImageError(
            HTTPStatus.CONFLICT, "Managed source could not be read safely"
        ) from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


class OperationalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, router: OperationalRouter):
        host = str(address[0])
        if not is_loopback_host(host):
            raise ConfigurationError("The operational HTTP server may bind only to loopback")
        try:
            resolved = socket.getaddrinfo(host, int(address[1]), type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ConfigurationError("The operational HTTP bind host could not be resolved") from exc
        if not resolved or any(
            not ipaddress.ip_address(str(item[4][0])).is_loopback for item in resolved
        ):
            raise ConfigurationError("The operational HTTP bind host must resolve only to loopback")
        self.router = router
        super().__init__(address, OperationalHandler)


class OperationalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HandwrittenNoteRouter/0.3"

    @property
    def router(self) -> OperationalRouter:
        return self.server.router  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        print(f"[http] {self.client_address[0]} - {format % args}")

    def parse_request(self) -> bool:
        if not super().parse_request():
            self.close_connection=True
            return False
        self.close_connection = self.close_connection or False
        if self.headers.get_all("Transfer-Encoding",[]):
            return self._gate_error(HTTPStatus.BAD_REQUEST,"Transfer-Encoding is unsupported")
        lengths=self.headers.get_all("Content-Length",[])
        if len(lengths)>1:
            return self._gate_error(HTTPStatus.BAD_REQUEST,"Duplicate Content-Length is rejected")
        length=0
        if lengths:
            try:
                if not lengths[0].isdigit(): raise ValueError
                length=int(lengths[0])
            except ValueError:
                return self._gate_error(HTTPStatus.BAD_REQUEST,"Invalid Content-Length")
            if length>self.router.config.max_request_bytes:
                return self._gate_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,"Request body is too large",
                                        drain=min(length,self.router.config.max_request_bytes+1))
        hosts=self.headers.get_all("Host",[])
        if len(hosts)!=1 or not is_loopback_host(_host_from_header(hosts[0])):
            return self._gate_error(HTTPStatus.MISDIRECTED_REQUEST,
                                    "Exactly one loopback Host is required",drain=length)
        if self.command not in {"GET","HEAD"} and not _safe_origin(self.headers.get("Origin")):
            return self._gate_error(HTTPStatus.FORBIDDEN,
                                    "Cross-origin browser mutations are rejected",drain=length)
        if self.command not in {"GET","HEAD","POST"}:
            return self._gate_error(HTTPStatus.METHOD_NOT_ALLOWED,"Method not allowed",
                                    allow=True,drain=length)
        if self.command in {"GET","HEAD"} and length:
            return self._gate_error(HTTPStatus.BAD_REQUEST,
                                    f"{self.command} request bodies are rejected",drain=length)
        return True

    def _gate_error(self, status: int, message: str, *, allow: bool=False, drain: int=0) -> bool:
        self.close_connection=True
        if drain:
            try:
                self.connection.settimeout(0.1)
                self.rfile.read(drain)
            except (OSError,socket.timeout):
                pass
        data=(json.dumps({"status":int(status),"error":message})+"\n").encode()
        self._send(status,data,"application/json; charset=utf-8",head=self.command=="HEAD",
                   extra_headers={"Allow":"GET, HEAD, POST"} if allow else None)
        return False

    def _headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )

    def _send(self, status: int, data: bytes, content_type: str, *, head: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self._headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def _json(self, status: int, value: Any, *, head: bool = False) -> None:
        self._send(
            status,
            (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
            "application/json; charset=utf-8",
            head=head,
        )

    def _error(self, status: int, message: str, *, head: bool = False) -> None:
        self._json(status, {"status": status, "error": message}, head=head)

    def _allowed(self) -> bool:
        if not is_loopback_host(_host_from_header(self.headers.get("Host"))):
            self._consume_rejected_body()
            self._error(HTTPStatus.MISDIRECTED_REQUEST, "Host must resolve to loopback")
            return False
        if self.command not in {"GET", "HEAD"} and not _safe_origin(self.headers.get("Origin")):
            self._consume_rejected_body()
            self._error(HTTPStatus.FORBIDDEN, "Cross-origin browser mutations are rejected")
            return False
        return True

    def _consume_rejected_body(self) -> None:
        """Drain only a valid bounded body before closing so the error is observable."""
        self.close_connection = True
        if self.headers.get("Transfer-Encoding"):
            return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            return
        try:
            length = int(lengths[0])
        except ValueError:
            return
        if 0 < length <= self.router.config.max_request_bytes:
            self.rfile.read(length)

    def _body(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise ValueError("Transfer-Encoding is unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(set(lengths)) > 1 or len(lengths) > 1:
            self.close_connection = True
            raise ValueError("Conflicting Content-Length")
        raw = lengths[0] if lengths else None
        if not raw:
            return {}
        try:
            length = int(raw)
        except ValueError as exc:
            self.close_connection = True
            raise ValueError("Invalid Content-Length") from exc
        if length < 0:
            self.close_connection = True
            raise ValueError("Invalid Content-Length")
        if length > self.router.config.max_request_bytes:
            self.close_connection = True
            raise OverflowError("Request body is too large")
        if length == 0:
            return {}
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            # Drain a known bounded body before closing.  This avoids a Windows TCP reset race
            # that can hide the deliberate 400 response from a compliant client.
            self._consume_rejected_body()
            raise ValueError("Mutation bodies must use application/json")
        try:
            self.connection.settimeout(2.0)
            data = self.rfile.read(length)
            if len(data) != length:
                self.close_connection = True
                raise ValueError("Incomplete request body")
            value = json.loads(data.decode("utf-8"))
        except socket.timeout as exc:
            self.close_connection=True
            raise ValueError("Incomplete request body timed out") from exc
        except (UnicodeError, json.JSONDecodeError) as exc:
            self.close_connection = True
            raise ValueError("Request body must be valid UTF-8 JSON") from exc
        finally:
            if not self.close_connection:
                self.connection.settimeout(None)
        if not isinstance(value, dict):
            self.close_connection = True
            raise ValueError("JSON request body must be an object")
        return value

    def do_HEAD(self) -> None:
        self._get(head=True)

    def do_GET(self) -> None:
        self._get(head=False)

    def _get(self, *, head: bool) -> None:
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self._send(HTTPStatus.OK, _DASHBOARD.encode("utf-8"), "text/html; charset=utf-8", head=head)
                return
            if path == "/api/status":
                self._json(HTTPStatus.OK, self.router.status(), head=head)
                return
            if path == "/api/health":
                integrity = self.router.store.integrity()
                self._json(HTTPStatus.OK if integrity["ok"] else HTTPStatus.SERVICE_UNAVAILABLE, integrity, head=head)
                return
            if path == "/api/captures":
                self._json(HTTPStatus.OK, self.router.store.recent_captures(), head=head)
                return
            if path == "/api/review":
                self._json(HTTPStatus.OK, self.router.store.review_objects(), head=head)
                return
            if path == "/api/destinations":
                self._json(HTTPStatus.OK, self.router.list_destinations(), head=head)
                return
            if path == "/api/providers":
                self._json(HTTPStatus.OK, self.router.list_providers(), head=head)
                return
            if path == "/api/acceptance":
                self._json(HTTPStatus.OK, self.router.store.latest_acceptance() or {}, head=head)
                return
            if path == "/api/benchmarks":
                self._json(HTTPStatus.OK, self.router.store.benchmark_runs(), head=head)
                return
            if path == "/api/exports/planner-v2":
                self._send(HTTPStatus.OK, self.router.planner_export_bytes(), "application/json", head=head)
                return
            match = _CAPTURE_IMAGE_RE.fullmatch(path)
            if match:
                capture = self.router.store.get_capture(match.group(1))
                if capture is None:
                    self._error(HTTPStatus.NOT_FOUND, "Capture not found", head=head)
                    return
                try:
                    source, data = _read_capture_image(
                        capture,
                        self.router.config.originals_dir,
                        self.router.config.max_file_bytes,
                    )
                except _CaptureImageError as exc:
                    self._error(exc.status, str(exc), head=head)
                    return
                self._send(
                    HTTPStatus.OK,
                    data,
                    mimetypes.guess_type(source.name)[0] or "application/octet-stream",
                    head=head,
                )
                return
            match = _CAPTURE_RE.fullmatch(path)
            if match:
                capture = self.router.store.get_capture(match.group(1))
                if capture is None:
                    self._error(HTTPStatus.NOT_FOUND, "Capture not found", head=head)
                else:
                    self._json(HTTPStatus.OK, capture, head=head)
                return
            self._error(HTTPStatus.NOT_FOUND, "Resource not found", head=head)
        except Exception as exc:
            self._exception(exc, head=head)

    def do_POST(self) -> None:
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        try:
            body = self._body()
            if path == "/api/scan":
                self._json(
                    HTTPStatus.OK,
                    [asdict(item) for item in self.router.scan_once(force=bool(body.get("force")))],
                )
                return
            if path == "/api/recover":
                self._json(HTTPStatus.OK, self.router.recover_routes())
                return
            if path == "/api/reload-rules":
                self.router.reload_rules()
                self._json(HTTPStatus.OK, {"reloaded": True})
                return
            if path == "/api/destinations/reload":
                self._json(HTTPStatus.OK, {"profiles": self.router.reload_destinations()})
                return
            match = _DESTINATION_HEALTH_RE.fullmatch(path)
            if match:
                self._json(HTTPStatus.OK, self.router.destination_health(match.group(1)))
                return
            match = _DESTINATION_DRY_RUN_RE.fullmatch(path)
            if match:
                if body.get("object_id") is not None:
                    obj = self.router.store.get_object(str(body["object_id"]))
                    if obj is None:
                        raise KeyError(str(body["object_id"]))
                    route = self.router.store.latest_route_for_object(obj["id"])
                    if route is None:
                        raise ValueError("Object has no active route")
                    detailed = self.router.store.get_route(int(route["id"]))
                    assert detailed is not None
                    result = self.router.destination_dry_run(match.group(1), detailed)
                else:
                    fixture = body.get("fixture", {})
                    if not isinstance(fixture, dict):
                        raise ValueError("dry-run fixture must be an object")
                    result = self.router.destination_dry_run_fixture(match.group(1), fixture)
                self._json(HTTPStatus.OK, result)
                return
            match = _ROUTE_RETRY_RE.fullmatch(path)
            if match:
                self._json(HTTPStatus.OK, self.router.retry_route(int(match.group(1))))
                return
            match = _CAPTURE_RETRY_RE.fullmatch(path)
            if match:
                self._json(HTTPStatus.OK, asdict(self.router.retry_capture(
                    match.group(1), body.get("transcription"))))
                return
            match = _REVIEW_RE.fullmatch(path)
            if match:
                object_id, action = match.groups()
                if action == "approve":
                    value = self.router.approve_object(object_id)
                elif action == "dismiss":
                    value = self.router.dismiss_object(object_id)
                else:
                    destination = str(body.get("destination", "")).strip()
                    if not destination:
                        raise ValueError("destination is required")
                    value = self.router.reroute_object(
                        object_id,
                        destination,
                        str(body.get("route_key", "Inbox")),
                        str(body["note"]) if body.get("note") is not None else None,
                    )
                self._json(HTTPStatus.OK, value)
                return
            self._error(HTTPStatus.NOT_FOUND, "API route not found")
        except OverflowError as exc:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
            self.wfile.flush()
            try:
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        except Exception as exc:
            self._exception(exc)

    def do_OPTIONS(self) -> None:
        if not self._allowed():
            return
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Length") not in {None, "0"}:
            self._consume_rejected_body()
        data = (json.dumps({"status": 405, "error": "Method not allowed"}) + "\n").encode()
        self._send(HTTPStatus.METHOD_NOT_ALLOWED, data, "application/json; charset=utf-8",
                   extra_headers={"Allow": "GET, HEAD, POST"})

    do_PUT = do_OPTIONS
    do_PATCH = do_OPTIONS
    do_DELETE = do_OPTIONS
    do_TRACE = do_OPTIONS
    do_CONNECT = do_OPTIONS

    def _exception(self, exc: Exception, *, head: bool = False) -> None:
        if isinstance(exc, (KeyError, FileNotFoundError)):
            status = HTTPStatus.NOT_FOUND
        elif isinstance(exc, (ValueError, ConfigurationError)):
            status = HTTPStatus.BAD_REQUEST
        elif isinstance(exc, RuntimeError):
            status = HTTPStatus.CONFLICT
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        self._error(status, str(exc), head=head)


def create_server(router: OperationalRouter) -> OperationalHTTPServer:
    if not is_loopback_host(router.config.host):
        raise ConfigurationError("The HTTP server may bind only to loopback")
    return OperationalHTTPServer((router.config.host, router.config.port), router)
