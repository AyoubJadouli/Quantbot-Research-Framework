from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import random
import secrets
import socketserver
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import parse_qs, urlencode, urlparse

import requests
import yaml

from quantbot.supervisor.schema import SupervisorDecision

AUTH_PORT_MIN = 48801
AUTH_PORT_MAX = 48802
AUTH_CALLBACK_TIMEOUT_SECONDS = 180
DEFAULT_CALLBACK_PATH = "/auth/oca"
LOCAL_CALLBACK_HOSTS = {"127.0.0.1", "localhost"}
DEFAULT_STATE_DIR = Path(
    os.environ.get("QUANTBOT_OCA_STATE_DIR", Path.home() / "cache" / "OCAStarter")
)
REASONING_MODELS_WITH_TEMP_RESTRICTIONS = ("o1-mini", "o3-mini", "o4-mini")


class AuthConfig(Protocol):
    mode: str
    idcs_url: str
    client_id: str
    scopes: str
    oca_base_url: str
    redirect_uri: str


@dataclass
class OcaRuntimeConfig:
    mode: str
    idcs_url: str
    client_id: str
    scopes: str
    oca_base_url: str
    redirect_uri: str
    selected_model: str
    temperature: float | int | None
    max_tokens: int | None
    thinking_budget_tokens: int
    use_prompt_cache: bool


def default_config_path() -> Path:
    return (DEFAULT_STATE_DIR / "config.yaml").expanduser()


def default_token_path() -> Path:
    return (DEFAULT_STATE_DIR / "token.json").expanduser()


def load_tokens(token_path: Path) -> dict[str, Any] | None:
    if not token_path.exists():
        return None
    with token_path.open("r", encoding="utf-8") as file_handle:
        loaded = json.load(file_handle)
    return cast(dict[str, Any], loaded)


def save_tokens(token_path: Path, tokens: dict[str, Any]) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(json.dumps(tokens, indent=2), encoding="utf-8")
    with suppress(OSError):
        os.chmod(token_path, 0o600)


def base64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def generate_code_verifier(length: int = 64) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
    return "".join(secrets.choice(alphabet) for _ in range(length))


def code_challenge_from_verifier(verifier: str) -> str:
    return base64url(hashlib.sha256(verifier.encode("utf-8")).digest())


def decode_jwt_payload(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    padded = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def token_is_expiring_soon(access_token: str, skew_seconds: int = 300) -> bool:
    payload = decode_jwt_payload(access_token)
    exp = payload.get("exp")
    if not exp:
        return True
    return time.time() > (int(exp) - skew_seconds)


def get_user_info(id_token: str, access_token: str) -> dict[str, Any]:
    payload = decode_jwt_payload(id_token or access_token)
    subject = payload.get("sub") or payload.get("email") or "unknown"
    return {
        "uid": subject,
        "display_name": payload.get("name") or subject,
        "email": payload.get("email") or subject,
    }


def calculate_expires_at(
    token_response: dict[str, Any],
    fallback: dict[str, Any] | None = None,
) -> int | None:
    expires_in = token_response.get("expires_in")
    if expires_in is not None:
        try:
            return int(time.time()) + int(expires_in)
        except (TypeError, ValueError):
            pass

    payload = decode_jwt_payload(token_response.get("access_token", ""))
    exp = payload.get("exp")
    if exp is not None:
        try:
            return int(exp)
        except (TypeError, ValueError):
            pass

    if fallback and fallback.get("expires_at") is not None:
        try:
            return int(fallback["expires_at"])
        except (TypeError, ValueError):
            return None
    return None


class OAuthCallbackHandler(http.server.BaseHTTPRequestHandler):
    server_version = "QuantbotOcaAuth/1.0"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query_string = parse_qs(parsed.query)
        server = cast(Any, self.server)
        expected_auth_path = getattr(server, "expected_auth_path", DEFAULT_CALLBACK_PATH)
        is_auth_callback = parsed.path == expected_auth_path
        server.auth_path = parsed.path

        if is_auth_callback:
            server.auth_code = query_string.get("code", [None])[0]
            server.auth_state = query_string.get("state", [None])[0]
            server.auth_error = query_string.get("error", [None])[0]
            server.auth_error_description = query_string.get("error_description", [None])[0]

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()

        if server.auth_error:
            description = server.auth_error_description or server.auth_error
            html = (
                "<html><body><h2>Authentication failed.</h2>"
                f"<p>{description}</p>"
                "<p>You can close this window and return to the terminal.</p></body></html>"
            )
        else:
            html = (
                "<html><body><h2>Authentication received.</h2>"
                "<p>You can close this window and return to the terminal.</p></body></html>"
            )
        self.wfile.write(html.encode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        return


class OAuthServer(socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[http.server.BaseHTTPRequestHandler],
    ):
        super().__init__(server_address, handler_class)
        self.expected_auth_path: str = DEFAULT_CALLBACK_PATH
        self.auth_path: str | None = None
        self.auth_code: str | None = None
        self.auth_state: str | None = None
        self.auth_error: str | None = None
        self.auth_error_description: str | None = None


def resolve_callback_binding(redirect_uri: str) -> tuple[str, int | None, str]:
    parsed_redirect = urlparse(redirect_uri)
    if parsed_redirect.scheme != "http" or parsed_redirect.hostname not in LOCAL_CALLBACK_HOSTS:
        raise RuntimeError(
            f"Unsupported redirect_uri '{redirect_uri}'. Expected an http localhost/127.0.0.1 "
            "callback."
        )

    callback_host = parsed_redirect.hostname or "127.0.0.1"
    callback_path = parsed_redirect.path or DEFAULT_CALLBACK_PATH
    configured_port = parsed_redirect.port

    if configured_port is None:
        return callback_host, None, callback_path

    if AUTH_PORT_MIN <= configured_port <= AUTH_PORT_MAX:
        return callback_host, configured_port, callback_path

    return callback_host, None, callback_path


def build_callback_url(host: str, port: int, path: str) -> str:
    normalized_path = path if path.startswith("/") else f"/{path}"
    return f"http://{host}:{port}{normalized_path}"


def iter_candidate_ports(preferred_port: int | None = None) -> list[int]:
    ports = list(range(AUTH_PORT_MIN, AUTH_PORT_MAX + 1))
    system_random = random.SystemRandom()
    system_random.shuffle(ports)

    if preferred_port is None:
        return ports

    if preferred_port in ports:
        ports.remove(preferred_port)
    return [preferred_port, *ports]


def start_callback_server(
    host: str = "127.0.0.1",
    preferred_port: int | None = None,
    callback_path: str = DEFAULT_CALLBACK_PATH,
) -> tuple[OAuthServer, int, threading.Thread]:
    last_error: OSError | None = None
    for candidate_port in iter_candidate_ports(preferred_port):
        try:
            server = OAuthServer((host, candidate_port), OAuthCallbackHandler)
            server.expected_auth_path = (
                callback_path if callback_path.startswith("/") else f"/{callback_path}"
            )
            bound_port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            return server, bound_port, thread
        except OSError as exc:
            last_error = exc
            continue

    raise RuntimeError(
        "Unable to bind a local OAuth callback server in the port range "
        f"{AUTH_PORT_MIN}-{AUTH_PORT_MAX}."
    ) from last_error


def open_authentication_window(authorize_url: str) -> bool:
    try:
        if webbrowser.open_new(authorize_url):
            return True
    except webbrowser.Error:
        pass

    try:
        if webbrowser.open(authorize_url, new=1, autoraise=True):
            return True
    except webbrowser.Error:
        return False
    return False


def discover_token_endpoint(idcs_url: str) -> str:
    response = requests.get(f"{idcs_url.rstrip('/')}/.well-known/openid-configuration", timeout=30)
    response.raise_for_status()
    data = response.json()
    token_endpoint = data.get("token_endpoint")
    if not token_endpoint:
        raise RuntimeError("token_endpoint not found in OIDC discovery document")
    return str(token_endpoint)


class OcaAuthManager:
    def __init__(self, token_path: Path):
        self.token_path = token_path.expanduser()

    def load_tokens(self) -> dict[str, Any] | None:
        return load_tokens(self.token_path)

    def save_tokens(self, tokens: dict[str, Any]) -> None:
        save_tokens(self.token_path, tokens)

    def interactive_login(self, cfg: AuthConfig) -> dict[str, Any]:
        callback_host, preferred_port, callback_path = resolve_callback_binding(cfg.redirect_uri)
        server, port, server_thread = start_callback_server(
            callback_host,
            preferred_port,
            callback_path,
        )
        callback_url = build_callback_url(callback_host, port, callback_path)

        state = secrets.token_urlsafe(24)
        nonce = secrets.token_urlsafe(24)
        code_verifier = generate_code_verifier()
        code_challenge = code_challenge_from_verifier(code_verifier)

        authorize_url = (
            f"{cfg.idcs_url.rstrip('/')}/oauth2/v1/authorize?"
            + urlencode(
                {
                    "client_id": cfg.client_id,
                    "response_type": "code",
                    "scope": cfg.scopes,
                    "code_challenge": code_challenge,
                    "code_challenge_method": "S256",
                    "redirect_uri": callback_url,
                    "state": state,
                    "nonce": nonce,
                }
            )
        )

        opened = open_authentication_window(authorize_url)
        if not opened:
            print(f"Open this URL to authenticate:\n{authorize_url}\n")

        deadline = time.time() + AUTH_CALLBACK_TIMEOUT_SECONDS
        try:
            while time.time() < deadline:
                if server.auth_error:
                    description = server.auth_error_description or server.auth_error
                    raise RuntimeError(f"Authentication failed: {description}")
                if server.auth_code:
                    break
                time.sleep(0.2)

            if not server.auth_code:
                if server.auth_path and server.auth_path != callback_path:
                    raise RuntimeError(
                        f"OAuth callback hit unexpected path '{server.auth_path}'. "
                        f"Expected '{callback_path}'."
                    )
                raise TimeoutError("Timed out waiting for OAuth callback")

            if server.auth_state != state:
                raise RuntimeError("State verification failed")

            token_endpoint = discover_token_endpoint(cfg.idcs_url)
            response = requests.post(
                token_endpoint,
                data={
                    "grant_type": "authorization_code",
                    "code": server.auth_code,
                    "redirect_uri": callback_url,
                    "client_id": cfg.client_id,
                    "code_verifier": code_verifier,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=30,
            )
            response.raise_for_status()
            tokens = response.json()

            id_token = tokens.get("id_token")
            if not id_token:
                raise RuntimeError("No id_token returned by IDCS")

            id_payload = decode_jwt_payload(id_token)
            if id_payload.get("nonce") != nonce:
                raise RuntimeError("Nonce verification failed")

            saved = {
                "access_token": tokens.get("access_token"),
                "refresh_token": tokens.get("refresh_token"),
                "id_token": id_token,
                "token_type": tokens.get("token_type", "Bearer"),
                "scope": tokens.get("scope", cfg.scopes),
                "saved_at": int(time.time()),
                "expires_at": calculate_expires_at(tokens),
                "mode": cfg.mode,
                "idcs_url": cfg.idcs_url,
                "client_id": cfg.client_id,
                "oca_base_url": cfg.oca_base_url,
                "redirect_uri": callback_url,
                "user": get_user_info(id_token, tokens.get("access_token", "")),
            }
            self.save_tokens(saved)
            return saved
        finally:
            server.shutdown()
            if server_thread.is_alive():
                server_thread.join(timeout=1)
            server.server_close()

    def ensure_valid_tokens(
        self,
        cfg: AuthConfig,
        tokens: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        current_tokens = tokens or self.load_tokens()
        if not current_tokens or not current_tokens.get("access_token"):
            return self.interactive_login(cfg)

        if current_tokens.get("mode") != cfg.mode:
            return self.interactive_login(cfg)

        if current_tokens.get("idcs_url") and current_tokens.get("idcs_url") != cfg.idcs_url:
            return self.interactive_login(cfg)

        if current_tokens.get("client_id") and current_tokens.get("client_id") != cfg.client_id:
            return self.interactive_login(cfg)

        if not token_is_expiring_soon(str(current_tokens["access_token"])):
            return current_tokens

        refresh_token = current_tokens.get("refresh_token")
        if not refresh_token:
            return self.interactive_login(cfg)

        return self.refresh_access_token(cfg, current_tokens)

    def refresh_access_token(self, cfg: AuthConfig, tokens: dict[str, Any]) -> dict[str, Any]:
        token_endpoint = discover_token_endpoint(cfg.idcs_url)
        response = requests.post(
            token_endpoint,
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                "client_id": cfg.client_id,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        if response.status_code >= 400:
            return self.interactive_login(cfg)

        refreshed = response.json()
        id_token = refreshed.get("id_token", tokens.get("id_token", ""))
        updated = {
            **tokens,
            "access_token": refreshed.get("access_token", tokens.get("access_token")),
            "refresh_token": refreshed.get("refresh_token", tokens.get("refresh_token")),
            "id_token": id_token,
            "scope": refreshed.get("scope", tokens.get("scope", cfg.scopes)),
            "saved_at": int(time.time()),
            "expires_at": calculate_expires_at(refreshed, tokens),
            "mode": cfg.mode,
            "idcs_url": cfg.idcs_url,
            "client_id": cfg.client_id,
            "oca_base_url": cfg.oca_base_url,
            "user": get_user_info(
                id_token,
                refreshed.get("access_token", tokens.get("access_token", "")),
            ),
        }
        self.save_tokens(updated)
        return updated


def require_config_value(section_name: str, key: str, value: Any) -> str:
    text = str(value or "").strip()
    if not text or "<" in text or ">" in text:
        raise RuntimeError(
            f"Missing OCA config value for {section_name}.{key}. "
            "Use an OCAStarter-compatible config.yaml with local OCA values."
        )
    return text


def normalize_thinking_budget(value: Any) -> int:
    if value in (None, "", False):
        return 0
    try:
        parsed = int(value)
        return max(parsed, 0)
    except (TypeError, ValueError):
        return 0


def load_runtime_config(config_path: Path) -> OcaRuntimeConfig:
    path = config_path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"OCA config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("OCA config root must be a mapping")

    app = raw.get("app", {})
    if not isinstance(app, dict):
        raise ValueError("OCA config app section must be a mapping")

    mode = str(app.get("mode", "internal"))
    section = raw.get(mode, {})
    if not isinstance(section, dict):
        raise ValueError(f"OCA config section '{mode}' must be a mapping")

    return OcaRuntimeConfig(
        mode=mode,
        idcs_url=require_config_value(mode, "idcs_url", section.get("idcs_url")),
        client_id=require_config_value(mode, "client_id", section.get("client_id")),
        scopes=str(section.get("scopes", "openid offline_access")),
        oca_base_url=require_config_value(mode, "oca_base_url", section.get("oca_base_url")),
        redirect_uri=str(app.get("redirect_uri", "http://127.0.0.1/auth/oca")),
        selected_model=str(app.get("selected_model", "")),
        temperature=app.get("temperature"),
        max_tokens=app.get("max_tokens"),
        thinking_budget_tokens=normalize_thinking_budget(app.get("thinking_budget_tokens", 0)),
        use_prompt_cache=bool(app.get("use_prompt_cache", False)),
    )


def generate_opc_request_id(task_id: str, token: str) -> str:
    def hash8(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]

    timestamp_hex = f"{int(time.time()):08x}"[-8:]
    random_hex = f"{secrets.randbits(32):08x}"
    return f"{hash8(token)}{hash8(task_id)}{timestamp_hex}{random_hex}"


def create_oca_headers(access_token: str, task_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "client": "Quantbot",
        "client-version": "0.1",
        "client-ide": "python-cli",
        "client-ide-version": sys.version.split()[0],
        "opc-request-id": generate_opc_request_id(task_id, access_token),
    }


def build_messages(prompt: str, use_prompt_cache: bool) -> list[dict[str, Any]]:
    user_message: dict[str, Any] = {"role": "user", "content": prompt}
    if use_prompt_cache:
        user_message["cache_control"] = {"type": "ephemeral"}
    return [user_message]


def build_payload(
    model: str,
    prompt: str,
    *,
    temperature: float | int | None,
    max_tokens: int | None,
    thinking_budget_tokens: int,
    use_prompt_cache: bool,
    session_id: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_messages(prompt, use_prompt_cache),
        "stream": True,
        "stream_options": {"include_usage": True},
        "litellm_session_id": session_id,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens:
        payload["max_tokens"] = max_tokens
        payload["max_completion_tokens"] = max_tokens
    if thinking_budget_tokens:
        effective_budget = thinking_budget_tokens
        if max_tokens and effective_budget >= max_tokens:
            effective_budget = max(int(max_tokens) - 1, 0)
        payload["thinking"] = {"type": "enabled", "budget_tokens": effective_budget}
        if any(name in model for name in REASONING_MODELS_WITH_TEMP_RESTRICTIONS):
            payload.pop("temperature", None)
    return payload


class OcaClient:
    def __init__(
        self,
        cfg: OcaRuntimeConfig,
        auth_manager: OcaAuthManager,
        timeout_seconds: float = 300.0,
    ) -> None:
        self.cfg = cfg
        self.auth_manager = auth_manager
        self.timeout_seconds = timeout_seconds

    def access_token(self) -> str:
        tokens = self.auth_manager.ensure_valid_tokens(self.cfg, self.auth_manager.load_tokens())
        access_token = tokens.get("access_token")
        if not access_token:
            raise RuntimeError("No OCA access token available after authentication")
        return str(access_token)

    def fetch_models(self) -> list[dict[str, Any]]:
        task_id = "models-refresh"
        headers = create_oca_headers(self.access_token(), task_id)
        url = f"{self.cfg.oca_base_url.rstrip('/')}/v1/model/info"
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        data = response.json()
        items = data.get("data") or []
        models: list[dict[str, Any]] = []
        for item in items:
            model_id = (item.get("litellm_params") or {}).get("model")
            if not model_id:
                continue
            info = item.get("model_info") or {}
            models.append(
                {
                    "id": model_id,
                    "description": info.get("description", ""),
                    "context_window": info.get("context_window"),
                    "supports_prompt_cache": bool(info.get("supports_caching", False)),
                    "supports_vision": bool(info.get("supports_vision", False)),
                    "temperature": info.get("temperature"),
                    "max_tokens": (item.get("litellm_params") or {}).get("max_tokens"),
                    "max_output_tokens": info.get("max_output_tokens"),
                    "supported_api_list": info.get("supported_api_list") or [],
                    "is_reasoning_model": bool(info.get("is_reasoning_model", False)),
                    "reasoning_effort_options": info.get("reasoning_effort_options") or [],
                    "thinking_config": info.get("thinking_config"),
                }
            )
        return models

    def stream_prompt(self, prompt: str, session_id: str) -> str:
        if not self.cfg.selected_model:
            raise RuntimeError("No selected OCA model configured")

        headers = create_oca_headers(self.access_token(), session_id)
        payload = build_payload(
            self.cfg.selected_model,
            prompt,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            thinking_budget_tokens=self.cfg.thinking_budget_tokens,
            use_prompt_cache=self.cfg.use_prompt_cache,
            session_id=session_id,
        )
        url = f"{self.cfg.oca_base_url.rstrip('/')}/v1/chat/completions"
        chunks: list[str] = []
        with requests.post(
            url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=self.timeout_seconds,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0] or {}).get("delta") or {}
                content = delta.get("content")
                if content:
                    chunks.append(str(content))
        return "".join(chunks)


def build_supervisor_prompt(summary: str) -> str:
    allowed = [
        "NO_CHANGE",
        "RECOMMEND_PAUSE",
        "RECOMMEND_HALT",
        "REQUEST_HUMAN",
        "ANNOTATE_REGIME",
        "TIGHTEN_RISK_RECOMMENDATION",
    ]
    schema = {
        "action": allowed[0],
        "confidence": 1.0,
        "rationale": "short shadow-only rationale",
        "annotation": None,
    }
    return (
        "You are the shadow-only Quantbot supervisor. You cannot place, size, cancel, "
        "resume, loosen risk, or change compliance policy. Return only strict JSON matching "
        "this schema and choose action from this allowlist: "
        f"{', '.join(allowed)}.\n"
        f"Schema example: {json.dumps(schema, sort_keys=True)}\n"
        f"Sanitized runtime summary:\n{summary}"
    )


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("OCA supervisor output must be a JSON object")
    return value


class OcaProvider:
    def __init__(
        self,
        config_path: Path | None = None,
        token_path: Path | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        cfg_path = config_path or default_config_path()
        tok_path = token_path or default_token_path()
        self.init_error: Exception | None = None
        self.client: OcaClient | None = None
        try:
            cfg = load_runtime_config(cfg_path)
            self.client = OcaClient(cfg, OcaAuthManager(tok_path), timeout_seconds=timeout_seconds)
        except Exception as exc:
            self.init_error = exc

    def review(self, summary: str) -> SupervisorDecision:
        try:
            if self.init_error is not None:
                raise self.init_error
            if self.client is None:
                raise RuntimeError("OCA client unavailable")
            session_id = f"Quantbot-supervisor-{uuid.uuid4().hex[:12]}"
            content = self.client.stream_prompt(build_supervisor_prompt(summary), session_id)
            return SupervisorDecision.model_validate(parse_json_object(content))
        except Exception as exc:
            return SupervisorDecision(
                action="NO_CHANGE",
                confidence=1.0,
                rationale=(
                    "OCA provider unavailable or malformed output safe fallback: "
                    f"{type(exc).__name__}"
                ),
            )
