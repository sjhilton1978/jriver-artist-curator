"""Optional Web UI authentication supporting local username/password and OIDC (Auth Code + PKCE)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass
from http.cookies import SimpleCookie
from urllib.parse import urlencode

import requests

from .config import Config

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "curator_session"
_OIDC_STATE_TTL_SECONDS = 600
_DISCOVERY_TTL_SECONDS = 3600


@dataclass
class SessionInfo:
    user: str
    method: str  # "local" or "oidc"
    exp: int


@dataclass
class _PendingOidcState:
    code_verifier: str
    nonce: str
    next_path: str
    created_at: float


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + padding)


def sanitize_next_path(next_path: str | None) -> str:
    """Allow only safe local relative paths to prevent open redirects."""
    if not next_path:
        return "/"
    cleaned = next_path.strip()
    if not cleaned.startswith("/") or cleaned.startswith("//") or cleaned.startswith("/\\"):
        return "/"
    return cleaned


def verify_password(plain: str, configured: str) -> bool:
    """Constant-time verification supporting plain text or pbkdf2_sha256$<iters>$<salt>$<hex>."""
    if not configured:
        return False
    if configured.startswith("pbkdf2_sha256$"):
        parts = configured.split("$")
        if len(parts) != 4:
            return False
        _, iter_str, salt, expected_hex = parts
        try:
            iterations = int(iter_str)
        except ValueError:
            return False
        derived = hashlib.pbkdf2_hmac(
            "sha256", plain.encode("utf-8"), salt.encode("utf-8"), iterations
        ).hex()
        return hmac.compare_digest(derived, expected_hex.lower())
    return hmac.compare_digest(plain.encode("utf-8"), configured.encode("utf-8"))


class AuthManager:
    def __init__(self, config: Config) -> None:
        self.config = config
        mode = (config.web_ui_auth_mode or "auto").strip().lower()
        has_local = bool(config.web_ui_username.strip() and config.web_ui_password)
        has_oidc = bool(config.oidc_issuer_url.strip() and config.oidc_client_id.strip())

        if mode == "none":
            self.local_enabled = False
            self.oidc_enabled = False
        elif mode == "local":
            self.local_enabled = has_local
            self.oidc_enabled = False
        elif mode == "oidc":
            self.local_enabled = False
            self.oidc_enabled = has_oidc
        else:  # "auto" or "both"
            self.local_enabled = has_local
            self.oidc_enabled = has_oidc

        if mode in {"local", "both"} and not has_local:
            logger.warning("WEB_UI_AUTH_MODE=%s but WEB_UI_USERNAME/WEB_UI_PASSWORD are not set.", mode)
        if mode in {"oidc", "both"} and not has_oidc:
            logger.warning("WEB_UI_AUTH_MODE=%s but OIDC_ISSUER_URL/OIDC_CLIENT_ID are not set.", mode)

        secret = config.web_ui_session_secret.strip()
        if not secret:
            secret = secrets.token_hex(32)
            if self.enabled:
                logger.info(
                    "WEB_UI_SESSION_SECRET not set; generated ephemeral secret (sessions reset on restart)."
                )
        self._secret = secret.encode("utf-8")
        self._session_ttl = max(300, int(config.web_ui_session_hours * 3600))

        self._lock = threading.Lock()
        self._pending_states: dict[str, _PendingOidcState] = {}
        self._discovery_cache: dict | None = None
        self._discovery_fetched_at: float = 0.0
        self._jwk_client: object | None = None
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": config.musicbrainz_user_agent})

    @property
    def enabled(self) -> bool:
        return self.local_enabled or self.oidc_enabled

    def describe_mode(self) -> str:
        if self.local_enabled and self.oidc_enabled:
            return "local+oidc"
        if self.oidc_enabled:
            return "oidc"
        if self.local_enabled:
            return "local"
        return "disabled"

    # --- Signed Session Cookies ---

    def create_session_token(self, user: str, method: str) -> str:
        payload = {
            "sub": user,
            "method": method,
            "exp": int(time.time()) + self._session_ttl,
        }
        body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = _b64url_encode(
            hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).digest()
        )
        return f"{body}.{sig}"

    def verify_session_token(self, token: str) -> SessionInfo | None:
        if not token or "." not in token:
            return None
        body, sig = token.split(".", 1)
        expected = _b64url_encode(
            hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            payload = json.loads(_b64url_decode(body).decode("utf-8"))
            exp = int(payload.get("exp", 0))
            user = str(payload.get("sub", "")).strip()
            method = str(payload.get("method", "local"))
        except Exception:
            return None
        if not user or exp <= int(time.time()):
            return None
        return SessionInfo(user=user, method=method, exp=exp)

    def get_session_from_cookie_header(self, cookie_header: str | None) -> SessionInfo | None:
        if not cookie_header:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except Exception:
            return None
        morsel = cookie.get(SESSION_COOKIE_NAME)
        if morsel is None:
            return None
        return self.verify_session_token(morsel.value)

    def build_set_cookie_header(self, token: str, *, secure: bool) -> str:
        parts = [
            f"{SESSION_COOKIE_NAME}={token}",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={self._session_ttl}",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    def build_clear_cookie_header(self, *, secure: bool) -> str:
        parts = [
            f"{SESSION_COOKIE_NAME}=",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            "Max-Age=0",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    # --- Local Login ---

    def authenticate_local(self, username: str, password: str) -> SessionInfo | None:
        if not self.local_enabled:
            return None
        user_ok = hmac.compare_digest(
            username.strip().encode("utf-8"),
            self.config.web_ui_username.strip().encode("utf-8"),
        )
        pass_ok = verify_password(password, self.config.web_ui_password)
        if user_ok and pass_ok:
            return SessionInfo(
                user=self.config.web_ui_username.strip(),
                method="local",
                exp=int(time.time()) + self._session_ttl,
            )
        return None

    # --- OIDC (Authorization Code + PKCE + JWKS) ---

    def _get_oidc_discovery(self) -> dict:
        now = time.monotonic()
        with self._lock:
            if self._discovery_cache and (now - self._discovery_fetched_at) < _DISCOVERY_TTL_SECONDS:
                return self._discovery_cache

        issuer = self.config.oidc_issuer_url.rstrip("/")
        url = (
            issuer
            if issuer.endswith("/.well-known/openid-configuration")
            else f"{issuer}/.well-known/openid-configuration"
        )
        resp = self._http.get(url, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        doc = resp.json()
        with self._lock:
            self._discovery_cache = doc
            self._discovery_fetched_at = now
        return doc

    def resolve_redirect_uri(self, host_header: str, *, is_https: bool) -> str:
        if self.config.oidc_redirect_uri.strip():
            return self.config.oidc_redirect_uri.strip()
        scheme = "https" if is_https else "http"
        host = host_header.strip() or f"localhost:{self.config.web_ui_port}"
        return f"{scheme}://{host}/auth/callback"

    def start_oidc_login(self, redirect_uri: str, next_path: str = "/") -> str:
        if not self.oidc_enabled:
            raise RuntimeError("OIDC authentication is not enabled.")
        doc = self._get_oidc_discovery()
        auth_endpoint = doc.get("authorization_endpoint")
        if not auth_endpoint:
            raise RuntimeError("OIDC discovery document missing authorization_endpoint.")

        state = secrets.token_urlsafe(24)
        nonce = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())

        now = time.monotonic()
        with self._lock:
            # Prune expired states
            expired = [
                k
                for k, v in self._pending_states.items()
                if (now - v.created_at) > _OIDC_STATE_TTL_SECONDS
            ]
            for k in expired:
                self._pending_states.pop(k, None)
            self._pending_states[state] = _PendingOidcState(
                code_verifier=code_verifier,
                nonce=nonce,
                next_path=sanitize_next_path(next_path),
                created_at=now,
            )

        params = {
            "response_type": "code",
            "client_id": self.config.oidc_client_id.strip(),
            "redirect_uri": redirect_uri,
            "scope": self.config.oidc_scopes.strip() or "openid profile email",
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        sep = "&" if "?" in auth_endpoint else "?"
        return f"{auth_endpoint}{sep}{urlencode(params)}"

    def complete_oidc_callback(
        self, code: str, state: str, redirect_uri: str
    ) -> tuple[SessionInfo, str]:
        if not self.oidc_enabled:
            raise RuntimeError("OIDC authentication is not enabled.")
        with self._lock:
            pending = self._pending_states.pop(state, None)
        if pending is None or (time.monotonic() - pending.created_at) > _OIDC_STATE_TTL_SECONDS:
            raise ValueError("Login session expired or invalid OIDC state. Please try again.")

        doc = self._get_oidc_discovery()
        token_endpoint = doc.get("token_endpoint")
        if not token_endpoint:
            raise RuntimeError("OIDC discovery document missing token_endpoint.")

        token_data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": self.config.oidc_client_id.strip(),
            "code_verifier": pending.code_verifier,
        }
        if self.config.oidc_client_secret.strip():
            token_data["client_secret"] = self.config.oidc_client_secret.strip()

        resp = self._http.post(
            token_endpoint,
            data=token_data,
            headers={"Accept": "application/json"},
            timeout=self.config.request_timeout_seconds,
        )
        if resp.status_code != 200:
            logger.warning("OIDC token exchange failed (HTTP %d): %s", resp.status_code, resp.text[:300])
            raise ValueError("OIDC token exchange failed.")
        tokens = resp.json()

        claims: dict = {}
        id_token = tokens.get("id_token")
        if id_token:
            claims = self._verify_id_token(id_token, doc, expected_nonce=pending.nonce)

        # Enrich from userinfo endpoint if needed for email/groups/preferred_username
        access_token = tokens.get("access_token")
        userinfo_endpoint = doc.get("userinfo_endpoint")
        need_userinfo = (
            not claims
            or (self.config.oidc_allowed_emails and not claims.get("email"))
            or (self.config.oidc_allowed_groups and not claims.get("groups"))
        )
        if access_token and userinfo_endpoint and need_userinfo:
            try:
                u_resp = self._http.get(
                    userinfo_endpoint,
                    headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
                    timeout=self.config.request_timeout_seconds,
                )
                if u_resp.status_code == 200:
                    u_claims = u_resp.json()
                    for k, v in u_claims.items():
                        claims.setdefault(k, v)
            except Exception as exc:
                logger.debug("OIDC userinfo lookup failed: %s", exc)

        if not claims:
            raise ValueError("Could not obtain verified user claims from OIDC provider.")

        self._check_oidc_authorization(claims)

        user_label = (
            claims.get("preferred_username")
            or claims.get("email")
            or claims.get("name")
            or claims.get("sub")
            or "oidc-user"
        )
        return (
            SessionInfo(
                user=str(user_label),
                method="oidc",
                exp=int(time.time()) + self._session_ttl,
            ),
            pending.next_path,
        )

    def _verify_id_token(self, id_token: str, doc: dict, *, expected_nonce: str) -> dict:
        import jwt
        from jwt import PyJWKClient

        jwks_uri = doc.get("jwks_uri")
        if not jwks_uri:
            raise RuntimeError("OIDC discovery document missing jwks_uri.")
        with self._lock:
            if self._jwk_client is None or getattr(self._jwk_client, "uri", None) != jwks_uri:
                self._jwk_client = PyJWKClient(jwks_uri)
            jwk_client = self._jwk_client

        signing_key = jwk_client.get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256"],
            audience=self.config.oidc_client_id.strip(),
            issuer=doc.get("issuer"),
            options={"require": ["exp", "sub"]},
        )
        token_nonce = claims.get("nonce")
        if token_nonce is not None and not hmac.compare_digest(str(token_nonce), expected_nonce):
            raise ValueError("OIDC nonce mismatch.")
        return claims

    def _check_oidc_authorization(self, claims: dict) -> None:
        if self.config.oidc_allowed_emails:
            allowed_emails = {e.lower() for e in self.config.oidc_allowed_emails}
            user_email = str(claims.get("email") or "").strip().lower()
            if not user_email or user_email not in allowed_emails:
                raise PermissionError("Your account email is not authorized to access this app.")

        if self.config.oidc_allowed_groups:
            allowed_groups = {g.lower() for g in self.config.oidc_allowed_groups}
            raw_groups = claims.get("groups") or []
            if isinstance(raw_groups, str):
                raw_groups = [raw_groups]
            user_groups = {str(g).strip().lower() for g in raw_groups if g}
            if not (user_groups & allowed_groups):
                raise PermissionError("Your account is not a member of an authorized group.")

    # --- Login Page ---

    def render_login_page(self, *, error: str = "", next_path: str = "/") -> str:
        safe_next = html.escape(sanitize_next_path(next_path), quote=True)
        err_html = f'<div class="error">{html.escape(error)}</div>' if error else ""

        oidc_block = ""
        if self.oidc_enabled:
            provider = html.escape(self.config.oidc_provider_name.strip() or "SSO")
            oidc_href = f"/auth/oidc/login?{urlencode({'next': sanitize_next_path(next_path)})}"
            oidc_block = f'<a class="btn primary" href="{html.escape(oidc_href, quote=True)}">Sign in with {provider}</a>'

        divider = '<div class="divider"><span>or</span></div>' if (self.oidc_enabled and self.local_enabled) else ""

        local_block = ""
        if self.local_enabled:
            local_block = f"""
            <form method="POST" action="/login">
              <input type="hidden" name="next" value="{safe_next}" />
              <label>Username
                <input type="text" name="username" autocomplete="username" required autofocus />
              </label>
              <label>Password
                <input type="password" name="password" autocomplete="current-password" required />
              </label>
              <button type="submit" class="btn {'secondary' if self.oidc_enabled else 'primary'}">Sign in</button>
            </form>
            """

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="theme-color" content="#0f1117" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png" />
<title>Sign In · JRiver Backdrop Curator</title>
<style>
  :root {{
    --bg: #0f1117; --panel: #171a22; --card: #1d212c; --border: #2a3040;
    --text: #eef1f7; --muted: #93a0b8; --accent: #4c8dff; --danger: #e5484d;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
          padding: 20px; background: var(--bg); color: var(--text);
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .box {{ width: 100%; max-width: 380px; background: var(--panel); border: 1px solid var(--border);
          border-radius: 14px; padding: 26px 24px; box-shadow: 0 12px 36px rgba(0,0,0,0.4); }}
  .brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
  .brand img {{ width: 28px; height: 28px; border-radius: 6px; }}
  .brand h1 {{ margin: 0; font-size: 18px; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .error {{ background: rgba(229, 72, 77, 0.14); border: 1px solid rgba(229, 72, 77, 0.5);
            color: #ffb3b6; padding: 10px 12px; border-radius: 8px; font-size: 13px; margin-bottom: 16px; }}
  form {{ display: flex; flex-direction: column; gap: 12px; }}
  label {{ display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); }}
  input[type="text"], input[type="password"] {{
    width: 100%; padding: 9px 11px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); font-size: 14px;
  }}
  input:focus {{ outline: none; border-color: var(--accent); }}
  .btn {{ display: block; width: 100%; text-align: center; text-decoration: none;
          padding: 10px 14px; border-radius: 8px; font-size: 14px; font-weight: 600;
          cursor: pointer; border: 1px solid var(--border); }}
  .btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .btn.secondary {{ background: var(--card); color: var(--text); }}
  .btn.secondary:hover {{ border-color: var(--accent); }}
  .divider {{ display: flex; align-items: center; gap: 10px; margin: 16px 0; color: var(--muted); font-size: 12px; }}
  .divider::before, .divider::after {{ content: ""; flex: 1; height: 1px; background: var(--border); }}
</style>
</head>
<body>
  <div class="box">
    <div class="brand"><img src="/favicon.svg" alt="" /><h1>JRiver Backdrop Curator</h1></div>
    <div class="sub">Sign in to review and manage Theater View backdrops.</div>
    {err_html}
    {oidc_block}
    {divider}
    {local_block}
  </div>
</body>
</html>
"""
