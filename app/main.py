"""FastAPI application factory: mounts the proxy routes and the admin console."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware

from app.admin import clients as admin_clients
from app.admin import credentials as admin_credentials
from app import holder_keys
from app.admin import login as admin_login
from app.admin import models as admin_models
from app.admin import providers as admin_providers
from app.admin import usage as admin_usage
from app.auth import (
    is_admin_session,
    is_redirect_exception,
    key_cache_refresh_loop,
    refresh_key_cache,
    resolve_requester_role,
    validate_api_key,
)
from app.config import DEFAULT_SESSION_SECRET, MIN_SESSION_SECRET_LENGTH, config
from app.db import SessionLocal, get_session
from app.deployments import listing_for, provider_limits_report
from app.orm import Model
from app.proxy import anthropic, chat_completions, compact, embeddings, responses, systemone
from app.proxy import websocket as ws_router
from app.retention import usage_prune_loop
from app.status import connectivity_probe_loop
from app.status import router as status_router
from app.utils import ConnectionLoggerMiddleware, log, redacted_credential

# Site favicon, loaded once at import. Served at /favicon.svg and /favicon.ico.
_FAVICON_SVG = (Path(__file__).resolve().parent / "static" / "favicon.svg").read_bytes()


#: Headers that carry a credential, never written to a log.
_SECRET_HEADERS = frozenset({"authorization", "api-key", "x-api-key", "cookie", "proxy-authorization"})


def redacted_headers(headers) -> dict:
    """A request's headers as they may be logged: every credential replaced."""
    return {
        name: ("<redacted>" if name.lower() in _SECRET_HEADERS else value)
        for name, value in dict(headers).items()
    }


def create_app() -> FastAPI:
    app = FastAPI(
        title="Inference Proxy",
        version="3.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # Order matters: ConnectionLogger first (sees raw scope), then SessionMiddleware.
    app.add_middleware(ConnectionLoggerMiddleware)
    app.add_middleware(
        SessionMiddleware,
        secret_key=config.session_secret,
        session_cookie="proxy_session",
        same_site="lax",
        https_only=False,  # A reverse proxy may terminate TLS upstream.
    )

    # ---- Redirect-exception handler -----------------------------------------
    @app.exception_handler(StarletteHTTPException)
    async def _handle_redirect_exc(request: Request, exc: StarletteHTTPException):
        loc = is_redirect_exception(exc) if isinstance(exc, HTTPException) else None
        if loc:
            return RedirectResponse(loc, status_code=303)
        # A dict detail is already a provider-shaped error envelope (see
        # `deployments._raise`), and it is the body the caller's SDK parses.
        # Wrapping it under `detail` buries `error.message` one level deeper
        # than every client looks, which is how a refusal naming the model
        # reaches a harness as "404 status code (no body)".
        if isinstance(exc.detail, dict):
            return JSONResponse(exc.detail, status_code=exc.status_code)
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    # ---- Startup ------------------------------------------------------------
    @app.on_event("startup")
    async def _startup():
        if (config.session_secret.strip() in ("", DEFAULT_SESSION_SECRET)
                or len(config.session_secret.strip()) < MIN_SESSION_SECRET_LENGTH):
            # Said and stopped, not carried on: with the shipped value anyone
            # can forge the cookie that makes them the administrator.
            raise RuntimeError(
                "SESSION_SECRET is unset, still the shipped default "
                f"({DEFAULT_SESSION_SECRET!r}) or shorter than {MIN_SESSION_SECRET_LENGTH} "
                "characters, so anyone could forge an "
                "administrator's session. Set it to a long random value in the "
                "proxy's settings and start again.")
        async with SessionLocal() as session:
            n = await refresh_key_cache(session)
            print(f"[startup] proxy key cache loaded: {n} active key(s)", flush=True)
        # Background tasks
        asyncio.create_task(usage_prune_loop())
        asyncio.create_task(key_cache_refresh_loop())
        asyncio.create_task(connectivity_probe_loop())

    @app.on_event("shutdown")
    async def _shutdown():
        from app.azure import close_shared_client
        from app.db import dispose_engine
        await close_shared_client()
        # Drain the pool: connections the server holds open until something
        # closes them.
        await dispose_engine()

    # ---- Public / health endpoints ------------------------------------------
    @app.get("/favicon.ico", include_in_schema=False)
    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon():
        # Same SVG for both paths; modern browsers accept image/svg+xml at .ico.
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/health")
    async def health():
        from app.usage import metering_failures

        # Metering that has stopped is the one failure a request cannot show:
        # every answer is normal and the usage log simply stops growing. A
        # count nothing reads is the same as no count at all.
        return {
            "status": "healthy",
            "streaming_enabled": config.enable_streaming,
            "metering_failures": metering_failures(),
        }

    @app.get("/")
    async def root(request: Request):
        if not is_admin_session(request):
            return RedirectResponse("/login", status_code=303)
        return RedirectResponse("/admin/", status_code=303)

    @app.get("/admin")
    async def admin_no_slash():
        return RedirectResponse("/admin/", status_code=308)

    def _require_listing_role(
        authorization: str | None,
        api_key: str | None,
        x_api_key: str | None,
    ) -> bool:
        """Authenticate a model-listing request and return whether the caller
        is privileged.

        Listing requires a valid issued proxy key (these endpoints are not
        public). Unprivileged clients never see admin-only models. The
        credential may arrive as `Authorization: Bearer`, `api-key`, or the
        Anthropic `x-api-key` header.
        """
        api_key_header = api_key or x_api_key
        if not validate_api_key(authorization, api_key_header):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return resolve_requester_role(authorization, api_key_header) == "admin"

    @app.get("/v1/models")
    async def list_models(
        harness: str | None = None,
        purpose: str | None = None,
        authorization: str | None = Header(None, alias="Authorization"),
        api_key: str | None = Header(None, alias="api-key"),
        x_api_key: str | None = Header(None, alias="x-api-key"),
        session: AsyncSession = Depends(get_session),
    ):
        """Every model this key may address, each naming the shapes it speaks.

        `harness` narrows the answer to the shapes that caller can send and
        applies per-model withholding. Omitting it returns the union, which
        is what a client speaking every shape wants. `purpose` (chat or
        embedding) keeps only the models of that purpose.
        """
        is_admin = _require_listing_role(authorization, api_key, x_api_key)
        return await listing_for(
            session, harness=harness, is_admin=is_admin, purpose=purpose)

    @app.get("/v1/providers/limits")
    async def provider_limit_report(
        authorization: str | None = Header(None, alias="Authorization"),
        api_key: str | None = Header(None, alias="api-key"),
        x_api_key: str | None = Header(None, alias="x-api-key"),
        session: AsyncSession = Depends(get_session),
    ):
        """How much of each provider's subscription allowance is spent.

        Read off responses already proxied rather than polled: the
        credentials are subscription OAuth — the same ones the minds spend —
        and a monitor polling Anthropic's usage route would degrade the
        allowance it reports. A provider that has taken no traffic this
        process is reported with `reporting: false`, which the caller must
        render as unknown; an empty bar and a quiet provider are opposite
        claims.

        Key-guarded like the listing: this names what the hive is spending
        and how close it is to being cut off.
        """
        if not validate_api_key(authorization, api_key or x_api_key):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return {"providers": await provider_limits_report(session)}

    @app.get("/v1/anthropic/models")
    async def list_anthropic_models():
        """Retired: one listing now serves every harness.

        Answered explicitly rather than left to the catch-all, which returns
        a 200 the caller would parse as a catalog — and an empty catalog
        renders as a mind with no models rather than as a misconfiguration
        somebody can see and fix.
        """
        raise HTTPException(
            status_code=410,
            detail="Retired; use /v1/models?harness=claude",
        )

    # ---- Proxy routers (auth via proxy API key, no session) -----------------
    app.include_router(chat_completions.router)
    app.include_router(embeddings.router)
    app.include_router(responses.router)
    app.include_router(compact.router)
    app.include_router(systemone.router)
    app.include_router(anthropic.router)
    app.include_router(ws_router.router)

    # ---- Admin console (session-authed) ------------------------------------
    app.include_router(admin_login.router)
    app.include_router(admin_clients.router)
    app.include_router(admin_credentials.router)
    app.include_router(holder_keys.router)
    app.include_router(admin_models.router)
    app.include_router(admin_providers.router)
    app.include_router(admin_usage.router)

    # ---- Public status page (anonymous, no session) -------------------------
    app.include_router(status_router)

    # ---- Catch-all (must be last) -------------------------------------------
    @app.websocket("/{path:path}")
    async def websocket_catch_all(ws: WebSocket):
        # Never the credential: a mind connects to an unknown socket path
        # carrying its hive key, whether or not the proxy knows it, and the
        # key also opens the gateway, the memory store and the tools (review
        # 887, J1). The HTTP catch-all below redacts the same way.
        log(
            f"[WS Catch-All] Unexpected WebSocket path: {ws.url.path} "
            f"headers: authorization={redacted_credential(ws.headers.get('authorization'))} "
            f"sec-websocket-protocol={ws.headers.get('sec-websocket-protocol', 'none')!r}"
        )
        await ws.accept()
        await ws.send_text(
            json.dumps({"error": f"Unknown WebSocket endpoint: {ws.url.path}. Use /v1/responses"})
        )
        await ws.close(code=4004, reason="Unknown endpoint")

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    async def catch_all(request: Request, path: str):
        # Never a credential or a body: an unknown route is reached by
        # clients that send their key on every request, and by a console
        # minting a key into a proxy that predates the route. Both used to
        # land in the journal in plain text.
        print(f"\n[CATCH-ALL] {request.method} /{path}")
        print(f"  Headers: {redacted_headers(request.headers)}")
        return JSONResponse(
            status_code=404,
            content={"error": f"Unknown route: {request.method} /{path}"},
        )

    return app


app = create_app()
