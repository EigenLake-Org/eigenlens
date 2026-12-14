"""Official MCP SDK server: stdio or authenticated Streamable HTTP."""
from __future__ import annotations
import argparse
import asyncio
import contextvars
import hmac
import logging
import os
from .environment import get_env
from pathlib import Path
import re
import tempfile
from typing import Literal
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from . import __version__
from .config import Config
from .service import Service
from .schemas import Record, Operation, Execution, VTError

principal = contextvars.ContextVar("principal", default="local")

def build_server(service, host="127.0.0.1", port=8000):
    server = FastMCP("EigenLens", host=host, port=port, stateless_http=True, json_response=True,
                     max_request_body_size=2 * 1024 * 1024,
                     instructions="Inspect capabilities. Connect a supported vector database, list collections and retrieve stored vectors/text to get a dataset_id, or register caller records. If retrieval count is zero, report no records instead of starting analysis. Run async clustering and BERTopic, poll job status, then inspect results and examples. Reuse caller-owned connection IDs. Whole-collection retrieval is complete or fails at limits; semantic retrieval is a bounded top-k selection. Never claim top-k results are every match. Counts are vector records, not deduplicated tickets. Themes are evidence for investigation, not confirmed causes.",
                     transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True,
                        allowed_hosts=["127.0.0.1:*", "localhost:*", "service:*", "worker:*", "testserver"],
                        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://service:*", "http://worker:*"]))
    server._mcp_server.version = __version__
    async def invoke(method, *args):
        try:
            return await asyncio.to_thread(getattr(service, method), principal.get(), *args)
        except VTError:
            raise
        except Exception as exc:
            # Internal exceptions may contain private records; never return them verbatim.
            raise VTError(f"{type(exc).__name__}: request failed; check request and service diagnostics") from None
    @server.tool()
    async def get_capabilities() -> dict:
        """List clustering algorithms, topic parameters, database adapters/installed drivers and limits."""
        return await invoke("get_capabilities")
    @server.tool()
    async def connect_database(db_type: str | None = None, url: str | None = None, api_key: str | None = None,
                               options: dict | None = None, name: str | None = None) -> dict:
        """Validate and save a caller-owned encrypted database connection; return connection_id. Requires EIGENLENS_CONNECTION_KEY on the server. No arguments uses the local caller's operator-configured EIGENLENS_DATABASE_* default. Do not ask users to paste secrets in chat; the client should supply credentials through its connection form/configuration. Supported adapters and required extras are in get_capabilities."""
        return await invoke("connect_database", db_type, url, api_key, options, name)
    @server.tool()
    async def list_connections() -> dict:
        """List this caller's saved connection IDs and labels without credentials or URLs."""
        return await invoke("list_connections")
    @server.tool()
    async def list_collections(connection_id: str) -> dict:
        """List collections/indexes/vector tables through the selected caller-owned connection."""
        return await invoke("list_collections", connection_id)
    @server.tool()
    async def retrieve_records(connection_id: str, collection: str, query: str | None = None,
                               query_vector: list[float] | None = None, search_limit: int = 1000) -> dict:
        """Read stored vectors/text and register a snapshot, returning dataset_id for run_analysis. Omit query/query_vector to paginate the entire collection or fail at limits. A query uses a SentenceTransformer model from saved options/stored embedding_model metadata; other embedding providers supply query_vector. Search is bounded top-k (default 1000), explicitly retrieval_results. Use all retrieved records for analysis. This tool does not start a clustering job."""
        return await invoke("retrieve_records", connection_id, collection, query, query_vector, search_limit)
    @server.tool()
    async def disconnect_database(connection_id: str) -> dict:
        """Delete this caller's saved connection and encrypted credentials. Registered datasets and analysis results remain."""
        return await invoke("disconnect_database", connection_id)
    @server.tool()
    async def register_records(records: list[Record] | None = None, artifact_name: str | None = None, selection_scope: Literal["retrieval_results", "complete_selection"] = "retrieval_results") -> dict:
        """Register bounded caller records OR an application-staged JSONL filename in ingress/<caller>/. External service handles are not automatically resolvable."""
        return await invoke("register_records", [r.model_dump() for r in records] if records is not None else None, artifact_name, selection_scope)
    @server.tool()
    async def run_analysis(dataset_id: str, operations: list[Operation], execution: Execution | None = None, idempotency_key: str | None = None) -> dict:
        """Validate a plan and submit a background local worker job. Reuse a stable idempotency key for retries. Topics require clusters_from."""
        return await invoke("run_analysis", dataset_id, [o.model_dump() for o in operations], execution.model_dump() if execution else None, idempotency_key)
    @server.tool()
    async def get_job(job_id: str) -> dict:
        """Inspect job status plus info (current stage, message, operation and measurable stage counters), terminal error, or result handles. Status remains queued/running/succeeded/failed/cancelled; failed/cancelled jobs retain their last stage. Let application code poll long jobs."""
        return await invoke("get_job", job_id)
    @server.tool()
    async def cancel_job(job_id: str) -> dict:
        """Stop the worker and report actual outcome. A job that already completed retains its results."""
        return await invoke("cancel_job", job_id)
    @server.tool()
    async def get_summary(result_id: str) -> dict:
        """Get compact computed counts, scope, effective parameters and provenance, without full assignments or embeddings."""
        return await invoke("get_summary", result_id)
    @server.tool()
    async def get_examples(result_id: str, cluster_id: int | None = None, limit: int = 5) -> dict:
        """Inspect up to 100 representative source IDs and text excerpts, optionally within one cluster."""
        return await invoke("get_examples", result_id, cluster_id, limit)
    @server.tool()
    async def get_result_page(result_id: str, cursor: str | None = None, limit: int = 100) -> dict:
        """Page cluster assignments, PCA coordinates or topic terms. Cursor is bound to this immutable result."""
        return await invoke("get_result_page", result_id, cursor, limit)
    @server.custom_route("/health", methods=["GET"])
    async def health(request):
        return JSONResponse({"status": "ok", "server_version": __version__, "supervisor_alive": service.supervisor.thread.is_alive(), "workers": service.config.limits.max_jobs})
    @server.custom_route("/ingress/{artifact_name}", methods=["POST", "DELETE"])
    async def ingress(request):
        """Stream bounded JSONL into the authenticated caller's staging directory."""
        name=request.path_params['artifact_name']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}\.jsonl',name):
            return JSONResponse({'error':'Expected a simple .jsonl filename'},status_code=400)
        folder=service.config.root/'ingress'/principal.get()
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/name
        if request.method=='DELETE':
            path.unlink(missing_ok=True)
            return JSONResponse({'deleted':True})
        if request.headers.get('content-type','').split(';')[0]!='application/x-ndjson':
            return JSONResponse({'error':'Use application/x-ndjson'},status_code=415)
        cap=service.config.limits.max_bytes
        try:
            length=int(request.headers.get('content-length','0'))
        except ValueError:
            return JSONResponse({'error':'Invalid Content-Length'},status_code=400)
        if length<0 or length>cap:
            return JSONResponse({'error':'Upload exceeds max_bytes'},status_code=413)
        temp_path=None
        try:
            with tempfile.NamedTemporaryFile(dir=folder,prefix='.upload-',delete=False) as target:
                temp_path=Path(target.name)
                size=0
                async for chunk in request.stream():
                    size+=len(chunk)
                    if size>cap:
                        return JSONResponse({'error':'Upload exceeds max_bytes'},status_code=413)
                    await asyncio.to_thread(target.write,chunk)
            # Publish only a complete upload; never replace another staged input.
            try:os.link(temp_path,path)
            except FileExistsError:
                return JSONResponse({'error':'Artifact already exists; choose a new filename'},status_code=409)
            return JSONResponse({'artifact_name':name,'bytes':size},status_code=201)
        finally:
            if temp_path is not None:temp_path.unlink(missing_ok=True)
    return server

class AccessMiddleware:
    def __init__(self, app, config, allow_local=False):
        self.app, self.config, self.allow_local = app, config, allow_local
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope.get("path") == "/health":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        auth = headers.get(b"authorization", b"").decode()
        owner = None
        for name, cfg in self.config.callers.items():
            token = get_env(cfg.get("token_env", "EIGENLENS_MCP_TOKEN"))
            if token and hmac.compare_digest(auth, "Bearer " + token):
                owner = name; break
        if owner is None and self.allow_local and not auth:
            owner = "local"
        if owner is None:
            return await JSONResponse({"error": "Unauthorized"}, status_code=401)(scope, receive, send)
        if scope.get('path','').startswith('/ingress/'):
            token=principal.set(owner)
            try:
                # The upload route enforces max_bytes while streaming, rather than buffering vectors.
                await self.app(scope,receive,send)
            finally:principal.reset(token)
            return
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            body.extend(event.get("body", b""))
            if len(body) > 2 * 1024 * 1024:
                return await JSONResponse({"error": "Request exceeds 2 MiB; use staged JSONL registration"}, status_code=413)(scope, receive, send)
            if not event.get("more_body", False):
                break
        sent = False
        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        token = principal.set(owner)
        try:
            await self.app(scope, replay, send)
        finally:
            principal.reset(token)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    config = Config(args.config)
    service = Service(config)
    server = build_server(service, args.host, args.port)
    try:
        if args.transport == "stdio":
            principal.set(get_env("EIGENLENS_CALLER", "local"))
            server.run(transport="stdio")
        else:
            import uvicorn
            allow_local = args.host in {"127.0.0.1", "localhost", "::1"} and not any(get_env(c.get("token_env", "EIGENLENS_MCP_TOKEN")) for c in config.callers.values())
            if not allow_local and not any(get_env(c.get("token_env", "EIGENLENS_MCP_TOKEN")) for c in config.callers.values()):
                raise VTError("Non-loopback HTTP requires configured bearer tokens")
            uvicorn.run(AccessMiddleware(server.streamable_http_app(), config, allow_local), host=args.host, port=args.port, log_level="warning")
    finally:
        service.close()

if __name__ == "__main__":
    main()
