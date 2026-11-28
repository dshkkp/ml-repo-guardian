
import asyncio
import concurrent.futures
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
import hashlib
import json
from .config import ROOT
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SANDBOX_IMAGE = "ml-repo-guardian-sandbox:1"
CODER_TOOLS = {"list_files", "read_file", "search", "replace_in_file", "write_file", "run_tests"}
REVIEWER_TOOLS = {"list_files", "read_file", "search", "run_tests", "diff", "changed_files", "new_tests_on_original"}




def sandbox_fingerprints(tools):
    result = {}

    for tool in tools:
        data = {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.input_schema
        }
        canonical = json.dumps( data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        result[tool.name] = hashlib.sha256( canonical.encode("utf-8")).hexdigest()

    return result


def check_sandbox_pins(tools):
    path = ROOT / "sandbox_pins.json"

    if not path.is_file():
        raise FileNotFoundError("Не найден sandbox_pins.json")

    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = sandbox_fingerprints(tools)

    if actual != expected:
        raise RuntimeError( "Описание инструментов Sandbox MCP изменилось. "
            "Проверь сервер перед обновлением закреплённых хешей.")
    return True



def as_openai_tools(tools, allow=None):
    result = []
    for tool in tools:
        if allow is not None and tool.name not in allow:
            continue
        schema = getattr(tool, "inputSchema", None)
        if schema is None:
            schema = getattr(tool, "input_schema", {})
        result.append({"type": "function", "function": { "name": tool.name, "description": tool.description or "", "parameters": schema }})
    return result


def prepare_sandbox(source):
    source = Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Репозиторий не найден: {source}")

    work = Path(tempfile.mkdtemp(prefix="mlrg-sandbox-"))
    ignored = shutil.ignore_patterns(".git", ".env", ".env.*", ".venv", "__pycache__", ".pytest_cache")
    try:
        shutil.copytree(source, work / "repo", ignore=ignored)
        shutil.copytree(source, work / "orig", ignore=ignored)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return work


def sandbox_args(work, name):
    return [
        "run", "-i", "--rm", "--name", name,
        "--network", "none", "--memory", "1g", "--cpus", "1",
        "--pids-limit", "128", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--tmpfs", "/tmp:rw,size=128m",
        "--mount", f"type=bind,source={work / 'repo'},target=/work/repo",
        "--mount", f"type=bind,source={work / 'orig'},target=/work/orig,readonly",
        SANDBOX_IMAGE
    ]


class SandboxMCP:
    def __init__(self, params, timeout=120):
        self.params = params
        self.timeout = timeout
        self.loop = asyncio.new_event_loop()
        self.ready = concurrent.futures.Future()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self.held = asyncio.run_coroutine_threadsafe(self._connect(), self.loop)
        self.ready.result(timeout)
        self.tools = self._run(self.session.list_tools()).tools

    
    def _run_loop(self):
        asyncio.set_event_loop(self.loop)

        try:
            self.loop.run_forever()
        finally:
            self.loop.run_until_complete( self.loop.shutdown_asyncgens())
            self.loop.run_until_complete(self.loop.shutdown_default_executor())
            self.loop.close()


    async def _connect(self):
        self.stop = asyncio.Event()
        try:
            async with stdio_client(self.params, errlog=None) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self.session = session
                    self.ready.set_result(True)
                    await self.stop.wait()
        except BaseException as error:
            if not self.ready.done():
                self.ready.set_exception(error)
            raise

    def _run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result(self.timeout)

    def call(self, name, args=None):
        result = self._run(self.session.call_tool(name, arguments=args or {}))
        content = "\n".join(item.text for item in result.content if item.type == "text")
        if result.is_error:
            raise RuntimeError(content)
        return content

    def close(self):
        self.loop.call_soon_threadsafe(self.stop.set)
        try:
            self.held.result(30)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)


def sandbox_fingerprints(tools):
    result = {}

    for tool in tools:
        data = {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.input_schema,
        }

        canonical = json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        result[tool.name] = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

    return result


def check_sandbox_pins(tools):
    path = ROOT / "sandbox_pins.json"

    if not path.is_file():
        raise FileNotFoundError("Не найден sandbox_pins.json")

    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = sandbox_fingerprints(tools)

    if actual != expected:
        raise RuntimeError(
            "Sandbox MCP Tool Pinning failed: "
            "инструменты или их описания изменились"
        )

    return True




def open_sandbox(source):
    work = prepare_sandbox(source)
    name = f"mlrg-sbx-{uuid.uuid4().hex[:8]}"
    params = StdioServerParameters( command="docker", args=sandbox_args(work, name),)
    box = None

    try:
        box = SandboxMCP(params)
        check_sandbox_pins(box.tools)

        return box, work, name

    except Exception:
        if box is not None:
            box.close()

        shutil.rmtree(work, ignore_errors=True)
        raise

class RoleTools:
    def __init__(self, mcp, allowed):
        self.mcp = mcp
        self.allowed = frozenset(allowed)
        missing = self.allowed - {tool.name for tool in mcp.tools}
        if missing:
            raise ValueError(f"Инструменты не найдены: {missing}")
        self.schemas = as_openai_tools(mcp.tools, allow=self.allowed)

    def call(self, name, args=None):
        if name not in self.allowed:
            raise PermissionError(f"Роли запрещён инструмент: {name}")
        return self.mcp.call(name, args)
