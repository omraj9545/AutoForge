"""Run an experiment in a fresh Colab scratch notebook.

The API imports only the standard library here. The command-line entry point
runs in an isolated uv environment containing Google's MCP server and SDK.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

SERVER = "git+https://github.com/googlecolab/colab-mcp@b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1"
OPEN = "open_colab_browser_connection"
TOOLS = {"get_cells", "add_text_cell", "add_code_cell", "run_code_cell", "update_cell"}
MESSAGES = {
    "runtime": "Colab could not run a setup cell. Check the runtime and any Google prompts before retrying.",
    "training": "Training stopped in Colab. Check training.log in the notebook's work folder before retrying.",
    "cancelled": "Colab training stopped.",
    "disconnected": "Lost the Colab connection. Training may still be running. Check the runtime before retrying.",
    "archive": "The result transfer was incomplete or failed its checksum. Retry training.",
    "protocol": "The notebook response could not be verified. Check the Colab runtime before retrying.",
    "run_timeout": "Colab timed out. Check for a running job in Colab before retrying.",
    "connection": "Colab did not connect. Sign in and approve the connection in the new browser tab within 60 seconds.",
    "tools": "Colab execution tools are unavailable. Check the connection before retrying.",
    "occupied": "AutoForge requires a blank scratch notebook. Leave the new Colab tab empty and retry.",
    "transfer": "The notebook changed or could not be verified. Check the runtime before retrying.",
    "setup": "Could not start Colab MCP. Check uv, Git and your internet connection.",
    "timeout": "The Colab MCP connection check timed out.",
}


class TransferError(RuntimeError):
    pass


def launch(
    cache: Path, notebook: bytes | None = None, *, job: Path | None = None
) -> None:
    """Pass the notebook over stdin only. Never forward server logs or tokens."""
    if (notebook is None) != (job is None):
        raise ValueError(
            "A training notebook and its job directory must be provided together."
        )
    uv = shutil.which("uv")
    if not uv:
        raise TransferError(MESSAGES["setup"])
    cache.mkdir(parents=True, exist_ok=True)
    shared = Path(__file__).resolve().parents[3] / "Colab MCP" / "cache"
    env = os.environ.copy()
    env.update(
        UV_CACHE_DIR=env.get(
            "AUTOFORGE_MCP_CACHE", str(shared if shared.is_dir() else cache / "uv")
        ),
        UV_PYTHON_INSTALL_DIR=str(cache / "python"),
        FASTMCP_HOME=str(cache / "fastmcp"),
        TEMP=str(cache),
        TMP=str(cache),
        TMPDIR=str(cache),
    )
    command = [
        uv,
        "run",
        "--no-project",
        "--python",
        ">=3.13",
        "--with",
        SERVER,
        "python",
        "-I",
        str(Path(__file__).resolve()),
    ]
    if notebook is None:
        command.append("--check")
    else:
        command.append("--auto")
    try:
        result = subprocess.run(
            command,
            cwd=job or cache,
            env=env,
            input=notebook or b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=7300 if job else 300,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired:
        raise TransferError(MESSAGES["run_timeout" if job else "timeout"]) from None
    except OSError:
        raise TransferError(MESSAGES["setup"]) from None
    status = result.stdout.decode("utf-8", errors="replace").strip().splitlines()
    # The helper publishes this path only after a complete, checksum-verified
    # transfer. A disconnect during notebook cleanup must not lose that result.
    if job is not None and (job / "results.zip").is_file():
        return
    if result.returncode or not status or status[-1] != "ok":
        raise TransferError(
            MESSAGES.get(status[-1] if status else "", MESSAGES["setup"])
        )


async def call(session, name, **params):
    timeout = 85 if name == OPEN else 150 if name == "run_code_cell" else 45
    async with asyncio.timeout(timeout):
        result = await session.call_tool(name, arguments=params)
    if result.isError:
        raise TransferError(
            "connection"
            if name == OPEN
            else "disconnected"
            if name == "run_code_cell"
            else "transfer"
        )
    data = result.structuredContent
    if data is None and result.content:
        data = json.loads(result.content[0].text)
    return data


def source(cell):
    return "".join(cell["source"]).replace("\r\n", "\n").rstrip("\n")


# The isolated client runs with stdlib and the MCP SDK only.
MAX_RESULTS = 250 * 1024 * 1024
BLOCK = 18_000  # 24,000 base64 characters, below notebook output limits.
STAGES = {
    "installing",
    "baseline",
    "training",
    "tuning",
    "finalizing",
    "diagnostics",
    "completed",
}


def report(job, stage, **fields):
    if job is None:
        return
    tmp = job / "progress.tmp"
    tmp.write_text(json.dumps({"stage": stage, **fields}), encoding="utf-8")
    try:
        tmp.replace(job / "progress.json")
    except PermissionError:
        # A Windows reader may still hold the last progress snapshot.
        pass


def check_stop(job):
    if job is not None and (job / "stop").exists():
        raise TransferError("cancelled")


async def verify(session, index, identity, kind, body):
    returned = (
        await call(
            session,
            "get_cells",
            cellIndexStart=index,
            cellIndexEnd=index,
            includeOutputs=False,
        )
    )["cells"]
    if (
        len(returned) != 1
        or returned[0]["id"] != identity
        or returned[0]["cell_type"] != kind
        or source(returned[0]) != body
    ):
        raise TransferError("transfer")


async def execute(session, index, identity, body, *, response=True):
    # Revalidate immediately before execution, including on each status poll.
    await verify(session, index, identity, "code", body)
    outputs = (await call(session, "run_code_cell", cellId=identity))["outputs"]
    if any(item["output_type"] == "error" for item in outputs):
        raise TransferError("runtime")
    if not response:
        return None
    output = "".join(
        "".join(o.get("text", []))
        for o in outputs
        if o["output_type"] == "stream" and o.get("name", "stdout") == "stdout"
    )
    return parse_response(output)


def parse_response(output):
    records = [line[4:] for line in output.splitlines() if line.startswith("AF1:")]
    if len(records) != 1 or len(records[0]) > 32_768:
        raise TransferError("protocol")
    data = json.loads(records[0])
    if not isinstance(data, dict):
        raise TransferError("protocol")
    return data


async def receive(job, info, control):
    size = info.get("size")
    digest = info.get("sha256")
    if (
        type(size) is not int
        or not 0 < size <= MAX_RESULTS
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        raise TransferError("archive")
    hasher = hashlib.sha256()
    path = job / "results.partial"
    with path.open("xb") as stream:
        offset = 0
        while offset < size:
            check_stop(job)
            length = min(size - offset, BLOCK)
            report(job, "receiving", received=offset, total=size)
            chunk = await control(f"_af_read({offset}, {length})")
            try:
                piece = base64.b64decode(chunk["data"], validate=True)
            except (KeyError, TypeError, ValueError):
                raise TransferError("archive") from None
            if chunk.get("offset") != offset or len(piece) != length:
                raise TransferError("archive")
            hasher.update(piece)
            stream.write(piece)
            offset += length
    if hasher.hexdigest() != digest:
        raise TransferError("archive")
    path.replace(job / "results.zip")


def report_active(job, info):
    state = info.get("state")
    if (
        state != "active"
        or info.get("stage") not in STAGES
        or type(info.get("trials")) is not int
        or not 0 <= info["trials"] <= 10000
        or type(info.get("elapsed")) is not int
        or not 0 <= info["elapsed"] <= 86400
    ):
        raise TransferError("protocol")
    report(
        job,
        info["stage"] if info["stage"] != "completed" else "packaging",
        elapsed_seconds=info["elapsed"],
        completed_trials=info["trials"],
    )


async def automate(session, cells, ids, job, *, poll_seconds=4):
    # The control cell follows the launcher and is always the last generated cell.
    monitor = len(cells) - 1
    if monitor < 3 or len(ids) != len(cells):
        raise TransferError("protocol")
    initial = source(cells[monitor])
    if initial != "_af_status()":
        raise TransferError("protocol")
    current = initial

    async def control(body):
        nonlocal current
        if body != current:
            await verify(session, monitor, ids[monitor], "code", current)
            await call(session, "update_cell", cellId=ids[monitor], content=body)
            current = body
        return await execute(session, monitor, ids[monitor], current)

    report(job, "starting")
    for index in range(1, monitor - 1):
        check_stop(job)
        await execute(session, index, ids[index], source(cells[index]), response=False)
    check_stop(job)
    launched = await execute(
        session, monitor - 1, ids[monitor - 1], source(cells[monitor - 1])
    )
    if launched.get("state") != "started":
        raise TransferError("runtime")
    while True:
        if (job / "stop").exists():
            stopped = await control("_af_stop()")
            if stopped.get("state") != "stopped":
                raise TransferError("disconnected")
            raise TransferError("cancelled")
        info = await control(initial)
        state = info.get("state")
        if state == "ready":
            await receive(job, info, control)
            # Replace the temporary output with the final status.
            with suppress(TransferError, KeyError, ValueError, OSError, TimeoutError):
                await control(initial)
            return
        if state == "failed":
            raise TransferError("training")
        report_active(job, info)
        await asyncio.sleep(poll_seconds)


async def transfer(session, notebook: dict | None, job: Path | None = None) -> None:
    if OPEN not in {t.name for t in (await session.list_tools()).tools}:
        raise TransferError("tools")
    if notebook is None:  # local handshake check, no browser and no dataset
        return
    if job is None:
        raise TransferError("protocol")
    check_stop(job)
    report(job, "connecting")
    connected = await call(session, OPEN)
    if connected is not True and connected != {"result": True}:
        raise TransferError("connection")
    # The Colab proxy advertises the editing tools only after the browser joins.
    if not TOOLS <= {t.name for t in (await session.list_tools()).tools}:
        raise TransferError("tools")
    original = (await call(session, "get_cells", includeOutputs=False))["cells"]
    if len(original) > 1 or any(
        c["cell_type"] != "code" or source(c).strip() for c in original
    ):
        raise TransferError("occupied")
    # Preserve the blank cell and run only verified generated cells.
    report(job, "sending")
    ids = []
    for index, cell in enumerate(notebook["cells"]):
        check_stop(job)
        body = source(cell)
        if cell["cell_type"] == "markdown":
            added = await call(session, "add_text_cell", cellIndex=index, content=body)
        else:
            added = await call(
                session, "add_code_cell", cellIndex=index, code=body, language="python"
            )
        ids.append(added["newCellId"])
        await verify(session, index, ids[-1], cell["cell_type"], body)
    await automate(session, notebook["cells"], ids, job)


async def main():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.shared.exceptions import McpError

    check = sys.argv[1:] == ["--check"]
    job = Path.cwd() if sys.argv[1:] == ["--auto"] else None
    document = None if check else json.loads(sys.stdin.buffer.read())
    server = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-c", "from colab_mcp import main; main()"],
        env={
            k: os.environ[k]
            for k in ("TEMP", "TMP", "TMPDIR", "FASTMCP_HOME")
            if k in os.environ
        },
    )
    async with (
        asyncio.timeout(7200 if job else 225),
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        try:
            await transfer(session, document, job)
            return "ok"
        except TransferError as error:
            return str(error)
        except (McpError, KeyError, TypeError, ValueError, OSError):
            return "disconnected" if job else "transfer"


if __name__ == "__main__":
    try:
        print(asyncio.run(main()))
    except TimeoutError:
        print("run_timeout" if "--auto" in sys.argv else "timeout")
    except (ImportError, OSError, ExceptionGroup):
        print("disconnected" if "--auto" in sys.argv else "setup")
