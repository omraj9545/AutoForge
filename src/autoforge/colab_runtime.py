"""Notebook code for MCP runs. Keep the kernel available during long fits."""

AUTOMATIC = """import signal

def _af_emit(**data):
    print("AF1:" + json.dumps(data, separators=(',', ':')), flush=True)

def _af_status():
    exit_code = _af_process.poll()
    if exit_code is None:
        path = work / "progress.json"
        info = json.loads(path.read_text()) if path.is_file() else {}
        _af_emit(state="active", stage=info.get("stage", "installing"),
                 trials=info.get("completed_trials", 0),
                 elapsed=int(info.get("elapsed_seconds", 0)))
    elif exit_code:
        _af_emit(state="failed")
    else:
        path = work / "results.zip"
        with path.open("rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        _af_emit(state="ready", size=path.stat().st_size, sha256=sha.hexdigest())

def _af_read(offset, length):
    with (work / "results.zip").open("rb") as stream:
        stream.seek(offset)
        _af_emit(offset=offset, data=base64.b64encode(stream.read(length)).decode("ascii"))

def _af_stop():
    if _af_process.poll() is None:
        try:
            os.killpg(_af_process.pid, signal.SIGTERM)
            _af_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(_af_process.pid, signal.SIGKILL)
            _af_process.wait(timeout=5)
        except ProcessLookupError:
            _af_process.wait(timeout=5)
    _af_emit(state="stopped")

# Run all three commands in one process group so MCP can cancel an active fit.
_af_commands = [
    [sys.executable, "-m", "pip", "install", "--quiet", "uv"],
    ["uv", "sync", "--frozen", "--project", str(work / "trainer"), "--no-dev"],
    ["uv", "run", "--frozen", "--project", str(work / "trainer"),
     "python", "-m", "autoforge.runner", "--work", str(work),
     "--checkpoint-dir", str(run_dir / "checkpoints")],
]
_af_script = "import json, subprocess, sys; [subprocess.run(c, check=True) for c in json.loads(sys.argv[1])]"
with (work / "training.log").open("wb") as log:
    _af_process = subprocess.Popen([sys.executable, "-c", _af_script, json.dumps(_af_commands)],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("AutoForge is monitoring training. Keep this tab open. Log:", work / "training.log")
_af_emit(state="started")
"""
