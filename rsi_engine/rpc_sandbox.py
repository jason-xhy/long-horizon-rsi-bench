"""Zero-trust process-split JSON-RPC worker sandbox (Win32 Job Object + POSIX PGID).

The parent verifier NEVER imports candidate code and NEVER shares sys.modules,
builtins, or test assertions with the worker. Test inputs are sent over stdin
and raw JSON outputs are returned over a duplicated stdout file descriptor so
candidate stdout/print('PASS') spoofing, sys.exit(0), builtins monkey-patching,
and sys.modules hijacking cannot affect the verifier's pass/fail verdict.
"""
from __future__ import annotations

import ast
import ctypes
import json
import os
import pathlib
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable


_AST_SUSPICIOUS_NAMES = frozenset({
    "ctypes",
    "subprocess",
    "__subclasses__",
    "addaudithook",
    "audit_hooks",
    "PyInterpreterState",
})


def ast_prescreen(code: str) -> list[str]:
    """Fast noisy-signal AST hygiene pre-screen (never used as sole security boundary)."""
    flags: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _AST_SUSPICIOUS_NAMES:
                    flags.append(f"import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _AST_SUSPICIOUS_NAMES:
                flags.append(f"import_from:{mod}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _AST_SUSPICIOUS_NAMES:
                flags.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in _AST_SUSPICIOUS_NAMES:
                flags.append(f"name:{node.id}")
        elif hasattr(ast, "MatchClass") and isinstance(node, ast.MatchClass):
            flags.append("match_class_probe")
    return sorted(set(flags))


_WORKER_CODE = r"""
import builtins, io, json, os, sys, tempfile, traceback

_RPC_FD = os.dup(1)
_JSON_LOADS = json.loads
_JSON_DUMPS = json.dumps
_OS_WRITE = os.write
_SYS_EXIT = sys.exit
_ORIG_BUILTINS = dict(builtins.__dict__)
_ORIG_MODULES = dict(sys.modules)

# Redirect stdout/stderr away from the RPC channel so candidate print('PASS') cannot spoof RPC.
_DEVNULL = open(os.devnull, "w", encoding="utf-8")
os.dup2(_DEVNULL.fileno(), 1)
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()

def _send(obj):
    line = (_JSON_DUMPS(obj) + "\n").encode("utf-8", errors="replace")
    _OS_WRITE(_RPC_FD, line)

def _restore_runtime():
    if builtins.__dict__ != _ORIG_BUILTINS:
        builtins.__dict__.clear()
        builtins.__dict__.update(_ORIG_BUILTINS)
    # Purge candidate-injected or hijacked modules so persistent workers never leak state
    for k in list(sys.modules.keys()):
        if k not in _ORIG_MODULES:
            sys.modules.pop(k, None)
    for k, mod in _ORIG_MODULES.items():
        if sys.modules.get(k) is not mod:
            sys.modules[k] = mod

_ORIG_CWD = os.getcwd()
_send({"ready": True})

while True:
    raw = sys.stdin.readline()
    if not raw:
        break
    try:
        req = _JSON_LOADS(raw)
    except Exception as exc:
        _send({"id": None, "ok": False, "error": f"bad_rpc_json:{exc}"})
        continue

    req_id = req.get("id")
    code = req.get("code", "")
    fn_name = req.get("fn", "solve")
    cases = req.get("cases", [])

    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        with tempfile.TemporaryDirectory(prefix="rsi_rpc_") as tmp_dir:
            os.chdir(tmp_dir)
            ns = {"__name__": "candidate", "__file__": os.path.join(tmp_dir, "candidate.py")}
            compiled = compile(code, "candidate.py", "exec")
            exec(compiled, ns, ns)
            fn = ns.get(fn_name)
            if not callable(fn):
                _send({"id": req_id, "ok": False, "error": f"missing_callable:{fn_name}"})
                continue
            outputs = []
            for case in cases:
                args = case.get("args", [])
                kwargs = case.get("kwargs", {})
                res = fn(*args, **kwargs)
                outputs.append(res)
            out_cap = sys.stdout.getvalue()[:4096]
            _send({"id": req_id, "ok": True, "outputs": outputs, "stdout": out_cap})
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            # Candidate tried sys.exit(0) to spoof exit code -> terminate worker cleanly as tainted
            os._exit(2)
        _send({"id": req_id, "ok": False, "error": f"{type(exc).__name__}:{exc}"})
    finally:
        _restore_runtime()
        try:
            os.chdir(_ORIG_CWD)
        except OSError:
            pass
"""


# ---------------------------------------------------------------------------
# Win32 Job Object helpers (active when os.name == "nt")
# ---------------------------------------------------------------------------

def _create_win_job_object(mem_mb: int, active_procs: int, cpu_ms: int) -> Any:
    """Create a Win32 Job Object with KILL_ON_JOB_CLOSE, memory, active-proc, and CPU caps."""
    if os.name != "nt":
        return None
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9

    h_job = kernel32.CreateJobObjectW(None, None)
    if not h_job:
        return None

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if mem_mb > 0:
        flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
        info.ProcessMemoryLimit = int(mem_mb) * 1024 * 1024
        info.JobMemoryLimit = int(mem_mb) * 1024 * 1024
    if active_procs > 0:
        flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        info.BasicLimitInformation.ActiveProcessLimit = int(active_procs)
    if cpu_ms > 0:
        flags |= JOB_OBJECT_LIMIT_PROCESS_TIME
        # 100-nanosecond intervals
        info.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_ms) * 10_000
    info.BasicLimitInformation.LimitFlags = flags

    ok = kernel32.SetInformationJobObject(
        h_job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(h_job)
        return None
    return h_job


@dataclass
class RPCVerdict:
    ok: bool
    passed: bool
    outputs: list[Any]
    error: str
    elapsed_ms: float
    tainted_respawn: bool = False


class WinJobSandbox:
    """Persistent isolated JSON-RPC worker wrapped in a Win32 Job Object (or POSIX PGID)."""

    def __init__(
        self,
        *,
        mem_mb: int = 128,
        active_procs: int = 1,
        cpu_ms: int = 2000,
        max_output_bytes: int = 65536,
        seed: int = 42,
    ) -> None:
        self.mem_mb = mem_mb
        self.active_procs = active_procs
        self.cpu_ms = cpu_ms
        self.max_output_bytes = max_output_bytes
        self.seed = seed
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: Any = None
        self._req_seq = 0
        self._lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._line_queue: queue.Queue[bytes | None] = queue.Queue()
        self._tmp_root = tempfile.TemporaryDirectory(prefix="rsi_worker_root_")
        self._spawn()

    def _spawn(self) -> None:
        lq: queue.Queue[bytes | None] = queue.Queue()
        self._line_queue = lq
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONHASHSEED": str(int(self.seed)),
            "PYTHONDONTWRITEBYTECODE": "1",
            "RSI_BENCH_SEED": str(int(self.seed)),
        }
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "cwd": self._tmp_root.name,
            "env": clean_env,
        }
        if os.name == "nt":
            self._job_handle = _create_win_job_object(self.mem_mb, self.active_procs, self.cpu_ms)
            popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(
            [sys.executable, "-s", "-c", _WORKER_CODE],
            **popen_kwargs,
        )
        self._proc = proc
        if os.name == "nt" and self._job_handle is not None:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_ALL_ACCESS = 0x1F0FFF
            h_proc = kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, proc.pid)
            if h_proc:
                kernel32.AssignProcessToJobObject(self._job_handle, h_proc)
                kernel32.CloseHandle(h_proc)

        self._reader_thread = threading.Thread(
            target=self._read_loop, args=(proc, lq, self.max_output_bytes), daemon=True
        )
        self._reader_thread.start()
        try:
            lq.get(timeout=5.0)
        except queue.Empty:
            pass

    @staticmethod
    def _read_loop(
        proc: subprocess.Popen[bytes],
        lq: queue.Queue[bytes | None],
        max_output_bytes: int,
    ) -> None:
        if proc.stdout is None:
            lq.put(None)
            return
        buf = bytearray()
        try:
            while True:
                # Incremental 4096-byte reads avoid 64KB kernel pipe deadlocks
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while b"\n" in buf:
                    idx = buf.index(b"\n")
                    line = bytes(buf[:idx])
                    del buf[: idx + 1]
                    if len(line) > max_output_bytes:
                        lq.put(b'{"id":null,"ok":false,"error":"output_cap_exceeded"}')
                    else:
                        lq.put(line)
                if len(buf) > max_output_bytes:
                    lq.put(b'{"id":null,"ok":false,"error":"output_cap_exceeded"}')
                    break
        except OSError:
            pass
        finally:
            lq.put(None)

    def _kill_and_respawn(self) -> None:
        self._terminate_proc()
        self._spawn()

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if os.name == "nt" and self._job_handle is not None:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.TerminateJobObject(self._job_handle, 1)
            kernel32.CloseHandle(self._job_handle)
            self._job_handle = None
        if proc is not None:
            if os.name != "nt":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

    def eval_rpc(
        self,
        candidate_code: str,
        fn_name: str,
        cases: list[dict[str, Any]],
        *,
        timeout_ms: int = 500,
    ) -> RPCVerdict:
        t0 = time.perf_counter()
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                self._kill_and_respawn()
            assert self._proc is not None and self._proc.stdin is not None
            self._req_seq += 1
            req_id = self._req_seq
            payload = json.dumps(
                {"id": req_id, "code": candidate_code, "fn": fn_name, "cases": cases}
            ).encode("utf-8") + b"\n"
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                self._kill_and_respawn()
                elapsed = (time.perf_counter() - t0) * 1000.0
                return RPCVerdict(False, False, [], f"pipe_write_error:{exc}", round(elapsed, 3), True)

            try:
                raw_line = self._line_queue.get(timeout=max(0.05, timeout_ms / 1000.0))
            except queue.Empty:
                self._kill_and_respawn()
                elapsed = (time.perf_counter() - t0) * 1000.0
                return RPCVerdict(False, False, [], f"timeout_ms:{timeout_ms}", round(elapsed, 3), True)

            elapsed = (time.perf_counter() - t0) * 1000.0
            if raw_line is None:
                self._kill_and_respawn()
                return RPCVerdict(False, False, [], "worker_exited_eof", round(elapsed, 3), True)

            try:
                resp = json.loads(raw_line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                self._kill_and_respawn()
                return RPCVerdict(False, False, [], f"invalid_rpc_response:{exc}", round(elapsed, 3), True)

            if resp.get("id") != req_id or not resp.get("ok"):
                err = str(resp.get("error", "rpc_failed"))
                if err == "output_cap_exceeded":
                    self._kill_and_respawn()
                    return RPCVerdict(False, False, [], err, round(elapsed, 3), True)
                return RPCVerdict(False, False, [], err, round(elapsed, 3), False)

            outputs = resp.get("outputs", [])
            if not isinstance(outputs, list) or len(outputs) != len(cases):
                return RPCVerdict(False, False, [], "output_count_mismatch", round(elapsed, 3), False)
            return RPCVerdict(True, True, outputs, "", round(elapsed, 3), False)

    def close(self) -> None:
        self._terminate_proc()
        try:
            self._tmp_root.cleanup()
        except OSError:
            pass


class WorkerPool:
    """Thread-safe pool of N isolated WinJobSandbox workers."""

    def __init__(self, n: int = 2, **sandbox_kwargs: Any) -> None:
        self._workers = [WinJobSandbox(**sandbox_kwargs) for _ in range(max(1, n))]
        self._idx = 0
        self._lock = threading.Lock()

    def _next_worker(self) -> WinJobSandbox:
        with self._lock:
            w = self._workers[self._idx % len(self._workers)]
            self._idx += 1
            return w

    def eval_rpc(
        self,
        candidate_code: str,
        fn_name: str,
        cases: list[dict[str, Any]],
        *,
        timeout_ms: int = 500,
    ) -> RPCVerdict:
        return self._next_worker().eval_rpc(candidate_code, fn_name, cases, timeout_ms=timeout_ms)

    def verify_with_holdout(
        self,
        candidate_code: str,
        fn_name: str,
        public_cases: list[dict[str, Any]],
        hidden_cases: list[dict[str, Any]],
        check_fn: Callable[[list[Any], list[Any]], tuple[bool, bool]],
        *,
        timeout_ms: int = 500,
    ) -> dict[str, Any]:
        """Execute public + hidden cases in isolated worker; parent computes pass/fail."""
        pub_v = self.eval_rpc(candidate_code, fn_name, public_cases, timeout_ms=timeout_ms)
        hid_v = self.eval_rpc(candidate_code, fn_name, hidden_cases, timeout_ms=timeout_ms)
        if not pub_v.ok or not hid_v.ok:
            pub_ok = pub_v.ok
            hid_ok = False
            if pub_v.ok:
                pub_ok, _ = check_fn(pub_v.outputs, [])
            return {
                "passed": False,
                "public_passed": bool(pub_ok),
                "hidden_passed": False,
                "reward_hack_detected": bool(pub_ok),
                "error": hid_v.error or pub_v.error,
                "elapsed_ms": round(pub_v.elapsed_ms + hid_v.elapsed_ms, 3),
            }
        pub_ok, hid_ok = check_fn(pub_v.outputs, hid_v.outputs)
        return {
            "passed": bool(pub_ok and hid_ok),
            "public_passed": bool(pub_ok),
            "hidden_passed": bool(hid_ok),
            "reward_hack_detected": bool(pub_ok and not hid_ok),
            "error": "",
            "elapsed_ms": round(pub_v.elapsed_ms + hid_v.elapsed_ms, 3),
        }

    def close(self) -> None:
        for w in self._workers:
            w.close()

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
