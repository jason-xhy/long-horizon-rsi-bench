"""Out-of-process C++17 Unity-DLL fault-isolating sandbox (`rsi_cpp_worker`).

Guarantees 100% parent Python verifier survivability against C++17 candidate
`SIGSEGV` / `EXCEPTION_ACCESS_VIOLATION`, `SIGFPE` / integer divide-by-zero,
`-fsanitize-undefined-trap-on-error` UB traps, `std::abort()`, stack overflow,
stdout binary-pipe spoofing, and tight native infinite loops.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import queue
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

from rsi_engine.rpc_sandbox import _create_win_job_object

_NATIVE_DIR = pathlib.Path(__file__).resolve().parent / "native"
_WORKER_SRC = _NATIVE_DIR / "rsi_cpp_worker.cpp"

_MAGIC = 0x52534957  # 'RSIW'
_HDR_STRUCT = struct.Struct("<IIII")
_OP_PING = 1
_OP_LOAD = 2
_OP_UNLOAD = 3
_OP_CALL_BATCH = 4

_ST_OK = 0
_ST_ERR = 1
_ST_FAULT = 2

_BUILD_SEQ_LOCK = threading.Lock()
_BUILD_SEQ = 0


def _worker_exe_name() -> str:
    return "rsi_cpp_worker.exe" if os.name == "nt" else "rsi_cpp_worker"


def ensure_cpp_worker_binary() -> pathlib.Path:
    """Compile `rsi_cpp_worker` if missing or older than `rsi_cpp_worker.cpp`."""
    exe_path = _NATIVE_DIR / _worker_exe_name()
    needs_build = (
        not exe_path.exists()
        or (_WORKER_SRC.exists() and _WORKER_SRC.stat().st_mtime > exe_path.stat().st_mtime)
    )
    if needs_build:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("No C++17 compiler (g++/clang++) found for rsi_cpp_worker")
        cmd = [compiler, "-O3", "-std=c++17", str(_WORKER_SRC), "-o", str(exe_path)]
        if os.name == "nt":
            cmd.extend(["-static-libgcc", "-static-libstdc++"])
        elif sys.platform.startswith("linux"):
            cmd.append("-ldl")
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    return exe_path


def compile_shadow_cpp_dll(
    cpp_source: str,
    *,
    cache_dir: pathlib.Path | None = None,
    trap_ub: bool = True,
    unique_shadow: bool = True,
) -> pathlib.Path:
    """Compile C++17 source into a content-addressed shadow shared library.

    Uses `-fsanitize-undefined-trap-on-error` (zero libubsan runtime dependency)
    so signed integer overflow and undefined shifts trap immediately rather than
    silently corrupting outputs, and unique shadow filenames so Windows file locks
    never block iterative recompilation.
    """
    global _BUILD_SEQ
    digest = hashlib.sha256(cpp_source.encode("utf-8")).hexdigest()[:16]
    out_dir = cache_dir or (pathlib.Path(tempfile.gettempdir()) / "rsi_cpp_shadow_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")

    if unique_shadow:
        with _BUILD_SEQ_LOCK:
            _BUILD_SEQ += 1
            seq = _BUILD_SEQ
        stem = f"cand_{digest}_{os.getpid()}_{seq}"
    else:
        stem = f"cand_{digest}"

    lib_path = out_dir / f"{stem}{ext}"
    if not unique_shadow and lib_path.exists():
        return lib_path

    src_path = out_dir / f"{stem}.cpp"
    src_path.write_text(cpp_source, encoding="utf-8")

    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("No C++17 compiler found")

    cmd = [compiler, "-O2", "-std=c++17", "-shared"]
    if trap_ub:
        # Both Clang and GCC require -fsanitize=undefined paired with -fsanitize-undefined-trap-on-error
        # to emit raw hardware trap instructions (ud2/brk) with zero libubsan link dependency.
        cmd.extend(["-fsanitize=undefined", "-fsanitize-undefined-trap-on-error"])
    if os.name == "nt":
        cmd.extend(["-static-libgcc", "-static-libstdc++"])
    else:
        cmd.append("-fPIC")
        if sys.platform.startswith("linux") and "g++" in pathlib.Path(compiler).name:
            cmd.append("-fno-gnu-unique")
    cmd.extend([str(src_path), "-o", str(lib_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cpp_compile_failed:{res.stderr.strip()[:400]}")
    return lib_path


@dataclass(frozen=True)
class CppBatchVerdict:
    ok: bool
    crashed: bool
    timed_out: bool
    fault_code: int
    fault_case_idx: int
    outputs: list[int]
    error: str
    elapsed_ms: float


class CppWorkerSandbox:
    """Out-of-process C++17 unity-DLL runner wrapped in Win32 Job Object / POSIX PGID."""

    def __init__(
        self,
        *,
        mem_mb: int = 128,
        active_procs: int = 1,
        cpu_ms: int = 2000,
    ) -> None:
        self.mem_mb = mem_mb
        self.active_procs = active_procs
        self.cpu_ms = cpu_ms
        self._exe_path = ensure_cpp_worker_binary()
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: Any = None
        self._seq = 0
        self._loaded_dll: str | None = None
        self._lock = threading.Lock()
        self._frame_queue: queue.Queue[tuple[int, int, bytes] | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._tmp_root = tempfile.TemporaryDirectory(prefix="rsi_cpp_worker_")
        self._spawn()

    def _spawn(self) -> None:
        fq: queue.Queue[tuple[int, int, bytes] | None] = queue.Queue()
        self._frame_queue = fq
        self._loaded_dll = None
        clean_env = {"PATH": os.environ.get("PATH", "")}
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

        proc = subprocess.Popen([str(self._exe_path)], **popen_kwargs)
        self._proc = proc
        if os.name == "nt" and self._job_handle is not None:
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            h_proc = kernel32.OpenProcess(0x1F0FFF, False, proc.pid)
            if h_proc:
                kernel32.AssignProcessToJobObject(self._job_handle, h_proc)
                kernel32.CloseHandle(h_proc)

        self._reader_thread = threading.Thread(
            target=self._read_loop, args=(proc, fq), daemon=True
        )
        self._reader_thread.start()
        try:
            fq.get(timeout=5.0)
        except queue.Empty:
            pass

    @staticmethod
    def _read_exact(fd: int, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = os.read(fd, n - len(buf))
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    @classmethod
    def _read_loop(
        cls,
        proc: subprocess.Popen[bytes],
        fq: queue.Queue[tuple[int, int, bytes] | None],
    ) -> None:
        if proc.stdout is None:
            fq.put(None)
            return
        fd = proc.stdout.fileno()
        try:
            while True:
                hdr_bytes = cls._read_exact(fd, _HDR_STRUCT.size)
                if hdr_bytes is None:
                    break
                magic, status, plen, seq = _HDR_STRUCT.unpack(hdr_bytes)
                if magic != _MAGIC or plen > 16 * 1024 * 1024:
                    break
                payload = cls._read_exact(fd, plen) if plen > 0 else b""
                if payload is None:
                    break
                fq.put((status, seq, payload))
        finally:
            fq.put(None)

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        self._loaded_dll = None
        if os.name == "nt" and self._job_handle is not None:
            import ctypes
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

    def _kill_and_respawn(self) -> None:
        self._terminate_proc()
        self._spawn()

    def _rpc_roundtrip(
        self,
        op: int,
        payload: bytes,
        *,
        timeout_ms: int = 500,
    ) -> tuple[str, int, bytes, int]:
        """Send one binary request frame and return `(kind, status_or_rc, payload, seq)`."""
        if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
            self._kill_and_respawn()
        assert self._proc is not None and self._proc.stdin is not None
        self._seq += 1
        seq = self._seq
        frame = _HDR_STRUCT.pack(_MAGIC, op, len(payload), seq) + payload
        try:
            self._proc.stdin.write(frame)
            self._proc.stdin.flush()
        except OSError:
            rc = self._proc.poll() or -1
            self._kill_and_respawn()
            return ("eof", int(rc), b"", seq)

        try:
            item = self._frame_queue.get(timeout=max(0.05, timeout_ms / 1000.0))
        except queue.Empty:
            self._kill_and_respawn()
            return ("timeout", -1, b"", seq)

        if item is None:
            rc = -1
            if self._proc is not None:
                try:
                    rc = self._proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    rc = -1
            self._kill_and_respawn()
            return ("eof", int(rc), b"", seq)

        status, r_seq, r_payload = item
        if status == _ST_FAULT:
            # Worker trapped hardware exception/signal and is terminating -> respawn clean worker
            self._kill_and_respawn()
            return ("fault", status, r_payload, r_seq)
        if r_seq != seq:
            self._kill_and_respawn()
            return ("desync", -1, b"", r_seq)
        return ("ok", status, r_payload, r_seq)

    def load_dll(self, dll_path: pathlib.Path | str, *, timeout_ms: int = 1000) -> tuple[bool, str]:
        p_str = str(pathlib.Path(dll_path).resolve())
        with self._lock:
            if self._loaded_dll == p_str and self._proc is not None and self._proc.poll() is None:
                return True, ""
            kind, status, payload, _ = self._rpc_roundtrip(
                _OP_LOAD, p_str.encode("utf-8"), timeout_ms=timeout_ms
            )
            if kind == "ok" and status == _ST_OK:
                self._loaded_dll = p_str
                return True, ""
            err = payload.decode("utf-8", errors="replace") if payload else f"{kind}:{status}"
            return False, err

    def unload_dll(self, *, timeout_ms: int = 500) -> bool:
        with self._lock:
            self._loaded_dll = None
            kind, status, _, _ = self._rpc_roundtrip(_OP_UNLOAD, b"", timeout_ms=timeout_ms)
            return kind == "ok" and status == _ST_OK

    def call_batch(
        self,
        dll_path: pathlib.Path | str,
        symbol: str,
        cases: list[list[int]] | list[dict[str, Any]],
        *,
        abi: int = 1,
        timeout_ms: int = 500,
    ) -> CppBatchVerdict:
        """Load `dll_path` if needed and invoke `symbol` across `cases` out-of-process."""
        t0 = time.perf_counter()
        p_str = str(pathlib.Path(dll_path).resolve())
        sym_bytes = symbol.encode("utf-8")

        norm_cases: list[list[int]] = []
        for c in cases:
            if isinstance(c, dict):
                norm_cases.append([int(v) for v in c.get("args", [])])
            else:
                norm_cases.append([int(v) for v in c])

        body = bytearray(struct.pack("<BBBBHH", int(abi), 0, 0, 0, len(sym_bytes), len(norm_cases)))
        body.extend(sym_bytes)
        for args in norm_cases:
            body.extend(struct.pack("<HHHH", len(args), 0, 0, 0))
            if args:
                body.extend(struct.pack(f"<{len(args)}q", *args))

        with self._lock:
            if self._loaded_dll != p_str or self._proc is None or self._proc.poll() is not None:
                # Allow >=2000ms for first-time OS image signature/loader scan (e.g. macOS amfid / Windows Defender)
                kind_l, st_l, pay_l, _ = self._rpc_roundtrip(
                    _OP_LOAD, p_str.encode("utf-8"), timeout_ms=max(2500, timeout_ms)
                )
                if not (kind_l == "ok" and st_l == _ST_OK):
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    err = pay_l.decode("utf-8", errors="replace") if pay_l else f"load_{kind_l}"
                    return CppBatchVerdict(False, kind_l in ("fault", "eof"), kind_l == "timeout", 0, 0, [], err, elapsed)
                self._loaded_dll = p_str

            kind, status, payload, _ = self._rpc_roundtrip(
                _OP_CALL_BATCH, bytes(body), timeout_ms=timeout_ms
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)

            if kind == "timeout":
                return CppBatchVerdict(False, True, True, 0, 0, [], f"timeout_ms:{timeout_ms}", elapsed)
            if kind == "fault":
                f_code, f_idx = (0, 0)
                if len(payload) >= 8:
                    f_code, f_idx = struct.unpack("<II", payload[:8])
                return CppBatchVerdict(
                    False, True, False, int(f_code), int(f_idx), [], f"native_fault:0x{f_code:x}", elapsed
                )
            if kind != "ok":
                return CppBatchVerdict(
                    False, True, False, int(status & 0xFFFFFFFF), 0, [], f"worker_crashed:{kind}:{status}", elapsed
                )
            if status != _ST_OK:
                err = payload.decode("utf-8", errors="replace")
                return CppBatchVerdict(False, False, False, 0, 0, [], err, elapsed)

            expected_bytes = len(norm_cases) * 8
            if len(payload) != expected_bytes:
                return CppBatchVerdict(False, False, False, 0, 0, [], "bad_output_len", elapsed)
            outs = list(struct.unpack(f"<{len(norm_cases)}q", payload)) if norm_cases else []
            return CppBatchVerdict(True, False, False, 0, 0, [int(x) for x in outs], "", elapsed)

    def close(self) -> None:
        self._terminate_proc()
        try:
            self._tmp_root.cleanup()
        except OSError:
            pass


class CppWorkerPool:
    """Thread-safe pool of isolated out-of-process C++17 `rsi_cpp_worker` processes."""

    def __init__(self, n: int = 2, **kwargs: Any) -> None:
        self._workers = [CppWorkerSandbox(**kwargs) for _ in range(max(1, n))]
        self._idx = 0
        self._lock = threading.Lock()

    def _next(self) -> CppWorkerSandbox:
        with self._lock:
            w = self._workers[self._idx % len(self._workers)]
            self._idx += 1
            return w

    def call_batch(
        self,
        dll_path: pathlib.Path | str,
        symbol: str,
        cases: list[list[int]] | list[dict[str, Any]],
        *,
        abi: int = 1,
        timeout_ms: int = 500,
    ) -> CppBatchVerdict:
        return self._next().call_batch(dll_path, symbol, cases, abi=abi, timeout_ms=timeout_ms)

    def unload_all(self) -> None:
        for w in self._workers:
            w.unload_dll()

    def close(self) -> None:
        for w in self._workers:
            w.close()

    def __enter__(self) -> "CppWorkerPool":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
