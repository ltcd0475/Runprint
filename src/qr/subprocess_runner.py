"""
Subprocess Runner with Binary Live Tee Logging, Smart CR Collapse, Stream Hooks & Watchdog Support
==================================================================================================
Spawns child processes with unbuffered UTF-8 output by default, passes raw bytes
(including `\r` and ANSI codes) directly to the terminal so `tqdm` renders smoothly
in-place, collapses rapid `\r` progress redraws in log files (throttled every 2s
and on `\n`), invokes optional live line/activity callbacks, and cleanly handles
Ctrl+C and Hang Watchdog process-tree termination without deadlocks.
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, IO, List, Optional

_CR_FLUSH_INTERVAL_SECONDS = 2.0
_MAX_BUFFERED_LINE_CHARS = 1024 * 1024  # 1 MB cap prevents OOM on binary dumps without newlines


def _write_log_line(
    file_handle: IO[str],
    line: str,
    write_lock: threading.Lock,
    stop_event: threading.Event,
) -> bool:
    with write_lock:
        if stop_event.is_set() or file_handle.closed:
            return False
        try:
            file_handle.write(line)
            file_handle.flush()
            return True
        except (ValueError, OSError):
            return False


def _write_terminal(
    terminal_stream: Any,
    raw_chunk: bytes,
    decoded_text: str,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Write raw bytes to real terminal `.buffer` when safe, else write decoded text."""
    if stop_event is not None and stop_event.is_set():
        return
    try:
        # Avoid bypassing custom stream wrappers like qr.sdk._TeeStream
        use_buffer = (
            hasattr(terminal_stream, "buffer")
            and getattr(terminal_stream, "buffer", None) is not None
            and type(terminal_stream).__name__ != "_TeeStream"
        )
        if use_buffer:
            try:
                terminal_stream.flush()
            except Exception:
                pass
            terminal_stream.buffer.write(raw_chunk)
            terminal_stream.buffer.flush()
        else:
            terminal_stream.write(decoded_text)
            terminal_stream.flush()
    except (ValueError, OSError, AttributeError):
        try:
            terminal_stream.write(decoded_text)
            terminal_stream.flush()
        except Exception:
            pass


def _stream_pipe_binary(
    pipe: IO[bytes],
    file_handle: IO[str],
    terminal_stream: Any,
    write_lock: threading.Lock,
    stop_event: threading.Event,
    cr_flush_interval: float = _CR_FLUSH_INTERVAL_SECONDS,
    stream_name: str = "",
    on_line: Optional[Callable[[str, str], None]] = None,
    on_activity: Optional[Callable[[], None]] = None,
) -> None:
    """
    Read raw binary chunks from a subprocess pipe:
      - Pass raw bytes untouched to terminal_stream (smooth `\r` tqdm + ANSI).
      - Collapse bare `\r` progress updates when writing to `file_handle`,
        flushing at most once every `cr_flush_interval` seconds and on every `\n`.
      - Safely handles `\r\n` split across 4KB read chunk boundaries.
      - Emits `on_line(stream_name, line_without_newline)` in 1:1 lockstep with committed
        log lines (outside `write_lock`), and `on_activity()` on every chunk.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    current_line = ""
    pending_cr = False
    last_cr_flush: Optional[float] = None
    fd = pipe.fileno()

    def _should_flush_cr(now: float) -> bool:
        return last_cr_flush is None or (now - last_cr_flush) >= cr_flush_interval

    def _commit_line(line_text: str) -> None:
        written = _write_log_line(file_handle, line_text + "\n", write_lock, stop_event)
        if written and on_line is not None:
            try:
                on_line(stream_name, line_text)
            except Exception:
                pass

    def _append_segment(seg: str) -> None:
        nonlocal current_line
        if not seg:
            return
        current_line += seg
        while len(current_line) >= _MAX_BUFFERED_LINE_CHARS:
            chunk_line = current_line[:_MAX_BUFFERED_LINE_CHARS]
            current_line = current_line[_MAX_BUFFERED_LINE_CHARS:]
            _commit_line(chunk_line)

    def _process_text(text: str) -> None:
        nonlocal current_line, pending_cr, last_cr_flush
        if not text:
            return
        idx = 0
        length = len(text)
        while idx < length:
            ch = text[idx]
            if pending_cr:
                pending_cr = False
                if ch == "\n":
                    # Completed \r\n across chunk boundary -> commit current_line
                    _commit_line(current_line)
                    current_line = ""
                    idx += 1
                    continue
                else:
                    # Bare \r followed by new text -> progress overwrite
                    now = time.monotonic()
                    if current_line and _should_flush_cr(now):
                        _commit_line(current_line)
                        last_cr_flush = now
                    current_line = ""
                    # Re-process ch on next iteration without advancing idx
                    continue

            next_r = text.find("\r", idx)
            next_n = text.find("\n", idx)

            if next_r == -1 and next_n == -1:
                _append_segment(text[idx:])
                break

            if next_n != -1 and (next_r == -1 or next_n < next_r):
                _append_segment(text[idx:next_n])
                _commit_line(current_line)
                current_line = ""
                idx = next_n + 1
            else:
                _append_segment(text[idx:next_r])
                if next_r + 1 < length:
                    if text[next_r + 1] == "\n":
                        _commit_line(current_line)
                        current_line = ""
                        idx = next_r + 2
                    else:
                        now = time.monotonic()
                        if current_line and _should_flush_cr(now):
                            _commit_line(current_line)
                            last_cr_flush = now
                        current_line = ""
                        idx = next_r + 1
                else:
                    pending_cr = True
                    idx = length

    try:
        while not stop_event.is_set():
            try:
                raw = os.read(fd, 4096)
            except (OSError, ValueError):
                break
            if not raw:
                break
            if on_activity is not None:
                try:
                    on_activity()
                except Exception:
                    pass
            decoded = decoder.decode(raw, final=False)
            _write_terminal(terminal_stream, raw, decoded, stop_event=stop_event)
            _process_text(decoded)

        # Flush incremental UTF-8 decoder tail & any remaining buffered line
        tail = decoder.decode(b"", final=True)
        if tail:
            _write_terminal(terminal_stream, b"", tail, stop_event=stop_event)
            _process_text(tail)
        if current_line:
            _commit_line(current_line)
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def is_pid_alive(pid: Optional[int]) -> bool:
    """
    Check if a process with the given PID is currently active.
    Works natively across Windows and POSIX without third-party dependencies.
    """
    if pid is None or pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.WaitForSingleObject.restype = ctypes.c_uint32
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int

            # SYNCHRONIZE (0x00100000) | PROCESS_QUERY_LIMITED_INFORMATION (0x1000)
            handle = kernel32.OpenProcess(0x00101000, False, int(pid))
            if handle:
                try:
                    # WAIT_TIMEOUT = 0x00000102 means process has not signaled (still running)
                    wait_res = kernel32.WaitForSingleObject(handle, 0)
                    return wait_res == 0x00000102
                finally:
                    kernel32.CloseHandle(handle)
            err = ctypes.get_last_error()
            if err == 5:  # ERROR_ACCESS_DENIED -> process exists (different privilege level)
                return True
            handle_q = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle_q:
                return ctypes.get_last_error() == 5
            try:
                exit_code = ctypes.c_uint32()
                if kernel32.GetExitCodeProcess(handle_q, ctypes.byref(exit_code)):
                    return exit_code.value == 259
                return False
            finally:
                kernel32.CloseHandle(handle_q)
        except Exception:
            return False
    else:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        if sys.platform.startswith("linux"):
            try:
                stat_txt = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                if rparen != -1:
                    fields = stat_txt[rparen + 2 :].split()
                    if fields and fields[0] == "Z":
                        return False
            except OSError:
                pass
        return True


def _terminate_process_tree(proc: subprocess.Popen, force: bool = False) -> None:
    """Terminate a subprocess and its children cleanly across Windows and POSIX."""
    if sys.platform == "win32":
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            res = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=creationflags,
            )
            if res.returncode == 0:
                return
        except Exception:
            pass
        try:
            proc.kill() if force else proc.terminate()
        except Exception:
            pass
    else:
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(proc.pid, sig)
        except Exception:
            try:
                proc.kill() if force else proc.terminate()
            except Exception:
                pass


def _kill_and_reap_tree(proc: subprocess.Popen) -> int:
    """Escalate process-tree termination cleanly and return final exit code."""
    if proc.poll() is not None:
        return proc.returncode if proc.returncode is not None else -1
    if sys.platform == "win32":
        _terminate_process_tree(proc, force=True)
        try:
            return proc.wait(timeout=3)
        except Exception:
            return -1
    else:
        _terminate_process_tree(proc, force=False)
        try:
            return proc.wait(timeout=3)
        except Exception:
            _terminate_process_tree(proc, force=True)
            try:
                return proc.wait(timeout=2)
            except Exception:
                return -1


class ExecutionResult:
    """Outcome of a wrapped subprocess execution."""

    def __init__(
        self,
        exit_code: int,
        duration_seconds: float,
        interrupted: bool = False,
        pid: Optional[int] = None,
        hung_killed: bool = False,
    ):
        self.exit_code = exit_code
        self.duration_seconds = duration_seconds
        self.interrupted = interrupted
        self.pid = pid
        self.hung_killed = hung_killed


def run_command_with_tee(
    command: List[str],
    cwd: Path,
    stdout_log_path: Path,
    stderr_log_path: Path,
    env_overrides: Optional[dict] = None,
    on_start: Optional[Callable[[int], None]] = None,
    on_exit: Optional[Callable[[], None]] = None,
    on_line: Optional[Callable[[str, str], None]] = None,
    on_activity: Optional[Callable[[], None]] = None,
    hang_kill_event: Optional[threading.Event] = None,
    cr_flush_interval: float = _CR_FLUSH_INTERVAL_SECONDS,
) -> ExecutionResult:
    """
    Execute `command` in `cwd`, teeing raw bytes live to terminal and smart-collapsed
    lines to log files. Defaults to PYTHONUNBUFFERED=1 and PYTHONIOENCODING=utf-8.

    - `on_line(stream_name, line)` receives committed lines (`stdout.log` / `stderr.log`).
    - `on_activity()` fires on every stdout/stderr chunk for Hang Watchdog liveness.
    - `on_exit()` fires immediately after child exit BEFORE stream-drain joins.
    - `hang_kill_event` switches wait to 0.25s polling and terminates the tree cleanly.
    """
    stdout_log_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if env_overrides:
        env.update(env_overrides)

    start_time = time.perf_counter()
    interrupted = False
    hung_killed = False
    sigint_count = 0

    out_lock = threading.Lock()
    err_lock = threading.Lock()
    proc_lock = threading.Lock()
    exited = False
    stop_event = threading.Event()
    pid_file = stdout_log_path.parent / "run.pid"

    popen_kwargs: dict = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": False,
        "bufsize": 0,
        "env": env,
    }
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True

    out_f: Optional[IO[str]] = None
    err_f: Optional[IO[str]] = None
    proc: Optional[subprocess.Popen] = None
    t_out: Optional[threading.Thread] = None
    t_err: Optional[threading.Thread] = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    old_sigint = None
    on_exit_called = False

    def _fire_on_exit() -> None:
        nonlocal on_exit_called
        if not on_exit_called and on_exit is not None:
            on_exit_called = True
            try:
                on_exit()
            except Exception:
                pass

    try:
        out_f = open(stdout_log_path, "w", encoding="utf-8", errors="replace")
        err_f = open(stderr_log_path, "w", encoding="utf-8", errors="replace")

        proc = subprocess.Popen(command, **popen_kwargs)

        try:
            pid_file.write_text(str(proc.pid), encoding="utf-8")
        except Exception:
            pass

        if on_start is not None:
            try:
                on_start(proc.pid)
            except Exception:
                pass

        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(
            target=_stream_pipe_binary,
            args=(
                proc.stdout,
                out_f,
                sys.stdout,
                out_lock,
                stop_event,
                cr_flush_interval,
                stdout_log_path.name,
                on_line,
                on_activity,
            ),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_stream_pipe_binary,
            args=(
                proc.stderr,
                err_f,
                sys.stderr,
                err_lock,
                stop_event,
                cr_flush_interval,
                stderr_log_path.name,
                on_line,
                on_activity,
            ),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        if in_main_thread:
            def sigint_handler(signum, frame):
                nonlocal interrupted, sigint_count
                interrupted = True
                sigint_count += 1
                if proc is None or proc.poll() is not None:
                    return
                if sigint_count == 1:
                    if sys.platform != "win32":
                        try:
                            os.killpg(proc.pid, signal.SIGINT)
                        except Exception:
                            try:
                                proc.send_signal(signal.SIGINT)
                            except Exception:
                                pass
                else:
                    raise KeyboardInterrupt

            old_sigint = signal.signal(signal.SIGINT, sigint_handler)

        try:
            if hang_kill_event is None:
                return_code = proc.wait()
            else:
                while True:
                    try:
                        return_code = proc.wait(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        if hang_kill_event.is_set():
                            with proc_lock:
                                if not exited and not interrupted and proc.poll() is None:
                                    hung_killed = True
                                    return_code = _kill_and_reap_tree(proc)
                                    exited = True
                                    break
                                elif proc.poll() is not None:
                                    return_code = proc.returncode if proc.returncode is not None else -1
                                    exited = True
                                    break
        except KeyboardInterrupt:
            interrupted = True
            with proc_lock:
                exited = True
                if proc is not None and proc.poll() is None:
                    return_code = _kill_and_reap_tree(proc)
                else:
                    return_code = proc.returncode if (proc is not None and proc.returncode is not None) else -1
        else:
            with proc_lock:
                exited = True
    finally:
        # Ensure live child process is reaped even if interrupted before entering the wait loop
        if proc is not None and proc.poll() is None:
            _kill_and_reap_tree(proc)
        # Stop telemetry immediately after child exit BEFORE waiting on pipe drain joins
        _fire_on_exit()
        if in_main_thread and old_sigint is not None:
            try:
                signal.signal(signal.SIGINT, old_sigint)
            except Exception:
                pass
        if t_out is not None:
            t_out.join(timeout=5)
        if t_err is not None:
            t_err.join(timeout=5)
        stop_event.set()
        if proc is not None:
            # Only close pipe FDs if the corresponding reader thread has exited (avoids FD-reuse race)
            if proc.stdout is not None and (t_out is None or not t_out.is_alive()):
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr is not None and (t_err is None or not t_err.is_alive()):
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        if out_f is not None:
            with out_lock:
                try:
                    out_f.close()
                except Exception:
                    pass
        if err_f is not None:
            with err_lock:
                try:
                    err_f.close()
                except Exception:
                    pass
        try:
            if pid_file.exists():
                pid_file.unlink()
        except OSError:
            pass

    duration = round(time.perf_counter() - start_time, 2)
    return ExecutionResult(
        exit_code=return_code,
        duration_seconds=duration,
        interrupted=interrupted,
        pid=proc.pid if proc is not None else None,
        hung_killed=hung_killed,
    )
