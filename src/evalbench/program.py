"""Running another program with a time limit that also ends what it started.

``subprocess.run(timeout=...)`` kills the program it started and nothing else.
A wrapper script, or the ``python.exe`` of a virtual environment on Windows,
does its work in a second process. That one lived on, and because it still held
the output pipe the caller waited for it, however short the time limit was.

:func:`run` ends the whole process tree at the limit: with a process group of
its own on Linux and macOS, with ``taskkill /T`` on Windows. It reads the output
in threads, so the limit holds even if a process that could not be ended keeps
the pipe open.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO

#: How long to wait, in seconds, for the processes and the pipes after the tree was ended.
_CLEANUP_TIMEOUT = 2.0
_READ_SIZE = 65536

#: Not every platform defines these names; they are only used on POSIX.
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_killpg = getattr(os, "killpg", None)


class ProgramStoppedError(Exception):
    """The program was ended by :meth:`Program.stop`."""


class Program:
    """One run of a program. Create it, then call :meth:`run` once.

    :meth:`stop` may be called from another thread at any time, also before the
    program has started.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False

    def stop(self) -> None:
        """End the program and everything it started. :meth:`run` then raises."""
        with self._lock:
            self._stopped = True
            process = self._process
            if process is not None:
                _kill_tree(process)

    def run(
        self,
        arguments: Sequence[str],
        *,
        stdin: bytes | None,
        timeout: float,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        """Start ``arguments`` without a shell and wait until its output ends.

        A process that the program leaves behind is not touched when the program
        ends by itself. If that process holds on to the output, the run lasts
        until it lets go, or until the time limit.

        Raises:
            subprocess.TimeoutExpired: at the time limit; the tree was ended.
            ProgramStoppedError: if :meth:`stop` was called.
            OSError, ValueError: if the program cannot be started.
        """
        deadline = time.monotonic() + timeout
        with self._lock:
            if self._stopped:
                raise ProgramStoppedError
            process = self._process = subprocess.Popen(  # an argument list, never a shell string
                list(arguments),
                stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=env,
                bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=True,  # its own process group; no effect on Windows
            )
        try:
            assert process.stdout is not None and process.stderr is not None
            output, errors = bytearray(), bytearray()
            readers = [
                _start(_read, process.stdout, output),
                _start(_read, process.stderr, errors),
            ]
            if process.stdin is not None:
                _start(_write, process.stdin, stdin or b"")
            # The process is not waited for before its output has ended: until
            # then its number cannot be given to another process, so ending the
            # process group cannot hit a stranger.
            if _join(readers, deadline):
                try:
                    process.wait(max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
                else:
                    if self._stopped:
                        raise ProgramStoppedError
                    return subprocess.CompletedProcess(
                        arguments, process.returncode, bytes(output), bytes(errors)
                    )
            self._end(process)
            _join(readers, time.monotonic() + _CLEANUP_TIMEOUT)
            if self._stopped:
                raise ProgramStoppedError
            raise subprocess.TimeoutExpired(arguments, timeout)
        except BaseException:
            self._end(process)
            raise

    def _end(self, process: subprocess.Popen[bytes]) -> None:
        with self._lock:
            _kill_tree(process)


def _start(
    target: Callable[..., None], pipe: IO[bytes], data: bytearray | bytes
) -> threading.Thread:
    # Daemon threads: one that waits for a pipe nobody closes must not keep
    # evalbench from ending.
    thread = threading.Thread(target=target, args=(pipe, data), daemon=True)
    thread.start()
    return thread


def _join(threads: Sequence[threading.Thread], deadline: float) -> bool:
    """Wait for ``threads`` until ``deadline``. Return whether all of them ended."""
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return not any(thread.is_alive() for thread in threads)


def _read(pipe: IO[bytes], into: bytearray) -> None:
    with pipe:
        try:
            while chunk := pipe.read(_READ_SIZE):
                into += chunk
        except OSError:  # pragma: no cover - the other end was torn down
            pass


def _write(pipe: IO[bytes], data: bytes) -> None:
    try:
        with pipe:
            rest = memoryview(data)
            while rest:
                rest = rest[pipe.write(rest) :]
    except OSError:
        pass  # the program does not read its input, which is up to the program


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """End ``process`` and everything it started, at once.

    Does nothing once the process was waited for. On Windows a process whose
    parent has already ended is out of reach.
    """
    if process.returncode is not None:
        return
    if os.name == "nt":
        if process.poll() is not None:
            return
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            subprocess.run(
                [str(taskkill), "/F", "/T", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif _killpg is not None:
        try:
            _killpg(process.pid, _SIGKILL)
        except OSError:  # nobody left, or only processes we may not signal
            pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=_CLEANUP_TIMEOUT)
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive
        pass
