"""Regular expression searches with a time limit, run in a helper process.

Python's ``re`` module cannot be interrupted: a pattern that backtracks for an
hour holds its thread for an hour. The only way to stop it on Linux, macOS and
Windows alike is to run the search in another process and kill that process
when it takes too long.

:func:`search` does that. A helper process (the same Python, started with
``-I -c`` and a few lines of standard-library code) reads one request per line
on its standard input and answers on its standard output. Helpers are reused:
one is started the first time it is needed and kept until the program ends, and
a second one only when two threads search at the same moment. A helper that
runs out of time is killed and replaced.

The cost is one round trip between two processes per search, plus the start of
a helper process the first time (see "regex_match and slow patterns" in the
README for measured numbers).
"""

from __future__ import annotations

import atexit
import json
import queue
import subprocess
import sys
import threading

#: How long a new helper process may take to start, in seconds.
STARTUP_TIMEOUT = 30.0

# The helper. It ignores Ctrl-C, so an interrupted run can still score the
# requests that were in flight; it ends when its standard input is closed,
# which also happens when the parent process dies.
_HELPER_SOURCE = r"""
import json, re, signal, sys, warnings
try:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
except (ValueError, OSError):
    pass
warnings.simplefilter("ignore")
stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
cache = {}
stdout.write(b"R\n")
stdout.flush()
for line in stdin:
    try:
        pattern, flags, text = json.loads(line)
        compiled = cache.get((pattern, flags))
        if compiled is None:
            if len(cache) >= 1024:
                cache.clear()
            compiled = cache[(pattern, flags)] = re.compile(pattern, flags)
        reply = b"1\n" if compiled.search(text) else b"0\n"
    except Exception as exc:
        message = json.dumps(type(exc).__name__ + ": " + str(exc))
        reply = b"E" + message.encode("ascii") + b"\n"
    stdout.write(reply)
    stdout.flush()
"""


class RegexWorkerError(RuntimeError):
    """Raised when the helper process cannot be started or stops answering."""


class RegexTimeoutError(RegexWorkerError):
    """Raised when a search takes longer than its time limit."""


class _Helper:
    """One helper process and the thread that reads its answers."""

    def __init__(self) -> None:
        if not sys.executable:
            raise RegexWorkerError("the path of the Python interpreter is not known")
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-I", "-c", _HELPER_SOURCE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise RegexWorkerError(f"cannot start a helper process ({exc})") from exc
        self._replies: queue.Queue[bytes] = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="evalbench-regex", daemon=True)
        self._reader.start()
        try:
            ready = self._replies.get(timeout=STARTUP_TIMEOUT)
        except queue.Empty:
            ready = b""
        if ready != b"R\n":
            self.close()
            raise RegexWorkerError("the helper process did not start")

    def _read(self) -> None:
        stdout = self._process.stdout
        assert stdout is not None
        try:
            for line in stdout:
                self._replies.put(line)
        except (OSError, ValueError):  # the pipe was closed under us
            pass
        self._replies.put(b"")  # end of output: the process is gone

    def search(self, pattern: str, flags: int, text: str, timeout: float) -> bool:
        """Ask the helper for one search. Raises if it dies or runs out of time."""
        stdin = self._process.stdin
        assert stdin is not None
        # ASCII JSON on one line: newlines and lone surrogates in the text are escaped.
        request = json.dumps([pattern, flags, text]).encode("ascii") + b"\n"
        try:
            stdin.write(request)
            stdin.flush()
        except (OSError, ValueError) as exc:
            raise _HelperGoneError("the helper process is gone") from exc
        try:
            reply = self._replies.get(timeout=timeout)
        except queue.Empty:
            raise RegexTimeoutError(f"no result after {timeout:g} s") from None
        if reply == b"1\n":
            return True
        if reply == b"0\n":
            return False
        if reply.startswith(b"E"):
            raise RegexWorkerError(str(json.loads(reply[1:])))
        raise _HelperGoneError("the helper process is gone")

    def close(self) -> None:
        """Stop the process, at once if it is in the middle of a search."""
        process = self._process
        try:
            process.kill()
        except OSError:
            pass
        process.wait()
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


_idle: list[_Helper] = []
_lock = threading.Lock()


class _HelperGoneError(RegexWorkerError):
    """The helper process ended before it answered."""


def _take() -> tuple[_Helper, bool]:
    """An idle helper, or a new one. The flag says whether it is new."""
    with _lock:
        if _idle:
            return _idle.pop(), False
    return _Helper(), True


def _give_back(helper: _Helper) -> None:
    with _lock:
        _idle.append(helper)


def search(pattern: str, flags: int, text: str, timeout: float) -> bool:
    """True if ``pattern`` matches somewhere in ``text``, within ``timeout`` seconds.

    Safe to call from several threads at once; each concurrent call uses its
    own helper process. The clock starts when the request has been handed to a
    helper that is already running, so starting a helper is not counted.

    Raises:
        RegexTimeoutError: if the search did not finish in time. The helper
            that was running it is killed.
        RegexWorkerError: if no helper could be started, or the search failed
            inside the helper.
    """
    while True:
        helper, new = _take()
        try:
            found = helper.search(pattern, flags, text, timeout)
        except _HelperGoneError:
            helper.close()
            if new:
                raise
            continue  # it died while idle: try the next one, or a new one
        except BaseException:
            helper.close()
            raise
        _give_back(helper)
        return found


def shutdown() -> None:
    """Stop every idle helper process. They are started again when needed."""
    with _lock:
        helpers = list(_idle)
        _idle.clear()
    for helper in helpers:
        helper.close()


atexit.register(shutdown)
