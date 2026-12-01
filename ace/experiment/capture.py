from __future__ import annotations

import io
import logging
import re
import sys
import traceback
from pathlib import Path
from types import TracebackType
from typing import Iterator, TextIO


def _descriptor(stream: TextIO) -> int | None:
    try:
        return stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None


class TeeStream(io.TextIOBase):
    _BREAKS = re.compile(r"([\r\n])")

    def __init__(self, *, console: TextIO, sink: TextIO) -> None:
        self.console = console
        self.sink = sink
        self._line = ""

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return bool(getattr(self.console, "isatty", bool)())

    def fileno(self) -> int:
        return self.console.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self.console, "encoding", "utf-8")

    def close(self) -> None:
        ...

    def write(self, text: str) -> int:
        written = self.console.write(text)
        self._mirror(text=text)
        return written

    def flush(self) -> None:
        self.console.flush()
        if not self.sink.closed:
            self.sink.flush()

    def mirror(self, text: str) -> None:
        self._mirror(text=text)

    def finish(self) -> None:
        if self._line:
            self.sink.write(self._line + "\n")
            self._line = ""
        if not self.sink.closed:
            self.sink.flush()

    def _mirror(self, text: str) -> None:
        if self.sink.closed:
            return
        for token in self._BREAKS.split(text):
            if token == "\n":
                self.sink.write(self._line + "\n")
                self.sink.flush()
                self._line = ""
            elif token == "\r":
                self._line = ""
            else:
                self._line += token


class OutputCapture:
    FILENAMES = {"stdout": "stdout.log", "stderr": "stderr.log"}

    def __init__(self, log_dir: Path | str) -> None:
        self.log_dir = Path(log_dir)
        self._tees: dict[str, TeeStream] = {}
        self._handlers: list[tuple[logging.StreamHandler, TextIO]] = []

    def __enter__(self) -> "OutputCapture":
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for name, filename in self.FILENAMES.items():
            console = getattr(sys, name)
            sink = (self.log_dir / filename).open(
                "a", buffering=1, encoding="utf-8", errors="backslashreplace"
            )
            self._tees[name] = TeeStream(console=console, sink=sink)
            setattr(sys, name, self._tees[name])
        self._rebind_log_handlers()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self._tees["stderr"].mirror(
                text="".join(traceback.format_exception(exc_type, exc, tb))
            )
        for handler, stream in self._handlers:
            handler.setStream(stream)
        self._handlers.clear()
        for name, tee in self._tees.items():
            setattr(sys, name, tee.console)
            tee.finish()
            tee.sink.close()
        self._tees.clear()

    def _rebind_log_handlers(self) -> None:
        for handler in self._stream_handlers():
            if isinstance(handler.stream, TeeStream):
                continue
            tee = self._tee_for(stream=handler.stream)
            if tee is not None:
                self._handlers.append((handler, handler.stream))
                handler.setStream(tee)

    def _tee_for(self, stream: TextIO | None) -> TeeStream | None:
        """A library may hold its own wrapper around the same descriptor rather
        than ``sys.stdout`` itself -- scrapemm re-wraps it to force UTF-8 -- so
        matching on identity alone would let those lines bypass the log file.
        """
        if stream is None:
            return None
        for tee in self._tees.values():
            if stream is tee.console:
                return tee
        descriptor = _descriptor(stream=stream)
        if descriptor is None:
            return None
        for tee in self._tees.values():
            if descriptor == _descriptor(stream=tee.console):
                return tee
        return None

    @staticmethod
    def _stream_handlers() -> Iterator[logging.StreamHandler]:
        loggers: list[logging.Logger] = [logging.getLogger()]
        loggers += [
            logger
            for logger in logging.Logger.manager.loggerDict.values()
            if isinstance(logger, logging.Logger)
        ]
        for logger in loggers:
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and not isinstance(
                    handler, logging.FileHandler
                ):
                    yield handler
