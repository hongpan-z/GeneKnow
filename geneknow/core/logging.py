"""Context-aware logging for geneknow.

Every log record belongs to the query currently bound to the running task.
The query id is stored in a context variable, so nested async tasks inherit it
without passing it through function signatures.
"""

import contextvars
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_query_id = contextvars.ContextVar("geneknow_query_id", default=0)
_query_info: dict[int, tuple[str, str]] = {}

_LOGGER_NAME = "geneknow"
_HANDLER_MARK = "_geneknow_handler"


class _QueryFilter(logging.Filter):
    """Attach query id and gene name to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        query_id = _query_id.get()
        record.query_id = query_id
        record.gene = _query_info.get(query_id, ("-", ""))[0] or "-"
        return True


class _ConsoleFormatter(logging.Formatter):
    """One concise line; tracebacks are reserved for the file log."""

    def format(self, record: logging.LogRecord) -> str:
        record_copy = logging.makeLogRecord(record.__dict__)
        record_copy.exc_info = None
        record_copy.exc_text = None
        record_copy.stack_info = None
        return super().format(record_copy)


def set_query_id(query_id: int) -> None:
    """Bind the current async task to a query id."""
    _query_id.set(query_id)


@contextmanager
def bind_query(query_id: int) -> Iterator[None]:
    """Temporarily bind a query id, restoring the previous value on exit."""
    token = _query_id.set(query_id)
    try:
        yield
    finally:
        _query_id.reset(token)


def register_query(query_id: int, gene: str, query: str = "") -> None:
    """Remember the gene and query string associated with a query id."""
    _query_info[query_id] = (gene, query)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def configure_logging(log_file: Path | None = None) -> None:
    """Configure console logging and, optionally, a detailed file log.

    Console: INFO+ on one stream, concise and without tracebacks.
    File: DEBUG+ UTF-8, including gene names and tracebacks.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(logging.DEBUG)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.addFilter(_QueryFilter())
    console.setFormatter(_ConsoleFormatter(
        "%(asctime)s %(levelname)-5s [q%(query_id)s] %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            path, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.addFilter(_QueryFilter())
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-8s [q%(query_id)s] gene=%(gene)s "
            "%(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(file_handler)


def log_exception(
        logger: logging.Logger, message: str, exc: BaseException) -> None:
    """Log an exception object returned by asyncio.gather."""
    logger.error(
        message,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
