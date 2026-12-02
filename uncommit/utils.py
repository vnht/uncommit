"""Logging, timing, and progress reporting."""

from __future__ import annotations

import logging
import time

_CONFIGURED = False


def get_logger(name: str = "uncommit") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        for noisy in ("httpx", "huggingface_hub.file_download",
                      "transformers.tokenization_utils_base", "torchao"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
        _CONFIGURED = True
    return logging.getLogger(name)


log = get_logger()


def format_duration(seconds: float) -> str:
    if seconds != seconds or seconds == float("inf"):
        return "--"
    seconds = max(int(seconds), 0)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


class Progress:
    """Periodic progress logger with rate and ETA.

    Logs the first item, every `every` items, and the last item.
    """

    def __init__(self, total: int, desc: str = "", every: int = 50) -> None:
        self.total = max(int(total), 0)
        self.desc = desc
        self.every = max(int(every), 1)
        self.started = time.time()
        self.count = 0

    def tick(self, **extras: object) -> None:
        self.count += 1
        is_first = self.count == 1
        is_last = self.count >= self.total
        if not (is_first or is_last or self.count % self.every == 0):
            return

        elapsed = time.time() - self.started
        rate = self.count / max(elapsed, 1e-6)
        remaining = max(self.total - self.count, 0)
        suffix = "".join(f"  {k}={v}" for k, v in extras.items())
        log.info(
            "  %s [%d/%d] %.2f/s  elapsed=%s  eta=%s%s",
            self.desc, self.count, self.total, rate,
            format_duration(elapsed), format_duration(remaining / max(rate, 1e-9)),
            suffix,
        )

    def done(self) -> float:
        elapsed = time.time() - self.started
        log.info("  %s finished: %d items in %s",
                 self.desc, self.count, format_duration(elapsed))
        return elapsed
