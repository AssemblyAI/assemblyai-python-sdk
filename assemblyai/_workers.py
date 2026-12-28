"""The worker threads behind the `_async` methods and `open_live()`.

Shared by the classes that keep a pool for as long as they live:
`Transcriber`, `TranscriptGroup`, `SyncTranscriber` and `DictationTranscriber`.
"""

from __future__ import annotations

import concurrent.futures
import os
import weakref
from typing import Optional


class WorkerPool(concurrent.futures.ThreadPoolExecutor):
    """A `ThreadPoolExecutor` that also works in a forked child."""

    def __init__(self, max_workers: Optional[int] = None) -> None:
        super().__init__(max_workers=max_workers)
        _WORKER_POOLS.add(self)

    def _start_afresh(self) -> None:
        """Sets the pool up as new; see `_restart_worker_pools_in_child`."""

        closed = self._shutdown
        super().__init__(max_workers=self._max_workers)
        if closed:
            self.shutdown(wait=False)


# Every `WorkerPool`, for `_restart_worker_pools_in_child()`.
_WORKER_POOLS: "weakref.WeakSet[WorkerPool]" = weakref.WeakSet()


def _restart_worker_pools_in_child() -> None:
    """
    Runs in a child process right after `fork()`, and sets up every pool the
    child inherited as new, so the child's next job starts a worker of its own.

    `fork()` copies a pool's records but not its threads. After a background
    call in the parent, such as a warm-up in a `gunicorn --preload` app, the
    records count a worker the child does not have, and a job submitted there
    can wait for it forever. A lock another thread held at the fork stays
    locked too, so a closed pool is also set up as new, and closed again.

    The parent's jobs stay with the parent: the child does not run the ones
    that were waiting, and an unfinished `Future` or live session from before
    the fork does not finish in the child.
    """

    for pool in list(_WORKER_POOLS):
        pool._start_afresh()


if hasattr(os, "register_at_fork"):  # POSIX only
    os.register_at_fork(after_in_child=_restart_worker_pools_in_child)
