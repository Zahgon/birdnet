from __future__ import annotations

import multiprocessing as mp
from multiprocessing.sharedctypes import Synchronized
from types import TracebackType


class CountedSemaphore:
  """
  Drop-in replacement for ``mp.Semaphore`` whose ``get_value()`` works on
  macOS by mirroring acquire/release into a shared counter.
  """

  def __init__(self, initial: int = 0) -> None:
    self._sem = mp.Semaphore(initial)
    self._counter: Synchronized = mp.Value("i", initial)




  def __enter__(self) -> bool:
    return self.acquire()

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    tb: TracebackType | None,
  ) -> None:
    self.release()
