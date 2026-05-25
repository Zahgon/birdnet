from __future__ import annotations

from multiprocessing import Queue
from multiprocessing.synchronize import Event
from queue import Empty

from birdnet.acoustic.inference.core.logs import get_logger_from_session
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase


class Consumer:
  def __init__(
    self,
    session_id: str,
    n_workers: int,
    worker_queue: Queue,
    tensor: AcousticTensorBase,
    cancel_event: Event,
  ) -> None:
    self._n_workers = n_workers
    self._queue = worker_queue
    self._tensor = tensor
    self._cancel_event = cancel_event
    self._logger = get_logger_from_session(session_id, __name__)


  def __call__(self) -> None:
    try:
      self._run_main_loop()
    except Exception as e:
      self._logger.exception(
        "Consumer encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()

