from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

from birdnet.acoustic.inference.core.logs import get_logger_from_session


@contextmanager  # type: ignore
def create_shm_ring(session_id: str, ring: RingField) -> shared_memory.SharedMemory:  # type: ignore
  shm = shared_memory.SharedMemory(name=ring.name, create=True, size=ring.nbytes)
  try:
    yield shm  # type: ignore
  finally:
    shm.close()
    with suppress(FileNotFoundError):
      shm.unlink()
    logger = get_logger_from_session(session_id, __name__)
    logger.debug(f"Shared memory {ring.name} cleaned up.")


@dataclass(slots=True, frozen=True)
class RingField:
  name: str
  dtype: np.dtype
  shape: tuple[int, ...]

  # ----------------------------------------

  def attach_shared_memory(self) -> shared_memory.SharedMemory:
    """
    Attaches to an existing shared memory segment with the specified name.
    """
    pass


  def get_array(self, shm: shared_memory.SharedMemory) -> np.ndarray:
    view = np.ndarray(self.shape, self.dtype, buffer=shm.buf)
    return view

