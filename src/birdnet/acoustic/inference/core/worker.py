from __future__ import annotations

import multiprocessing as mp
import multiprocessing.synchronize
import os
import time
from abc import abstractmethod
from multiprocessing import Queue, shared_memory
from multiprocessing.synchronize import Event, Semaphore
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import DTypeLike

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import CountedSemaphore
from birdnet.core.backends import BackendLoader, BatchT, VersionedBackendProtocol
from birdnet.globals import (
  READABLE_FLAG,
  READING_FLAG,
  WRITABLE_FLAG,
  WRITING_FLAG,
)

if TYPE_CHECKING:
  pass


class WorkerBase(bn_logging.LogableProcessBase):
  def __init__(
    self,
    session_id: str,
    name: str,
    backend_loader: BackendLoader,
    batch_size: int,
    n_slots: int,
    rf_file_indices: RingField,
    rf_segment_indices: RingField,
    rf_audio_samples: RingField,
    rf_batch_sizes: RingField,
    rf_flags: RingField,
    segment_duration_samples: int,
    out_q: Queue,
    wkr_ring_access_lock: multiprocessing.synchronize.Lock,
    sem_free: Semaphore,
    sem_fill: CountedSemaphore,
    sem_active_workers: CountedSemaphore | None,
    half_precision: bool,
    wkr_stats_queue: Queue | None,
    logging_queue: Queue,
    logging_level: int,
    device: str,
    cancel_event: Event,
    all_producers_finished: Event,
    start_signal: Event,
    finish_signal: Event,
    end_event: Event,
  ) -> None:
    super().__init__(session_id, name, logging_queue, logging_level)

    self._half_precision = half_precision
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._backend_loader = backend_loader
    self._all_producers_finished = all_producers_finished
    self._wkr_ring_access_lock = wkr_ring_access_lock
    self._backend: VersionedBackendProtocol | None = None
    self._wkr_stats_queue = wkr_stats_queue
    self._out_q = out_q
    self._sem_free = sem_free
    self._sem_filled = sem_fill
    self._sem_active_workers = sem_active_workers
    self._prediction_count = 0
    # Interpreter
    self._slot = 0
    self._batch_idx_cache = {}

    self._n_slots = n_slots
    self._batch_size = batch_size
    self._segment_duration_samples = segment_duration_samples

    self._species_dtype: DTypeLike | None = None

    self._rf_file_indices = rf_file_indices
    self._rf_segment_indices = rf_segment_indices
    self._rf_audio_samples = rf_audio_samples
    self._rf_batch_sizes = rf_batch_sizes
    self._rf_flags = rf_flags

    self._in_idx: int | None = None
    self._out_idx: int | None = None

    self._shm_file_indices: shared_memory.SharedMemory | None = None
    self._shm_segment_indices: shared_memory.SharedMemory | None = None
    self._shm_audio_samples: shared_memory.SharedMemory | None = None
    self._shm_batch_sizes: shared_memory.SharedMemory | None = None
    self._shm_ring_flags: shared_memory.SharedMemory | None = None

    self._ring_file_indices: np.ndarray | None = None
    self._ring_segment_indices: np.ndarray | None = None
    self._ring_audio_samples: np.ndarray | None = None
    self._ring_batch_sizes: np.ndarray | None = None
    self._ring_flags: np.ndarray | None = None
    self._device_name = device
    # self._mm: mmap.mmap | None = None

    self._cancel_event = cancel_event

    self._lazy_init = mp.get_start_method() != "fork"

    if not self._lazy_init:
      self._init_logging()
      self._load_ring_buffers()


  @abstractmethod
  def _infer(self, batch: BatchT) -> BatchT: ...







  @abstractmethod
  def _get_block(
    self,
    file_indices: np.ndarray,
    segment_indices: np.ndarray,
    infer_result: np.ndarray,
  ) -> tuple[np.ndarray, ...]: ...

  def __call__(self) -> None:
    start = time.perf_counter()

    if self._lazy_init:
      self._init_logging()

    try:
      if self._lazy_init:
        self._load_ring_buffers()

      self._load_model()

      duration_init = time.perf_counter() - start
      self._log(f"Initialized in {duration_init:.4f} seconds.")

      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "Worker encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()

    self._uninit_logging()


