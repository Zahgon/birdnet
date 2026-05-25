from __future__ import annotations

import ctypes
import multiprocessing as mp
import multiprocessing.synchronize
import queue
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import QueueHandler
from multiprocessing import Queue, shared_memory
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from typing import Self, cast, final

import numpy as np

from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.inference.core.logs import add_session_queue_handler
from birdnet.acoustic.inference.core.perf_tracker import (
  AcousticProgressStats,
  PerformanceTrackingResult,
)
from birdnet.acoustic.inference.core.shm import RingField, create_shm_ring
from birdnet.acoustic.inference.core.sync import CountedSemaphore
from birdnet.core.backends import BackendLoader
from birdnet.core.base import get_session_id_hash
from birdnet.globals import MODEL_TYPE_ACOUSTIC, PKG_NAME, WRITABLE_FLAG
from birdnet.utils.helper import (
  get_float_dtype,
  get_n_segments_speed,
  get_uint_dtype,
  uint_ctype_from_dtype,
)
from birdnet.utils.local_data import get_benchmark_dir
from birdnet.utils.logging_utils import get_package_logging_level


@dataclass(frozen=True)
class PipelineResources:
  stats_resources: StatisticsResources
  logging_resources: LoggingResources
  processing_resources: ProcessingResources
  analyzer_resources: InputAnalyzerResources
  producer_resources: ProducerResources
  worker_resources: WorkerResources
  ring_buffer_resources: RingBufferResources

  def reset(self) -> None:
    self.processing_resources.reset()
    self.analyzer_resources.reset()
    self.producer_resources.reset()
    self.worker_resources.reset()
    self.stats_resources.reset()
    self.logging_resources.reset()
    self.ring_buffer_resources.reset()


class ResourceManager:
  def __init__(self, conf: InferenceConfig) -> None:
    self.conf = conf
    self._resources: PipelineResources | None = None




@dataclass(frozen=True)
class RingBufferResources:
  rf_file_indices: RingField
  rf_segment_indices: RingField
  rf_audio_samples: RingField
  rf_batch_sizes: RingField
  rf_flags: RingField
  sem_free_slots: multiprocessing.synchronize.Semaphore
  sem_filled_slots: CountedSemaphore

  _rf_flags_memory: shared_memory.SharedMemory | None = None



  def reset(self) -> None:
    pass

  def set_all_flags_writeable(self) -> None:
    assert self._rf_flags_memory is not None
    flags = self.rf_flags.get_array(self._rf_flags_memory)
    flags[:] = WRITABLE_FLAG




@dataclass(frozen=True)
class ProducerResources:
  n_producers: int
  n_finished_pointer: (
    Synchronized[ctypes.c_uint8]
    | Synchronized[ctypes.c_uint16]
    | Synchronized[ctypes.c_uint32]
    | Synchronized[ctypes.c_uint64]
  )
  all_finished: multiprocessing.synchronize.Event
  ring_access_lock: multiprocessing.synchronize.Lock
  input_queue: Queue
  unprocessed_inputs_queue: Queue
  start_signals: list[multiprocessing.synchronize.Event]
  finish_signals: list[multiprocessing.synchronize.Event]

  _unprocessed_inputs: set[int] | None = None


  def reset(self) -> None:
    object.__setattr__(self, "_unprocessed_inputs", None)
    self.n_finished_pointer.value = 0  # type: ignore
    self.all_finished.clear()
    for start_signal in self.start_signals:
      start_signal.clear()
    for finish_signal in self.finish_signals:
      finish_signal.clear()


  def collect_unprocessed_inputs(self) -> None:
    unprocessed_inputs: set[int] = set()
    for _ in range(self.n_producers):
      unprocessed = self.unprocessed_inputs_queue.get(block=True, timeout=None)
      unprocessed_inputs.update(unprocessed)
    object.__setattr__(self, "_unprocessed_inputs", unprocessed_inputs)


@dataclass(frozen=True)
class WorkerResources:
  results_queue: Queue
  ring_access_lock: multiprocessing.synchronize.Lock
  devices: list[str]
  backend_loader: BackendLoader
  start_signals: list[multiprocessing.synchronize.Event]
  finish_signals: list[multiprocessing.synchronize.Event]


  def reset(self) -> None:
    for start_signal in self.start_signals:
      start_signal.clear()
    for finish_signal in self.finish_signals:
      finish_signal.clear()


# def _create_backend_loader(config: PredictionConfig) -> InferenceBackendLoader:
#   if config.model_conf.backend == MODEL_BACKEND_TF:
#     backend_type = TFInferenceBackend
#   elif config.model_conf.backend == MODEL_BACKEND_PB:
#     backend_type = PBInferenceBackend
#   else:
#     raise AssertionError(f"Unknown backend: {config.model_conf.backend}")

#   backend_loader = InferenceBackendLoader(
#     model_path=config.model_conf.path,
#     backend_type=backend_type,
#     backend_kwargs=config.model_conf.backend_kwargs,
#   )

#   return backend_loader


@dataclass(frozen=True)
class InputAnalyzerResources:
  input_queue: queue.Queue
  analyzer_queue: queue.Queue
  tot_n_segments_ptr: mp.RawValue  # type: ignore
  max_segment_idx_ptr: mp.RawValue  # type: ignore
  max_segment_idx_init_value: int
  finished: threading.Event
  # each resource needs own start signal to allow resetting it individually
  start_signal: threading.Event
  finish_signal: threading.Event
  segments_dtype: np.dtype

  _unprocessed_inputs: set[int] | None = None

  _input_durations: np.ndarray | None = None



  def collect_input_durations(self) -> None:
    durations: list[float] = self.analyzer_queue.get(block=True, timeout=None)
    # Bulk array: magnitude-based dtype for memory efficiency on large file sets.
    # Per-file rounding is acceptable here; precision-sensitive output paths
    # (e.g. structured-array export) upgrade the dtype as needed.
    dtype = get_float_dtype(max(durations))
    file_durations = np.array(durations, dtype=dtype)
    object.__setattr__(self, "_input_durations", file_durations)

  def reset(self) -> None:
    object.__setattr__(self, "_input_durations", None)
    object.__setattr__(self, "_unprocessed_inputs", None)
    self.tot_n_segments_ptr.value = 0
    self.max_segment_idx_ptr.value = self.max_segment_idx_init_value
    self.finished.clear()
    self.start_signal.clear()
    self.finish_signal.clear()



@dataclass(frozen=True)
class ProcessingResources:

  processing_finished_event: multiprocessing.synchronize.Event
  cancel_event: multiprocessing.synchronize.Event

  # end listening for new files
  end_event: multiprocessing.synchronize.Event

  current_run_nr: int


  def reset(self) -> None:
    self.processing_finished_event.clear()
    self.cancel_event.clear()
    self.end_event.clear()

  def increment_run_nr(self) -> None:
    object.__setattr__(self, "current_run_nr", self.current_run_nr + 1)



@dataclass(frozen=True)
class StatisticsResources:
  start: float
  start_time: float
  start_timepoint: datetime





  track_performance: bool
  wkr_stats_queue: Queue | None
  prd_stats_queue: Queue | None
  sem_active_workers: CountedSemaphore | None
  perf_res_queue: Queue | None
  perf_res_start_signal: multiprocessing.synchronize.Event | None
  perf_res_finish_signal: multiprocessing.synchronize.Event | None

  use_callback: bool
  callback_fn: Callable[[AcousticProgressStats], None] | None
  callback_queue: Queue | None
  callback_start_signal: threading.Event | None
  callback_finish_signal: threading.Event | None

  benchmarking: bool
  benchmark_dir: Path | None
  benchmark_session_dir: Path | None
  benchmark_dir_name: str

  _stop: float | None = None
  _end_timepoint: datetime | None = None
  _tracking_result: PerformanceTrackingResult | None = None

  def save_end_time(self) -> None:
    object.__setattr__(self, "_stop", time.perf_counter())
    object.__setattr__(self, "_end_timepoint", datetime.now())

  def collect_performance_results(self) -> None:
    if self.track_performance:
      assert self.perf_res_queue is not None
      # TODO handle cancel event?
      perf_result = cast(
        PerformanceTrackingResult, self.perf_res_queue.get(block=True, timeout=None)
      )
      object.__setattr__(self, "_tracking_result", perf_result)


  def reset(self) -> None:
    start = time.perf_counter()
    start_time = time.time()
    start_timepoint = datetime.now()

    object.__setattr__(self, "_stop", None)
    object.__setattr__(self, "_end_timepoint", None)
    object.__setattr__(self, "_tracking_result", None)
    object.__setattr__(self, "start", start)
    object.__setattr__(self, "start_time", start_time)
    object.__setattr__(self, "start_timepoint", start_timepoint)




@dataclass(frozen=True)
class LoggingResources:
  session_log_file: Path
  global_log_file: Path
  logging_level: int
  logging_queue: Queue
  queue_handler: QueueHandler
  stop_logging_event: threading.Event

  def reset(self) -> None:
    pass

