from __future__ import annotations

import ctypes
import datetime
import math
import os
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Queue, shared_memory
from multiprocessing.synchronize import Event
from queue import Empty

import numpy as np
import psutil

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import CountedSemaphore
from birdnet.globals import READABLE_FLAG, READING_FLAG, WRITABLE_FLAG


@dataclass
class PerformanceTrackingResult:
  worker_speed_xrt: float
  worker_speed_xrt_max: float
  worker_avg_wall_time_s: float
  total_segments_processed: int
  total_batches_processed: int
  n_usage_recordings: int

  max_memory_usages_MiB: float
  avg_memory_usages_MiB: float

  max_cpu_usages_pct: float
  avg_cpu_usages_pct: float

  avg_free_slots: float
  avg_busy_slots: float
  avg_preloaded_slots: float
  avg_busy_workers: float

  avg_wait_time_ms: float


class ValueTracker:
  def __init__(self, n_last: int) -> None:
    self._values = deque(maxlen=n_last)
    self._summed_val = 0
    self._avg_val = 0
    self._min_val = 0
    self._max_val = 0
    self._n_vals = 0


  def reset(self) -> None:
    self._values.clear()
    self._summed_val = 0
    self._avg_val = 0
    self._min_val = 0
    self._max_val = 0
    self._n_vals = 0










class PerformanceTracker(bn_logging.LogableProcessBase):
  def __init__(
    self,
    session_id: str,
    pred_dur_queue: Queue,
    prod_stats_queue: Queue,
    callback_queue: Queue | None,
    processing_finished_event: Event,
    update_interval: float,
    n_workers: int,
    logging_queue: Queue,
    logging_level: int,
    perf_res: Queue,
    sem_active_workers: CountedSemaphore,
    sem_filled_slots: CountedSemaphore,
    segment_size_s: float,
    parent_process_id: int,
    rf_flags: RingField,
    tot_n_segments_ptr: ctypes.c_uint64,
    cancel_event: Event,
    end_event: Event,
    start_signal: Event,
    finish_signal: Event,
    start: float,
  ) -> None:
    super().__init__(session_id, __name__, logging_queue, logging_level)

    n_last_batch_stats = 10
    n_last_seconds_live_stats = 5.0
    n_last_live_stats = math.ceil(n_last_seconds_live_stats / update_interval)

    self._sem_filled_slots = sem_filled_slots
    self._processing_finished_event = processing_finished_event
    self._n_workers = n_workers
    self._prd_stats_queue = prod_stats_queue
    self._perf_res = perf_res
    self._wkr_stats_queue = pred_dur_queue
    self._callback_queue = callback_queue

    self._sem_active_workers = sem_active_workers
    self._update_every = update_interval
    self._segment_size_s = segment_size_s

    self._parent_process_id = parent_process_id
    self._parent_process: psutil.Process | None = None
    self._rf_flags = rf_flags
    self._shm_ring_flags: shared_memory.SharedMemory | None = None
    self._ring_flags: np.ndarray | None = None
    self._tot_n_segments_ptr = tot_n_segments_ptr
    self._cancel_event = cancel_event

    self._wkr_wall_times = {}
    self._wkr_total_segments_processed = 0
    self._wkr_1_wait_dur_for_filled_slot_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_2_search_dur_for_filled_slot_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_3_get_job_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_4_copy_to_device_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_5_inference_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_6_add_to_queue_dur_tracker = ValueTracker(n_last_batch_stats)
    self._wkr_busy_tracker = ValueTracker(n_last_live_stats)
    self._wkr_speed_xrt_tracker = ValueTracker(n_last_live_stats)
    self._wkr_speed_seg_per_s_tracker = ValueTracker(n_last_live_stats)

    self._prd_wall_times = {}
    self._prd_total_segments_processed = 0
    self._prd_1_batch_loading_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_2_wait_dur_free_slot_tracker = ValueTracker(n_last_batch_stats)
    self._prd_3_free_slot_search_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_4_flush_dur_tracker = ValueTracker(n_last_batch_stats)
    self._prd_speed_xrt_tracker = ValueTracker(n_last_live_stats)
    self._prd_speed_seg_per_s_tracker = ValueTracker(n_last_live_stats)

    self._cpu_usage_tracker = ValueTracker(n_last_live_stats)
    self._memory_usage_MiB_tracker = ValueTracker(n_last_live_stats)

    self._rng_free_slots_tracker = ValueTracker(n_last_live_stats)
    self._rng_busy_slots_tracker = ValueTracker(n_last_live_stats)
    self._rng_preloaded_slots_tracker = ValueTracker(n_last_live_stats)

    self._sem_filled_tracker = ValueTracker(n_last_live_stats)
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._start = start




  def __call__(self) -> None:
    self._init_logging()

    try:
      self._shm_ring_flags, self._ring_flags = self._rf_flags.attach_and_get_array()
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "PerformanceTracker encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()

    self._uninit_logging()


  def reset(self) -> None:
    # TODO set to statisticresources start
    self._start = time.perf_counter()

    self._memory_usage_MiB_tracker.reset()
    self._cpu_usage_tracker.reset()
    self._rng_free_slots_tracker.reset()
    self._rng_busy_slots_tracker.reset()
    self._rng_preloaded_slots_tracker.reset()
    self._wkr_busy_tracker.reset()

    self._sem_filled_tracker.reset()

    self._wkr_wall_times.clear()
    self._wkr_total_segments_processed = 0
    self._wkr_1_wait_dur_for_filled_slot_tracker.reset()
    self._wkr_2_search_dur_for_filled_slot_tracker.reset()
    self._wkr_3_get_job_dur_tracker.reset()
    self._wkr_5_inference_dur_tracker.reset()
    self._wkr_6_add_to_queue_dur_tracker.reset()
    self._wkr_speed_xrt_tracker.reset()
    self._wkr_speed_seg_per_s_tracker.reset()

    self._prd_wall_times.clear()
    self._prd_total_segments_processed = 0
    self._prd_1_batch_loading_dur_tracker.reset()
    self._prd_2_wait_dur_free_slot_tracker.reset()
    self._prd_3_free_slot_search_dur_tracker.reset()
    self._prd_4_flush_dur_tracker.reset()
    self._prd_speed_xrt_tracker.reset()
    self._prd_speed_seg_per_s_tracker.reset()

















@dataclass
class WorkerStats:
  # x real time
  speed_xrt: float

  # segments per second
  speed_seg_per_s: float

  # median wait time for a filled slot in ms
  wait_ms: float

  # median search time for a filled slot in ms
  search_ms: float

  job_ms: float
  copy_ms: float
  inference_ms: float
  add_ms: float

  # total number of workers
  workers: int

  # median number of busy workers
  busy: float


@dataclass(frozen=True)
class ProducerStats:
  # x real time
  speed_xrt: float

  # segments per second
  speed_seg_per_s: float

  # median wait time for a free slot in buffer in ms
  wait_ms: float

  # median batch loading time in ms
  batch_ms: float

  # median search time for a free slot in ms
  search_ms: float

  # median flush time in ms
  flush_ms: float


@dataclass(frozen=True)
class BufferStats:
  # total number of slots in buffer
  slots: int

  # median number of free slots which can be written to
  free_slots: float

  # median number of slots which are being filled
  busy_slots: float

  # median number of slots which are prepared for reading
  preloaded_slots: float

  # median number of filled slots


@dataclass(frozen=True)
class AcousticProgressStats:
  # processing status
  finished: bool

  # buffer stats
  buffer_stats: BufferStats

  # producer stats
  producer_stats: ProducerStats

  # worker stats, or None if no worker has processed data yet
  worker_stats: WorkerStats | None

  # wall time since start in seconds
  wall_time_s: float

  # memory usage in MiB
  memory_usage_MiB: float

  # maximum memory usage in MiB
  memory_usage_max_MiB: float

  # CPU usage in percentage
  cpu_usage_pct: float

  # total maximum CPU usage in percentage
  cpu_usage_max_pct: float

  # percentage of progress [0-100]
  progress_pct: float

  # estimated remaining time in seconds, or None if still unknown
  est_remaining_time_s: float | None


  # number of processed segments
  processed_segments: int

  # number of processed batches
  processed_batches: int

  # total segments to process, or None if still unknown
  total_segments: int | None

  speed_xrt: float | None

  speed_seg_per_s: float | None


class ProgressDispatcher:
  def __init__(
    self,
    session_id: str,
    callback_queue: Queue,
    callback_fn: Callable[[AcousticProgressStats], None],
    cancel_event: Event,
    end_event: Event,
    start_signal: threading.Event,
    finish_signal: threading.Event,
    processing_finished_event: Event,
    check_interval: float,
  ) -> None:
    self._session_id = session_id
    self._callback_queue = callback_queue
    self._cancel_event = cancel_event
    self._end_event = end_event
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._callback_fn = callback_fn
    self._processing_finished_event = processing_finished_event
    self._check_interval = check_interval
    self._logger = bn_logging.get_logger_from_session(session_id, __name__)




  def __call__(self) -> None:
    try:
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "ProgressDispatcher encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()



