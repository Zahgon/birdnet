import ctypes
import multiprocessing as mp
import multiprocessing.synchronize
import os
import queue
import threading
from pathlib import Path
from queue import Empty

import numpy as np
import soundfile

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.producer import (
  get_audio_duration_from_sf,
  get_sf_info,
)
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.utils.helper import (
  get_n_segments_speed,
  max_value_for_uint_dtype,
)


class InputAnalyzer:
  def __init__(
    self,
    session_id: str,
    segment_duration_s: float,
    overlap_duration_s: float,
    speed: float,
    rf_segment_indices: RingField,
    max_segment_idx_ptr: mp.RawValue,  # type: ignore
    input_queue: queue.Queue,
    analyzing_result: queue.Queue,
    tot_n_segments: ctypes.c_uint64,
    cancel_event: multiprocessing.synchronize.Event,
    end_event: multiprocessing.synchronize.Event,
    finished: threading.Event,
    start_signal: threading.Event,
    finish_signal: threading.Event,
  ) -> None:
    self._logger = bn_logging.get_logger_from_session(session_id, __name__)
    self._input_queue = input_queue
    self._segment_duration_s = segment_duration_s
    self._overlap_duration_s = overlap_duration_s
    self._speed = speed
    self._rf_segment_indices = rf_segment_indices
    self._max_segment_idx_ptr = max_segment_idx_ptr
    self._tot_n_segments = tot_n_segments
    self._max_supported_segment_index = (
      max_value_for_uint_dtype(rf_segment_indices.dtype) - 1
    )
    self._analyzing_result = analyzing_result
    self._cancel_event = cancel_event
    self._end_event = end_event
    self._finished = finished
    self._start_signal = start_signal
    self._finish_signal = finish_signal




  def __call__(self) -> None:
    try:
      self.run_main_loop()
    except Exception as e:
      self._logger.exception(
        "InputAnalyzer encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()


