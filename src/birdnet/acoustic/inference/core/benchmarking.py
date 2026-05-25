from __future__ import annotations

import inspect
import multiprocessing as mp
import platform
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import psutil

from birdnet.core.backends import (
  litert_installed,
  tf_installed,
)
from birdnet.globals import (
  ACOUSTIC_MODEL_VERSIONS,
  MODEL_PRECISIONS,
  MODEL_TYPES,
  NA,
)
from birdnet.utils.local_data import get_package_version


@dataclass
class MinimalBenchmarkMetaBase:
  # Timestamp
  _start_timepoint: datetime
  _end_timepoint: datetime

  _time_wall_time_s: float




  # Dataset
  _file_durations: np.ndarray






  file_formats: str

  # Memory
  mem_result_total_memory_usage_MiB: float

  mem_shm_size_file_indices_MiB: float
  mem_shm_size_segment_indices_MiB: float
  mem_shm_size_audio_samples_MiB: float
  mem_shm_size_batch_sizes_MiB: float
  mem_shm_size_flags_MiB: float


  # Speed

  file_segments_total: int
  model_segment_duration_seconds: float






@dataclass
class FullBenchmarkMetaBase(MinimalBenchmarkMetaBase):

  _time_rampup_first_line_s: float


  # Hardware






  # Software






  # Model
  model_type: MODEL_TYPES
  model_backend: str
  model_version: ACOUSTIC_MODEL_VERSIONS
  model_is_custom: bool
  model_path: str
  model_species: int
  model_sig_fmin: int
  model_sig_fmax: int
  model_sample_rate: int
  model_precision: MODEL_PRECISIONS

  file_segments_maximum: int
  file_batches_processed: int

  # Parameter
  param_producers: int
  param_workers: int
  param_overlap_seconds: float
  param_batch_size: int
  param_prefetch_ratio: int
  param_bandpass_fmin: int
  param_bandpass_fmax: int
  param_half_precision: bool
  param_devices: str
  param_inference_library: str | None

  worker_busy_average: float
  worker_wait_time_average_milliseconds: float

  speed_worker_xrt: float


  speed_worker_xrt_max: float
  _worker_avg_wall_time_s: float




  # Memory
  mem_shm_ringsize: int

  mem_memory_usage_maximum_MiB: float
  mem_memory_usage_average_MiB: float
  cpu_usage_maximum_pct: float
  cpu_usage_average_pct: float

  mem_shm_slots_average_free: float


  mem_shm_slots_average_busy: float
  mem_shm_slots_average_buffered: float

  # avg_free_slots_last: float
  # avg_filled_slots_last: float
  # avg_busy_slots_last: float
  # avg_preloaded_slots_last: float
  # avg_busy_workers_last: float

  def to_dict(self) -> dict[str, Any]:
    result = asdict(self)
    del_keys = [k for k in result if k.startswith("_")]
    for k in del_keys:
      del result[k]

    for name, _attr in inspect.getmembers(
      self.__class__, lambda o: isinstance(o, property)
    ):
      if name.startswith("_"):
        continue
      try:
        result[name] = getattr(self, name)
      except Exception as exc:
        result[name] = f"<error: {exc}>"
    # sort result by keys
    result = OrderedDict(sorted(result.items()))
    return result
