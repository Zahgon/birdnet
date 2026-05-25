from __future__ import annotations

import ctypes
import multiprocessing.synchronize
import os
import time
from collections.abc import Callable, Generator
from functools import partial
from itertools import count
from multiprocessing import Queue, shared_memory
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event, Semaphore
from pathlib import Path
from queue import Empty

import numpy as np
import numpy.typing as npt
import soundfile

import birdnet.acoustic.inference.core.logs as bn_logging
from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.sync import CountedSemaphore
from birdnet.globals import (
  READABLE_FLAG,
  READING_FLAG,
  WRITABLE_FLAG,
  WRITING_FLAG,
  Float32Array,
  FloatArray,
  IntArray,
)
from birdnet.utils.helper import (
  SF_FORMATS,
  apply_speed_to_samples,
  assert_queue_is_empty,
  bandpass_signal,
  duration_as_samples,
  fillup_with_silence,
  get_n_segments_speed,
  itertools_batched,
  max_value_for_uint_dtype,
)


class Producer(bn_logging.LogableProcessBase):
  def __init__(
    self,
    session_id: str,
    input_queue: Queue,
    batch_size: int,
    n_slots: int,
    rf_file_indices: RingField,
    rf_segment_indices: RingField,
    rf_audio_samples: RingField,
    rf_batch_sizes: RingField,
    rf_flags: RingField,
    sem_free_slots: Semaphore,
    sem_filled_slots: CountedSemaphore,
    max_segment_idx_ptr: ctypes.c_uint8
    | ctypes.c_uint16
    | ctypes.c_uint32
    | ctypes.c_uint64,
    prod_done_ptr: Synchronized[ctypes.c_uint8]
    | Synchronized[ctypes.c_uint16]
    | Synchronized[ctypes.c_uint32]
    | Synchronized[ctypes.c_uint64],
    end_event: Event,
    start_signal: Event,
    finish_signal: Event,
    n_producers: int,
    prd_ring_access_lock: multiprocessing.synchronize.Lock,
    logging_queue: Queue,
    logging_level: int,
    prod_stats_queue: Queue | None,
    segment_duration_s: float,
    overlap_duration_s: float,
    speed: float,
    target_sample_rate: int,
    cancel_event: Event,
    all_finished: Event,
    use_bandpass: bool,
    bandpass_fmin: int,
    bandpass_fmax: int,
    fmin: int | None,
    fmax: int | None,
    unprocessed_inputs_queue: Queue,
  ):
    super().__init__(session_id, __name__, logging_queue, logging_level)
    self._end_event = end_event
    self._all_finished = all_finished
    self._prd_ring_access_lock = prd_ring_access_lock
    self._prod_stats_queue = prod_stats_queue
    self._segment_duration_s = segment_duration_s
    self._overlap_duration_s = overlap_duration_s
    self._target_sample_rate = target_sample_rate
    self._speed = speed
    self._batch_size = batch_size
    self._n_slots = n_slots
    self._sem_free_slots = sem_free_slots
    self._sem_filled_slots = sem_filled_slots
    self._input_queue = input_queue
    self._use_bandpass = use_bandpass
    self._max_segment_idx_ptr = max_segment_idx_ptr  # type: ignore
    self._prod_done_ptr: Synchronized[int] = prod_done_ptr  # type: ignore
    self._n_producers = n_producers
    self._start_signal = start_signal
    self._finish_signal = finish_signal
    self._unprocessable_inputs: set[int] = set()
    self._unprocessed_inputs_queue = unprocessed_inputs_queue

    if use_bandpass:
      assert bandpass_fmin is not None
      assert bandpass_fmax is not None
      assert 0 <= bandpass_fmin < bandpass_fmax <= target_sample_rate // 2
      self.bandpass_fmin = bandpass_fmin
      self.bandpass_fmax = bandpass_fmax
      self.sig_fmin = fmin
      self.sig_fmax = fmax
    else:
      self.bandpass_fmin = None
      self.bandpass_fmax = None
      self.sig_fmin = None
      self.sig_fmax = None

    self.segment_duration_samples = target_sample_rate * int(segment_duration_s)

    self._rf_file_indices = rf_file_indices
    self._rf_segment_indices = rf_segment_indices
    self._rf_audio_samples = rf_audio_samples
    self._rf_batch_sizes = rf_batch_sizes
    self._rf_flags = rf_flags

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

    self._max_supported_segment_index = (
      max_value_for_uint_dtype(rf_segment_indices.dtype) - 1
    )

    self._cancel_event = cancel_event










  def __call__(self) -> None:
    self._init_logging()

    try:
      self._load_ring_buffers()

      self._run_main_loop()
    except Exception as e:
      self._logger.exception(
        "Producer encountered an exception.", exc_info=e, stack_info=True
      )
      self._cancel_event.set()

    self._uninit_logging()




def get_sf_info(audio_path: Path) -> soundfile._SoundFileInfo:
  """
  Returns the soundfile info of the audio file.
  """
  assert audio_path.is_file()
  assert audio_path.suffix.upper() in SF_FORMATS
  sf_info = soundfile.info(audio_path)
  return sf_info


def get_audio_duration_from_sf(sf_info: soundfile._SoundFileInfo) -> float:
  result = float(sf_info.duration)
  return result






def get_audio_duration_s(audio_path: Path) -> float:
  """
  Returns the duration of the audio file in seconds.
  """
  pass


def get_audio_n_samples(audio_path: Path) -> int:
  """
  Returns the number of samples in the audio file.
  """
  pass


def get_file_segments_with_overlap(
  audio_path: Path,
  audio_n_samples: int,
  sample_rate: int,
  segment_duration_s: float,
  overlap_duration_s: float,
  speed: float,
  target_sample_rate: int,
) -> Generator[Float32Array, None, None]:
  """Load audio in overlapping segments with optional speed change.

  speed:
    Speed factor for audio playback. Values < 1.0 slow down the audio,
    values > 1.0 speed it up.

  segment_duration_s, overlap_duration_s:
    Refer to the *speed-adjusted* playback domain. For example, with
    segment_duration_s=3 and target_sample_rate=48000, each yielded
    segment will have 3 * 48000 samples, independent of the speed
    setting. Changing speed only changes how many segments are produced.
  """
  read_method = partial(read_file_in_mono, audio_path=audio_path)

  segments = get_segments_with_overlap(
    audio_n_samples,
    sample_rate,
    read_method,
    segment_duration_s=segment_duration_s,
    overlap_duration_s=overlap_duration_s,
    speed=speed,
    target_sample_rate=target_sample_rate,
  )

  yield from segments




def get_segments_with_overlap(
  audio_n_samples: int,
  audio_sr: int,
  audio_read_fn: Callable[[int, int], Float32Array],
  segment_duration_s: float,
  overlap_duration_s: float,
  speed: float,
  target_sample_rate: int,
) -> Generator[Float32Array, None, None]:
  assert audio_sr > 0
  assert audio_n_samples >= 0
  assert target_sample_rate > 0

  if audio_n_samples == 0:
    return

  n_samples_orig_seg = duration_as_samples(segment_duration_s, audio_sr)
  n_samples_orig_overlap = duration_as_samples(overlap_duration_s, audio_sr)

  if not 1 / round(segment_duration_s * audio_sr) <= speed:
    raise ValueError(
      f"for sample rate {audio_sr} and segment duration of {segment_duration_s} "
      f"parameter speed must be >= {1 / round(segment_duration_s * audio_sr)}"
    )

  if not speed <= audio_n_samples:
    raise ValueError(
      f"for audio with {audio_n_samples} samples parameter speed must be <= "
      f"{audio_n_samples}"
    )

  for (
    start_samples_scaled,
    end_samples_scaled,
    target_n_samples,
  ) in get_segments_with_overlap_samples(
    audio_n_samples,
    segment_samples=n_samples_orig_seg,
    overlap_samples=n_samples_orig_overlap,
    speed=speed,
  ):
    audio = audio_read_fn(start_samples_scaled, end_samples_scaled)
    assert audio.dtype == np.float32

    audio = resample_array_by_stretching(audio, target_n_samples)
    audio = resample_array_by_sr(audio, audio_sr, target_sample_rate)
    yield audio


def get_segments_with_overlap_samples(
  n_samples: int,
  segment_samples: int,
  overlap_samples: int,
  speed: float = 1.0,
) -> Generator[tuple[int, int, int], None, None]:
  """
  returns tuples of (start_samples_scaled, end_samples_scaled, target_n_samples)
  samples lie in range [0, n_samples]
  target_n_samples is the number of samples after speed adjustment
  """
  assert 1 / segment_samples <= speed <= n_samples
  # assert speed >= 0.01

  n_samples_orig = n_samples
  n_samples_orig_seg = segment_samples
  n_samples_orig_overlap = overlap_samples
  # n_samples_orig_scaled = round(n_samples_orig / speed)
  n_samples_orig_scaled = apply_speed_to_samples(n_samples_orig, 1 / speed)

  # Playback duration after speed adjustment: slower -> longer, faster -> shorter.
  # n_samples_scaled = round(n_samples_orig * speed)
  n_samples_scaled_seg = apply_speed_to_samples(segment_samples, speed)
  n_samples_scaled_overlap = apply_speed_to_samples(overlap_samples, speed)

  timestamps_orig_samples = get_segments_with_overlap_all_int(
    n_samples_orig_scaled,
    n_samples_orig_seg,
    n_samples_orig_overlap,
  )

  timestamps_scaled_samples = get_segments_with_overlap_all_int(
    n_samples_orig,
    n_samples_scaled_seg,
    n_samples_scaled_overlap,
  )

  for (start_samples_orig, end_samples_orig), (
    start_samples_scaled,
    end_samples_scaled,
  ) in zip(timestamps_orig_samples, timestamps_scaled_samples, strict=True):
    assert start_samples_orig < n_samples_orig_scaled
    assert end_samples_orig <= n_samples_orig_scaled
    assert start_samples_scaled < n_samples_orig
    assert end_samples_scaled <= n_samples_orig

    target_n_samples = end_samples_orig - start_samples_orig

    yield start_samples_scaled, end_samples_scaled, target_n_samples


def get_segments_with_overlap_all_int(
  total_duration: int,
  segment_duration: int,
  overlap_duration: int,
) -> Generator[tuple[int, int], None, None]:
  assert isinstance(total_duration, int)
  assert isinstance(segment_duration, int)
  assert isinstance(overlap_duration, int)
  assert total_duration > 0
  assert segment_duration > 0
  assert 0 <= overlap_duration < segment_duration

  step_duration = segment_duration - overlap_duration
  for start in count(0, step=step_duration):
    if start >= total_duration:
      break
    end = min(start + segment_duration, total_duration)
    yield start, end




def resample_array_by_sr(
  array: npt.NDArray, sample_rate: int, target_sample_rate: int
) -> npt.NDArray:
  assert len(array.shape) == 1
  assert sample_rate > 0
  assert target_sample_rate > 0

  if sample_rate == target_sample_rate:
    return array

  dur_seconds = len(array) / sample_rate
  target_sample_count = round(dur_seconds * target_sample_rate)

  from scipy.signal import resample

  array_resampled: npt.NDArray = resample(array, target_sample_count)
  assert array_resampled.dtype == array.dtype
  return array_resampled


def resample_array_by_stretching(
  array: npt.NDArray, target_n_samples: int
) -> npt.NDArray:
  assert len(array.shape) == 1

  if len(array) == target_n_samples:
    return array

  from scipy.signal import resample

  array_resampled: npt.NDArray = resample(array, target_n_samples)
  assert array_resampled.dtype == array.dtype
  return array_resampled




def to_float32(audio: IntArray | FloatArray) -> Float32Array:
  """
  Convert integer or floating audio arrays to float32.
  """
  pass


def read_file_in_mono(
  start_samples: int,
  end_samples: int,
  audio_path: Path,
) -> Float32Array:
  assert audio_path.is_file()
  assert audio_path.suffix.upper() in SF_FORMATS
  assert 0 <= start_samples < end_samples

  audio, _ = soundfile.read(
    audio_path, start=start_samples, stop=end_samples, dtype="float32"
  )  # type: ignore

  if (
    not isinstance(audio, np.ndarray)
    and audio.dtype != np.float32
    and audio.ndim not in (1, 2)
  ):
    raise Exception("Invalid audio data read from file using soundfile.")

  return convert_to_mono(audio)


def convert_to_mono(
  audio_data: npt.NDArray,
) -> Float32Array:
  if audio_data.ndim == 2:
    n_channels = audio_data.shape[1]
    if not n_channels > 1:
      raise Exception("Invalid audio data.")
    result: Float32Array = np.mean(audio_data, axis=1, dtype=np.float32)
    return result
  else:
    assert audio_data.ndim == 1
    return audio_data
