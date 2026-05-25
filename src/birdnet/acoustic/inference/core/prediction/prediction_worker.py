from __future__ import annotations

import multiprocessing.synchronize
from multiprocessing import Queue
from multiprocessing.synchronize import Event, Semaphore
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import DTypeLike

from birdnet.acoustic.inference.core.shm import RingField
from birdnet.acoustic.inference.core.worker import WorkerBase
from birdnet.core.backends import BackendLoader, BatchT
from birdnet.utils.helper import flat_sigmoid_logaddexp_fast, get_uint_dtype

if TYPE_CHECKING:
  pass


class PredictionWorker(WorkerBase):
  def __init__(
    self,
    session_id: str,
    backend_loader: BackendLoader,
    top_k: int,
    species_thresholds: np.ndarray,
    species_blacklist: np.ndarray,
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
    sem_fill: Semaphore,
    sem_active_workers: Semaphore | None,
    half_precision: bool,
    apply_sigmoid: bool,
    sigmoid_sensitivity: float | None,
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
    assert species_thresholds.shape[0] == 1
    assert species_blacklist.shape[0] == 1
    assert species_thresholds.shape[1] == species_blacklist.shape[1]
    assert species_thresholds.flags.aligned
    assert species_blacklist.flags.aligned

    self._top_k = top_k
    self._thresholds = species_thresholds
    self._blacklist = species_blacklist
    self._apply_sigmoid = apply_sigmoid
    self._sigmoid_sensitivity = None
    if apply_sigmoid:
      assert sigmoid_sensitivity is not None
      self._sigmoid_sensitivity = sigmoid_sensitivity
    self._batch_idx_cache = {}

    self._species_dtype: DTypeLike | None = None

    super().__init__(
      session_id=session_id,
      name=__name__,
      backend_loader=backend_loader,
      batch_size=batch_size,
      n_slots=n_slots,
      rf_file_indices=rf_file_indices,
      rf_segment_indices=rf_segment_indices,
      rf_audio_samples=rf_audio_samples,
      rf_batch_sizes=rf_batch_sizes,
      rf_flags=rf_flags,
      segment_duration_samples=segment_duration_samples,
      out_q=out_q,
      wkr_ring_access_lock=wkr_ring_access_lock,
      sem_free=sem_free,
      sem_fill=sem_fill,
      sem_active_workers=sem_active_workers,
      half_precision=half_precision,
      wkr_stats_queue=wkr_stats_queue,
      logging_queue=logging_queue,
      logging_level=logging_level,
      device=device,
      cancel_event=cancel_event,
      all_producers_finished=all_producers_finished,
      start_signal=start_signal,
      finish_signal=finish_signal,
      end_event=end_event,
    )

  def _infer(self, batch: BatchT) -> BatchT:
    assert self._backend is not None
    return self._backend.predict(batch)


