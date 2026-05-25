from __future__ import annotations

import multiprocessing as mp

import numpy as np
from numpy.typing import DTypeLike

from birdnet.acoustic.inference.core.logs import get_logger_from_session
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase


class AcousticEncodingTensor(AcousticTensorBase):
  def __init__(
    self,
    session_id: str,
    n_inputs: int,
    emb_dim: int,
    half_precision: bool,
    input_indices_dtype: DTypeLike,
    segment_indices_dtype: DTypeLike,
    max_segment_index: mp.RawValue,  # type: ignore
  ) -> None:
    self._session_id = session_id
    self._logger = get_logger_from_session(session_id, __name__)

    self._input_indices_dtype = input_indices_dtype
    self._segment_indices_dtype = segment_indices_dtype
    self._max_segment_index = max_segment_index

    initial_n_segments = max_segment_index.value + 1

    emb_dtype = np.float16 if half_precision else np.float32
    self._emb = np.empty((n_inputs, initial_n_segments, emb_dim), dtype=emb_dtype)
    self._emb_masked = np.full(self._emb.shape, True, dtype=bool)

    self._logger.debug(f"Resulting array allocated: {self.memory_usage_mb:.2f} MB")





  def set_unprocessable_inputs(self, unprocessable_inputs: set[int]) -> None:
    super().set_unprocessable_inputs(unprocessable_inputs)
    self._emb[self._unprocessable_inputs, :, :] = 0
    self._emb_masked[self._unprocessable_inputs, :, :] = True
