from __future__ import annotations

import multiprocessing as mp

import numpy as np
from numpy.typing import DTypeLike

from birdnet.acoustic.inference.core.logs import get_logger_from_session
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase
from birdnet.utils.helper import get_uint_dtype


class AcousticPredictionTensor(AcousticTensorBase):
  def __init__(
    self,
    session_id: str,
    n_inputs: int,
    top_k: int,
    n_species: int,
    half_precision: bool,
    input_indices_dtype: DTypeLike,
    segment_indices_dtype: DTypeLike,
    max_segment_index: mp.RawValue,  # TODO: watch max_n_segments instead # type: ignore
  ) -> None:
    self._session_id = session_id
    self._logger = get_logger_from_session(session_id, __name__)

    self._input_indices_dtype = input_indices_dtype
    self._segment_indices_dtype = segment_indices_dtype
    self._top_k = top_k
    self._max_segment_index = max_segment_index

    initial_n_segments = max_segment_index.value

    self._species_ids = np.empty(
      (n_inputs, initial_n_segments, self._top_k),
      dtype=get_uint_dtype(
        max(0, n_species - 1),
      ),
    )

    _species_probs_type = np.float16 if half_precision else np.float32

    self._species_probs = np.empty(
      (n_inputs, initial_n_segments, self._top_k), dtype=_species_probs_type
    )

    self._species_masked = np.full(
      (n_inputs, initial_n_segments, self._top_k), True, dtype=bool
    )
    self._logger.debug(f"Resulting array allocated: {self.memory_usage_mb:.2f} MB")





  def set_unprocessable_inputs(self, unprocessable_inputs: set[int]) -> None:
    super().set_unprocessable_inputs(unprocessable_inputs)
    self._species_probs[self._unprocessable_inputs, :, :] = 0.0
    self._species_ids[self._unprocessable_inputs, :, :] = 0
    self._species_masked[self._unprocessable_inputs, :, :] = True
