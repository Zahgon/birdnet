from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from birdnet.acoustic.inference.core.encoding.encoding_tensor import (
  AcousticEncodingTensor,
)
from birdnet.acoustic.inference.core.result_base import (
  VAR_END_TIME,
  VAR_INPUT,
  VAR_START_TIME,
  AcousticResultBase,
)
from birdnet.utils.helper import (
  apply_speed_to_duration,
  format_input_for_csv,
  get_uint_dtype,
  hms_centis_fast,
)

if TYPE_CHECKING:
  import pyarrow as pa

VAR_EMBEDDING = "embedding"

NP_EMB_KEY = "embeddings"
NP_EMB_MASKED_KEY = "embeddings_masked"
NP_UNPROCESSABLE_INPUTS_KEY = "unprocessable_inputs"


class AcousticEncodingResultBase(AcousticResultBase):
  def __init__(
    self,
    inputs: np.ndarray,
    input_durations: np.ndarray,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    tensor: AcousticEncodingTensor,
  ) -> None:
    super().__init__(
      inputs=inputs,
      input_durations=input_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
    )
    assert tensor._emb.dtype in (np.float16, np.float32)
    assert tensor._emb_masked.dtype == bool

    self._embeddings = tensor._emb
    self._embeddings_masked = tensor._emb_masked
    self._unprocessable_inputs = tensor.unprocessable_inputs

  @property
  def memory_size_MiB(self) -> float:
    """Return the total result memory usage including embeddings buffers.

    Returns:
      float: Memory size in mebibytes.
    """
    pass

  @property
  def embeddings(self) -> np.ndarray:
    """Return the raw embedding tensor produced by the encoder.

    Returns:
      np.ndarray: Embeddings with shape `(n_inputs, n_segments, emb_dim)`.
    """
    pass

  @property
  def embeddings_masked(self) -> np.ndarray:
    """Return the mask that marks relevant segments across files.

    Returns:
      np.ndarray: Boolean mask of the same shape as `embeddings`.
    """
    pass

  @property
  def emb_dim(self) -> int:
    """Return the embedding dimensionality.

    Returns:
      int: Number of coefficients per embedding vector.
    """
    pass

  @property
  def max_n_segments(self) -> int:
    """Return the maximum segment count reserved per input.

    Returns:
      int: Number of overlapping windows available per file.
    """
    pass

  def to_structured_array(self) -> np.ndarray:
    """Convert the embeddings and timing metadata into a structured array.

    Returns:
      np.ndarray: Array with fields for input path, start/end times, and embedding.
    """
    valid_mask_per_segment = ~(self._embeddings_masked).all(axis=2)
    valid_file_idx, valid_seg_idx = np.where(valid_mask_per_segment)
    n_embeddings = len(valid_file_idx)

    embeddings_selected = self.embeddings[valid_file_idx, valid_seg_idx]

    hop_duration_s = self.hop_duration_s
    # Force at least float32 for timing columns. The bulk _input_durations
    # array is stored in a magnitude-based dtype (float16 for files <= 2**11 s),
    # which is too coarse for accumulated i*hop products and would also produce
    # Arrow halffloat that some implementations (e.g. R) cannot read.
    time_dtype = np.result_type(self._input_durations.dtype, np.float32)

    dtype = [
      (VAR_INPUT, self._input_dtype),
      (VAR_START_TIME, time_dtype),
      (VAR_END_TIME, time_dtype),
      (VAR_EMBEDDING, self._embeddings.dtype, self.emb_dim),
    ]

    structured_array = np.empty(n_embeddings, dtype=dtype)
    del dtype

    if n_embeddings == 0:
      return structured_array
    del n_embeddings

    sort_keys = (
      valid_seg_idx,
      valid_file_idx,
    )
    sort_indices = np.lexsort(sort_keys)
    del sort_keys

    file_idx_flat = valid_file_idx[sort_indices]
    chunk_idx_flat = valid_seg_idx[sort_indices]
    emb_flat = embeddings_selected[sort_indices]
    del embeddings_selected
    del sort_indices

    start_times = chunk_idx_flat.astype(time_dtype) * hop_duration_s
    del hop_duration_s
    del chunk_idx_flat

    structured_array[VAR_START_TIME] = start_times
    structured_array[VAR_END_TIME] = np.minimum(
      start_times
      + apply_speed_to_duration(self._segment_duration_s[0], self._speed[0]),
      self._input_durations[file_idx_flat].astype(time_dtype),
    )
    del start_times
    structured_array[VAR_INPUT] = self._inputs[file_idx_flat]
    del file_idx_flat

    structured_array[VAR_EMBEDDING] = emb_flat
    del emb_flat

    return structured_array

  def to_arrow_table(self) -> pa.Table:
    """Produce a PyArrow table that serializes each embedding with timing metadata.

    Returns:
      pa.Table: Table containing dictionary-encoded inputs and embeddings lists.
    """
    pass

  def to_csv(
    self,
    path: os.PathLike | str,
    *,
    encoding: str = "utf-8",
    buffer_size_kb: int = 1024,
    silent: bool = False,
  ) -> None:
    """Dump the structured embeddings to a CSV file for downstream analysis.

    Args:
      path: File path where the CSV will be written (must end with .csv).
      encoding: Text encoding for the output file.
      buffer_size_kb: Buffer size used when writing the file.
      silent: Suppress progress messages when True.
    """
    if not silent:
      print("Preparing CSV export...")  # noqa: T201

    structured = self.to_structured_array()

    buffer_bytes = buffer_size_kb * 1024
    output_path = Path(path)

    if output_path.suffix != ".csv":
      raise ValueError("Output path must have a .csv suffix")

    with output_path.open("w", encoding=encoding, buffering=buffer_bytes) as f:
      f.write(f"{VAR_INPUT},{VAR_START_TIME},{VAR_END_TIME},{VAR_EMBEDDING}\n")

      block: list[str] = []
      block_size_bytes = 0
      total_size_bytes = 0
      collected_size_bytes = 0
      update_size_every = 1024**2 * 100

      with tqdm(
        total=len(structured),
        desc="Writing CSV",
        unit="embeddings",
        disable=silent,
      ) as pbar:
        for record in structured:
          line = (
            f"{format_input_for_csv(record[VAR_INPUT])},"
            f'"{hms_centis_fast(record[VAR_START_TIME])}",'
            f'"{hms_centis_fast(record[VAR_END_TIME])}",'
            f"{_format_embedding_for_csv(record[VAR_EMBEDDING])}\n"
          )

          block.append(line)
          block_size_bytes += len(line.encode(encoding))

          if block_size_bytes >= buffer_bytes:
            f.writelines(block)
            block.clear()
            collected_size_bytes += block_size_bytes
            block_size_bytes = 0

          pbar.update(1)

          if collected_size_bytes >= update_size_every or pbar.n == pbar.total:
            total_size_bytes += collected_size_bytes
            collected_size_bytes = 0

            if not silent:
              pbar.set_postfix({"CSV": f"{total_size_bytes / 1024**2:.0f} MB"})

        if block:
          f.writelines(block)

  def unprocessable_inputs(self) -> np.ndarray:
    """Return the indices of inputs that could not be processed.

    Returns:
      np.ndarray: Boolean mask or indices for skipped inputs.
    """
    pass

  def _get_extra_save_data(self) -> dict[str, np.ndarray]:
    return super()._get_extra_save_data() | {
      NP_EMB_KEY: self._embeddings,
      NP_EMB_MASKED_KEY: self._embeddings_masked,
      NP_UNPROCESSABLE_INPUTS_KEY: self._unprocessable_inputs,
    }

  @classmethod
  def _set_extra_load_data(cls, data: dict[str, np.ndarray]) -> None:
    super()._set_extra_load_data(data)
    cls._embeddings = data[NP_EMB_KEY]
    cls._embeddings_masked = data[NP_EMB_MASKED_KEY]
    cls._unprocessable_inputs = data[NP_UNPROCESSABLE_INPUTS_KEY]


class AcousticFileEncodingResult(AcousticEncodingResultBase):
  def __init__(
    self,
    tensor: AcousticEncodingTensor,
    files: list[Path],
    file_durations: np.ndarray,
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
  ) -> None:
    all_files = [str(file.absolute()) for file in files]
    max_len = max(map(len, all_files))
    inputs = np.asarray(all_files, dtype=f"<U{max_len}")

    super().__init__(
      tensor=tensor,
      inputs=inputs,
      input_durations=file_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
    )



class AcousticDataEncodingResult(AcousticEncodingResultBase):
  def __init__(
    self,
    tensor: AcousticEncodingTensor,
    input_durations: np.ndarray,
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
  ) -> None:
    n_arrays = len(input_durations)
    array_indices = np.arange(n_arrays, dtype=get_uint_dtype(n_arrays - 1))

    super().__init__(
      tensor=tensor,
      inputs=array_indices,
      input_durations=input_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
    )


def _format_embedding_for_csv(embedding: np.ndarray, decimals: int = 6) -> str:
  fmt = f"{{:.{decimals}f}}"
  formatted = ",".join(fmt.format(value) for value in embedding)
  return f'"{formatted}"'
