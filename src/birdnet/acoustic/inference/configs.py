from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import numpy.typing as npt
import psutil
from ordered_set import OrderedSet

from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase
from birdnet.core.backends import VersionedBackendProtocol
from birdnet.core.base import ResultBase
from birdnet.globals import ACOUSTIC_MODEL_VERSIONS
from birdnet.utils.helper import (
  SF_FORMATS,
  get_supported_audio_files_recursive,
  is_supported_audio_file,
  validate_species_list,
)

ResultType = TypeVar("ResultType", bound="ResultBase")
ConfigType = TypeVar("ConfigType", bound="SpecificConfigBase")
TensorType = TypeVar("TensorType", bound="AcousticTensorBase")


@dataclass(frozen=True)
class ModelConfig:
  species_list: OrderedSet[str]
  path: Path
  version: ACOUSTIC_MODEL_VERSIONS
  segment_size_s: float
  sample_rate: int
  sig_fmin: int
  sig_fmax: int
  is_custom: bool
  backend_type: type[VersionedBackendProtocol]
  backend_kwargs: dict[str, Any]





@dataclass(frozen=True)
class ProcessingConfig:
  producers: int
  workers: int
  batch_size: int
  prefetch_ratio: int
  overlap_duration_s: float
  speed: float
  half_precision: bool
  max_audio_duration_min: float | None
  device: str | list[str]
  max_n_files: int













@dataclass(frozen=True)
class FilteringConfig:
  bandpass_fmin: int
  bandpass_fmax: int



@dataclass(frozen=True)
class OutputConfig:
  show_stats: None | Literal["minimal", "progress", "benchmark"]
  progress_callback: Callable[[AcousticProgressStats], None] | None



@dataclass(frozen=True)
class SpecificConfigBase:
  pass


@dataclass(frozen=True)
class EncodingConfig(SpecificConfigBase):
  emb_dim: int


@dataclass(frozen=True)
class PredictionConfig(SpecificConfigBase):
  top_k: int | None
  default_confidence_threshold: float | None
  custom_confidence_thresholds: dict[str, float] | None
  custom_species_list: set[str] | None
  apply_sigmoid: bool
  sigmoid_sensitivity: float | None







@dataclass(frozen=True)
class InferenceConfig:
  model_conf: ModelConfig
  processing_conf: ProcessingConfig
  filtering_conf: FilteringConfig
  output_conf: OutputConfig


  @classmethod
  def validate_input_files(
    cls,
    input_files: Any | Iterable[Any],  # noqa: ANN401
  ) -> list[Path]:
    parsed_audio_paths: set[Path] = set()

    if isinstance(input_files, Path | str):
      # progress further as Iterable
      input_files = (Path(input_files),)

    if not isinstance(input_files, Iterable):
      raise ValueError(f"Unsupported input type: {type(input_files)}")

    for inp_audio in input_files:
      if not isinstance(inp_audio, Path | str):
        raise ValueError(f"Unsupported input type: {type(inp_audio)}")

      inp_path = Path(inp_audio)

      if not inp_path.exists():
        raise ValueError(f"Input path '{inp_path}' was not found.")

      if inp_path.is_file():
        if not is_supported_audio_file(inp_path):
          raise ValueError(
            f"Input file '{inp_path}' is not a supported audio format! "
            f"Supported formats: {sorted(SF_FORMATS)}."
          )
        parsed_audio_paths.add(inp_path.absolute())
      else:
        assert inp_path.is_dir()
        parsed_audio_paths.update(get_supported_audio_files_recursive(inp_path))

    for p in parsed_audio_paths:
      assert p.is_absolute()

    if len(parsed_audio_paths) == 0:
      raise ValueError("No valid audio files were found in the provided input paths.")

    result = sorted(parsed_audio_paths)
    return result

