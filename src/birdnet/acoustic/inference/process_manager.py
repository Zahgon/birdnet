from __future__ import annotations

import os
import threading
from multiprocessing import Process
from pathlib import Path

import numpy as np

from birdnet.acoustic.inference.configs import (
  ConfigType,
  InferenceConfig,
  ResultType,
  TensorType,
)
from birdnet.acoustic.inference.core.consumer import Consumer
from birdnet.acoustic.inference.core.input_analyzer import InputAnalyzer
from birdnet.acoustic.inference.core.logs import (
  get_logger_from_session,
)
from birdnet.acoustic.inference.core.perf_tracker import (
  PerformanceTracker,
  ProgressDispatcher,
)
from birdnet.acoustic.inference.core.producer import Producer
from birdnet.acoustic.inference.core.tensor import AcousticTensorBase
from birdnet.acoustic.inference.file_writer import QueueFileWriter
from birdnet.acoustic.inference.resources import PipelineResources
from birdnet.acoustic.inference.strategy import InferenceStrategyBase
from birdnet.core.base import get_session_id_hash


class ProcessManager:
  def __init__(
    self,
    session_id: str,
    config: InferenceConfig,
    strategy: InferenceStrategyBase[ResultType, ConfigType, TensorType],
    specific_config: ConfigType,
    resources: PipelineResources,
  ) -> None:
    self._session_id = session_id
    self._session_hash = get_session_id_hash(session_id)
    self._logger = get_logger_from_session(session_id, __name__)
    self._cfg = config
    self._strategy = strategy
    self._specific_cfg = specific_config
    self._res = resources
    self._logging_thread: threading.Thread | None = None
    self._analyzer_thread: threading.Thread | None = None
    self._progress_dispatcher_thread: threading.Thread | None = None
    self._perf_tracker_process: Process | None = None
    self._producer_processes: list[Process] | None = None
    self._worker_processes: list[Process] | None = None







  def start_processing(
    self, input_data: list[Path] | list[tuple[np.ndarray, int]]
  ) -> None:
    res = self._res
    # start file analyzer
    self._logger.debug("[START_SIG] Starting file analyzer...")
    res.analyzer_resources.start_signal.set()
    res.analyzer_resources.input_queue.put(input_data, block=True)

    # start producers
    self._logger.debug("[START_SIG] Starting producers...")
    for i in range(res.producer_resources.n_producers):
      res.producer_resources.start_signals[i].set()

    # set input data for producers
    self._logger.debug("Feeding input data to producers...")
    for input_idx, inp_data in enumerate(input_data):
      res.producer_resources.input_queue.put((input_idx, inp_data), block=True)
    for _ in range(res.producer_resources.n_producers):
      res.producer_resources.input_queue.put(None, block=True)

    # start workers
    self._logger.debug("[START_SIG] Starting workers...")
    for i in range(self._cfg.processing_conf.workers):
      res.worker_resources.start_signals[i].set()

    # start performance tracker
    self._logger.debug("[START_SIG] Starting performance tracker...")
    if res.stats_resources.track_performance:
      assert res.stats_resources.perf_res_start_signal is not None
      res.stats_resources.perf_res_start_signal.set()

    # start progress dispatcher
    self._logger.debug("[START_SIG] Starting progress dispatcher...")
    if res.stats_resources.use_callback:
      assert res.stats_resources.callback_start_signal is not None
      res.stats_resources.callback_start_signal.set()

  def wait_until_all_finished(self) -> None:
    res = self._res

    # wait for file analyzer to finish
    res.analyzer_resources.finish_signal.wait(timeout=None)

    # wait for producers to finish
    for i in range(res.producer_resources.n_producers):
      res.producer_resources.finish_signals[i].wait(timeout=None)

    # wait for workers to finish
    for i in range(self._cfg.processing_conf.workers):
      res.worker_resources.finish_signals[i].wait(timeout=None)

    # wait for performance tracker to finish
    if res.stats_resources.track_performance:
      assert res.stats_resources.perf_res_finish_signal is not None
      res.stats_resources.perf_res_finish_signal.wait(timeout=None)

    # wait for progress dispatcher to finish
    if res.stats_resources.use_callback:
      assert res.stats_resources.callback_finish_signal is not None
      res.stats_resources.callback_finish_signal.wait(timeout=None)

  def run_consumer(self, result_tensor: AcousticTensorBase) -> None:
    consumer = Consumer(
      session_id=self._session_id,
      n_workers=self._cfg.processing_conf.workers,
      worker_queue=self._res.worker_resources.results_queue,
      tensor=result_tensor,
      cancel_event=self._res.processing_resources.cancel_event,
    )
    consumer()


  def join(self) -> None:
    logger = get_logger_from_session(self._session_id, __name__)

    logger.debug("Joining file analyzer thread...")
    assert self._analyzer_thread is not None
    self._analyzer_thread.join()
    self._analyzer_thread = None
    logger.debug("File analyzer finished.")

    logger.debug("Joining producer processes...")
    assert self._producer_processes is not None
    for p in self._producer_processes:
      p.join()
      logger.debug(f"Producer '{p.name}' finished.")
    self._producer_processes = None
    logger.debug("All producers finished.")

    logger.debug("Joining worker processes...")
    assert self._worker_processes is not None
    for w in self._worker_processes:
      w.join()
      logger.debug(f"Worker '{w.name}' finished.")
    self._worker_processes = None
    logger.debug("All workers finished.")

    if self._res.stats_resources.track_performance:
      logger.debug("Joining performance tracker process...")
      assert self._perf_tracker_process is not None
      self._perf_tracker_process.join()
      self._perf_tracker_process = None
      logger.debug("Performance tracker finished.")

    if self._res.stats_resources.use_callback:
      logger.debug("Joining dispatcher thread...")
      assert self._progress_dispatcher_thread is not None
      self._progress_dispatcher_thread.join()
      self._progress_dispatcher_thread = None
      logger.debug("Dispatcher thread finished.")

