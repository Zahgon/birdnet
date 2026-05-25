import logging
import multiprocessing as mp
import multiprocessing.synchronize
from logging.handlers import QueueHandler
from multiprocessing import Queue

from birdnet.core.base import get_session_id_hash
from birdnet.utils.logging_utils import get_package_logger, init_package_logger


def get_session_logger(session_id: str) -> logging.Logger:
  logger_name = f"birdnet.session_{session_id}"
  logger = logging.getLogger(logger_name)
  logger.parent = get_package_logger()
  return logger






def get_logger_from_session(session_id: str, name: str) -> logging.Logger:
  session_logger = get_session_logger(session_id)
  logger = logging.getLogger(f"{session_logger.name}.{name}")
  logger.parent = session_logger
  return logger




def add_session_queue_handler(session_id: str, logging_queue: Queue) -> QueueHandler:
  root = get_session_logger(session_id)
  h = QueueHandler(logging_queue)  # Just the one handler needed
  root.addHandler(h)
  return h




class LogableProcessBase:
  def __init__(
    self,
    session_id: str,
    name: str,
    logging_queue: Queue,
    logging_level: int,
  ) -> None:
    self.__logger: logging.Logger | None = None
    self.__logging_queue = logging_queue
    self.__logging_level = logging_level
    self.__local_queue_handler: QueueHandler | None = None
    self.__name = name
    self.__session_id = session_id
    self._session_hash = get_session_id_hash(session_id)



