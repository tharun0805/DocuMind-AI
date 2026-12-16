"""Application diagnostics to stderr only; never write user data to log files."""

import sys
from loguru import logger as _logger


_logger.remove()
_logger.add(sys.stderr, level="WARNING", diagnose=False)


def get_logger(module_name: str):
    return _logger.bind(module=module_name)


logger = _logger.bind(module="app")
