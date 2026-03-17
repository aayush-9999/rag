import sys
import logging
from loguru import logger
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "logs" / "rag_system.log"

# Create logs directory
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# Remove default loguru handler
logger.remove()

# Console handler — colorized
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)

# File handler — rotating
logger.add(
    str(LOG_FILE),
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} - {message}",
    level="INFO",
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    enqueue=True
)


def get_logger(name: str = __name__):
    """
    Returns a loguru logger bound to the given name.
    Usage: logger = get_logger(__name__)
    """
    return logger.bind(name=name)