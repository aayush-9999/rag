import sys
from pathlib import Path
from loguru import logger
from config.settings import get_settings

settings = get_settings()

# Remove default logger
logger.remove()

# Console handler — colored, readable
logger.add(
    sys.stdout,
    level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    colorize=True
)

# File handler — full logs, rotation
logger.add(
    settings.log_file,
    level=settings.log_level,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} — {message}",
    rotation="10 MB",      # new file after 10MB
    retention="7 days",    # delete logs older than 7 days
    compression="zip",     # compress old logs
    enqueue=True           # async safe — won't block
)

def get_logger(name: str):
    return logger.bind(name=name)