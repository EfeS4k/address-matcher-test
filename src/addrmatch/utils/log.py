from rich.logging import RichHandler
from rich.console import Console
import logging

_console = Console()

def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler(console=_console)], format="%(message)s")
    return logging.getLogger(name)
