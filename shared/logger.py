"""
Production-ready logging module for RAG Mastery Hub.

Provides structured logging with:
- Multiple output formats (JSON, text)
- Log rotation and retention
- Sensitive data masking
- Contextual information
- Performance tracking
- Integration with monitoring systems
"""

import logging
import sys
import json
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, List
from datetime import datetime
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from functools import wraps
import time
import re


class SensitiveDataFilter(logging.Filter):
    """
    Filter to mask sensitive data in log messages.

    This filter searches for common patterns like API keys, tokens,
    and passwords and masks them before logging.
    """

    SENSITIVE_PATTERNS = [
        (re.compile(r'(api[_-]?key["\s:=]+)([^\s,"}\]]+)', re.IGNORECASE), r'\1***REDACTED***'),
        (re.compile(r'(token["\s:=]+)([^\s,"}\]]+)', re.IGNORECASE), r'\1***REDACTED***'),
        (re.compile(r'(password["\s:=]+)([^\s,"}\]]+)', re.IGNORECASE), r'\1***REDACTED***'),
        (re.compile(r'(secret["\s:=]+)([^\s,"}\]]+)', re.IGNORECASE), r'\1***REDACTED***'),
        (re.compile(r'(bearer\s+)([^\s]+)', re.IGNORECASE), r'\1***REDACTED***'),
        (re.compile(r'(authorization["\s:=]+)([^\s,"}\]]+)', re.IGNORECASE), r'\1***REDACTED***'),
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter and mask sensitive data in log record."""
        if hasattr(record, 'msg'):
            msg = str(record.msg)
            for pattern, replacement in self.SENSITIVE_PATTERNS:
                msg = pattern.sub(replacement, msg)
            record.msg = msg

        # Also filter args if present
        if hasattr(record, 'args') and record.args:
            filtered_args = []
            for arg in record.args:
                arg_str = str(arg)
                for pattern, replacement in self.SENSITIVE_PATTERNS:
                    arg_str = pattern.sub(replacement, arg_str)
                filtered_args.append(arg_str)
            record.args = tuple(filtered_args)

        return True


class JSONFormatter(logging.Formatter):
    """
    Custom JSON formatter for structured logging.

    Outputs log records as JSON objects for easy parsing
    by log aggregation systems (ELK, Datadog, etc.).
    """

    def __init__(self, include_extra: bool = True):
        """
        Initialize JSON formatter.

        Args:
            include_extra: Include extra fields in JSON output
        """
        super().__init__()
        self.include_extra = include_extra

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info)
            }

        # Add extra fields
        if self.include_extra:
            # Get all extra attributes added to the record
            standard_attrs = {
                'name', 'msg', 'args', 'created', 'filename', 'funcName',
                'levelname', 'levelno', 'lineno', 'module', 'msecs',
                'message', 'pathname', 'process', 'processName',
                'relativeCreated', 'thread', 'threadName', 'exc_info',
                'exc_text', 'stack_info'
            }
            extra = {
                k: v for k, v in record.__dict__.items()
                if k not in standard_attrs and not k.startswith('_')
            }
            if extra:
                log_data["extra"] = extra

        return json.dumps(log_data)


class ColoredFormatter(logging.Formatter):
    """
    Colored console formatter for better readability.

    Uses ANSI color codes to highlight different log levels.
    """

    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors."""
        # Color the level name
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"

        # Format the message
        formatted = super().format(record)

        # Reset levelname for next use
        record.levelname = levelname

        return formatted


class PerformanceLogger:
    """
    Context manager and decorator for performance logging.

    Tracks execution time and logs it with contextual information.
    """

    def __init__(self, logger: logging.Logger, operation: str, level: int = logging.INFO):
        """
        Initialize performance logger.

        Args:
            logger: Logger instance to use
            operation: Name of the operation being tracked
            level: Log level to use
        """
        self.logger = logger
        self.operation = operation
        self.level = level
        self.start_time: Optional[float] = None

    def __enter__(self):
        """Start timing."""
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timing and log."""
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            self.logger.log(
                self.level,
                f"Operation '{self.operation}' completed in {elapsed:.4f}s",
                extra={"operation": self.operation, "duration_seconds": elapsed}
            )

    def __call__(self, func):
        """Decorator usage."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper


class LoggerFactory:
    """
    Factory for creating and configuring loggers.

    Implements singleton pattern to ensure consistent logging configuration
    across the application.
    """

    _loggers: Dict[str, logging.Logger] = {}
    _configured = False

    @classmethod
    def configure(
        cls,
        log_level: str = "INFO",
        log_format: str = "text",
        log_file: Optional[Path] = None,
        enable_console: bool = True,
        enable_rotation: bool = True,
        max_bytes: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5,
        enable_json: bool = False,
        mask_sensitive: bool = True
    ) -> None:
        """
        Configure global logging settings.

        Args:
            log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_format: Format type ('text' or 'json')
            log_file: Path to log file
            enable_console: Enable console logging
            enable_rotation: Enable log file rotation
            max_bytes: Maximum size per log file
            backup_count: Number of backup files to keep
            enable_json: Use JSON format for file logging
            mask_sensitive: Enable sensitive data masking
        """
        if cls._configured:
            return

        # Set root logger level
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_level.upper()))

        # Remove existing handlers
        root_logger.handlers.clear()

        # Console handler
        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, log_level.upper()))

            if log_format == "json":
                console_formatter = JSONFormatter()
            else:
                console_formatter = ColoredFormatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )

            console_handler.setFormatter(console_formatter)

            if mask_sensitive:
                console_handler.addFilter(SensitiveDataFilter())

            root_logger.addHandler(console_handler)

        # File handler
        if log_file:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)

            if enable_rotation:
                file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=max_bytes,
                    backupCount=backup_count
                )
            else:
                file_handler = logging.FileHandler(log_file)

            file_handler.setLevel(getattr(logging, log_level.upper()))

            if enable_json or log_format == "json":
                file_formatter = JSONFormatter()
            else:
                file_formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(funcName)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )

            file_handler.setFormatter(file_formatter)

            if mask_sensitive:
                file_handler.addFilter(SensitiveDataFilter())

            root_logger.addHandler(file_handler)

        cls._configured = True

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger instance.

        Args:
            name: Logger name (typically __name__ of the module)

        Returns:
            logging.Logger: Configured logger instance
        """
        if name not in cls._loggers:
            cls._loggers[name] = logging.getLogger(name)
        return cls._loggers[name]

    @classmethod
    def reset(cls) -> None:
        """Reset logger configuration (mainly for testing)."""
        cls._loggers.clear()
        cls._configured = False
        logging.getLogger().handlers.clear()


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get a logger.

    Args:
        name: Logger name (typically __name__)

    Returns:
        logging.Logger: Configured logger instance
    """
    return LoggerFactory.get_logger(name)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False,
    console: bool = True
) -> None:
    """
    Quick setup for application logging.

    Args:
        level: Log level
        log_file: Path to log file
        json_format: Use JSON format
        console: Enable console logging
    """
    LoggerFactory.configure(
        log_level=level,
        log_format="json" if json_format else "text",
        log_file=Path(log_file) if log_file else None,
        enable_console=console,
        enable_json=json_format
    )


def log_function_call(logger: Optional[logging.Logger] = None, level: int = logging.DEBUG):
    """
    Decorator to log function calls with arguments and return values.

    Args:
        logger: Logger to use (creates one if None)
        level: Log level to use

    Returns:
        Decorated function
    """
    def decorator(func):
        nonlocal logger
        if logger is None:
            logger = get_logger(func.__module__)

        @wraps(func)
        def wrapper(*args, **kwargs):
            # Log function entry
            logger.log(
                level,
                f"Calling {func.__name__}",
                extra={
                    "function": func.__name__,
                    "args": str(args)[:100],  # Truncate to prevent huge logs
                    "kwargs": str(kwargs)[:100]
                }
            )

            try:
                result = func(*args, **kwargs)
                logger.log(
                    level,
                    f"Completed {func.__name__}",
                    extra={
                        "function": func.__name__,
                        "result_type": type(result).__name__
                    }
                )
                return result
            except Exception as e:
                logger.exception(
                    f"Error in {func.__name__}: {str(e)}",
                    extra={"function": func.__name__}
                )
                raise

        return wrapper
    return decorator


class LogContext:
    """
    Context manager for adding contextual information to logs.

    Usage:
        with LogContext(logger, user_id="123", request_id="abc"):
            logger.info("Processing request")
    """

    def __init__(self, logger: logging.Logger, **context):
        """
        Initialize log context.

        Args:
            logger: Logger instance
            **context: Context key-value pairs
        """
        self.logger = logger
        self.context = context
        self.old_factory = None

    def __enter__(self):
        """Enter context and add contextual info."""
        old_factory = logging.getLogRecordFactory()

        def record_factory(*args, **kwargs):
            record = old_factory(*args, **kwargs)
            for key, value in self.context.items():
                setattr(record, key, value)
            return record

        logging.setLogRecordFactory(record_factory)
        self.old_factory = old_factory
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and restore original factory."""
        if self.old_factory:
            logging.setLogRecordFactory(self.old_factory)


if __name__ == "__main__":
    # Example usage
    import os

    # Setup logging
    setup_logging(
        level="DEBUG",
        log_file="./logs/app.log",
        json_format=False,
        console=True
    )

    # Get logger
    logger = get_logger(__name__)

    # Basic logging
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")

    # Logging with sensitive data (will be masked)
    logger.info("User logged in with api_key=sk-1234567890abcdef")
    logger.info("Token: bearer abc123def456")

    # Performance logging
    with PerformanceLogger(logger, "database_query"):
        time.sleep(0.1)  # Simulate work

    # Function decorator
    @log_function_call(logger, level=logging.INFO)
    def example_function(x, y):
        return x + y

    result = example_function(5, 3)

    # Contextual logging
    with LogContext(logger, user_id="12345", session_id="abc-def"):
        logger.info("User action performed")

    # Exception logging
    try:
        raise ValueError("Example error")
    except ValueError:
        logger.exception("An error occurred")
