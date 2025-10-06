"""
Environment variable management module.

Provides safe and secure access to environment variables with:
- Type conversion and validation
- Default value handling
- Secret masking for logging
- .env file loading
- Environment-specific configurations
"""

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Union
from dotenv import load_dotenv
import json

T = TypeVar('T')


class EnvVarNotFoundError(Exception):
    """Raised when a required environment variable is not found."""
    pass


class EnvVarValidationError(Exception):
    """Raised when environment variable validation fails."""
    pass


class EnvironmentManager:
    """
    Manages environment variables with type safety and validation.

    This class provides a centralized way to access environment variables
    with proper type conversion, validation, and error handling.

    Attributes:
        env_file: Path to .env file
        _loaded: Whether .env file has been loaded
        _cache: Cache for environment variables
        _sensitive_keys: Set of keys considered sensitive
    """

    # Default sensitive key patterns (will be masked in logs)
    SENSITIVE_PATTERNS: Set[str] = {
        "API_KEY", "SECRET", "PASSWORD", "TOKEN", "PRIVATE_KEY",
        "ACCESS_KEY", "AUTH", "CREDENTIALS", "JWT"
    }

    def __init__(
        self,
        env_file: Optional[Union[str, Path]] = None,
        auto_load: bool = True,
        cache_enabled: bool = True
    ) -> None:
        """
        Initialize the environment manager.

        Args:
            env_file: Path to .env file (default: .env in project root)
            auto_load: Automatically load .env file on initialization
            cache_enabled: Enable caching of environment variables
        """
        self.env_file = Path(env_file) if env_file else self._find_env_file()
        self._loaded = False
        self._cache: Dict[str, Any] = {}
        self._cache_enabled = cache_enabled
        self._sensitive_keys: Set[str] = set()

        if auto_load:
            self.load_env_file()

    @staticmethod
    def _find_env_file() -> Optional[Path]:
        """
        Find .env file in project root or current directory.

        Returns:
            Path to .env file if found, None otherwise
        """
        # Check current directory
        current_dir = Path.cwd()
        env_path = current_dir / ".env"
        if env_path.exists():
            return env_path

        # Check parent directories
        for parent in current_dir.parents:
            env_path = parent / ".env"
            if env_path.exists():
                return env_path

        return None

    def load_env_file(self, override: bool = False) -> bool:
        """
        Load environment variables from .env file.

        Args:
            override: Whether to override existing environment variables

        Returns:
            bool: True if file was loaded successfully
        """
        if self._loaded and not override:
            return True

        if self.env_file and self.env_file.exists():
            load_dotenv(self.env_file, override=override)
            self._loaded = True
            return True

        return False

    def _is_sensitive(self, key: str) -> bool:
        """
        Check if a key should be treated as sensitive.

        Args:
            key: Environment variable key

        Returns:
            bool: True if key is sensitive
        """
        key_upper = key.upper()
        return any(pattern in key_upper for pattern in self.SENSITIVE_PATTERNS)

    def _mask_value(self, value: str, show_chars: int = 4) -> str:
        """
        Mask sensitive value for logging.

        Args:
            value: Value to mask
            show_chars: Number of characters to show at the end

        Returns:
            str: Masked value
        """
        if len(value) <= show_chars:
            return "***"
        return f"***{value[-show_chars:]}"

    def get(
        self,
        key: str,
        default: Optional[T] = None,
        required: bool = False,
        cast: Optional[Callable[[str], T]] = None,
        validator: Optional[Callable[[T], bool]] = None,
        sensitive: bool = False
    ) -> Optional[T]:
        """
        Get environment variable with type conversion and validation.

        Args:
            key: Environment variable name
            default: Default value if not found
            required: Raise error if not found
            cast: Function to convert string value to desired type
            validator: Function to validate the value
            sensitive: Mark this key as sensitive (for logging)

        Returns:
            Environment variable value (converted if cast provided)

        Raises:
            EnvVarNotFoundError: If required=True and variable not found
            EnvVarValidationError: If validator returns False
            ValueError: If cast fails
        """
        # Check cache first
        if self._cache_enabled and key in self._cache:
            return self._cache[key]

        # Get raw value
        value = os.getenv(key)

        # Handle missing value
        if value is None:
            if required:
                raise EnvVarNotFoundError(f"Required environment variable '{key}' not found")
            return default

        # Mark as sensitive if needed
        if sensitive or self._is_sensitive(key):
            self._sensitive_keys.add(key)

        # Type conversion
        try:
            converted_value = cast(value) if cast else value
        except (ValueError, TypeError) as e:
            raise ValueError(f"Failed to convert environment variable '{key}': {e}")

        # Validation
        if validator and not validator(converted_value):
            raise EnvVarValidationError(
                f"Validation failed for environment variable '{key}'"
            )

        # Cache the result
        if self._cache_enabled:
            self._cache[key] = converted_value

        return converted_value

    def get_string(
        self,
        key: str,
        default: Optional[str] = None,
        required: bool = False,
        non_empty: bool = False
    ) -> Optional[str]:
        """Get string environment variable."""
        validator = (lambda x: bool(x.strip())) if non_empty else None
        return self.get(key, default, required, str, validator)

    def get_int(
        self,
        key: str,
        default: Optional[int] = None,
        required: bool = False,
        min_value: Optional[int] = None,
        max_value: Optional[int] = None
    ) -> Optional[int]:
        """Get integer environment variable."""
        def validator(x: int) -> bool:
            if min_value is not None and x < min_value:
                return False
            if max_value is not None and x > max_value:
                return False
            return True

        return self.get(key, default, required, int, validator)

    def get_float(
        self,
        key: str,
        default: Optional[float] = None,
        required: bool = False,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None
    ) -> Optional[float]:
        """Get float environment variable."""
        def validator(x: float) -> bool:
            if min_value is not None and x < min_value:
                return False
            if max_value is not None and x > max_value:
                return False
            return True

        return self.get(key, default, required, float, validator)

    def get_bool(
        self,
        key: str,
        default: bool = False,
        required: bool = False
    ) -> bool:
        """Get boolean environment variable."""
        def cast_bool(value: str) -> bool:
            return value.lower() in ('true', '1', 'yes', 'on', 'enabled')

        result = self.get(key, str(default), required, cast_bool)
        return result if result is not None else default

    def get_list(
        self,
        key: str,
        default: Optional[List[str]] = None,
        required: bool = False,
        separator: str = ","
    ) -> Optional[List[str]]:
        """Get list environment variable (comma-separated by default)."""
        def cast_list(value: str) -> List[str]:
            return [item.strip() for item in value.split(separator) if item.strip()]

        return self.get(key, default, required, cast_list)

    def get_dict(
        self,
        key: str,
        default: Optional[Dict] = None,
        required: bool = False
    ) -> Optional[Dict]:
        """Get dictionary environment variable (JSON format)."""
        def cast_dict(value: str) -> Dict:
            try:
                return json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in environment variable '{key}': {e}")

        return self.get(key, default, required, cast_dict)

    def get_path(
        self,
        key: str,
        default: Optional[Path] = None,
        required: bool = False,
        must_exist: bool = False,
        create: bool = False
    ) -> Optional[Path]:
        """Get path environment variable."""
        def cast_path(value: str) -> Path:
            path = Path(value).expanduser().resolve()
            if must_exist and not path.exists():
                raise ValueError(f"Path does not exist: {path}")
            if create:
                path.mkdir(parents=True, exist_ok=True)
            return path

        return self.get(key, default, required, cast_path)

    def set(self, key: str, value: Any, override: bool = True) -> None:
        """
        Set environment variable.

        Args:
            key: Environment variable name
            value: Value to set
            override: Whether to override if already exists
        """
        if override or key not in os.environ:
            os.environ[key] = str(value)
            if self._cache_enabled and key in self._cache:
                del self._cache[key]

    def require(self, *keys: str) -> Dict[str, str]:
        """
        Require multiple environment variables.

        Args:
            *keys: Environment variable names

        Returns:
            Dict of key-value pairs

        Raises:
            EnvVarNotFoundError: If any required variable is missing
        """
        missing = [key for key in keys if key not in os.environ]
        if missing:
            raise EnvVarNotFoundError(
                f"Required environment variables not found: {', '.join(missing)}"
            )
        return {key: os.environ[key] for key in keys}

    def get_all(self, prefix: Optional[str] = None, mask_sensitive: bool = True) -> Dict[str, str]:
        """
        Get all environment variables, optionally filtered by prefix.

        Args:
            prefix: Only return variables starting with this prefix
            mask_sensitive: Mask sensitive values in output

        Returns:
            Dict of environment variables
        """
        result = {}
        for key, value in os.environ.items():
            if prefix and not key.startswith(prefix):
                continue

            if mask_sensitive and (key in self._sensitive_keys or self._is_sensitive(key)):
                result[key] = self._mask_value(value)
            else:
                result[key] = value

        return result

    def clear_cache(self) -> None:
        """Clear the environment variable cache."""
        self._cache.clear()

    def validate_required(self, required_vars: List[str]) -> List[str]:
        """
        Validate that required environment variables are set.

        Args:
            required_vars: List of required variable names

        Returns:
            List of missing variables (empty if all present)
        """
        return [var for var in required_vars if var not in os.environ]

    def print_config(self, prefix: Optional[str] = None, mask_sensitive: bool = True) -> None:
        """
        Print configuration to stdout.

        Args:
            prefix: Only print variables starting with this prefix
            mask_sensitive: Mask sensitive values in output
        """
        config = self.get_all(prefix, mask_sensitive)
        print(f"\n{'='*60}")
        print("Environment Configuration")
        print(f"{'='*60}")
        for key, value in sorted(config.items()):
            print(f"{key}: {value}")
        print(f"{'='*60}\n")

    def export_to_file(
        self,
        filepath: Union[str, Path],
        prefix: Optional[str] = None,
        mask_sensitive: bool = True
    ) -> None:
        """
        Export environment variables to a file.

        Args:
            filepath: Path to output file
            prefix: Only export variables starting with this prefix
            mask_sensitive: Mask sensitive values in output
        """
        config = self.get_all(prefix, mask_sensitive)
        filepath = Path(filepath)

        with filepath.open('w') as f:
            for key, value in sorted(config.items()):
                f.write(f"{key}={value}\n")


# Global environment manager instance
_env_manager: Optional[EnvironmentManager] = None


def get_env_manager() -> EnvironmentManager:
    """
    Get or create the global environment manager instance.

    Returns:
        EnvironmentManager: The global instance
    """
    global _env_manager
    if _env_manager is None:
        _env_manager = EnvironmentManager()
    return _env_manager


# Convenience functions for common use cases
def get_env(key: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    """Convenience function to get environment variable."""
    return get_env_manager().get_string(key, default, required)


def get_env_int(key: str, default: Optional[int] = None) -> Optional[int]:
    """Convenience function to get integer environment variable."""
    return get_env_manager().get_int(key, default)


def get_env_bool(key: str, default: bool = False) -> bool:
    """Convenience function to get boolean environment variable."""
    return get_env_manager().get_bool(key, default)


def require_env(*keys: str) -> Dict[str, str]:
    """Convenience function to require multiple environment variables."""
    return get_env_manager().require(*keys)


if __name__ == "__main__":
    # Example usage
    env = EnvironmentManager()

    # Print current configuration
    print("Current environment configuration:")
    env.print_config(prefix="GROK", mask_sensitive=True)

    # Test various getters
    try:
        # String
        api_key = env.get_string("GROK_API_KEY", required=False)
        print(f"\nGROK_API_KEY: {'Found' if api_key else 'Not found'}")

        # Integer with validation
        max_tokens = env.get_int("GROK_MAX_TOKENS", default=2048, min_value=1, max_value=8192)
        print(f"GROK_MAX_TOKENS: {max_tokens}")

        # Boolean
        debug = env.get_bool("DEBUG", default=False)
        print(f"DEBUG: {debug}")

        # List
        allowed_hosts = env.get_list("ALLOWED_HOSTS", default=["localhost"])
        print(f"ALLOWED_HOSTS: {allowed_hosts}")

    except (EnvVarNotFoundError, EnvVarValidationError) as e:
        print(f"Error: {e}")
