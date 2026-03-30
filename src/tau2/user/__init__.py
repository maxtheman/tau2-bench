"""
User module exports.
"""

from importlib import import_module
import warnings

from tau2.user.user_simulator_base import (
    FullDuplexUser,
    FullDuplexVoiceUser,
    HalfDuplexUser,
    HalfDuplexVoiceUser,
    UserState,
    ValidUserInputMessage,
)

_LAZY_EXPORTS = {
    "DummyUser": ("tau2.user.user_simulator", "DummyUser"),
    "UserSimulator": ("tau2.user.user_simulator", "UserSimulator"),
    "VoiceUserSimulator": ("tau2.user.user_simulator", "VoiceUserSimulator"),
    "VoiceStreamingUserSimulator": (
        "tau2.user.user_simulator_streaming",
        "VoiceStreamingUserSimulator",
    ),
}

# =============================================================================
# DEPRECATION ALIASES
# =============================================================================
# These aliases maintain backward compatibility with code using old names.
# They will emit DeprecationWarning when used.


def __getattr__(name: str):
    """Module-level __getattr__ for deprecation warnings."""
    deprecated_aliases = {
        "BaseUser": ("HalfDuplexUser", HalfDuplexUser),
        "BaseStreamingUser": ("FullDuplexUser", FullDuplexUser),
        "BaseVoiceUser": ("HalfDuplexVoiceUser", HalfDuplexVoiceUser),
    }

    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value

    if name in deprecated_aliases:
        new_name, new_class = deprecated_aliases[name]
        warnings.warn(
            f"{name} is deprecated, use {new_name} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return new_class

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Direct aliases for static analysis tools (these don't trigger warnings on import)
BaseUser = HalfDuplexUser
BaseStreamingUser = FullDuplexUser
BaseVoiceUser = HalfDuplexVoiceUser


__all__ = [
    # Base classes
    "HalfDuplexUser",
    "FullDuplexUser",
    "HalfDuplexVoiceUser",
    "FullDuplexVoiceUser",
    "UserState",
    "ValidUserInputMessage",
    # User simulators
    "UserSimulator",
    "DummyUser",
    # Voice users
    "VoiceUserSimulator",
    "VoiceStreamingUserSimulator",
    # Deprecated aliases (kept for backward compatibility)
    "BaseUser",
    "BaseStreamingUser",
    "BaseVoiceUser",
]
