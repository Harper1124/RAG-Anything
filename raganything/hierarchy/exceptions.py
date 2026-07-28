"""Exceptions raised by the optional hierarchy subsystem."""


class HierarchyError(Exception):
    """Base class for hierarchy-specific failures."""


class HierarchyConfigError(HierarchyError, ValueError):
    """Raised when hierarchy configuration is invalid."""


class HierarchyValidationError(HierarchyError, ValueError):
    """Raised when a hierarchy snapshot violates structural invariants."""


class HierarchyCycleError(HierarchyValidationError):
    """Raised when a cycle is encountered while following parent links."""
