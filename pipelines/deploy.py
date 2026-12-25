"""Put a new model into use, and bring the old one back if the new one does not work."""

from collections.abc import Callable


def deploy(release: Callable, check: Callable, restore: Callable) -> bool:
    """Returns True if the new model stays in use."""
    try:
        release()
        check()
    except Exception as problem:
        print(f"the new model failed: {problem}")
        restore()
        return False
    return True
