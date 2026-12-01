"""scrapeMM reads its server address and key from the environment the moment it
is imported, so ``.env`` has to be loaded before a submodule pulls it in.
"""

from ace import env  # noqa: F401
