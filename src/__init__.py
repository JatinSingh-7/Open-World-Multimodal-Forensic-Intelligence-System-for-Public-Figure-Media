"""Forensic Intelligence System package."""

__version__ = "0.1.0"


def _load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE lines from .env without overriding variables already set."""
    import os

    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip().strip("'\"")
                if value:
                    os.environ.setdefault(key.strip(), value)


_load_dotenv()
