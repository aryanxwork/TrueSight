"""Pre-download every model so the first request is fast (used by the Dockerfile)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detectors.registry import registry  # noqa: E402

if __name__ == "__main__":
    registry.load()
    print(registry.describe())
    if registry.state == "error":
        sys.exit(1)
