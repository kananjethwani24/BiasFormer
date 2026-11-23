"""Expose Person 3's standalone package without changing its public CLI imports."""
import sys
from pathlib import Path

# Person 3 deliberately supplies a standalone `src` package. Add exactly its
# parent rather than duplicating the implementation or importing person3.py.
PERSON3_ROOT = str(Path(__file__).resolve().parents[1] / "person3")
if PERSON3_ROOT not in sys.path:
    sys.path.insert(0, PERSON3_ROOT)
if "src" in sys.modules:
    existing = getattr(sys.modules["src"], "__file__", None)
    if existing is None or Path(existing).resolve().parent != Path(PERSON3_ROOT) / "src":
        raise ImportError("An unrelated 'src' package is already loaded; use a clean process for Person 3 integration")

from src.reward.value import ValueHead, RewardNormalizer, masked_reward_loss  # noqa: E402,F401
from src.feedback.feedback_loss import feedback_loss  # noqa: E402,F401
from src.reward.adapters import get_adapter  # noqa: E402,F401
