"""Compatibility import for the shared dataset reward scorers."""

from pathlib import Path
import sys

EVALUATION_ROOT = Path(__file__).resolve().parents[2] / "Evaluation_scripts"
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))

from scoring.answer_type_rewards import (  # noqa: E402,F401
    REWARD_MODES,
    RewardMetadataError,
    score_mapwise_record,
    score_training_record,
    validate_mapwise_training_record,
)
