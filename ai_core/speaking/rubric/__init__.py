"""
Speaking evaluation rubrics.

Contains rubric definitions for different speaking assessment types:
- OPIC: Oral Proficiency Interview by Computer
- SPAC: Speaking Proficiency Assessment by Computer
"""

from ai_core.speaking.rubric.opic_basic import OPIC_RUBRIC
from ai_core.speaking.rubric.spac_basic import SPAC_RUBRIC

__all__ = ["OPIC_RUBRIC", "SPAC_RUBRIC"]
