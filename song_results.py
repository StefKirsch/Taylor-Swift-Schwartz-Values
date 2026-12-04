from typing import Literal

from pyvalues import RefinedValuesWithAttainment, ValuesAnnotatedDocument


SegmentMode = Literal["line", "part", "song"]


class ScoredSong(ValuesAnnotatedDocument[RefinedValuesWithAttainment]):
    segment_on: SegmentMode | None = None
