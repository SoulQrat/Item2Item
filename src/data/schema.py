"""Имена колонок и типы событий, общие для всех модулей.

RID это внутренний целочисленный id запроса. Он нужен, потому что строки request_id дорого
таскать по десяткам миллионов строк кандидатов.
"""

from __future__ import annotations

from typing import Final

import polars as pl

EVENT_TIME: Final = "event_time_offset_us"
ANCHOR_TIME: Final = "anchor_view_offset_us"

RID: Final = "rid"

VIEW: Final = "view"
FAVORITE: Final = "favorite"
CONTACT: Final = "first_text_message"
EVENT_TYPE = pl.Enum([VIEW, FAVORITE, CONTACT])
