"""Все параметры решения в одном месте.

Времена задаются в микросекундах относительно момента сбора датасета.
`TEST_CUTOFF_US` задаёт момент отсечения теста, вся выданная история строго раньше нуля.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

SECOND_US = 1_000_000
HOUR_US = 3600 * SECOND_US
DAY_US = 24 * HOUR_US

TEST_CUTOFF_US = 0


@dataclass(frozen=True)
class Paths:
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")

    @property
    def catalog(self) -> Path:
        return self.data_dir / "catalog.parquet"

    @property
    def history(self) -> Path:
        return self.data_dir / "history.parquet"

    @property
    def requests(self) -> Path:
        return self.data_dir / "requests.parquet"


@dataclass(frozen=True)
class SplitConfig:
    """Как строится валидационный срез, повторяющий форму теста.

    user_sample_rate задаёт долю пользователей в псевдо-запросах (детерминированно по хэшу
    user_id), only_labelled_requests оставляет только запросы с метками (для обучения).
    """

    request_window_us: int = 6 * HOUR_US
    label_window_us: int = 24 * HOUR_US
    user_sample_rate: float = 0.1
    only_labelled_requests: bool = False


@dataclass(frozen=True)
class EventWeights:
    view: float = 1.0
    favorite: float = 3.0
    first_text_message: float = 10.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class UserHistoryConfig:
    """Самый сильный источник, поэтому берётся вся выданная история (28 дней)."""

    lookback_us: int = 28 * DAY_US
    decay_us: int = 2 * DAY_US
    top_k: int = 100
    weights: EventWeights = field(default_factory=EventWeights)


@dataclass(frozen=True)
class AnchorSessionConfig:
    """Взаимодействия пользователя рядом по времени с просмотром якоря."""

    window_us: int = 3 * HOUR_US
    decay_us: int = 30 * 60 * SECOND_US
    top_k: int = 50
    weights: EventWeights = field(default_factory=EventWeights)


@dataclass(frozen=True)
class CovisitationConfig:
    lookback_us: int = 14 * DAY_US
    pair_window_us: int = 1 * HOUR_US
    pair_decay_us: int = 20 * 60 * SECOND_US
    neighbours_per_seed: int = 50
    top_k: int = 100
    target_weights: EventWeights = field(default_factory=EventWeights)


@dataclass(frozen=True)
class RecentSeedsConfig:
    """Какие недавние айтемы пользователя считать «затравками» для co-visitation."""

    lookback_us: int = 2 * DAY_US
    max_seeds: int = 10
    decay_us: int = 12 * HOUR_US


@dataclass(frozen=True)
class PopularConfig:
    lookback_us: int = 3 * DAY_US
    top_k: int = 100
    weights: EventWeights = field(
        default_factory=lambda: EventWeights(view=0.05, favorite=0.5, first_text_message=1.0)
    )


@dataclass(frozen=True)
class FreshConfig:
    """Свежие объявления, у которых первое событие не раньше max_age_us до cutoff.

    smoothing_us сглаживает возраст, чтобы объявление часового возраста не получало
    бесконечную «скорость» от пары просмотров.
    """

    max_age_us: int = 2 * DAY_US
    smoothing_us: int = 6 * HOUR_US
    top_k: int = 100
    weights: EventWeights = field(default_factory=EventWeights)

    @property
    def popular(self) -> PopularConfig:
        return PopularConfig(lookback_us=self.max_age_us, top_k=self.top_k, weights=self.weights)


@dataclass(frozen=True)
class RankingConfig:
    """rerank_pool_k задаёт число лучших по RRF кандидатов для CatBoost, это же N в Recall@N."""

    final_k: int = 10
    rerank_pool_k: int = 100


@dataclass(frozen=True)
class Config:
    paths: Paths = field(default_factory=Paths)
    split: SplitConfig = field(default_factory=SplitConfig)
    user_history: UserHistoryConfig = field(default_factory=UserHistoryConfig)
    anchor_session: AnchorSessionConfig = field(default_factory=AnchorSessionConfig)
    covisitation: CovisitationConfig = field(default_factory=CovisitationConfig)
    contact_covisitation: CovisitationConfig = field(
        default_factory=lambda: CovisitationConfig(
            lookback_us=21 * DAY_US,
            pair_window_us=6 * HOUR_US,
            pair_decay_us=2 * HOUR_US,
            target_weights=EventWeights(view=0.0, favorite=0.0, first_text_message=1.0),
        )
    )
    recent_seeds: RecentSeedsConfig = field(default_factory=RecentSeedsConfig)
    popular: PopularConfig = field(default_factory=PopularConfig)
    fresh: FreshConfig = field(default_factory=FreshConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
