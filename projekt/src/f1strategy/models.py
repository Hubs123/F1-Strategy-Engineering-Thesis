"""Model danych systemu (zakres pracy, pkt 5).

Opisuje tor, samochód, kierowcę, dostępne mieszanki opon, parametry zdarzeń
losowych oraz strategię (sekwencję stintów). Wszystkie czasy w sekundach.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum

from .degradation import DegradationModel, degradation_from_dict


class Condition(str, Enum):
    """Stan nawierzchni toru."""
    DRY = "DRY"
    WET = "WET"


class TyreCategory(str, Enum):
    SLICK = "SLICK"            # SOFT / MEDIUM / HARD (C1-C6)
    INTERMEDIATE = "INTERMEDIATE"
    WET = "WET"


@dataclass
class TyreCompound:
    """Mieszanka opon.

    pace_offset   – różnica tempa nowej opony względem opony referencyjnej [s]
    degradation   – model przyrostu czasu okrążenia w funkcji wieku opony
    max_laps      – maksymalna sensowna długość stintu (None = brak limitu)
    """
    name: str
    pace_offset: float
    degradation: DegradationModel
    category: TyreCategory = TyreCategory.SLICK
    max_laps: int | None = None

    @property
    def is_slick(self) -> bool:
        return self.category == TyreCategory.SLICK

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pace_offset": self.pace_offset,
            "degradation": self.degradation.to_dict(),
            "category": self.category.value,
            "max_laps": self.max_laps,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TyreCompound":
        return cls(
            name=d["name"],
            pace_offset=float(d["pace_offset"]),
            degradation=degradation_from_dict(d["degradation"]),
            category=TyreCategory(d.get("category", "SLICK")),
            max_laps=d.get("max_laps"),
        )


@dataclass
class TyreSet:
    """Grupa identycznych kompletów opon dostępnych na wyścig.

    age = 0 – komplet nowy; age > 0 – komplet używany (np. po kwalifikacjach).
    """
    compound: str
    age: int = 0
    count: int = 1


# Typowa pula na wyścig (z 13 kompletów weekendowych: 2 H, 3 M, 8 S). Dane 2022–2025:
# ~46% stintów wyścigowych na SOFT to komplety używane (~4 okr. po kwalifikacjach),
# nowe SOFT są zużywane w Q1–Q3. Wariant wybrany na zbiorze walidacyjnym 2024.
TYPICAL_RACE_SETS = [
    {"compound": "HARD", "age": 0, "count": 2},
    {"compound": "MEDIUM", "age": 0, "count": 2},
    {"compound": "MEDIUM", "age": 4, "count": 1},
    {"compound": "SOFT", "age": 4, "count": 3},
]
# Wariant porównawczy: jeden nowy komplet SOFT zachowany na wyścig.
RACE_SETS_WITH_NEW_SOFT = TYPICAL_RACE_SETS + [{"compound": "SOFT", "age": 0, "count": 1}]


@dataclass
class Track:
    """Tor i jego parametry wyścigowe."""
    name: str
    total_laps: int
    base_lap_time: float          # czas okrążenia bez paliwa, nowa opona referencyjna [s]
    pit_loss: float               # strata czasu na pit stop przy zielonej fladze [s]
    pit_loss_sc_factor: float = 0.55   # strata pod SC jako ułamek pit_loss
    pit_loss_vsc_factor: float = 0.65  # strata pod VSC jako ułamek pit_loss
    lap_length_km: float | None = None


@dataclass
class Car:
    """Samochód: tempo względne oraz efekt masy paliwa."""
    name: str = "Referencyjny"
    pace_offset: float = 0.0          # [s/okr] względem bazowego czasu toru
    fuel_effect_per_lap: float = 0.06  # zysk czasu na każde spalone okrążenie paliwa [s/okr]
    fuel_deg_interaction: float = 0.0  # kappa: degradacja x (1 + kappa * udział paliwa w baku)


@dataclass
class Driver:
    """Kierowca: tempo, oszczędzanie opon, powtarzalność."""
    name: str = "Kierowca"
    pace_offset: float = 0.0
    tyre_management: float = 1.0      # mnożnik degradacji (<1 = oszczędza opony)
    lap_time_std: float = 0.35        # odchylenie standardowe czasu okrążenia [s]


@dataclass
class RandomEvents:
    """Parametry zdarzeń losowych dla symulacji Monte Carlo (pkt 7)."""
    p_safety_car: float = 0.40        # prawdopodobieństwo >=1 SC w wyścigu
    p_vsc: float = 0.30               # prawdopodobieństwo >=1 VSC w wyścigu
    sc_duration: tuple[int, int] = (3, 6)
    vsc_duration: tuple[int, int] = (1, 3)
    sc_lap_factor: float = 1.40       # czas okrążenia pod SC względem normalnego
    vsc_lap_factor: float = 1.30
    sc_tyre_wear_factor: float = 0.4  # zużycie opon pod neutralizacją względem normalnego
    p_rain: float = 0.05              # prawdopodobieństwo opadów w trakcie wyścigu
    rain_duration: tuple[int, int] = (5, 20)
    deg_uncertainty: float = 0.20     # sigma log-normalnego mnożnika degradacji
    pit_loss_std: float = 0.8
    p_slow_stop: float = 0.04         # prawdopodobieństwo nieudanego pit stopu
    slow_stop_extra: tuple[float, float] = (2.0, 8.0)

    p_sc_lap1: float = 0.0            # P(SC wywołanego na 1. okrążeniu – kolizje na starcie)

    def per_lap_hazard(self, p_race: float, total_laps: int) -> float:
        """Zamienia prawdopodobieństwo zdarzenia w wyścigu na hazard na okrążenie."""
        if p_race <= 0:
            return 0.0
        return 1.0 - (1.0 - p_race) ** (1.0 / total_laps)

    def sc_hazard(self, total_laps: int) -> float:
        """Hazard SC na okrążeniach 2..N, tak by łącznie P(>=1 SC) = p_safety_car:
        1 - p_sc = (1 - p_sc_lap1) * (1 - h)^(N - 1)."""
        p1 = min(self.p_sc_lap1, self.p_safety_car)
        if self.p_safety_car <= p1:
            return 0.0
        rest = (1.0 - self.p_safety_car) / (1.0 - p1)
        return 1.0 - rest ** (1.0 / max(total_laps - 1, 1))

    @staticmethod
    def mean_duration(rng_tuple) -> float:
        return 0.5 * (rng_tuple[0] + rng_tuple[1])


@dataclass
class Regulations:
    """Ograniczenia regulaminowe istotne dla strategii."""
    min_dry_compounds: int = 2   # obowiązek użycia 2 różnych mieszanek slick (wyścig suchy)
    min_pit_stops: int = 0       # np. 2 dla GP Monako 2025
    max_pit_stops: int = 4
    max_stint_laps: int | None = None  # limit okrążeń na komplet (np. Katar 2023: 18, 2025: 25)


@dataclass
class RaceScenario:
    """Pełny opis scenariusza wyścigu – wejście dla optymalizatora i symulatora."""
    track: Track
    compounds: list[TyreCompound]
    car: Car = field(default_factory=Car)
    driver: Driver = field(default_factory=Driver)
    events: RandomEvents = field(default_factory=RandomEvents)
    regulations: Regulations = field(default_factory=Regulations)
    wet_penalties: dict = field(default_factory=lambda: {
        # dodatkowa strata [s] mieszanki danej kategorii w danych warunkach
        "SLICK": {"DRY": 0.0, "WET": 9.0},
        "INTERMEDIATE": {"DRY": 4.5, "WET": 0.0},
        "WET": {"DRY": 8.0, "WET": 1.5},
    })
    tyre_sets: list[TyreSet] | None = None   # None = nieograniczona liczba nowych kompletów

    def compound_index(self, name: str) -> int:
        for i, c in enumerate(self.compounds):
            if c.name.upper() == name.upper():
                return i
        raise KeyError(name)

    def to_dict(self) -> dict:
        return {
            "track": asdict(self.track),
            "compounds": [c.to_dict() for c in self.compounds],
            "car": asdict(self.car),
            "driver": asdict(self.driver),
            "events": asdict(self.events),
            "regulations": asdict(self.regulations),
            "wet_penalties": self.wet_penalties,
            "tyre_sets": None if self.tyre_sets is None else [asdict(t) for t in self.tyre_sets],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RaceScenario":
        ev = dict(d.get("events", {}))
        for k in ("sc_duration", "vsc_duration", "rain_duration", "slow_stop_extra"):
            if k in ev:
                ev[k] = tuple(ev[k])
        sc = cls(
            track=Track(**d["track"]),
            compounds=[TyreCompound.from_dict(c) for c in d["compounds"]],
            car=Car(**d.get("car", {})),
            driver=Driver(**d.get("driver", {})),
            events=RandomEvents(**ev),
            regulations=Regulations(**d.get("regulations", {})),
        )
        if "wet_penalties" in d:
            sc.wet_penalties = d["wet_penalties"]
        if d.get("tyre_sets"):
            sc.tyre_sets = [TyreSet(**t) for t in d["tyre_sets"]]
        return sc


@dataclass
class Stint:
    compound: str
    start_lap: int   # pierwsze okrążenie stintu (1-indeksowane)
    end_lap: int     # ostatnie okrążenie stintu (włącznie)
    start_age: int = 0   # wiek kompletu na początku stintu (0 = nowy)

    @property
    def length(self) -> int:
        return self.end_lap - self.start_lap + 1


@dataclass
class Strategy:
    """Strategia = sekwencja stintów; pit stopy na końcu każdego stintu poza ostatnim."""
    stints: list[Stint]
    expected_time: float | None = None

    @property
    def pit_laps(self) -> list[int]:
        return [s.end_lap for s in self.stints[:-1]]

    @property
    def n_stops(self) -> int:
        return len(self.stints) - 1

    @property
    def compounds(self) -> list[str]:
        return [s.compound for s in self.stints]

    def label(self) -> str:
        seq = "-".join(s.compound[0] + ("u" if s.start_age else "") for s in self.stints)
        laps = ",".join(str(p) for p in self.pit_laps)
        return f"{self.n_stops}-stop {seq} [{laps}]" if laps else f"0-stop {seq}"

    def __str__(self) -> str:
        return self.label()
