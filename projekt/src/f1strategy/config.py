"""Wczytywanie / zapis scenariuszy wyścigu (JSON)."""
from __future__ import annotations

import json
from pathlib import Path

from .models import RaceScenario

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "scenarios"


def load_scenario(name_or_path: str | Path) -> RaceScenario:
    p = Path(name_or_path)
    if not p.suffix:
        p = SCENARIO_DIR / f"{name_or_path}.json"
    with open(p, encoding="utf-8") as f:
        return RaceScenario.from_dict(json.load(f))


def save_scenario(sc: RaceScenario, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sc.to_dict(), f, indent=2, ensure_ascii=False)


def list_scenarios() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))
