# f1strategy

System wspomagania decyzji dotyczących strategii pit stopów w wyścigach Formuły 1
z zastosowaniem programowania dynamicznego i symulacji Monte Carlo
(praca inżynierska, Politechnika Łódzka, FTIMS, IS_s1_26/27 Z-120).

## Instalacja

```bash
cd projekt
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[data,plots,dev,gui]"
pytest                                    # 34 testy
python -m f1strategy gui                  # aplikacja w przeglądarce (Streamlit)
```

## Szybki start

```bash
python -m f1strategy optimize --scenario monza          # DP + ranking strategii
python -m f1strategy demo --scenario bahrain --sims 1000 # + Monte Carlo i tabela ryzyka
python scripts/figures.py --scenario monza --out ../praca/Figures/wyniki
python scripts/sc_experiment.py --data data_out --out wyniki   # DP stochastyczne vs re-planowanie
```

Pobranie danych i kalibracja (wymaga internetu, pierwsze pobranie trwa kilka minut na wyścig):

```bash
python -m f1strategy fetch --years 2023 2024 2025 --event "Italian Grand Prix" --out data_out
python -m f1strategy calibrate --laps data_out/laps_2024_Italian_Grand_Prix.csv \
    --track "Monza" --total-laps 53 --pit-loss 24 --out scenarios/monza_2024.json
```

## Struktura

| moduł | zawartość | punkt zakresu z karty |
|---|---|---|
| `models.py` | model danych: tor, samochód, kierowca, mieszanki, zdarzenia, regulamin, strategia | 5 |
| `degradation.py` | modele degradacji (liniowy, kwadratowy, klif, wykładniczy) + estymacja z efektami stałymi stintu | 4 |
| `laptime.py` | model czasu okrążenia, koszt stintu w O(1) | 4 |
| `optimizer.py` | DP (równanie Bellmana), re-planowanie, DP dla sekwencji + ranking strategii | 6 |
| `montecarlo.py` | generator niepewności (SC/VSC, deszcz, szum, degradacja, pit stopy), symulator | 7 |
| `policies.py` | plan sztywny, plan + reguła SC, DP re-planowanie (pętla zamknięta) | 7, 10 |
| `metrics.py` | tabela ryzyka: średnia, σ, P95, CVaR, P(najlepsza), żal | 9, 11 |
| `sensitivity.py` | analiza wrażliwości i odporności rekomendacji | 11 |
| `data/` | FastF1: pobieranie, czyszczenie, strata pit stopu, neutralizacje, kalibracja | 1, 5 |
| `stochastic.py` | stochastyczne DP: łańcuch Markowa SC/VSC, polityka optymalna w sensie wartości oczekiwanej, okno zjazdu pod SC | 6, 7 |
| `live.py` | tryb w trakcie wyścigu: opcje od bieżącego stanu (DP + MC), aktualizacja degradacji z obserwowanych okrążeń | 8, 9 |
| `whatif.py` | scenariusze co-jeśli: wymuszone SC/VSC/deszcz, optimum z wiedzą z góry, przegląd momentu SC | 9, 10 |
| `duel.py` | pojedynek z rywalem: brudne powietrze, wyprzedzanie, undercut/overcut, kontra rywala | 7, 10 |
| `validation.py` | walidacja bez przecieku danych (kalibracja na latach < rok testowy) | 10, 11 |
| `gui/core.py`, `gui/app.py` | aplikacja Streamlit: scenariusz, pula opon, rekomendacja, ranking, MC, undercut, wrażliwość | 8, 9 |
| `cli.py` | interfejs wiersza poleceń (`optimize`, `demo`, `fetch`, `calibrate`, `validate`, `gui`) | 8 |

Scenariusze `scenarios/*.json` mają na razie **parametry orientacyjne** – do zastąpienia
wynikami kalibracji.
