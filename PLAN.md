# Plan pracy inżynierskiej – stan na 3.11.2026

**Temat (karta, IS_s1_26/27 Z-120):** System wspomagania decyzji dotyczących strategii pit stopów
w wyścigach Formuły 1 z zastosowaniem programowania dynamicznego i symulacji Monte Carlo.
**Cel:** gotowy tekst do końca 2026 r.

## Co już jest

**Kod (`projekt/`)** – działający rdzeń systemu, 14 testów przechodzi:
- model danych, 4 modele degradacji z estymacją (efekty stałe stintu, wybór modelu BIC),
- model czasu okrążenia z paliwem i interakcją paliwo×degradacja, koszt stintu w O(1),
- DP w dwóch formułach (zweryfikowane z pełnym przeglądem): optimum ~25 ms, ranking 108 strategii ~0,4 s,
- Monte Carlo z SC/VSC, deszczem, niepewnością degradacji, nieudanymi postojami, wspólnymi liczbami losowymi,
- 3 polityki (plan sztywny / plan + reguła SC / DP re-planowanie), tabela ryzyka (CVaR, P(najlepsza), żal),
- analiza wrażliwości, warstwa danych FastF1 (przeniesiona ze `stare_skrypty`, poprawiona), CLI, skrypt rysunków.

**Tekst (`praca/`)** – kopia formatki z:
- wypełnioną stroną tytułową (temat z karty), słowami kluczowymi PL/EN,
- zredagowanym rozdziałem „Cel i zakres pracy” (cel, 6 mierzalnych mierników, zakres wg karty, wyłączenia),
- strukturą 6 rozdziałów odwzorowującą 12 punktów zakresu z karty, z notatkami co ma się znaleźć w każdej sekcji,
- gotowymi wzorami rozdz. 4 (model okrążenia, degradacja, koszt stintu, równanie Bellmana, CVaR),
- bibliografią z rzeczywistymi pozycjami (Bellman, Metropolis–Ulam, Sutton–Barto, Bekker–Lotz, Heilmeier ×2, Piccinotti, Msakamali, Neumann, FIA, FastF1).

## Do wyjaśnienia (najlepiej z promotorem w tym tygodniu)

1. **Temat z karty różni się od prezentacji** („…algorytmów optymalizacyjnych” → „…programowania dynamicznego i symulacji Monte Carlo”). Przyjąłem temat z karty – jest wiążący.
2. **Interakcja z rywalami** (undercut, ruch na torze) – zaproponowałem jako poza zakresem. Potwierdzić.
3. **GUI:** rekomenduję **Streamlit** (szybki, webowy, wykresy w kilku linijkach; wystarczający dla prototypu). Alternatywa: PySide6 (klasyczna aplikacja okienkowa, więcej pracy).
4. **Rok na stronie tytułowej:** wpisałem 2027 (semestr 2026/27 Z → obrona zapewne w 2027) – poprawić, jeśli obrona jest w 2026.
5. **Źródło FastF1 w prezentacji** podaje autora „Schutez, O.” – autorem jest Philipp Schaefer; poprawić przy okazji.

## Uwagi do starych danych (`f1_track_degradation_2025.csv`)

Wartości typu +4,31 s/okr. (Australia), ujemne degradacje (Wielka Brytania, Katar, Abu Zabi SOFT)
i próbki n=1–3 wynikają z: wyścigów deszczowych, braku odfiltrowania okrążeń pod SC/VSC, krótkich stintów
i regresji liniowej po pojedynczych stintach. Nowy loader filtruje zieloną flagę, okrążenia in/out, wyścigi mokre,
a estymacja łączy stinty modelem z efektami stałymi. **Do sprawdzenia na prawdziwych danych w tygodniu 2.**

## Harmonogram

| Tydzień | Implementacja | Tekst |
|---|---|---|
| **1** (3–9 XI) | `pip install -e ".[data,plots,dev]"`, `pytest`, `fetch` dla 2–3 GP; repozytorium Git | konsultacja z promotorem; szkic rozdz. 1 (problem) |
| **2** (10–16 XI) | kalibracja 2022–2025: tabela modeli degradacji, strata pit stopu, P(SC) per tor; poprawki loadera na realnych danych | rozdz. 4.2 (degradacja + czyszczenie danych) z tabelą wyników |
| **3** (17–23 XI) | moduł walidacji historycznej (kalibracja na latach < rok testowy); metryki z „Celu”; estymacja g i κ z danych; opony używane na starcie | rozdz. 4.1, 4.3–4.4 (opis słowny do wzorów) |
| **4** (24–30 XI) | GUI (Streamlit): edytor scenariusza, ranking, MC, wykresy; wektoryzacja MC (cel: 5000 symulacji < 10 s) | rozdz. 4.5 (Monte Carlo) |
| **5** (1–7 XII) | eksperymenty: 3 scenariusze (niska/wysoka degradacja, tor uliczny), polityki, wrażliwość, stabilność, czasy; komplet rysunków | rozdz. 6 – wyniki |
| **6** (8–14 XII) | zamrożenie kodu, licencja MIT, README | rozdz. 2 (przegląd), rozdz. 3 (wymagania, UML, architektura) |
| **7** (15–21 XII) | poprawki po wynikach | rozdz. 5 (implementacja, listingi, zrzuty GUI) → **wersja do promotora** |
| **8** (22–31 XII) | — | uwagi promotora, wstęp, streszczenie PL/EN, podsumowanie, aspekty prawne, korekta |

## Postęp (4.11.2026)
- [x] dane 2022–2025 (92 wyścigi), kalibracja łączna (kierowca×wyścig) + empiryczny Bayes
- [x] walidacja bez przecieku: wybór wariantu na 2024, test na 2025 (`python -m f1strategy validate`)
- [x] przepisy specyficzne dla wyścigu (`scenarios/regulamin_wyjatki.json`)
- [x] pula kompletów opon w DP (używane SOFT po kwalifikacjach) – poprawa trafności na obu sezonach
- [x] model pojedynku z rywalem: undercut/overcut, brudne powietrze, kontra rywala
- [x] GUI (Streamlit): `python -m f1strategy gui`
- [x] stochastyczne DP z łańcuchem Markowa SC/VSC (polityka optymalna, okno zjazdu pod SC)
- [x] dwa tryby pracy (Heilmeier i in. 2020): przed wyścigiem (strategia bazowa + co-jeśli) i w trakcie wyścigu (opcje od bieżącego stanu)
- [ ] tryb odtwarzania historycznego wyścigu okrążenie po okrążeniu (demonstracja trybu na żywo + walidacja decyzji)
- [ ] ponowne `fetch --offline` → okresy neutralizacji w races_meta.csv → P(SC na starcie), czas trwania SC z danych
- [ ] kalibracja trudności wyprzedzania per tor z danych (liczba zmian pozycji)
- [ ] walidacja undercutu na historycznych pojedynkach

## Pomysły rozszerzeń (jeśli starczy czasu)
- bayesowska aktualizacja degradacji w trakcie wyścigu (re-planowanie z uczeniem),
- porównanie z MCTS (nawiązanie do Piccinotti 2021).
