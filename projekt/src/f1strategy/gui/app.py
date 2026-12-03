"""Aplikacja GUI systemu wspomagania decyzji (Streamlit).

Uruchomienie (w folderze projekt, z aktywnym .venv):
    pip install -e ".[gui]"
    python -m f1strategy gui          # albo: streamlit run src/f1strategy/gui/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:   # uruchomienie przez "streamlit run" – pakiet może nie być zainstalowany
    from f1strategy.gui import core as G
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from f1strategy.gui import core as G

from f1strategy.metrics import format_time
from f1strategy.models import RACE_SETS_WITH_NEW_SOFT, TYPICAL_RACE_SETS

st.set_page_config(page_title="F1 – strategia pit stopów", page_icon="🏁", layout="wide")
DATA_DIR = Path(__file__).resolve().parents[3] / "data_out"


# ----------------------------------------------------------------------
# Cache obliczeń (Streamlit przelicza skrypt przy każdej interakcji)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Kalibracja modelu na danych FastF1…")
def cached_calibration(data_dir: str, event: str, years: tuple, use_priors: bool, model: str = "hier") -> dict:
    return G.scenario_from_data(data_dir, event, list(years), use_priors, model)


@st.cache_data
def cached_events(data_dir: str) -> pd.DataFrame:
    return G.available_events(data_dir)


@st.cache_resource(max_entries=32, show_spinner="Optymalizacja (programowanie dynamiczne)…")
def cached_analysis(base_json: str, params_json: str):
    sc = G.build_scenario(json.loads(base_json), G.Params(**json.loads(params_json)))
    return sc, G.analyse(sc)


@st.cache_resource(max_entries=32, show_spinner="Stochastyczne DP (Safety Car / VSC)…")
def cached_stochastic(base_json: str, params_json: str):
    sc = G.build_scenario(json.loads(base_json), G.Params(**json.loads(params_json)))
    return G.stochastic_analysis(sc)


@st.cache_resource(max_entries=32, show_spinner="Analiza wrażliwości…")
def cached_sensitivity(base_json: str, params_json: str, par: str, rel: float):
    sc = G.build_scenario(json.loads(base_json), G.Params(**json.loads(params_json)))
    return G.sensitivity(sc, par, rel, 9)


# ----------------------------------------------------------------------
# Panel boczny: scenariusz i parametry
# ----------------------------------------------------------------------
st.sidebar.title("🏁 Scenariusz wyścigu")
has_data = (DATA_DIR / "races_meta.csv").exists()
source = st.sidebar.radio("Źródło parametrów",
                          ["Kalibracja z danych FastF1", "Gotowy scenariusz (JSON)"] if has_data
                          else ["Gotowy scenariusz (JSON)"])

if source.startswith("Kalibracja"):
    events = cached_events(str(DATA_DIR))
    event = st.sidebar.selectbox("Grand Prix", events.index.tolist(),
                                 index=events.index.tolist().index("Italian Grand Prix")
                                 if "Italian Grand Prix" in events.index else 0)
    all_years = events.loc[event, "lata"]
    years = st.sidebar.multiselect("Sezony do kalibracji", all_years, default=all_years)
    model_kind = st.sidebar.radio(
        "Model degradacji", ["Dwupoziomowy (zalecany)", "Osobny dla toru"],
        help="Dwupoziomowy: profil mieszanek ze wszystkich torów × jeden mnożnik zużycia opon toru "
             "(odporny na małą liczbę danych). Osobny: wszystkie parametry z danych tego toru.")
    use_priors = True
    if model_kind == "Osobny dla toru":
        use_priors = st.sidebar.checkbox("Ściąganie w stronę średniej z torów", value=True,
                                         help="Empiryczny Bayes – stabilizuje oszacowania mieszanek "
                                              "z małą liczbą danych (np. SOFT).")
    try:
        base = cached_calibration(str(DATA_DIR), event, tuple(sorted(years)), use_priors,
                                  "hier" if model_kind.startswith("Dwu") else "track")
    except ValueError as e:
        st.error(str(e))
        st.stop()
else:
    names = [n for n in G.available_scenarios() if not n.startswith("regulamin")]
    name = st.sidebar.selectbox("Scenariusz", names)
    base = G.scenario_from_file(name)

p0 = G.Params.from_scenario(base)
st.sidebar.subheader("Parametry wyścigu")
total_laps = st.sidebar.number_input("Liczba okrążeń", 20, 90, int(p0.total_laps))
pit_loss = st.sidebar.number_input("Strata na pit stop [s]", 10.0, 40.0, float(round(p0.pit_loss, 1)), 0.5)
fuel = st.sidebar.number_input("Efekt paliwa [s/okr.]", 0.0, 0.15, float(round(p0.fuel_effect, 3)), 0.005,
                               format="%.3f")
deg_scale = st.sidebar.slider("Mnożnik degradacji opon", 0.5, 2.0, 1.0, 0.05,
                              help="1,0 = wartości z kalibracji; >1 = wyższa temperatura toru / większe zużycie")

st.sidebar.subheader("Zdarzenia losowe")
p_sc = st.sidebar.slider("P(Safety Car w wyścigu)", 0.0, 1.0, float(round(p0.p_sc, 2)), 0.05)
p_sc1 = st.sidebar.slider("P(SC na 1. okrążeniu – start)", 0.0, 0.5, float(round(min(p0.p_sc_lap1, 0.5), 2)), 0.01,
                          help="Kolizje na starcie; reszta P(SC) rozkłada się na pozostałe okrążenia.")
p_vsc = st.sidebar.slider("P(VSC w wyścigu)", 0.0, 1.0, float(round(p0.p_vsc, 2)), 0.05)
if "_neutralizacje" in base:
    nz = base["_neutralizacje"]
    st.sidebar.caption(f"Z danych ({nz['n_races_track']} wyścigów toru, {nz['n_races_all']} łącznie): "
                       f"SC trwa śr. {nz['mean_sc_laps']:.1f} okr.; czas SC {nz['sc_duration'][0]}–{nz['sc_duration'][1]} okr.")
p_rain = st.sidebar.slider("P(opadów)", 0.0, 1.0, float(round(p0.p_rain, 2)), 0.05)

st.sidebar.subheader("Regulamin")
c1, c2 = st.sidebar.columns(2)
min_stops = c1.number_input("Min. postojów", 0, 3, int(p0.min_stops))
max_stops = c2.number_input("Maks. postojów", 1, 4, int(max(p0.max_stops, 1)))
use_stint_limit = st.sidebar.checkbox("Limit okrążeń na komplet", value=p0.max_stint is not None)
max_stint = st.sidebar.number_input("Limit [okr.]", 5, 60, int(p0.max_stint or 25)) if use_stint_limit else None

st.sidebar.subheader("Opony na wyścig")
pool_mode = st.sidebar.radio("Pula kompletów",
                             ["Typowa (używane SOFT)", "Typowa + 1 nowy SOFT", "Bez limitu", "Własna"],
                             help="Typowa pula wynika z danych 2022–2025: nowe SOFT zużywane są w kwalifikacjach.")
if pool_mode.startswith("Typowa (") or pool_mode == "Własna":
    pool = [dict(t) for t in TYPICAL_RACE_SETS]
elif pool_mode.startswith("Typowa +"):
    pool = [dict(t) for t in RACE_SETS_WITH_NEW_SOFT]
else:
    pool = None
if pool_mode == "Własna":
    edited = st.sidebar.data_editor(pd.DataFrame(pool), num_rows="dynamic", key="pool",
                                    column_config={
                                        "compound": st.column_config.SelectboxColumn(
                                            "mieszanka", options=["SOFT", "MEDIUM", "HARD"]),
                                        "age": st.column_config.NumberColumn("wiek [okr.]", min_value=0),
                                        "count": st.column_config.NumberColumn("sztuk", min_value=0)})
    pool = edited.dropna().astype({"age": int, "count": int}).to_dict("records")

st.sidebar.subheader("Monte Carlo")
n_sims = st.sidebar.select_slider("Liczba symulacji", [200, 500, 1000, 2000, 5000], 1000)
n_cand = st.sidebar.slider("Liczba porównywanych typów strategii", 1, 6, 3)
seed = st.sidebar.number_input("Ziarno generatora", 0, 10 ** 6, 2026)

params = G.Params(total_laps=total_laps, pit_loss=pit_loss, p_sc=p_sc, p_vsc=p_vsc, p_rain=p_rain,
                  p_sc_lap1=p_sc1,
                  deg_scale=deg_scale, fuel_effect=fuel, min_stops=min_stops, max_stops=max_stops,
                  max_stint=max_stint, tyre_sets=pool)

# ----------------------------------------------------------------------
# Obliczenia
# ----------------------------------------------------------------------
st.title("System wspomagania decyzji – strategia pit stopów F1")
st.caption(f"{base['track']['name']} · {total_laps} okr. · strata na postój {pit_loss:.1f} s · "
           "programowanie dynamiczne + symulacja Monte Carlo")

base_json = json.dumps(base, sort_keys=True, ensure_ascii=False)
params_json = json.dumps(params.__dict__, sort_keys=True)
try:
    sc, an = cached_analysis(base_json, params_json)
except RuntimeError as e:
    st.error(f"Brak dopuszczalnej strategii: {e}. Zwiększ pulę opon lub limit postojów.")
    st.stop()

st.caption("**Przed wyścigiem:** Rekomendacja · Ranking · Monte Carlo · Co jeśli · Pojedynek · Wrażliwość   |   "
           "**W trakcie wyścigu:** zakładka 🔴 W trakcie wyścigu")
tab_rec, tab_rank, tab_mc, tab_whatif, tab_live, tab_duel, tab_sens, tab_model = st.tabs(
    ["🏆 Rekomendacja", "📋 Ranking strategii", "🎲 Monte Carlo i ryzyko", "🔮 Co jeśli…",
     "🔴 W trakcie wyścigu", "⚔️ Pojedynek / undercut", "📈 Wrażliwość", "🛞 Model opon"])

# --- Rekomendacja --------------------------------------------------------
with tab_rec:
    b = an.best
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rekomendowana strategia", b.label().split(" [")[0])
    m2.metric("Okrążenia zjazdów", ", ".join(map(str, b.pit_laps)) or "–")
    m3.metric("Przewidywany czas", format_time(b.expected_time))
    m4.metric("Czas obliczeń", f"{an.t_dp + an.t_rank:.2f} s")
    st.dataframe(pd.DataFrame([{"stint": k + 1, "mieszanka": s.compound,
                                "komplet": f"używany ({s.start_age} okr.)" if s.start_age else "nowy",
                                "okrążenia": f"{s.start_lap}–{s.end_lap}", "długość": s.length}
                               for k, s in enumerate(b.stints)]), hide_index=True)
    st.pyplot(G.fig_strategies(G.candidate_strategies(an, 5), sc.track.total_laps,
                               b.expected_time, "Rekomendacja i najlepsze alternatywy"))
    st.subheader("Plan uwzględniający Safety Car")
    sopt, sc_win = cached_stochastic(base_json, params_json)
    n1, n2, n3 = st.columns(3)
    n1.metric("Plan nominalny (bez neutralizacji)", sopt.nominal.label().split(" [")[0],
              help="Polityka optymalna stochastycznego DP – przebieg, gdy SC/VSC nie wystąpi.")
    n2.metric("Zjazdy w planie nominalnym", ", ".join(map(str, sopt.nominal.pit_laps)) or "–")
    n3.metric("Oczekiwany czas (z SC/VSC)", format_time(sopt.expected_time))
    if sopt.nominal.label() != b.label():
        st.warning(f"Uwzględnienie prawdopodobieństwa neutralizacji zmienia plan: "
                   f"{b.label()} → {sopt.nominal.label()}.")
    st.pyplot(G.fig_sc_window(sc_win, sc.track.total_laps))
    with st.expander("Okrążenie po okrążeniu: co zrobić, gdy wyjedzie SC / VSC"):
        st.dataframe(sc_win, hide_index=True)
    st.info("Ocena ryzyka wariantów: zakładka **Monte Carlo i ryzyko**.")

# --- Ranking -------------------------------------------------------------
with tab_rank:
    top = st.slider("Liczba pozycji", 5, 40, 15)
    st.dataframe(G.ranking_table(an, top), hide_index=True)
    st.pyplot(G.fig_strategies(an.ranking[:top], sc.track.total_laps, b.expected_time,
                               "Ranking strategii (model deterministyczny)"))

# --- Monte Carlo ---------------------------------------------------------
with tab_mc:
    st.write("Porównanie strategii w warunkach niepewności: Safety Car / VSC, deszcz, "
             "zmienność degradacji i czasów okrążeń, nieudane postoje. Wszystkie strategie oceniane "
             "na tych samych losowych scenariuszach (wspólne liczby losowe).")
    sc_rule = st.checkbox("Dodaj warianty z regułą reakcji na Safety Car", value=True)
    use_sto = st.checkbox("Dodaj politykę stochastycznego DP (przewiduje SC/VSC)", value=True)
    if st.button("▶ Uruchom symulację", type="primary"):
        with st.spinner("Symulacja…"):
            res, risk, t_mc = G.run_monte_carlo(sc, an, n_cand, n_sims, int(seed), sc_rule,
                                                cached_stochastic(base_json, params_json)[0] if use_sto else None)
        st.session_state["mc"] = (res, risk, t_mc, params_json + base_json)
    if "mc" in st.session_state:
        res, risk, t_mc, for_key = st.session_state["mc"]
        if for_key != params_json + base_json:
            st.warning("Parametry zmieniły się od ostatniej symulacji – uruchom ją ponownie.")
        st.caption(f"{n_sims} symulacji × {len(res)} polityk w {t_mc:.1f} s")
        cols = ["strategia", "średnia [s]", "Δ do najlepszej [s]", "odch. std [s]", "P95 [s]",
                "CVaR95 [s]", "P(najlepsza)", "śr. żal [s]", "śr. l. postojów"]
        st.dataframe(risk[cols].style.format(precision=2), hide_index=True)
        st.pyplot(G.fig_mc(res))
        st.markdown("**Jak czytać:** *CVaR95* – średni czas w 5% najgorszych scenariuszy (ryzyko); "
                    "*P(najlepsza)* – w ilu scenariuszach strategia była najszybsza; "
                    "*żal* – średnia strata do najlepszej strategii w danym scenariuszu.")

# --- Co jeśli (przed wyścigiem) -------------------------------------------
with tab_whatif:
    st.write("Konkretne scenariusze zdarzeń bez losowości: jak zachowa się plan sztywny, DP z re-planowaniem "
             "i stochastyczne DP oraz ile tracą do **optimum z wiedzą z góry** (najlepsza strategia, gdyby "
             "przebieg zdarzeń był znany przed startem).")
    ev_default = pd.DataFrame([{"rodzaj": "SC", "od okrążenia": max(2, sc.track.total_laps // 3),
                                "liczba okrążeń": 4}])
    ev_df = st.data_editor(ev_default, num_rows="dynamic", key="whatif_events",
                           column_config={"rodzaj": st.column_config.SelectboxColumn(
                               "rodzaj", options=["SC", "VSC", "DESZCZ"]),
                               "od okrążenia": st.column_config.NumberColumn(min_value=1, max_value=sc.track.total_laps),
                               "liczba okrążeń": st.column_config.NumberColumn(min_value=0, max_value=40)})
    if st.button("▶ Oceń scenariusz", type="primary"):
        st.session_state["whatif"] = (G.run_whatif(sc, ev_df), params_json + base_json)
    if "whatif" in st.session_state:
        wdf, key = st.session_state["whatif"]
        if key != params_json + base_json:
            st.warning("Parametry zmieniły się – oceń scenariusz ponownie.")
        st.dataframe(wdf.round(2), hide_index=True)
    st.divider()
    st.subheader("Przegląd: kiedy wyjedzie neutralizacja?")
    w1, w2 = st.columns(2)
    sw_kind = w1.radio("Rodzaj", ["SC", "VSC"], horizontal=True)
    sw_len = w2.slider("Czas trwania [okr.]", 1, 8, 4 if sw_kind == "SC" else 2)
    if st.button("▶ Przelicz przegląd"):
        with st.spinner("Przegląd wszystkich okrążeń wyjazdu…"):
            st.session_state["sweep"] = (G.run_sc_sweep(sc, sw_kind, sw_len), sw_kind, params_json + base_json)
    if "sweep" in st.session_state:
        sw, kind_s, key = st.session_state["sweep"]
        st.pyplot(G.fig_sc_sweep(sw, kind_s, b))
        st.caption("Linia zielona – dolna granica (wiedza z góry). Odległość pozostałych linii od zielonej to "
                   "koszt niewiedzy, kiedy wyjedzie neutralizacja.")
        with st.expander("Tabela"):
            st.dataframe(sw.round(2), hide_index=True)

# --- W trakcie wyścigu ----------------------------------------------------
with tab_live:
    st.write("Podaj bieżącą sytuację na końcu okrążenia – system oceni opcje od tego momentu "
             "(czas bez zdarzeń losowych + rozkład z symulacji Monte Carlo pozostałej części wyścigu).")
    slicks = [c.name for c in sc.compounds if c.is_slick]
    l1, l2, l3, l4 = st.columns(4)
    lap_now = l1.number_input("Ukończone okrążenie", 1, sc.track.total_laps - 1, min(15, sc.track.total_laps - 2))
    comp_now = l2.selectbox("Bieżąca mieszanka", slicks, index=min(1, len(slicks) - 1))
    pool_ages = sorted({int(t["age"]) for t in (pool or []) if t["compound"] == comp_now}) or [0]
    set_age0 = l3.selectbox("Komplet założony jako", pool_ages,
                            format_func=lambda a: "nowy" if a == 0 else f"używany ({a} okr.)")
    tyre_age = l4.number_input("Wiek opon teraz [okr.]", 0, 80, int(set_age0 + lap_now))
    m1_, m2_ = st.columns(2)
    status_now = m1_.radio("Stan toru na tym okrążeniu", ["GREEN", "VSC", "SC"], horizontal=True)
    wet_now = m2_.checkbox("Mokro (deszcz)", value=False)
    used_df = st.data_editor(pd.DataFrame(columns=["mieszanka", "wiek startowy"]), num_rows="dynamic",
                             key="used_sets", column_config={
                                 "mieszanka": st.column_config.SelectboxColumn(options=slicks),
                                 "wiek startowy": st.column_config.NumberColumn(min_value=0)})
    st.caption("Tabela powyżej: komplety użyte we **wcześniejszych** stintach (pusta – brak postojów).")
    obs_text = st.text_area("Obserwowane okrążenia bieżącego stintu (opcjonalnie): `okrążenie;wiek opon;czas`",
                            placeholder="10;10;1:36.512\n11;11;1:36.640\n12;12;1:36.801", height=100)
    o1, o2, o3 = st.columns(3)
    apply_mult = o1.checkbox("Aktualizuj degradację z obserwacji", value=True)
    horizon = o2.slider("Horyzont opcji [okr.]", 3, 20, 10)
    n_live = o3.select_slider("Symulacje", [100, 200, 300, 500, 1000], 300)
    if st.button("▶ Oceń opcje", type="primary"):
        from f1strategy.live import RaceSituation
        used = [(r["mieszanka"], 0 if pd.isna(r["wiek startowy"]) else int(r["wiek startowy"]))
                for _, r in used_df.dropna(subset=["mieszanka"]).iterrows()]
        sit = RaceSituation(int(lap_now), comp_now, int(tyre_age), int(set_age0), used, status_now, wet_now)
        try:
            with st.spinner("Ocena opcji…"):
                st.session_state["live"] = G.live_evaluate(sc, sit, obs_text, apply_mult, horizon, n_live, int(seed))
        except (ValueError, KeyError) as e:
            st.error(str(e))
    if "live" in st.session_state:
        ldf, info = st.session_state["live"]
        if len(ldf):
            k1, k2, k3 = st.columns(3)
            k1.metric("Rekomendacja (Monte Carlo)", info["rekomendacja_MC"])
            k2.metric("Przewaga nad 2. opcją", f"{info['przewaga_nad_drugą_s']:.2f} s")
            k3.metric("Mnożnik degradacji", f"{info['mnożnik']:.2f}",
                      help=f"Z {info['n_obs']} obserwowanych okrążeń (1,00 = zgodnie z kalibracją).")
            st.caption(f"Najlepsza opcja przy założeniu, że trwająca neutralizacja kończy się teraz i nie będzie "
                       f"kolejnych zdarzeń: {info['rekomendacja_det']}. Pozostało {info['pozostało_okr']} okr. "
                       "Model jednego samochodu nie uwzględnia utraty pozycji w stawce przy zwlekaniu ze zjazdem pod SC.")
            st.pyplot(G.fig_live_options(ldf))
            st.dataframe(ldf.round(2), hide_index=True)

# --- Pojedynek z rywalem / undercut --------------------------------------
with tab_duel:
    from f1strategy.duel import DuelParams
    st.write("Walka o pozycję z rywalem: brudne powietrze, trudność wyprzedzania, przewaga świeżych "
             "opon na okrążeniu wyjazdowym i ewentualna kontra rywala. Pozwala ocenić undercut i overcut.")
    cands = G.candidate_strategies(an, 6)
    labels_c = [s.label() for s in cands]
    d1, d2 = st.columns(2)
    our_i = d1.selectbox("Nasza strategia", range(len(cands)), format_func=lambda i: labels_c[i])
    riv_i = d2.selectbox("Strategia rywala", range(len(cands)), format_func=lambda i: labels_c[i])
    e1, e2, e3 = st.columns(3)
    gap = e1.number_input("Odstęp startowy do rywala [s]", -10.0, 10.0, 1.5, 0.5,
                          help="> 0: rywal jest przed nami")
    rpace = e2.number_input("Tempo rywala [s/okr.]", -1.0, 1.0, 0.0, 0.05, help="> 0: rywal wolniejszy")
    thr = e3.slider("Trudność wyprzedzania [s/okr.]", 0.2, 4.0, 0.8, 0.1,
                    help="Przewaga tempa potrzebna do wyprzedzenia (np. Monza ~0,5; Monako ~3+)")
    f1_, f2_, f3_ = st.columns(3)
    dirty = f1_.slider("Strata w brudnym powietrzu [s/okr.]", 0.0, 1.0, 0.35, 0.05)
    outlap = f2_.slider("Kara za rozgrzewanie opon [s]", 0.0, 3.0, 1.0, 0.1)
    cover = f3_.checkbox("Rywal kontruje undercut", value=False)
    dp = DuelParams(start_gap=gap, rival_pace=rpace, overtake_threshold=thr, dirty_air=dirty,
                    outlap_penalty=outlap, rival_cover=cover)
    n_duel = st.select_slider("Liczba symulacji pojedynku", [100, 200, 300, 500, 1000], 300)
    if st.button("▶ Oblicz pojedynek i okno undercutu", type="primary"):
        with st.spinner("Symulacja pojedynku…"):
            df_d, summ = G.run_duel(sc, cands[our_i], cands[riv_i], dp, n_duel, int(seed))
            win = G.run_undercut_window(sc, cands[riv_i], dp, range(-6, 7), n_duel, int(seed))
        st.session_state["duel"] = (df_d, summ, win, cands[riv_i].pit_laps[0] if cands[riv_i].pit_laps else 0)
    if "duel" in st.session_state:
        df_d, summ, win, rlap = st.session_state["duel"]
        g1, g2, g3 = st.columns(3)
        g1.metric("P(ukończenia przed rywalem)", f"{100 * summ['P(przed rywalem)']:.0f}%")
        g2.metric("Średnia przewaga na mecie", f"{summ['średnia różnica [s]']:+.1f} s")
        g3.metric("Śr. liczba wyprzedzeń", f"{summ['śr. liczba wyprzedzeń']:.2f}")
        st.pyplot(G.fig_duel(df_d))
        st.pyplot(G.fig_undercut(win, rlap))
        best_row = win.loc[win["P – rywal bez reakcji"].idxmax()]
        st.success(f"Najlepszy moment 1. zjazdu względem rywala: {int(best_row['przesunięcie [okr.]']):+d} okr. "
                   f"(P = {100 * best_row['P – rywal bez reakcji']:.0f}% bez reakcji rywala).")
        st.dataframe(win.round(3), hide_index=True)

# --- Wrażliwość ----------------------------------------------------------
with tab_sens:
    labels = {"pit_loss": "Strata na pit stop [s]", "deg_scale": "Mnożnik degradacji",
              "fuel_effect": "Efekt paliwa [s/okr.]"}
    par = st.selectbox("Parametr", list(labels), format_func=labels.get)
    rel = st.slider("Zakres zmian [±%]", 10, 60, 30) / 100
    sens = cached_sensitivity(base_json, params_json, par, rel)
    stable = (sens["typ"] == b.label().split(" [")[0]).mean()
    st.metric("Odporność rekomendacji", f"{100 * stable:.0f}%",
              help="Odsetek wartości parametru, dla których typ rekomendowanej strategii się nie zmienia.")
    st.pyplot(G.fig_sensitivity(sens, labels[par]))
    st.dataframe(sens, hide_index=True)

# --- Model opon ----------------------------------------------------------
with tab_model:
    st.pyplot(G.fig_degradation(sc))
    if source.startswith("Kalibracja") and model_kind.startswith("Dwu"):
        hm = G.hierarchical_model(str(DATA_DIR), tuple(sorted(years)))
        sev = hm.severity.get(event)
        if sev is not None:
            rank = sorted(hm.severity.values()).index(sev) + 1
            st.caption(f"Mnożnik zużycia opon toru: {sev:.3f} ({rank}. z {len(hm.severity)} torów, rosnąco). "
                       f"Profil degradacji mieszanek (MEDIUM = 1): "
                       + ", ".join(f"{c} {k:.2f}" for c, k in hm.kappa.items()))
            with st.expander("Mnożniki zużycia wszystkich torów"):
                st.dataframe(hm.table().round(3), hide_index=True)
    st.dataframe(pd.DataFrame([{"mieszanka": c.name, "Δ tempa [s/okr.]": round(c.pace_offset, 3),
                                "model degradacji": c.degradation.to_dict(), "limit stintu": c.max_laps}
                               for c in sc.compounds if c.is_slick]), hide_index=True,
                 )
    st.download_button("Pobierz scenariusz (JSON)", data=json.dumps(sc.to_dict(), indent=2, ensure_ascii=False),
                       file_name="scenariusz.json", mime="application/json")
