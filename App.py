%%writefile pharmastock-dashboard/app.py
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ------------------------------------------------------------------ configuration
st.set_page_config(page_title="PharmaStock – Pilotage de la pharmacie", page_icon="💊", layout="wide")
DATA = Path(__file__).parent / "data"
PAIR = ["id_medicament", "id_service"]


def fmt(n, decimales=0):
    """Nombre avec espace comme séparateur de milliers : 379 073."""
    return f"{n:,.{decimales}f}".replace(",", " ")


# ------------------------------------------------------------------ chargement des données
@st.cache_data
def charger():
    hist = pd.read_csv(DATA / "historique.csv", parse_dates=["date"])
    prev = pd.read_csv(DATA / "prevision_juin2024.csv", parse_dates=["date"])
    back = pd.read_csv(DATA / "backtest.csv", parse_dates=["date"])
    couples = pd.read_csv(DATA / "couples.csv")
    for d in (hist, prev, back, couples):
        d["couple"] = d.id_medicament + "_" + d.id_service
    return hist, prev, back, couples


hist, prev, back, couples = charger()

# ------------------------------------------------------------------ barre latérale : filtres
st.sidebar.title("Filtres")
d_min, d_max = hist.date.min().date(), hist.date.max().date()
d_defaut = (max(d_min, (hist.date.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)).date()), d_max)
periode = st.sidebar.date_input("Période", value=d_defaut, min_value=d_min, max_value=d_max)
if len(periode) != 2:
    st.info("Sélectionnez une date de début et une date de fin.")
    st.stop()
debut, fin = pd.Timestamp(periode[0]), pd.Timestamp(periode[1])

tous_med, tous_srv = sorted(hist.id_medicament.unique()), sorted(hist.id_service.unique())
medicaments = st.sidebar.multiselect("Médicaments (vide = tous)", tous_med) or tous_med
services = st.sidebar.multiselect("Services (vide = tous)", tous_srv) or tous_srv


def filtrer(d, a, b):
    return d[(d.date >= a) & (d.date <= b) & d.id_medicament.isin(medicaments) & d.id_service.isin(services)]


df = filtrer(hist, debut, fin)
if df.empty:
    st.warning("Aucune donnée pour cette sélection.")
    st.stop()

# ------------------------------------------------------------------ en-tête
st.title("💊 PharmaStock : pilotage de la consommation de médicaments")
st.caption(f"Historique du {d_min:%d/%m/%Y} au {d_max:%d/%m/%Y} · {hist.couple.nunique()} couples médicament × service")

onglets = st.tabs(["Vue d'ensemble", "Analyses", "Prévision juin 2024", "Pilotage du stock", "Fiabilité"])

# ------------------------------------------------------------------ onglet 1 : vue d'ensemble
with onglets[0]:
    total = df.target.sum()
    nb_jours = df.date.nunique()
    par_jour = total / nb_jours

    # période équivalente un an plus tôt (comparaison seulement si elle est dans l'historique)
    debut_n1, fin_n1 = debut - pd.DateOffset(years=1), fin - pd.DateOffset(years=1)
    if debut_n1 >= pd.Timestamp(d_min):
        total_n1 = filtrer(hist, debut_n1, fin_n1).target.sum()
        variation = (total / total_n1 - 1) * 100 if total_n1 else None
    else:
        variation = None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Consommation totale", fmt(total), help="Unités consommées sur la période et la sélection.")
    c2.metric("Moyenne par jour", fmt(par_jour, 1), help="Total des couples sélectionnés, moyenné sur les jours de la période.")
    c3.metric("Évolution vs an dernier", "n.d." if variation is None else f"{variation:+.1f} %",
              help="Même période un an plus tôt. Non disponible si elle précède le début de l'historique.")
    c4.metric("Couples actifs", df.couple.nunique())

    st.subheader("Évolution mensuelle")
    mensuel = df.groupby(df.date.dt.to_period("M").dt.to_timestamp()).target.sum().reset_index()
    fig = px.line(mensuel, x="date", y="target", markers=True,
                  labels={"date": "Mois", "target": "Unités consommées"})
    st.plotly_chart(fig, width="stretch")

    st.subheader("Comparaison des années : saisonnalité")
    st.caption("Toutes les années disponibles, indépendamment de la période choisie ; filtres médicaments et services appliqués.")
    tout = filtrer(hist, pd.Timestamp(d_min), pd.Timestamp(d_max))
    saison = tout.assign(annee=tout.date.dt.year.astype(str), mois=tout.date.dt.month) \
                 .groupby(["annee", "mois"]).target.sum().reset_index()
    fig2 = px.line(saison, x="mois", y="target", color="annee", markers=True,
                   labels={"mois": "Mois", "target": "Unités consommées", "annee": "Année"})
    fig2.update_xaxes(dtick=1)
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------ onglet 2 : analyses
with onglets[1]:
    # --- effet du jour de la semaine
    st.subheader("Effet du jour de la semaine")
    quotidien = df.groupby("date").target.sum().reset_index()
    quotidien["jour"] = quotidien.date.dt.dayofweek
    moy_jour = quotidien.groupby("jour").target.mean().reindex(range(7))
    semaine, weekend = moy_jour.iloc[:5].mean(), moy_jour.iloc[5:].mean()

    g1, g2 = st.columns([2, 1])
    fig = px.bar(x=["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"], y=moy_jour.values,
                 labels={"x": "Jour de la semaine", "y": "Unités par jour"})
    g1.plotly_chart(fig, width="stretch")
    if pd.notna(semaine) and pd.notna(weekend):
        g2.metric("Week-end vs semaine", f"{(weekend / semaine - 1) * 100:+.1f} %",
                  help="Consommation moyenne par jour du samedi-dimanche, comparée à celle du lundi-vendredi.")
        g2.caption("Cet effet est stable d'un couple à l'autre : il sert de variable dans le modèle de prévision.")
    else:
        g2.info("Période trop courte pour comparer semaine et week-end.")

    # --- carte de chaleur médicament x service
    st.subheader("Consommation moyenne par jour : médicament × service")
    carte = df.groupby(PAIR).target.mean().unstack("id_service")
    fig = px.imshow(carte, text_auto=".1f", aspect="auto", color_continuous_scale="Viridis",
                    labels={"color": "Unités/jour", "x": "Service", "y": "Médicament"})
    fig.update_layout(height=max(350, 28 * len(carte)))
    st.plotly_chart(fig, width="stretch")
    st.caption("Les cases vides correspondent aux couples médicament × service qui n'existent pas : "
               "chaque médicament n'est distribué que dans certains services.")

    # --- classement des couples
    st.subheader("Classement des couples sur la période")
    rang = (df.groupby("couple")
              .agg(total=("target", "sum"), moyenne_par_jour=("target", "mean"),
                   maximum=("target", "max"), pics=("pic", "sum"))
              .sort_values("total", ascending=False).reset_index())
    r1, r2 = st.columns([1, 1])
    fig = px.bar(rang.head(10), x="total", y="couple", orientation="h",
                 labels={"total": "Unités consommées", "couple": "Couple"})
    fig.update_yaxes(autorange="reversed")
    r1.plotly_chart(fig, width="stretch")
    r2.dataframe(rang.round(1), width="stretch", hide_index=True, height=380)

# ------------------------------------------------------------------ onglets à venir
for i, nom in enumerate(["Prévision juin 2024", "Pilotage du stock", "Fiabilité"], start=2):
    with onglets[i]:
        st.info(f"Onglet « {nom} » : à construire aux étapes suivantes.")