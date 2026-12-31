"""PharmaStock : application Streamlit (prévision de consommation et plan de stock).

Lancer :  streamlit run app.py
Données : placer pharmastock_train.csv et pharmastock_test.csv à côté de app.py (ou dans data/).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize
from scipy.stats import norm

st.set_page_config(page_title="PharmaStock", page_icon="💊", layout="wide")

# Paramètres issus du notebook (section 8.1 : sigma² = a·prévision² + b)
A_VAR, B_VAR = 0.0234, 0.193
PALIER = {1: 0, 2: 0, 11: 0, 12: 0, 3: 1, 4: 1, 5: 1, 9: 1, 10: 1, 6: 2, 7: 2, 8: 2}
FORMATS = ["%Y/%m/%d", "%Y/%d/%m", "%d/%m/%Y", "%m/%d/%Y"]


def chemin(nom):
    for d in (Path(__file__).parent, Path(__file__).parent / "data", Path.cwd(), Path.cwd() / "data"):
        if (d / nom).exists():
            return d / nom
    st.error(f"Fichier introuvable : {nom}. Placez-le à côté de app.py ou dans data/.")
    st.stop()


# ----------------------------------------------------------------------------- préparation
def nettoyer(brut):
    df = brut.copy()
    for c in ["id_medicament", "id_service"]:
        df[c] = df[c].str.strip().str.upper().str.replace("-", "", regex=False)
    df["serie"] = df["id_service"] + "_" + df["id_medicament"]
    df["est_doublon"] = df["id"].str.startswith("DUP")
    iso = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    df["date_voisine"] = iso.where(~df["est_doublon"]).ffill().bfill()
    meilleure = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    ecart = pd.Series(np.inf, index=df.index)
    for fmt in FORMATS:
        cand = pd.to_datetime(df["date"], format=fmt, errors="coerce")
        e = (cand - df["date_voisine"]).dt.days.abs().astype(float).fillna(np.inf)
        mieux = e < ecart
        meilleure[mieux], ecart[mieux] = cand[mieux], e[mieux]
    df["date_propre"] = iso.fillna(meilleure)
    cal = pd.date_range(df["date_propre"].min(), df["date_propre"].max(), freq="D")
    for i in df.index[df["date_propre"].isna()]:
        pres = set(df.loc[(df["serie"] == df.at[i, "serie"]) & df["date_propre"].notna(), "date_propre"])
        libres = [d for d in cal if d not in pres]
        df.at[i, "date_propre"] = min(libres, key=lambda d: abs((d - df.at[i, "date_voisine"]).days))
    return df


def calendrier(df):
    d = df["date_propre"]
    df["weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["mois"] = d.dt.month
    df["palier"] = df["mois"].map(PALIER)
    df["t"] = (d - pd.Timestamp("2022-01-01")).dt.days / 365.25
    return df


@st.cache_data(show_spinner="Préparation des données…")
def charger():
    tr_brut = pd.read_csv(chemin("pharmastock_train.csv"), dtype=str)
    te_brut = pd.read_csv(chemin("pharmastock_test.csv"), dtype=str)
    tr, te = nettoyer(tr_brut), nettoyer(te_brut)
    tr["target"] = tr["target"].astype(float)
    nb_dup = int(tr["est_doublon"].sum())
    tr = tr[~tr["est_doublon"]].copy()
    ratio = tr["target"] / tr.groupby("serie")["target"].transform("median")
    neg, pic = ratio < 0, ratio >= 3
    tr["y"] = tr["target"].abs()
    tr.loc[pic, "y"] = tr.loc[pic, "y"] / 8
    audit = {"Lignes DUP supprimées": nb_dup, "Signes corrigés": int(neg.sum()),
             "Pics (unité ×8) corrigés": int(pic.sum()), "Cibles manquantes exclues": int(tr["target"].isna().sum()),
             "Dates ambiguës arbitrées": int((tr["date"].str.contains("/", na=False)).sum() + te["date"].str.contains("/", na=False).sum()),
             "Dates manquantes imputées": int(tr_brut["date"].isna().sum() + te_brut["date"].isna().sum())}
    tr, te = calendrier(tr), calendrier(te)
    return tr[tr["y"].notna()].copy(), te, audit


class ModeleConso:
    """Consommation = niveau × saison × week-end × (1 + a·t) + c   (niveaux mutualisés par groupe)."""

    SEUIL = 0.06

    def _ajuster(self, df, groupes):
        cat = pd.Categorical(groupes)
        g, n = cat.codes, len(cat.categories)
        X = np.column_stack([df["weekend"], df["palier"] == 1, df["palier"] == 2]).astype(float)
        t, y = df["t"].values, df["y"].values

        def perte(p):
            niv, a, b, c = np.exp(p[:n]), p[n], p[n + 1:n + 4], p[n + 4]
            T = 1 + a * t
            base = niv[g] * T * np.exp(X @ b)
            mu = np.maximum(base + c, 1e-6)
            r = (1 - y / mu) / len(y)
            grad = np.concatenate([np.bincount(g, r * base, n), [(r * base / T * t).sum()], X.T @ (r * base), [r.sum()]])
            return (mu - y * np.log(mu)).mean(), grad

        dep = np.r_[np.log(pd.Series(y).groupby(g).mean().values) + 0.3, 0.10, -0.29, -0.22, -0.39, -0.5]
        res = minimize(perte, dep, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-11})
        return pd.Series(np.exp(res.x[:n]), index=cat.categories), res.x[n:]

    def fit(self, df):
        niv_s, _ = self._ajuster(df, df["serie"].values)
        lg = np.log(niv_s.sort_values())
        self.groupe_ = (lg.diff() > self.SEUIL).cumsum()
        niv_g, self.params_ = self._ajuster(df, df["serie"].map(self.groupe_).values)
        self.niveaux_ = self.groupe_.map(niv_g)
        return self

    def predict(self, df):
        a, b, c = self.params_[0], self.params_[1:4], self.params_[4]
        X = np.column_stack([df["weekend"], df["palier"] == 1, df["palier"] == 2]).astype(float)
        return df["serie"].map(self.niveaux_).values * (1 + a * df["t"].values) * np.exp(X @ b) + c


@st.cache_data(show_spinner="Entraînement du modèle…")
def modeliser():
    obs, test, audit = charger()
    m = ModeleConso().fit(obs)
    test = test.copy()
    test["prevision"] = m.predict(test)
    obs = obs.copy()
    obs["ajuste"] = m.predict(obs)
    vol = obs.groupby("id_medicament")["y"].sum().sort_values(ascending=False)
    part = vol.cumsum() / vol.sum()
    abc = pd.Series(np.where(part.shift(fill_value=0) < .80, "A", np.where(part.shift(fill_value=0) < .95, "B", "C")), index=vol.index)
    p = m.params_
    facteurs = {"Week-end (vs semaine)": np.exp(p[1]), "Saison haute (vs moyenne)": 1 / np.exp(p[2]),
                "Saison basse (vs moyenne)": np.exp(p[3]) / np.exp(p[2]), "Tendance / an": p[0], "Décalage c": p[4]}
    return obs, test, audit, abc, vol, facteurs


def sigma(mu):
    return np.sqrt(A_VAR * np.asarray(mu) ** 2 + B_VAR)


def plan_stock(test, date_cmd, L, R, taux, abc):
    f = test[(test["date_propre"] >= date_cmd) & (test["date_propre"] < date_cmd + pd.Timedelta(days=L + R))]
    g = f.assign(var=sigma(f["prevision"]) ** 2).groupby("id_medicament").agg(demande_prevue=("prevision", "sum"), var=("var", "sum"))
    g.insert(0, "ABC", abc.reindex(g.index))
    g["taux_service"] = g["ABC"].map(taux)
    g["stock_securite"] = np.ceil(norm.ppf(g["taux_service"]) * np.sqrt(g["var"]))
    g["niveau_cible"] = np.ceil(g["demande_prevue"]) + g["stock_securite"]
    jours = g["demande_prevue"] / (L + R)
    g["point_de_commande"] = np.ceil(jours * L + g["stock_securite"])
    g["securite_en_jours"] = g["stock_securite"] / jours
    return g.drop(columns="var").sort_values("demande_prevue", ascending=False)


# ----------------------------------------------------------------------------- interface
obs, test, audit, abc, vol, facteurs = modeliser()

st.sidebar.title("💊 PharmaStock")
st.sidebar.caption("Pharmacie de l'Hôpital Général Universitaire de Cocody")
page = st.sidebar.radio("Navigation", ["Vue d'ensemble", "Prévisions", "Plan de stock", "Structure de la demande", "Qualité des données"])
st.sidebar.markdown("---")
st.sidebar.caption("Équipe : GBAH KAPEU Fabien · TOURE Mamadou · YEO Tenegnigui")

total_juin = test["prevision"].sum()
mai = obs[obs["date_propre"] >= "2024-05-01"]["y"].sum()
juin23 = obs[(obs["date_propre"].dt.year == 2023) & (obs["mois"] == 6)]["y"].sum()

if page == "Vue d'ensemble":
    st.title("Prévision de consommation, juin 2024")
    st.caption("59 couples médicament × service · modèle structurel à 15 paramètres · validé sur 10 mois glissants")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Consommation prévue (juin 2024)", f"{total_juin:,.0f}".replace(",", " "))
    c2.metric("Par jour vs mai 2024", f"{total_juin / 30 / (mai / 31) - 1:+.1%}")
    c3.metric("Total vs juin 2023", f"{total_juin / juin23 - 1:+.1%}")
    c4.metric("Erreur mensuelle par médicament", "≈ 1,4 %", help="WAPE hors échantillon (notebook, section 6.2)")
    hist = obs[obs["date_propre"] >= "2024-02-01"].groupby("date_propre")["y"].sum().rename("Réel (nettoyé)")
    prev = test.groupby("date_propre")["prevision"].sum().rename("Prévision juin")
    st.subheader("Consommation totale de l'hôpital")
    st.line_chart(pd.concat([hist, prev], axis=1), color=["#8a8984", "#2a78d6"])
    st.info("La consommation entre dans le **palier bas** (juin–août) : conserver les niveaux de commande de mai créerait du surstock. "
            "Voir l'onglet *Plan de stock* pour les niveaux cibles.")
    sub = pd.DataFrame({"id": test["id"], "prediction": test["prevision"].round(4)})
    st.download_button("⬇️ Télécharger le fichier de soumission (submission.csv)", sub.to_csv(index=False), "submission.csv", "text/csv")

elif page == "Prévisions":
    st.title("Prévisions par série")
    c1, c2 = st.columns(2)
    meds = sorted(test["id_medicament"].unique())
    med = c1.selectbox("Médicament", meds, format_func=lambda m: f"{m} (classe {abc[m]})")
    services = sorted(test.loc[test["id_medicament"] == med, "id_service"].unique())
    srv = c2.selectbox("Service", ["Tous les services"] + services)
    nb = st.slider("Jours d'historique affichés", 30, 365, 120)
    o, t = obs[obs["id_medicament"] == med], test[test["id_medicament"] == med]
    if srv != "Tous les services":
        o, t = o[o["id_service"] == srv], t[t["id_service"] == srv]
    h = o[o["date_propre"] > o["date_propre"].max() - pd.Timedelta(days=nb)]
    ch = pd.concat([h.groupby("date_propre")["y"].sum().rename("Réel"),
                    h.groupby("date_propre")["ajuste"].sum().rename("Modèle (ajustement)"),
                    t.groupby("date_propre")["prevision"].sum().rename("Prévision")], axis=1)
    st.line_chart(ch, color=["#8a8984", "#86b6ef", "#2a78d6"])
    k1, k2, k3 = st.columns(3)
    k1.metric("Prévu sur juin", f"{t['prevision'].sum():,.0f}".replace(",", " "))
    k2.metric("Moyenne / jour", f"{t['prevision'].sum() / 30:.1f}")
    k3.metric("Réel mai 2024 / jour", f"{o[o['date_propre'] >= '2024-05-01']['y'].sum() / 31:.1f}")
    with st.expander("Détail journalier"):
        st.dataframe(t[["date_propre", "id_service", "prevision"]].rename(columns={"date_propre": "date"}).sort_values(["date", "id_service"]).round(2), hide_index=True, use_container_width=True)

elif page == "Plan de stock":
    st.title("Plan de stock (réapprovisionnement périodique)")
    st.caption("Niveau cible = demande prévue sur (délai + période de révision) jours + z × incertitude cumulée.")
    c1, c2, c3 = st.columns(3)
    L = c1.slider("Délai de livraison (jours)", 1, 14, 7)
    R = c2.slider("Période de révision (jours)", 1, 14, 7)
    dmax = (pd.Timestamp("2024-06-30") - pd.Timedelta(days=L + R - 1)).date()
    date_cmd = pd.Timestamp(c3.date_input("Date de commande", pd.Timestamp("2024-06-01").date(), min_value=pd.Timestamp("2024-06-01").date(), max_value=dmax))
    s1, s2, s3 = st.columns(3)
    taux = {"A": s1.slider("Taux de service A", 0.90, 0.999, 0.99, 0.005), "B": s2.slider("Taux de service B", 0.90, 0.999, 0.975, 0.005),
            "C": s3.slider("Taux de service C", 0.90, 0.999, 0.95, 0.005)}
    plan = plan_stock(test, date_cmd, L, R, taux, abc)
    k1, k2, k3 = st.columns(3)
    k1.metric("Demande prévue sur la période", f"{plan['demande_prevue'].sum():,.0f}".replace(",", " "))
    k2.metric("Stock de sécurité total", f"{plan['stock_securite'].sum():,.0f}".replace(",", " "))
    k3.metric("Niveau cible total", f"{plan['niveau_cible'].sum():,.0f}".replace(",", " "))
    st.dataframe(plan.round(1), use_container_width=True,
                 column_config={"taux_service": st.column_config.NumberColumn("taux de service", format="%.3f")})
    st.bar_chart(plan[["demande_prevue", "stock_securite"]], color=["#2a78d6", "#eb6834"], stack=True)
    st.download_button("⬇️ Télécharger le plan (CSV)", plan.round(2).to_csv(), "plan_stock.csv", "text/csv")
    st.caption("Hypothèses de travail (délais, taux de service) à valider avec la pharmacie.")

elif page == "Structure de la demande":
    st.title("Ce que le modèle a appris")
    cols = st.columns(len(facteurs))
    for c, (k, v) in zip(cols, facteurs.items()):
        c.metric(k, f"{v:+.3f}" if k == "Décalage c" else (f"{v:+.1%}" if "Tendance" in k else f"{v:.3f}"))
    a, b = st.columns(2)
    noms_m = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sep", "oct", "nov", "déc"]
    o23 = obs[obs["date_propre"].dt.year == 2023].copy()
    o23["indice"] = o23["y"] / o23.groupby("serie")["y"].transform("mean")
    pm = o23.groupby("mois")["indice"].mean()
    a.subheader("Profil mensuel 2023")
    a.bar_chart(pd.Series((pm / pm.mean()).values, index=noms_m), color="#2a78d6")
    o = obs.copy()
    o["indice"] = o["y"] / o.groupby("serie")["y"].transform("mean")
    pj = o.groupby(o["date_propre"].dt.dayofweek)["indice"].mean()
    b.subheader("Profil hebdomadaire")
    b.bar_chart(pd.Series(pj.values, index=["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]), color="#eb6834")
    st.subheader("Classification ABC")
    seg = pd.DataFrame({"volume": vol, "part_%": (vol / vol.sum() * 100).round(1), "ABC": abc}).join(
        obs.groupby("id_medicament")["id_service"].nunique().rename("services"))
    st.dataframe(seg, use_container_width=True)

else:
    st.title("Qualité des données")
    st.write("Anomalies détectées dans les fichiers bruts et traitement appliqué (notebook, section 2).")
    st.table(pd.DataFrame({"Volume": audit}))
    st.markdown("- **Dates** : trois formats mélangés ; les formats ambigus sont arbitrés par les lignes voisines (le format `AAAA/xx/xx` n'a pas le même sens dans le train et le test).\n"
                "- **Identifiants** : espaces, tirets et casse normalisés.\n"
                "- **Négatifs** : erreurs de signe, remplacées par la valeur absolue.\n"
                "- **Pics** : multiples exacts de 8 (erreur d'unité), divisés par 8.")
    st.metric("Observations utilisées pour l'apprentissage", f"{len(obs):,}".replace(",", " "))
