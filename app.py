
import streamlit as st
import pandas as pd
import numpy as np

# Configuration de la page
st.set_page_config(
    page_title="MASI Forecast - LSTM",
    page_icon="📈",
    layout="wide"
)

# Titre principal
st.title("📈 MASI Forecast - LSTM")

st.markdown(
    "### Application de prévision de l'indice MASI"
)

st.write(
    "Prévision boursière à l'aide du Deep Learning"
)

# Barre latérale
st.sidebar.header("Paramètres de l'application")

fichier = st.sidebar.file_uploader(
    "Importer les données historiques du MASI",
    type=["csv", "xlsx"]
)

st.sidebar.info(
    "Fenêtre temporelle : 60 séances boursières"
)

# Indicateurs de performance
st.subheader("Performances du modèle LSTM sur Test")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", "588,32 pts")
col2.metric("RMSE", "693,26 pts")
col3.metric("MAPE", "3,18 %")
col4.metric("R²", "0,1277")

st.divider()

# Espace de visualisation
st.subheader("Évolution historique de l'indice MASI")

# Espace de prévision
st.subheader("Prévision de la prochaine séance")

# Avertissement
st.warning(
    "Application à vocation académique. "
    "La méthode naïve a obtenu de meilleures "
    "performances que le LSTM sur l'ensemble de test."
)

st.caption(
    "Projet Deep Learning | Master Finance | MASI"
)

import joblib
from tensorflow.keras.models import load_model

# Chargement des fichiers sauvegardés
@st.cache_resource
def charger_modele():
    modele = load_model(
        "modele_LSTM_MASI.keras",
        compile=False
    )
    normaliseur = joblib.load("scaler_MASI.pkl")

    return modele, normaliseur

modele, normaliseur = charger_modele()

st.sidebar.success("Modèle LSTM chargé")

# Importation et traitement des données
if fichier is not None:

    try:
        if fichier.name.lower().endswith(".csv"):
            df_app = pd.read_csv(fichier, sep=None,
                                 engine="python")
        else:
            df_app = pd.read_excel(fichier)

        df_app.columns = df_app.columns.str.strip()

        # Vérification des colonnes
        if not {"Date", "Dernier"}.issubset(df_app.columns):
            st.error("Les colonnes Date et Dernier sont obligatoires.")
            st.stop()

        # Préparation des données
        df_app["Date"] = pd.to_datetime(
            df_app["Date"], format="mixed", dayfirst=False, errors="coerce"
        )

        df_app["Dernier"] = pd.to_numeric(
            df_app["Dernier"], errors="coerce"
        )

        df_app = df_app.dropna(
            subset=["Date", "Dernier"]
        )

        df_app = df_app[df_app["Dernier"] > 0]

        df_app = df_app.sort_values("Date")
        df_app = df_app.drop_duplicates(subset="Date")

        # Vérification du nombre d'observations
        if len(df_app) < 60:
            st.error("Au moins 60 observations sont nécessaires.")
            st.stop()

        st.success("Données importées avec succès.")

        # Extraction des 60 dernières observations
        donnees = df_app[["Dernier"]].values[-60:]

        # Normalisation
        donnees_norm = normaliseur.transform(donnees)

        # Mise en forme pour le LSTM
        X_app = donnees_norm.reshape(1, 60, 1)

        # Génération de la prévision
        if st.button("Générer la prévision"):

            prediction = modele.predict(
                X_app, verbose=0
            )

            prediction_lstm = normaliseur.inverse_transform(
                prediction
            )[0, 0]

            prediction_naive = donnees[-1, 0]

            col1, col2 = st.columns(2)

            col1.metric(
                "Prévision LSTM",
                f"{prediction_lstm:,.2f} pts"
            )

            col2.metric(
                "Prévision naïve",
                f"{prediction_naive:,.2f} pts"
            )

    except Exception as e:
        st.error(f"Erreur : {e}")

# Visualisation des données historiques
if fichier is not None and "df_app" in locals():

    st.subheader("Historique du cours de clôture du MASI")

    st.line_chart(
        df_app.set_index("Date")["Dernier"],
        color="#163A70"
    )

    # Informations sur les données importées
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre d'observations",
        len(df_app)
    )

    col2.metric(
        "Dernière clôture",
        f"{df_app['Dernier'].iloc[-1]:,.2f} pts"
    )

    col3.metric(
        "Dernière séance",
        df_app["Date"].iloc[-1].strftime("%d/%m/%Y")
    )

# Comparaison graphique des prévisions
if "prediction_lstm" in locals() and "prediction_naive" in locals():

    st.subheader("Comparaison des prévisions")

    comparaison = pd.DataFrame({
        "Méthode": ["LSTM", "Naïve"],
        "Prévision": [
            float(prediction_lstm),
            float(prediction_naive)
        ]
    })

    st.bar_chart(
        comparaison.set_index("Méthode"),
        color="#163A70"
    )

    ecart = prediction_lstm - prediction_naive

    st.metric(
        "Écart entre les deux prévisions",
        f"{ecart:,.2f} pts"
    )

    st.info(
        "La prévision concerne la prochaine séance "
        "suivant la dernière date du fichier importé."
    )
