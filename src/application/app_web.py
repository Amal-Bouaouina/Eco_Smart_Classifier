# app_web.py - Design clair et moderne Eco-Smart Classifier
import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Eco-Smart Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================================
# CSS MODERNE (Light theme avec fond légèrement plus foncé)
# ============================================================================
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,300;14..32,400;14..32,500;14..32,600;14..32,700&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css');
    
    /* Global - fond légèrement plus foncé */
    .stApp {
        background: #eef2f6;
        font-family: 'Inter', sans-serif;
    }
    
    /* Titre principal */
    .main-title {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        padding: 2rem 0 0.5rem 0;
        font-size: 2.8rem;
        font-weight: 700;
        color: #1e293b;
        letter-spacing: -0.5px;
    }
    
    .main-icon {
        font-size: 2.8rem;
    }
    
    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Cartes stats */
    .stat-card {
        background: white;
        border-radius: 20px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        border: 1px solid #cbd5e1;
        transition: all 0.2s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px -5px rgba(0,0,0,0.1);
        border-color: #94a3b8;
    }
    
    .stat-icon {
        font-size: 2rem;
        margin-bottom: 0.75rem;
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    
    .stat-label {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.5rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Section headers */
    .section-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.25rem;
        font-weight: 600;
        color: #1e293b;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #cbd5e1;
    }
    
    .section-icon {
        font-size: 1.25rem;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: #e2e8f0;
        border-radius: 12px;
        padding: 0.25rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1.25rem;
        font-weight: 500;
        color: #64748b;
        transition: all 0.2s;
    }
    
    .stTabs [aria-selected="true"] {
        background: white;
        color: #0f172a;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    
    /* Sliders */
    .stSlider label {
        color: #334155 !important;
        font-weight: 500 !important;
        font-size: 0.8rem !important;
    }
    
    .stSlider > div > div > div > div {
        background: #3b82f6 !important;
    }
    
    /* Boutons */
    .stButton > button {
        background: #3b82f6;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 500;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        background: #2563eb;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59,130,246,0.3);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background: #3b82f6;
        border-radius: 10px;
    }
    
    .stProgress > div {
        background: #e2e8f0;
        border-radius: 10px;
    }
    
    /* Metrics */
    [data-testid="stMetric"] {
        background: white;
        border-radius: 16px;
        padding: 1rem;
        border: 1px solid #cbd5e1;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    
    [data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-weight: 500 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 1.5rem !important;
    }
    
    /* Text area */
    textarea {
        background: white !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
        color: #1e293b !important;
        font-family: 'Inter', monospace !important;
        font-size: 0.85rem !important;
    }
    
    textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59,130,246,0.1) !important;
    }
    
    /* Selectbox */
    [data-baseweb="select"] {
        background: white !important;
        border-radius: 10px !important;
        border-color: #cbd5e1 !important;
    }
    
    /* Info/Success/Error */
    .stAlert {
        border-radius: 12px;
        border-left-width: 4px;
        font-size: 0.85rem;
    }
    
    .stInfo {
        background: #eff6ff !important;
        border-left-color: #3b82f6 !important;
    }
    
    /* Plotly charts background */
    .js-plotly-plot .plotly {
        background: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-title">
    <span class="main-icon">♻️</span>
    <span>Eco-Smart Classifier</span>
</div>
<div class="subtitle">
    Classification automatique des déchets • Estimation du prix de revente
</div>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD DATA
# ============================================================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/processed/clean_data.csv")
        return df
    except:
        return pd.DataFrame({
            "Categorie": ["Plastique", "Verre", "Papier", "Métal"],
            "Source": ["Usine_A", "Collecte_Citoyenne", "Centre_Tri", "Usine_B"]
        })

# ============================================================================
# TABLES
# ============================================================================
tab1, tab2, tab3 = st.tabs([
    "📊 Dashboard Data",
    "🎚️ Prédiction Manuelle",
    "🤖 Assistant Intelligent"
])

# ============================================================================
# TAB 1: Dashboard Data
# ============================================================================
with tab1:
    df = load_data()
    
    # Stats cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">📊</div>
            <div class="stat-number">{len(df):,}</div>
            <div class="stat-label">Échantillons</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">🏷️</div>
            <div class="stat-number">{df['Categorie'].nunique() if 'Categorie' in df else 4}</div>
            <div class="stat-label">Catégories</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">📍</div>
            <div class="stat-number">{df['Source'].nunique() if 'Source' in df else 4}</div>
            <div class="stat-label">Sources</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">💰</div>
            <div class="stat-number">58.6 €</div>
            <div class="stat-label">Prix moyen</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Graphiques
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="section-title"><span class="section-icon">🥧</span> Distribution des catégories</div>', unsafe_allow_html=True)
        if "Categorie" in df.columns:
            fig = px.pie(df, names="Categorie", title=None, hole=0.35,
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                             font_color='#334155', showlegend=True)
            fig.update_traces(textinfo='percent+label', textfont_size=12)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div class="section-title"><span class="section-icon">📊</span> Distribution des sources</div>', unsafe_allow_html=True)
        if "Source" in df.columns:
            src_counts = df["Source"].value_counts()
            fig = px.bar(x=src_counts.index, y=src_counts.values, title=None,
                        color=src_counts.index, color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                             font_color='#334155', showlegend=False,
                             xaxis_title="Source", yaxis_title="Nombre")
            fig.update_traces(textposition='outside', text=src_counts.values)
            st.plotly_chart(fig, use_container_width=True)
    
    # PCA
    st.markdown('<div class="section-title"><span class="section-icon">📈</span> Projection PCA des clusters</div>', unsafe_allow_html=True)
    try:
        pca_df = pd.read_csv("data/processed/pca_data.csv")
        fig = px.scatter(pca_df, x="PC1", y="PC2", color="cluster", 
                         title=None, opacity=0.7,
                         color_continuous_scale='Blues')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                         font_color='#334155')
        st.plotly_chart(fig, use_container_width=True)
    except:
        st.info("💡 Données PCA non disponibles. Lancez d'abord le pipeline de clustering.")

# ============================================================================
# TAB 2: Prédiction Manuelle
# ============================================================================
with tab2:
    st.markdown('<div class="section-title"><span class="section-icon">⚙️</span> Paramètres de l\'échantillon</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**⚖️ Physique**")
        poids = st.slider("Poids (kg)", 0.0, 1000.0, 50.0, key="poids")
        volume = st.slider("Volume (L)", 0.0, 10000.0, 100.0, key="volume")
        conductivite = st.slider("Conductivité", 0.0, 1.0, 0.5, key="cond")
    
    with col2:
        st.markdown("**🔬 Optique & Mécanique**")
        opacite = st.slider("Opacité", 0.0, 1.0, 0.5, key="opac")
        rigidite = st.slider("Rigidité", 1.0, 10.0, 5.0, key="rig")
        source = st.selectbox("Source", ["Usine_A", "Usine_B", "Centre_Tri", "Collecte_Citoyenne"], key="src")
    
    with col3:
        st.markdown("**📝 Description**")
        rapport = st.text_area("Rapport de collecte", "Lot de plastique récupéré. Matériau recyclable.", key="rapport", height=150)
    
    if st.button("🚀 Lancer la prédiction", type="primary", use_container_width=True):
        payload = {
            "Poids": poids, "Volume": volume, "Conductivite": conductivite,
            "Opacite": opacite, "Rigidite": rigidite, "Source": source,
            "Rapport_Collecte": rapport
        }
        
        try:
            with st.spinner("🔄 Prédiction en cours..."):
                response = requests.post("http://localhost:8000/predict", json=payload, timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                
                st.markdown('<div class="section-title"><span class="section-icon">✨</span> Résultats</div>', unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Catégorie prédite", result['categorie_predite'])
                with col2:
                    prix_val = result.get('prix_estime')
                    st.metric("Prix estimé", f"{prix_val} €" if prix_val else "N/A")
                with col3:
                    st.metric("Confiance", f"{result.get('confidence', 0):.2%}")
                
                if result.get('probabilites'):
                    st.markdown("**📊 Probabilités par catégorie**")
                    for cat, prob in sorted(result['probabilites'].items(), key=lambda x: -x[1]):
                        col_label, col_bar = st.columns([1, 4])
                        col_label.markdown(f"**{cat}**")
                        col_bar.progress(prob, text=f"{prob:.2%}")
            else:
                st.error(f"⚠️ Erreur API: {response.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("❌ API non disponible. Lancez `uvicorn src.api.app:app --reload`")
        except Exception as e:
            st.error(f"Erreur: {e}")

# ============================================================================
# TAB 3: Assistant Intelligent (NLP pur) - AVEC SEUIL DE CONFIANCE
# ============================================================================
with tab3:
    st.markdown('<div class="section-title"><span class="section-icon">🤖</span> Assistant Intelligent</div>', unsafe_allow_html=True)
    st.markdown("Décrivez le déchet en langage naturel - **Seule la description textuelle compte**")
    
    st.info("💡 Ce modèle utilise uniquement le texte pour la classification, sans les caractéristiques numériques (poids, volume, etc.)")
    
    text_input = st.text_area("Description du déchet", height=120,
                              placeholder="Ex: Bouteille en verre transparent, épaisse, avec bouchon métallique...",
                              key="nlp_text")
    
    if st.button("🔍 Classifier par texte", type="primary", use_container_width=True):
        if text_input.strip():
            payload = {
                "Poids": 50.0,
                "Volume": 100.0,
                "Conductivite": 0.5,
                "Opacite": 0.5,
                "Rigidite": 5.0,
                "Source": "Collecte_Citoyenne",
                "Rapport_Collecte": text_input
            }
            
            try:
                with st.spinner("🔄 Analyse du texte en cours..."):
                    response = requests.post("http://localhost:8000/predict_nlp", json=payload, timeout=10)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Afficher la catégorie prédite
                    categorie = result.get('categorie_predite', 'N/A')
                    
                    # Vérifier si c'est une erreur de reconnaissance
                    if "non reconnu" in categorie or "faible" in categorie:
                        st.warning(f"⚠️ {categorie}")
                    else:
                        st.success(f"**Catégorie prédite:** {categorie}")
                    
                    # Afficher la confiance
                    confidence = result.get('confidence')
                    if confidence is not None:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confiance", f"{confidence:.2%}")
                        # Barre de confiance visuelle
                        with col2:
                            st.progress(confidence, text=f"Niveau de confiance: {confidence:.0%}")
                    
                    # Afficher les probabilités détaillées
                    if result.get('probabilites'):
                        st.markdown("**📊 Détail des probabilités par catégorie**")
                        for cat, prob in sorted(result['probabilites'].items(), key=lambda x: -x[1]):
                            col_label, col_bar = st.columns([1, 4])
                            col_label.markdown(f"**{cat}**")
                            col_bar.progress(prob, text=f"{prob:.2%}")
                    
                    # Alerte si confiance faible
                    if confidence and confidence < 0.6:
                        st.info("💡 **Conseil:** Décrivez plus précisément le matériau (ex: 'bouteille en plastique', 'canette en aluminium', 'bris de verre')")
                
                elif response.status_code == 422:
                    st.error("⚠️ Format de requête invalide. Vérifiez votre description.")
                else:
                    st.error(f"⚠️ Erreur API: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ API non disponible. Vérifiez que l'API tourne sur http://localhost:8000")
            except Exception as e:
                st.error(f"Erreur: {e}")
        else:
            st.warning("Veuillez entrer une description")