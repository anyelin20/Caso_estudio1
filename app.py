from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Water Consumption Prediction Dashboard",
    page_icon="💧",
    layout="wide",
)

with open("assets/styles.css", "r", encoding="utf-8") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

st.title("💧 Water Consumption Prediction Dashboard")
st.markdown(
    """
    <div class="small-muted">
    Versión Streamlit (plantilla). Acá vas a poder conectar tu dataset real y tus módulos
    de series temporales (por ejemplo <code>time_series.py</code>) cuando me pases los documentos.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### ¿Qué incluye esta plantilla?")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">EDA</div>
          <div class="card-sub">Calidad de datos y estadísticas</div>
          <div class="card-metric">✔</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">Model Performance</div>
          <div class="card-sub">Métricas y validación</div>
          <div class="card-metric">✔</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">Predictions</div>
          <div class="card-sub">Pronóstico y alertas</div>
          <div class="card-metric">✔</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    **Cómo usar:**
    1) Corré el app: `streamlit run app.py`  
    2) Abrí las páginas en el menú de la izquierda: **EDA**, **Model Performance**, **Predictions**  
    3) Después conectamos tus cálculos reales (CSV + modelos) en `utils/data.py` y en cada página.
    """
)
