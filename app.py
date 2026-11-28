import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

st.set_page_config(page_title="Prevención de Ausentismo", layout="wide")
st.title("🏥 Prevención de Ausentismo y Cancelaciones · Salud Integral")

st.sidebar.header("Navegación del Taller")
opcion = st.sidebar.radio("Selecciona un Módulo:", [
    "1. Monitor de Citas en Vivo",
    "2. Simulador de Agendamiento (Riesgo de Inasistencia)"
])

# Reglas de decisión sobre el riesgo promedio de los 3 modelos (ajústalas a la tasa real de inasistencia)
UMBRAL_ALTO = 0.50
UMBRAL_MEDIO = 0.30

# Conexión a Neon con DATABASE_URL_ESTUDIANTE
DATABASE_URL_ESTUDIANTE = os.getenv("DATABASE_URL_ESTUDIANTE")

@st.cache_resource
def get_engine():
    if not DATABASE_URL_ESTUDIANTE:
        return None
    url = DATABASE_URL_ESTUDIANTE
    # Forzar el driver psycopg2, sea cual sea el prefijo que venga en el .env
    for prefijo in ("postgresql+psycopg://", "postgresql+psycopg2://", "postgresql://", "postgres://"):
        if url.startswith(prefijo):
            url = "postgresql+psycopg2://" + url[len(prefijo):]
            break
    return create_engine(url)

@st.cache_resource
def cargar_modelos():
    return {
        "KNN": joblib.load("modelo_knn.joblib"),
        "SVC": joblib.load("modelo_svc.joblib"),
        "ExtraTrees": joblib.load("modelo_extratrees.joblib"),
    }

engine = get_engine()

if opcion == "1. Monitor de Citas en Vivo":
    st.subheader("📊 Citas Registradas en el Sistema")
    if engine:
        with engine.connect() as conn:
            df = pd.read_sql("SELECT id_cita, fecha_hora, dias_anticipacion, es_telemedicina, estado, costo_total FROM citas LIMIT 10;", conn)
        st.dataframe(df)
    else:
        st.error("DATABASE_URL_ESTUDIANTE no configurada.")

elif opcion == "2. Simulador de Agendamiento (Riesgo de Inasistencia)":
    st.subheader("📞 Simulador de Agendamiento para Recepción")

    archivos = ["modelo_knn.joblib", "modelo_svc.joblib", "modelo_extratrees.joblib", "tarifas_especialidad.joblib"]
    faltan = [a for a in archivos if not os.path.exists(a)]
    if faltan:
        st.error("Faltan archivos: " + ", ".join(faltan) + ". Ejecuta primero la Actividad 5.1.")
        st.stop()

    modelos = cargar_modelos()
    tarifas = joblib.load("tarifas_especialidad.joblib")
    prep = modelos["ExtraTrees"].named_steps["prep"]
    sedes = list(prep.named_transformers_["cat"].categories_[0])
    dias = {"Lunes": 0, "Martes": 1, "Miércoles": 2, "Jueves": 3, "Viernes": 4, "Sábado": 5, "Domingo": 6}

    col1, col2 = st.columns(2)
    with col1:
        especialidad = st.selectbox("Especialidad:", sorted(tarifas.keys()))
        sede = st.selectbox("Sede:", sedes)
        dia = st.selectbox("Día de la semana:", list(dias.keys()))
        hora = st.slider("Hora de la cita (formato 24h):", min_value=6, max_value=20, value=10)
    with col2:
        anticipacion = st.slider("Días de anticipación:", min_value=0, max_value=90, value=15)
        edad = st.number_input("Edad del paciente:", min_value=0, max_value=110, value=35)
        estrato = st.selectbox("Estrato socioeconómico:", [1, 2, 3, 4, 5, 6])
        telemedicina = st.checkbox("¿Es consulta por telemedicina?")

    if st.button("Estimar riesgo de inasistencia"):
        X_nuevo = pd.DataFrame([{
            "dias_anticipacion": anticipacion,
            "es_telemedicina": int(telemedicina),
            "hora_cita": hora,
            "estrato": estrato,
            "edad": edad,
            "tarifa_base": tarifas[especialidad],
            "sede": sede,
            "dia_semana": dias[dia],
        }])
        X_nuevo = X_nuevo[list(modelos["ExtraTrees"].feature_names_in_)]

        probs = {nombre: float(m.predict_proba(X_nuevo)[0][1]) for nombre, m in modelos.items()}
        riesgo = float(np.mean(list(probs.values())))
        p_knn = probs["KNN"]
        p_svc = probs["SVC"]
        p_et = probs["ExtraTrees"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("KNN", f"{p_knn:.1%}")
        c2.metric("SVC", f"{p_svc:.1%}")
        c3.metric("ExtraTrees", f"{p_et:.1%}")
        c4.metric("Riesgo promedio", f"{riesgo:.1%}")

        if riesgo >= UMBRAL_ALTO:
            st.error("🔴 Riesgo ALTO de inasistencia")
            st.write("Acción recomendada: confirmación telefónica 24 horas antes de la cita y evaluar sobreagendamiento (overbooking) en este horario.")
        elif riesgo >= UMBRAL_MEDIO:
            st.warning("🟠 Riesgo MEDIO de inasistencia")
            st.write("Acción recomendada: recordatorio automático (SMS o WhatsApp) 24 horas antes y ofrecer reprogramación fácil.")
        else:
            st.success("🟢 Riesgo BAJO de inasistencia")
            st.write("Acción recomendada: recordatorio estándar, sin acciones adicionales.")

        st.caption("Tarifa base considerada: $" + format(tarifas[especialidad], ",.0f"))
