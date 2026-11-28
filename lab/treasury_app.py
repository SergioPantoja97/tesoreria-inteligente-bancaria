"""Executive demo for a Colombian bank treasury-dispatch forecasting product."""
from datetime import date, timedelta
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from lab.treasury import (
    AGENCIES,
    generate_dispatch_data,
    forecast,
    prepare_layers,
    train_forecaster,
)

st.set_page_config(
    page_title="EfectIA | Tesorería inteligente",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink:#142c3d; --muted:#607485; --teal:#10b9a2; --blue:#3a7af7; }
    html, body, [data-testid="stAppViewContainer"] { font-family:'Segoe UI',sans-serif; }
    [data-testid="stAppViewContainer"] { background:#f4f7fa; }
    .block-container { max-width:1420px; padding-top:1.55rem; padding-bottom:3rem; }
    [data-testid="stSidebar"] { background:#102b3b; }
    [data-testid="stSidebar"] * { color:#e7f2f6; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#d5e6ed; font-weight:650; }
    [data-testid="stMetric"] { background:#fff; border:1px solid #e3ebf0; border-radius:16px; padding:16px 18px; box-shadow:0 6px 20px #173a4b08; }
    [data-testid="stMetricLabel"] { color:#657b89; font-size:.84rem; }
    [data-testid="stMetricValue"] { color:#142c3d; font-family:'Segoe UI',sans-serif; font-size:1.7rem; }
    h1,h2,h3 { color:var(--ink); font-family:'Segoe UI',sans-serif; letter-spacing:-.035em; }
    .hero { border-radius:24px; padding:34px 38px; margin:4px 0 22px; color:#fff; background:radial-gradient(circle at 88% 18%,#1d827a 0,#123d51 30%,#102b3b 76%); box-shadow:0 18px 40px #102b3b24; }
    .hero .eyebrow { color:#72e0ce; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero h1 { color:#fff; font-size:2.5rem; margin:.42rem 0 .45rem; }
    .hero p { color:#d9e8ed; max-width:850px; line-height:1.65; font-size:1.03rem; margin:0; }
    .pill { display:inline-block; padding:6px 11px; border:1px solid #ffffff3c; background:#ffffff13; border-radius:99px; color:#e6f4f5; font-size:.77rem; margin:0 5px 0 0; }
    .section-label { color:#108e81; text-transform:uppercase; letter-spacing:.12em; font-weight:800; font-size:.72rem; }
    .layer-card { background:#fff; border:1px solid #e2ebef; border-radius:16px; padding:20px; min-height:150px; box-shadow:0 5px 20px #173a4b08; }
    .layer-card h3 { margin:.15rem 0 .5rem; font-size:1.15rem; }
    .layer-card p { color:#607485; line-height:1.55; margin:0; font-size:.91rem; }
    .pitch-card { background:#fff; border:1px solid #e2ebef; border-left:4px solid #10b9a2; border-radius:12px; padding:17px 19px; margin:10px 0; }
    .pitch-card strong { color:#108e81; }
    .fineprint { color:#708390; font-size:.8rem; border-top:1px solid #dfe8ed; padding-top:13px; margin-top:26px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def demo_layers():
    return prepare_layers(generate_dispatch_data())


@st.cache_resource(show_spinner="Entrenando y validando con datos históricos…")
def fitted_forecaster(gold):
    return train_forecaster(gold)


@st.cache_data(show_spinner=False)
def demo_csv():
    path = APP_ROOT / "data" / "efectia_demo_tesoreria.csv"
    return path.read_bytes()


def cop(value):
    return f"{value:,.0f} COP".replace(",", ".")


st.sidebar.image(str(APP_ROOT / "assets" / "efectia_logo.svg"), use_container_width=True)
st.sidebar.caption("Inteligencia para anticipar y optimizar el efectivo")
st.sidebar.caption("TESORERÍA INTELIGENTE · COLOMBIA")
st.sidebar.markdown("---")
st.sidebar.markdown("### Configura la demostración")
uploaded = st.sidebar.file_uploader("Cargar histórico CSV", type=["csv"])
st.sidebar.caption("Columnas mínimas: fecha, agencia, municipio, departamento y dinero_despachado_cop.")
st.sidebar.download_button(
    "Descargar CSV de demostración",
    data=demo_csv(),
    file_name="efectia_demo_tesoreria.csv",
    mime="text/csv",
)
if uploaded is None:
    layers = demo_layers()
    st.sidebar.success("Modo demo · datos 100% sintéticos")
else:
    try:
        uploaded.seek(0)
        raw_upload = pd.read_csv(uploaded)
        layers = prepare_layers(raw_upload)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.sidebar.error(f"No se pudo preparar el archivo: {error}")
        st.stop()
    st.sidebar.info("CSV cargado. Valida permisos y calidad antes de usar datos reales.")

try:
    fitted = fitted_forecaster(layers["gold"])
except ValueError as error:
    st.error(f"No se puede entrenar el pronóstico: {error}")
    st.stop()

agencies = layers["silver"][
    ["agency_id", "agency_name", "municipality", "department", "market_weekday"]
].drop_duplicates("agency_id").sort_values("agency_name")
agency_options = agencies["agency_id"].tolist()
agency_labels = {
    row.agency_id: f"{row.agency_name} · {row.municipality}"
    for row in agencies.itertuples(index=False)
}
selected_ids = st.sidebar.multiselect(
    "Agencias para pronosticar",
    options=agency_options,
    default=agency_options[: min(3, len(agency_options))],
    format_func=lambda value: agency_labels[value],
)
forecast_start = st.sidebar.date_input(
    "Fecha inicial",
    value=date.today() + timedelta(days=1),
    min_value=date.today(),
    max_value=date.today() + timedelta(days=365),
)
horizon = st.sidebar.slider("Días a proyectar", min_value=1, max_value=30, value=14)
plan_adjustment = st.sidebar.slider(
    "Ajuste del plan manual simulado (%)", min_value=-40, max_value=50, value=-10, step=5
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">EfectIA · Inteligencia para anticipar y optimizar el efectivo</div>
      <h1>Anticipa el efectivo.<br>Despacha con criterio.</h1>
      <p>Pronósticos diarios de dinero para operaciones de tesorería por agencia, con señales de mercado local, quincena, primas y fechas especiales de Colombia.</p>
      <div style="margin-top:19px"><span class="pill">Machine learning</span><span class="pill">Calendario colombiano</span><span class="pill">CRISP-DM + Medallion</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "PROTOTIPO COMERCIAL · La información precargada es sintética y solo demuestra el flujo analítico."
)
overview, method, pitch = st.tabs(
    ["📈 Pronóstico de tesorería", "🧱 CRISP-DM + Medallion", "🎙️ Pitch de 5 minutos"]
)

with overview:
    if not selected_ids:
        st.warning("Selecciona al menos una agencia en el panel lateral para ver el pronóstico.")
        st.stop()
    selected_agencies = agencies[agencies["agency_id"].isin(selected_ids)]
    forecast_dates = [
        forecast_start + timedelta(days=offset) for offset in range(horizon)
    ]
    forecast_frame = forecast(fitted["model"], selected_agencies, forecast_dates)
    daily = forecast_frame.groupby("date", as_index=False)["forecast_cop"].sum()
    total_forecast = float(daily["forecast_cop"].sum())
    planned = total_forecast * (1 + plan_adjustment / 100)
    difference = planned - total_forecast
    special_days = int(
        forecast_frame.loc[forecast_frame["events"] != "Día ordinario", "date"].nunique()
    )
    mae = fitted["metrics"]["mae_cop"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Efectivo recomendado", cop(total_forecast), f"{horizon} días · {len(selected_ids)} agencias")
    k2.metric("Plan manual simulado", cop(planned), f"{plan_adjustment:+d}% frente al pronóstico")
    k3.metric(
        "Brecha estimada",
        cop(abs(difference)),
        "Posible faltante" if difference < 0 else "Posible exceso",
        delta_color="inverse" if difference < 0 else "normal",
    )
    k4.metric("Días con evento", str(special_days), "Mercados, primas, quincena y festivos")

    left, right = st.columns([1.7, 1])
    with left:
        st.markdown('<div class="section-label">Vista de liquidez</div>', unsafe_allow_html=True)
        st.subheader("Despacho recomendado por día")
        daily["Plan manual simulado"] = daily["forecast_cop"] * (1 + plan_adjustment / 100)
        daily["Pronóstico del modelo"] = daily["forecast_cop"]
        chart = px.line(
            daily,
            x="date",
            y=["Pronóstico del modelo", "Plan manual simulado"],
            color_discrete_sequence=["#10b9a2", "#98aab5"],
            markers=True,
        )
        chart.update_layout(
            height=370,
            margin=dict(l=5, r=10, t=15, b=5),
            legend_title_text="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            yaxis_title="COP",
            xaxis_title="",
            hovermode="x unified",
        )
        chart.update_yaxes(tickformat=",.0f", gridcolor="#edf1f4")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.markdown('<div class="section-label">Calidad del pronóstico</div>', unsafe_allow_html=True)
        st.subheader("Validación temporal")
        st.metric("Error absoluto medio", cop(mae), f"Validación: {fitted['metrics']['validation_days']} días")
        st.metric("WAPE histórico", f"{fitted['metrics']['wape_pct']:.1f}%")
        comparison = fitted["metrics"]["improvement_vs_naive_pct"]
        st.metric(
            "Cambio vs. línea base",
            f"{comparison:+.1f}%",
            "Error histórico frente a mediana por día/agencia",
            delta_color="normal",
        )
        st.caption(
            f"Validación separada en el tiempo desde {fitted['metrics']['cutoff_date']}. "
            "El error en COP es retrospectivo, no una garantía de desempeño futuro."
        )

    st.markdown('<div class="section-label">Detalle operativo</div>', unsafe_allow_html=True)
    st.subheader("¿Qué agencias concentran el despacho?")
    agency_totals = (
        forecast_frame.groupby(
            ["agency_id", "agency_name", "municipality"], as_index=False
        )["forecast_cop"]
        .sum()
        .rename(columns={"forecast_cop": "Efectivo recomendado (COP)"})
    )
    agency_totals["Plan manual simulado (COP)"] = (
        agency_totals["Efectivo recomendado (COP)"] * (1 + plan_adjustment / 100)
    )
    agency_totals["Brecha plan - modelo (COP)"] = (
        agency_totals["Plan manual simulado (COP)"]
        - agency_totals["Efectivo recomendado (COP)"]
    )
    st.dataframe(
        agency_totals.style.format(
            {
                "Efectivo recomendado (COP)": "{:,.0f}",
                "Plan manual simulado (COP)": "{:,.0f}",
                "Brecha plan - modelo (COP)": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    event_detail = forecast_frame[forecast_frame["events"] != "Día ordinario"][
        ["date", "agency_name", "municipality", "forecast_cop", "events"]
    ].rename(
        columns={
            "date": "Fecha",
            "agency_name": "Agencia",
            "municipality": "Municipio",
            "forecast_cop": "Pronóstico (COP)",
            "events": "Señales del calendario",
        }
    )
    with st.expander("Revisar días especiales considerados"):
        if event_detail.empty:
            st.info("No hay eventos configurados en este horizonte.")
        else:
            st.dataframe(
                event_detail.style.format({"Pronóstico (COP)": "{:,.0f}"}),
                use_container_width=True,
                hide_index=True,
            )
    st.caption(
        f"El MAE de validación fue {cop(mae)} por fila agencia-día; la banda orientativa del 90% "
        f"de errores absolutos fue ±{cop(fitted['metrics']['error_band_90_cop'])}. "
        "Es una referencia empírica y no un intervalo probabilístico garantizado."
    )

with method:
    st.markdown('<div class="section-label">Del problema bancario a una decisión trazable</div>', unsafe_allow_html=True)
    st.header("CRISP-DM organiza el proyecto; Medallion ordena los datos.")
    stages = [
        ("01 · Entendimiento del negocio", "Reducir excesos y faltantes de efectivo en agencias; definir costo, nivel de servicio y horizonte con Tesorería."),
        ("02 · Entendimiento de los datos", "Medir historia por agencia-día, faltantes, duplicados, cobertura temporal y calendario local autorizado."),
        ("03 · Preparación de los datos", "Bronze conserva la carga; Silver normaliza fechas, montos y agencias; Gold agrega señales de calendario para el modelo."),
        ("04 · Modelado", "Regresión Random Forest para estimar COP despachados por agencia y fecha con variables operativas y calendáricas."),
        ("05 · Evaluación", "Prueba temporal fuera de muestra: MAE, RMSE y WAPE, comparados con una línea base por agencia y día de semana."),
        ("06 · Despliegue", "Piloto supervisado, recomendación revisada por Tesorería y registro de despacho real para aprender del error."),
    ]
    for row in range(0, len(stages), 3):
        cols = st.columns(3)
        for col, (title, body) in zip(cols, stages[row : row + 3]):
            with col:
                st.markdown(
                    f'<div class="layer-card"><h3>{title}</h3><p>{body}</p></div>',
                    unsafe_allow_html=True,
                )
    st.markdown("### Arquitectura Medallion")
    layer_cols = st.columns(3)
    for col, title, body in zip(
        layer_cols,
        ["🥉 Bronze · aterrizaje", "🥈 Silver · confianza", "🥇 Gold · decisión"],
        [
            "Carga original con fuente y momento de ingestión. No sustituye una política segura de retención.",
            "Tipos y dominios validados; filas inválidas y duplicadas se contabilizan. La limpieza queda visible.",
            "Agencia-día enriquecida con pagos, primas, Día de la Madre y día de mercado configurable.",
        ],
    ):
        with col:
            st.markdown(
                f'<div class="layer-card"><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )
    quality = layers["quality"]
    st.markdown("### Preparación ejecutada en esta sesión")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Bronze · filas recibidas", f"{quality['bronze_rows']:,}")
    q2.metric("Silver · filas válidas", f"{quality['silver_rows']:,}")
    q3.metric("Filas inválidas", f"{quality['invalid_rows']:,}")
    q4.metric("Duplicados descartados", f"{quality['duplicate_rows']:,}")
    st.caption(
        f"Agencias: {quality['agencies']} · Cobertura: {quality['date_min']} a {quality['date_max']}. "
        "Los sábados de mercado son supuestos configurables por agencia, no una afirmación de calendario oficial."
    )
    with st.expander("Vista de las capas de datos"):
        selected_layer = st.radio(
            "Capa", ["Bronze", "Silver", "Gold"], horizontal=True, key="layer_selection"
        )
        frame = layers[selected_layer.lower()]
        st.dataframe(frame.head(20), use_container_width=True, hide_index=True)
with pitch:
    st.markdown('<div class="section-label">Narrativa comercial · 5 minutos</div>', unsafe_allow_html=True)
    st.header("EfectIA: efectivo donde hace falta, cuando hace falta")
    st.info(
        "Guion para presentar a una entidad financiera. Reemplaza los campos entre corchetes "
        "con cifras verificadas del banco antes de usarlo externamente."
    )
    sections = [
        (
            "0:00–0:45 · El problema",
            "Cada día, una entidad financiera decide cuánto efectivo enviar a cada agencia. "
            "Si despacha de más, inmoviliza liquidez y asume costos de custodia y transporte. "
            "Si despacha de menos, pone en riesgo la continuidad del servicio y la experiencia "
            "del cliente. Hoy esa decisión suele depender de promedios, hojas de cálculo y "
            "conocimiento que no siempre llega a tiempo a cada oficina.",
        ),
        (
            "0:45–1:35 · Por qué Colombia exige contexto",
            "La demanda no se comporta igual en todas las plazas. En un municipio donde el "
            "sábado es día de mercado puede aumentar el movimiento de efectivo. También "
            "influyen las quincenas, el pago de primas en junio y diciembre, el Día de la Madre, "
            "los festivos y las dinámicas locales. Una proyección nacional promedio puede "
            "pasar por alto justamente los días y las agencias donde más importa anticiparse.",
        ),
        (
            "1:35–2:30 · La solución",
            "EfectIA estima el dinero que se despachará por agencia y por día. Combina "
            "el historial operativo con variables de calendario y características de cada "
            "municipio. La pantalla compara el despacho recomendado con el plan actual, "
            "muestra brechas por oficina y hace visibles los días especiales que explican "
            "la previsión. No reemplaza al equipo: entrega una recomendación trazable para "
            "que Tesorería la revise y decida.",
        ),
        (
            "2:30–3:25 · Cómo se construye con confianza",
            "Trabajamos con CRISP-DM: definimos primero el objetivo de negocio, entendemos "
            "la historia, preparamos datos, modelamos, evaluamos y solo después desplegamos. "
            "La arquitectura Medallion separa Bronze, Silver y Gold para conservar "
            "trazabilidad, controlar calidad y preparar señales listas para el pronóstico. "
            "La evaluación se hace sobre fechas futuras no usadas en entrenamiento y se "
            "compara con una línea base sencilla.",
        ),
        (
            "3:25–4:15 · Valor y piloto",
            "El valor no se promete con una cifra inventada. Se mide con el banco: error de "
            "pronóstico en pesos, faltantes, excedentes, frecuencia de despachos urgentes "
            "y costo logístico. Proponemos un piloto en [número] agencias durante "
            "[duración], con revisión humana y comparación contra el proceso vigente. "
            "Éxito significa mejorar los indicadores acordados sin comprometer disponibilidad, "
            "seguridad ni cumplimiento.",
        ),
        (
            "4:15–5:00 · Cierre",
            "Nuestra propuesta es convertir datos históricos y conocimiento local en una "
            "decisión diaria más anticipada y medible. El siguiente paso es seleccionar "
            "[agencias piloto], validar calidad y permisos de los datos, acordar indicadores "
            "con Tesorería y ejecutar una prueba controlada. EfectIA ayuda a mover "
            "el efectivo necesario —no más del necesario— a la agencia correcta y en el "
            "momento oportuno. Gracias.",
        ),
    ]
    for title, body in sections:
        st.markdown(
            f'<div class="pitch-card"><strong>{title}</strong><p style="margin:.5rem 0 0;color:#435b6b;line-height:1.65">{body}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="fineprint">EfectIA es un prototipo de demostración, no un sistema de decisión financiera listo para producción. La data precargada es sintética. Las fechas locales de mercado deben validarse con cada agencia. No cargar información personal, credenciales ni datos bancarios identificables en una demo pública.</div>',
    unsafe_allow_html=True,
)
