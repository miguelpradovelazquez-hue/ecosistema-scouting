"""
Ecosistema de Scouting y Análisis Físico
=========================================
Flujo completo, sin intervención manual:
    Google Forms -> Google Sheets -> Python/Pandas -> Streamlit

La app lee los resultados desde la URL CSV publicada de Google Sheets,
convierte cada prueba física a puntaje Z, unifica los puntajes en un
solo Índice y muestra el ranking en vivo con el gráfico de radar de
cada participante contra la media del grupo.

Datos faltantes: un participante sin alguna prueba NO se trata como
"promedio" en esa prueba. Su Índice se calcula con las pruebas que sí
tiene, el tablero marca su perfil como incompleto y el radar solo
dibuja las pruebas con dato.

Fuerza sin plataforma (plan B): si un participante no tiene el dato de
plataforma pero sí su masa corporal y su distancia de empuje, la app
estima la fuerza media relativa del CMJ con el método simple de
Samozino/Jiménez-Reyes, validado contra plataforma de fuerzas
(Jiménez-Reyes et al., Int J Sports Physiol Perform 2017; sesgo medio
de 0.9 % en fuerza):

    F_rel (N/kg) = g * (altura_salto / distancia_empuje + 1)

Es una ESTIMACIÓN de fuerza media, no una medición de plataforma: el
tablero etiqueta el método de cada participante y avisa si se mezclan
métodos, porque plataforma y estimación no se comparan directamente.
Lo correcto es usar un solo método para todo el grupo.
"""

import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------
# CONFIGURACIÓN (edita solo esta parte)
# ----------------------------------------------------------------------
# Pega aquí la URL CSV de tu Google Sheet publicado:
# en Sheets ve a Archivo > Compartir > Publicar en la web, elige la
# hoja de respuestas y el formato "Valores separados por comas (.csv)".
# Si lo dejas vacío, la app usa datos_ejemplo.csv para poder probarla.
SHEET_CSV_URL = ""

# La potencia metabólica quedó "por definir" en Classroom, así que
# el proyecto la define operacionalmente (ver el protocolo en casa)
# y la app la calcula desde los datos crudos del formulario. Entra
# al Índice automáticamente cuando al menos 2 participantes tienen
# el dato; con menos datos, el Índice usa las demás pruebas y el
# perfil se marca incompleto, sin rellenar faltantes.
INCLUIR_POTENCIA_METABOLICA = True

# Gravedad para la estimación de fuerza sin plataforma (m/s²).
GRAVEDAD = 9.81

# Pruebas del ecosistema: (columna canónica, etiqueta, menor_es_mejor)
# menor_es_mejor=True significa que un valor más bajo es mejor
# rendimiento (en el 5-10-5 gana el menor tiempo), así que su
# puntaje Z se calcula invertido.
PRUEBAS = [
    ("cmj_cm", "CMJ (cm)", False),
    ("cmj_plataforma", "CMJ plataforma (N/kg)", False),
    ("dinamometria", "Dinamometría (kg)", False),
    ("test_5105", "5-10-5 (s)", True),
    ("potencia_metabolica", "Potencia metabólica (W/kg)", False),
]


# ----------------------------------------------------------------------
# CARGA Y LIMPIEZA DE DATOS
# ----------------------------------------------------------------------
def _normalizar(texto: str) -> str:
    """Pasa a minúsculas y quita acentos para comparar encabezados."""
    texto = unicodedata.normalize("NFKD", str(texto))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return texto.lower().strip()


def mapear_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renombra las columnas del Google Sheet a nombres canónicos.
    Se busca por palabras clave, así el código no se rompe si el
    encabezado del formulario cambia un poco.
    """
    mapa = {}
    for col in df.columns:
        c = _normalizar(col)
        if "nombre" in c or "participante" in c:
            mapa[col] = "nombre"
        elif "plataforma" in c or "n/kg" in c:
            mapa[col] = "cmj_plataforma"
        elif "cmj" in c or "salto" in c:
            mapa[col] = "cmj_cm"
        elif "dinamometr" in c or "agarre" in c or "prension" in c:
            mapa[col] = "dinamometria"
        elif "5-10-5" in c or "5105" in c or "agilidad" in c:
            mapa[col] = "test_5105"
        elif "potencia" in c or "metabol" in c:
            mapa[col] = "potencia_metabolica"
        elif "empuje" in c or "push" in c:
            # Distancia de empuje (cm): solo se usa para estimar la
            # fuerza cuando no hay dato de plataforma.
            mapa[col] = "hpo_cm"
        elif "masa" in c or "peso corporal" in c:
            mapa[col] = "masa_kg"
        elif "latidos" in c or "fc etapa" in c or "frecuencia cardiaca" in c:
            # Chester Step Test: latidos contados en 15 s al final de
            # cada etapa (la app los convierte a lpm). El número de
            # etapa va en el encabezado: "... etapa 1", "... etapa 2".
            for etapa in (1, 2, 3, 4, 5):
                if f"etapa {etapa}" in c or f"etapa{etapa}" in c:
                    mapa[col] = f"latidos15_e{etapa}"
                    break
        elif "escalon" in c:
            mapa[col] = "escalon_cm"
        elif "silla" in c and ("altura" in c or "cm" in c):
            mapa[col] = "silla_cm"
        elif "repeticiones" in c or "sentarse" in c or "sts" in c:
            mapa[col] = "sts_reps"
        elif "talla" in c or "estatura" in c:
            mapa[col] = "talla_cm"
        elif "edad" in c:
            mapa[col] = "edad"
        elif "esfuerzo percibido" in c or "rpe" in c or "borg" in c:
            mapa[col] = "rpe_final"
    return df.rename(columns=mapa)


@st.cache_data(ttl=30)
def cargar_datos(url: str) -> pd.DataFrame:
    """Lee el CSV (del Sheet publicado o el de ejemplo) y lo limpia."""
    df = pd.read_csv(url, dtype=str, keep_default_na=False)
    df = mapear_columnas(df)
    if "nombre" not in df.columns:
        raise ValueError("No se encontró la columna de nombre en los datos.")
    df["nombre"] = df["nombre"].astype(str).str.strip()
    df = df[df["nombre"] != ""]
    # Si alguien envía el formulario dos veces (p. ej. para corregir un
    # dato), se queda su envío más reciente: el último renglón.
    df["_clave"] = df["nombre"].map(_normalizar)
    df = df.drop_duplicates(subset="_clave", keep="last").drop(columns="_clave")
    for canonica, _, _ in PRUEBAS:
        if canonica in df.columns:
            # Acepta decimales con coma ("4,85") y espacios, como los
            # captura la gente en el celular; sin esto pandas los
            # convertiría en NaN y el participante perdería la prueba.
            serie = (
                df[canonica]
                .astype(str)
                .str.strip()
                .str.replace(",", ".", regex=False)
            )
            df[canonica] = pd.to_numeric(serie, errors="coerce")
    # Columnas auxiliares: fuerza estimada (masa, empuje) y potencia
    # metabólica Chester (edad, escalón, latidos por etapa) más el
    # respaldo sit-to-stand (talla, silla, repeticiones).
    for auxiliar in (
        "masa_kg", "hpo_cm", "edad", "escalon_cm", "talla_cm",
        "silla_cm", "sts_reps", "rpe_final",
        "latidos15_e1", "latidos15_e2", "latidos15_e3",
        "latidos15_e4", "latidos15_e5",
    ):
        if auxiliar in df.columns:
            serie = (
                df[auxiliar]
                .astype(str)
                .str.strip()
                .str.replace(",", ".", regex=False)
            )
            df[auxiliar] = pd.to_numeric(serie, errors="coerce")
    df = _completar_fuerza(df)
    df = _completar_potencia(df)
    return df.reset_index(drop=True)


def _completar_fuerza(df: pd.DataFrame) -> pd.DataFrame:
    """
    Etiqueta el método de fuerza de cada participante y, cuando falta
    el dato de plataforma, estima la fuerza media relativa con el
    método de Samozino/Jiménez-Reyes:

        F_rel (N/kg) = g * (altura_salto / distancia_empuje + 1)

    La estimación solo se aplica si hay salto CMJ y distancia de
    empuje válidos (la masa se cancela al expresar la fuerza en
    N/kg, así que no hace falta para el valor relativo; el formulario
    la pide igual porque sirve para la fuerza absoluta en la
    defensa). Nunca sustituye un dato de plataforma ya medido, y el
    método queda registrado en `metodo_fuerza` para que el tablero
    avise si se mezclan métodos.
    """
    if "cmj_plataforma" not in df.columns:
        df["cmj_plataforma"] = np.nan
    df["metodo_fuerza"] = np.where(
        df["cmj_plataforma"].notna(), "Plataforma", "Sin dato"
    )
    puede_estimar = (
        df["cmj_plataforma"].isna()
        & df.get("cmj_cm", pd.Series(np.nan, index=df.index)).notna()
        & df.get("hpo_cm", pd.Series(np.nan, index=df.index)).notna()
    )
    # Guardas de plausibilidad: salto y distancia de empuje en cm.
    if puede_estimar.any():
        salto = df.loc[puede_estimar, "cmj_cm"]
        empuje = df.loc[puede_estimar, "hpo_cm"]
        validos = salto.between(5, 100) & empuje.between(10, 80)
        indices = df.index[puede_estimar][validos]
        df.loc[indices, "cmj_plataforma"] = GRAVEDAD * (
            df.loc[indices, "cmj_cm"] / df.loc[indices, "hpo_cm"] + 1
        )
        df.loc[indices, "metodo_fuerza"] = "Estimada (Samozino)"
    return df


# Chester Step Test: cadencias de las 5 etapas (ciclos/min) y
# equivalente energético del oxígeno (kJ por litro, ACSM).
CHESTER_CADENCIAS = [15, 20, 25, 30, 35]
EQUIVALENTE_O2_KJ_L = 20.9


def _completar_potencia(df: pd.DataFrame) -> pd.DataFrame:
    """
    Potencia metabólica aeróbica máxima estimada (W/kg) con el
    Chester Step Test submáximo (Sykes & Roberts, 2004):

    1. VO2 de cada etapa con la ecuación ACSM de stepping:
       VO2 = 0.2f + 1.33*1.8*h*f + 3.5  (f = ciclos/min, h = m).
    2. Regresión VO2 = a + b*FC con las etapas completadas y
       extrapolación a la FCmáx estimada (220 - edad).
    3. Conversión a potencia metabólica: P = VO2máx * 20.9 / 60.

    El formulario captura latidos contados en 15 s al final de cada
    etapa; aquí se convierten a lpm (×4). Un valor >= 70 se toma
    como lpm ya convertido (reloj/monitor). Se exigen al menos 3
    etapas, pendiente positiva y un VO2máx plausible (15-65);
    el R² de la regresión queda guardado y el tablero avisa si es
    débil (< 0.80). Es una estimación: no se midió el consumo de
    oxígeno ni la contribución anaeróbica.

    Respaldo sit-to-stand 30 s (Alcázar): potencia mecánica
    funcional P_rel = 0.5886 * Δh * repeticiones (W/kg), con
    Δh = 0.5*talla - altura de la silla (m). Se calcula y se
    muestra como respaldo; NO entra al Índice salvo que se active
    USAR_STS_COMO_POTENCIA, y nunca se mezcla con valores Chester
    en la misma variable.
    """
    if "potencia_metabolica" not in df.columns:
        df["potencia_metabolica"] = np.nan
    df["metodo_potencia"] = np.where(
        df["potencia_metabolica"].notna(), "Directa (W/kg)", "Sin dato"
    )
    df["vo2max_estimado"] = np.nan
    df["chester_r2"] = np.nan
    df["potencia_sts"] = np.nan

    for idx, fila in df.iterrows():
        # --- Respaldo STS-30 (mecánica, no entra al Índice) ---
        talla = fila.get("talla_cm", np.nan)
        silla = fila.get("silla_cm", np.nan)
        reps = fila.get("sts_reps", np.nan)
        if pd.notna(talla) and pd.notna(silla) and pd.notna(reps):
            delta_h = 0.5 * (talla / 100) - (silla / 100)
            if 0.05 < delta_h < 0.80 and 1 <= reps <= 60:
                df.at[idx, "potencia_sts"] = 0.5886 * delta_h * reps

        # --- Chester: solo si no hay valor directo ---
        if pd.notna(fila["potencia_metabolica"]):
            continue
        edad = fila.get("edad", np.nan)
        escalon = fila.get("escalon_cm", np.nan)
        if pd.isna(edad) or pd.isna(escalon) or not (5 <= edad <= 100):
            continue
        if not (10 <= escalon <= 35):
            continue
        h_m = escalon / 100
        fcs, vo2s = [], []
        for etapa, cadencia in enumerate(CHESTER_CADENCIAS, start=1):
            conteo = fila.get(f"latidos15_e{etapa}", np.nan)
            if pd.isna(conteo):
                continue
            fc = conteo if conteo >= 70 else conteo * 4
            if not (50 <= fc <= 220):
                continue
            vo2 = 0.2 * cadencia + 1.33 * 1.8 * h_m * cadencia + 3.5
            fcs.append(float(fc))
            vo2s.append(float(vo2))
        if len(fcs) < 3:
            continue
        fcs_np = np.array(fcs)
        vo2s_np = np.array(vo2s)
        pendiente, intercepto = np.polyfit(fcs_np, vo2s_np, 1)
        if pendiente <= 0:
            continue
        prediccion = intercepto + pendiente * fcs_np
        ss_res = float(((vo2s_np - prediccion) ** 2).sum())
        ss_tot = float(((vo2s_np - vo2s_np.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        vo2max = intercepto + pendiente * (220 - edad)
        if not (15 <= vo2max <= 65):
            continue
        df.at[idx, "vo2max_estimado"] = vo2max
        df.at[idx, "chester_r2"] = r2
        df.at[idx, "potencia_metabolica"] = (
            vo2max * EQUIVALENTE_O2_KJ_L / 60
        )
        df.at[idx, "metodo_potencia"] = "Chester (estimada)"
    return df


# ----------------------------------------------------------------------
# PUNTAJES Z E ÍNDICE
# ----------------------------------------------------------------------
def pruebas_activas(df: pd.DataFrame) -> list:
    """Pruebas que entran al Índice según los datos disponibles."""
    activas = []
    for canonica, etiqueta, menor_es_mejor in PRUEBAS:
        if canonica == "potencia_metabolica" and not INCLUIR_POTENCIA_METABOLICA:
            continue
        if canonica in df.columns and df[canonica].notna().sum() >= 2:
            activas.append((canonica, etiqueta, menor_es_mejor))
    return activas


def calcular_puntajes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte cada prueba a puntaje Z:  Z = (valor - media) / desviación.
    En el 5-10-5 se invierte: Z = (media - valor) / desviación, porque
    un menor tiempo es mejor. El Índice es el promedio de los Z, así
    todas las pruebas pesan igual aunque se midan en unidades distintas.
    """
    df = df.copy()
    columnas_z = []
    for canonica, _, menor_es_mejor in pruebas_activas(df):
        media = df[canonica].mean()
        desviacion = df[canonica].std(ddof=0)  # desviación poblacional
        if pd.isna(desviacion) or desviacion == 0:
            df[f"z_{canonica}"] = 0.0
        elif menor_es_mejor:
            df[f"z_{canonica}"] = (media - df[canonica]) / desviacion
        else:
            df[f"z_{canonica}"] = (df[canonica] - media) / desviacion
        columnas_z.append(f"z_{canonica}")

    df["indice"] = df[columnas_z].mean(axis=1, skipna=True)
    # Completitud del perfil: cuántas de las 5 pruebas del ecosistema
    # tiene cada participante, entren o no al Índice. Una prueba sin
    # datos en todo el grupo (p. ej. la dinamometría si no se consiguió
    # el aparato) no puede aportar Z, pero el perfil se marca
    # incompleto igual: la limitación queda visible, no escondida.
    # El Índice promedia solo las pruebas con dato (nunca se rellena
    # un faltante con la media del grupo).
    esperadas = [
        canonica
        for canonica, _, _ in PRUEBAS
        if canonica != "potencia_metabolica" or INCLUIR_POTENCIA_METABOLICA
    ]
    df["n_pruebas"] = df[esperadas].notna().sum(axis=1)
    df["n_activas"] = len(esperadas)
    df["perfil_completo"] = df["n_pruebas"] == df["n_activas"]
    df = df.sort_values("indice", ascending=False).reset_index(drop=True)
    df.insert(0, "posicion", range(1, len(df) + 1))
    return df


# ----------------------------------------------------------------------
# GRÁFICO DE RADAR
# ----------------------------------------------------------------------
def figura_radar(fila: pd.Series, activas: list) -> go.Figure:
    """
    Radar del participante (sus Z) contra la media del grupo (Z = 0).

    Solo se dibujan las pruebas con dato: una prueba faltante no se
    dibuja en 0, porque eso la haría ver como "promedio" cuando en
    realidad no se midió. Las faltantes se nombran en una nota.
    """
    etiquetas = []
    valores = []
    faltantes = []
    for canonica, etiqueta, _ in activas:
        z = fila[f"z_{canonica}"]
        if pd.notna(z):
            etiquetas.append(etiqueta)
            valores.append(float(np.clip(z, -3, 3)))
        else:
            faltantes.append(etiqueta)

    fig = go.Figure()
    if len(valores) >= 2:
        # Cerrar el polígono repitiendo el primer punto
        etiquetas_c = etiquetas + etiquetas[:1]
        valores_c = valores + valores[:1]
        ceros = [0.0] * len(etiquetas_c)
        fig.add_trace(go.Scatterpolar(
            r=ceros, theta=etiquetas_c, fill="toself",
            name="Media del grupo (Z = 0)", line=dict(color="gray", dash="dot"),
        ))
        fig.add_trace(go.Scatterpolar(
            r=valores_c, theta=etiquetas_c, fill="toself",
            name=str(fila["nombre"]), line=dict(color="#1f77b4"),
        ))
    else:
        fig.add_annotation(
            text="Datos insuficientes para dibujar el radar",
            showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
        )
    if faltantes:
        fig.add_annotation(
            text="Sin dato (no se dibuja): " + ", ".join(faltantes),
            showarrow=False, x=0.5, y=-0.08, xref="paper", yref="paper",
            font=dict(color="#b00020", size=12),
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[-3, 3], dtick=1)),
        showlegend=True,
        title=f"Perfil de {fila['nombre']} (Índice {fila['indice']:.2f})",
        height=480,
    )
    return fig


# ----------------------------------------------------------------------
# INTERFAZ
# ----------------------------------------------------------------------
def url_de_datos() -> str:
    """URL del Sheet: primero secrets de Streamlit, luego la constante."""
    try:
        return st.secrets.get("sheet_csv_url", SHEET_CSV_URL)
    except Exception:
        return SHEET_CSV_URL


def main() -> None:
    st.set_page_config(page_title="Ecosistema de Scouting", layout="wide")
    st.title("Ecosistema de Scouting y Análisis Físico")
    st.caption(
        "Google Forms → Google Sheets → Python/Pandas → Streamlit · "
        "Ranking en vivo con puntajes Z"
    )

    url = url_de_datos()
    usando_ejemplo = not url
    if usando_ejemplo:
        url = "datos_ejemplo.csv"
        st.warning(
            "Estás viendo datos de ejemplo. Pega la URL CSV de tu Google "
            "Sheet en SHEET_CSV_URL (app.py) para conectar los datos reales."
        )

    if st.button("Actualizar datos"):
        st.cache_data.clear()
        st.rerun()

    try:
        datos = cargar_datos(url)
    except Exception as error:
        st.error(f"No se pudieron cargar los datos: {error}")
        return

    if len(datos) < 2:
        st.info(
            "Se necesitan al menos 2 participantes para calcular puntajes Z. "
            "Abajo se muestran los valores ya capturados; el ranking y el "
            "radar aparecen en cuanto entre el segundo participante."
        )
        if not datos.empty:
            st.subheader("Valores medidos")
            columnas = ["nombre"] + [
                canonica
                for canonica, _, _ in PRUEBAS
                if canonica in datos.columns and datos[canonica].notna().any()
            ]
            for extra in ("metodo_fuerza", "metodo_potencia", "potencia_sts"):
                if extra in datos.columns and datos[extra].notna().any():
                    columnas.append(extra)
            renombres = {"nombre": "Participante", "metodo_fuerza": "Método fuerza",
                         "metodo_potencia": "Método potencia",
                         "potencia_sts": "Potencia STS (W/kg, respaldo)"}
            renombres.update({c: e for c, e, _ in PRUEBAS})
            tabla = datos[columnas].rename(columns=renombres)
            numericas = [c for c in tabla.columns
                         if c not in ("Participante", "Método fuerza", "Método potencia")]
            st.dataframe(
                tabla.style.format({c: "{:.2f}" for c in numericas}, na_rep="Sin dato"),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "La fuerza (N/kg) puede ser estimada con Samozino/Jiménez-Reyes "
                "desde el CMJ y la distancia de empuje, y la potencia metabólica "
                "estimada con el Chester Step Test; las columnas de método dicen "
                "cuál es cuál. Un dato faltante se muestra como «Sin dato»: nunca "
                "se rellena con un valor inventado."
            )
        return

    activas = pruebas_activas(datos)
    ranking = calcular_puntajes(datos)
    etiquetas = {canonica: etiqueta for canonica, etiqueta, _ in PRUEBAS}

    # Avisos de calidad de datos: perfiles incompletos y métodos de
    # fuerza mezclados. Se muestran antes del ranking para que nadie
    # lea un Índice sin saber con cuántas pruebas se calculó.
    incompletos = ranking[~ranking["perfil_completo"]]
    if not incompletos.empty:
        detalle = "; ".join(
            f"{fila['nombre']}: {int(fila['n_pruebas'])}/{int(fila['n_activas'])} pruebas"
            for _, fila in incompletos.iterrows()
        )
        st.warning(
            "Perfiles incompletos (su Índice promedia solo las pruebas "
            f"con dato): {detalle}."
        )
    if len(ranking) < 4:
        st.info(
            f"Grupo pequeño ({len(ranking)} participantes): con 2 personas "
            "cada Z vale +1 o −1 por construcción, y con 3 el radar ya "
            "distingue perfiles pero sigue siendo una muestra chica. El "
            "ranking es correcto para este grupo; para la defensa conviene "
            "decirlo tal cual y, si se puede, sumar voluntarios con el "
            "mismo protocolo."
        )
    metodos = set(datos.get("metodo_fuerza", pd.Series(dtype=str)).unique())
    if {"Plataforma", "Estimada (Samozino)"} <= metodos:
        st.error(
            "Métodos de fuerza mezclados: unos participantes traen fuerza "
            "de plataforma y otros estimada (Samozino). No se comparan "
            "directamente; usen un solo método para todo el grupo antes "
            "de presentar el ranking."
        )
    elif "Estimada (Samozino)" in metodos:
        st.info(
            "La fuerza (N/kg) de algunos participantes es estimada con "
            "el método de Samozino/Jiménez-Reyes, no medida en "
            "plataforma. La columna «Método fuerza» dice cuál es cuál."
        )
    metodos_potencia = set(
        datos.get("metodo_potencia", pd.Series(dtype=str)).unique()
    )
    if "Chester (estimada)" in metodos_potencia:
        st.info(
            "La potencia metabólica (W/kg) es estimada con el Chester "
            "Step Test submáximo (VO2máx predicho × 20.9/60), no una "
            "medición directa de consumo de oxígeno. La columna "
            "«Método potencia» dice cuál es cuál."
        )
        debiles = ranking[
            ranking.get("chester_r2", pd.Series(np.nan, index=ranking.index))
            .fillna(1)
            < 0.80
        ]
        if not debiles.empty:
            st.warning(
                "Estimación Chester débil (R² < 0.80) en: "
                + ", ".join(debiles["nombre"].astype(str))
                + ". Revisa el conteo de latidos de esas etapas."
            )

    st.subheader("Ranking en vivo")
    tabla_ranking = ranking[["posicion", "nombre", "indice"]].copy()
    for canonica, etiqueta, _ in activas:
        tabla_ranking[etiqueta] = ranking[f"z_{canonica}"]
    tabla_ranking["Pruebas"] = (
        ranking["n_pruebas"].astype(int).astype(str)
        + "/"
        + ranking["n_activas"].astype(int).astype(str)
    )
    tabla_ranking = tabla_ranking.rename(
        columns={"posicion": "Posición", "nombre": "Participante", "indice": "Índice"}
    )
    st.dataframe(
        tabla_ranking.style.format(
            {c: "{:.2f}" for c in tabla_ranking.columns if c not in ("Posición", "Participante", "Pruebas")},
            na_rep="Sin dato",
        ),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Valores medidos")
    # Todas las pruebas del ecosistema, también las que aún no entran
    # al Índice: una columna en «Sin dato» muestra la limitación en
    # vez de esconderla.
    columnas_valores = ["nombre"] + [
        c for c, _, _ in PRUEBAS if c in ranking.columns
    ]
    if "metodo_fuerza" in ranking.columns:
        columnas_valores.append("metodo_fuerza")
    if "metodo_potencia" in ranking.columns:
        columnas_valores.append("metodo_potencia")
    if "potencia_sts" in ranking.columns and ranking["potencia_sts"].notna().any():
        columnas_valores.append("potencia_sts")
    tabla_valores = ranking[columnas_valores].rename(
        columns={
            "nombre": "Participante",
            "metodo_fuerza": "Método fuerza",
            "metodo_potencia": "Método potencia",
            "potencia_sts": "Respaldo STS-30 (W/kg)",
            **etiquetas,
        }
    )
    st.dataframe(tabla_valores, use_container_width=True, hide_index=True)

    st.subheader("Ficha de evaluación por participante")
    elegido = st.selectbox("Participante", ranking["nombre"].tolist())
    fila = ranking[ranking["nombre"] == elegido].iloc[0]
    col_radar, col_tabla = st.columns([3, 2])
    with col_radar:
        st.plotly_chart(figura_radar(fila, activas), use_container_width=True)
    with col_tabla:
        comparacion = pd.DataFrame({
            "Prueba": [etiqueta for _, etiqueta, _ in activas],
            "Valor": [fila[c] for c, _, _ in activas],
            "Media del grupo": [datos[c].mean() for c, _, _ in activas],
            "Puntaje Z": [fila[f"z_{c}"] for c, _, _ in activas],
        })
        st.dataframe(
            comparacion.style.format(
                {"Valor": "{:.2f}", "Media del grupo": "{:.2f}", "Puntaje Z": "{:.2f}"},
                na_rep="Sin dato",
            ),
            use_container_width=True, hide_index=True,
        )
        st.metric("Índice general", f"{fila['indice']:.2f}", f"Posición {int(fila['posicion'])} de {len(ranking)}")
        st.caption(
            f"Perfil calculado con {int(fila['n_pruebas'])} de "
            f"{int(fila['n_activas'])} pruebas"
            + ("" if fila["perfil_completo"] else " — perfil incompleto")
            + f". Método de fuerza: {fila.get('metodo_fuerza', 'Sin dato')}."
        )

    with st.expander("¿Cómo se calcula el Índice? (para la defensa teórica)"):
        st.markdown(
            """
            Cada prueba se mide en una unidad distinta (cm, N/kg, kg, segundos),
            así que no se pueden promediar directamente. Por eso cada resultado
            se convierte a **puntaje Z**:

            `Z = (valor − media del grupo) / desviación estándar`

            Un Z de 0 significa "igual que la media", +1 es una desviación por
            encima y −1 una por debajo. En la prueba **5-10-5** un menor tiempo
            es mejor, así que su Z se invierte: `Z = (media − valor) / desviación`.

            El **Índice** es el promedio de los puntajes Z de todas las pruebas,
            de modo que cada prueba pesa lo mismo en el perfil del participante.
            El gráfico de radar dibuja esos Z contra la media del grupo (Z = 0).

            **Datos faltantes.** Si a un participante le falta una prueba, esa
            prueba no cuenta como promedio ni se rellena: su Índice se calcula
            con las pruebas que sí tiene, el ranking muestra cuántas pruebas
            trae (p. ej. 3/4) y el radar solo dibuja las pruebas medidas. Así
            nadie gana ni pierde puntos por un dato que no existe.

            **Fuerza sin plataforma (estimación).** Cuando no hay acceso a la
            plataforma, la fuerza media relativa del CMJ se puede estimar con
            el método simple de Samozino, adaptado al CMJ por Jiménez-Reyes
            et al. (2017) y validado contra plataforma de fuerzas (sesgo
            medio de 0.9 % en fuerza, r = 0.985–0.991):

            `F_rel (N/kg) = 9.81 × (altura del salto / distancia de empuje + 1)`

            La distancia de empuje es cuánto sube la cadera desde el punto
            más bajo del contramovimiento hasta el despegue. Es una
            estimación de fuerza media, no una medición de plataforma: por
            eso el tablero etiqueta el método de cada participante y avisa
            si se mezclan métodos, porque un valor de plataforma y uno
            estimado no se comparan directamente. La regla es usar un
            solo método para todos los participantes.

            **Potencia metabólica (estimación Chester).** Classroom la
            dejó «por definir», así que se define operacionalmente como
            la potencia metabólica aeróbica máxima estimada: con el
            Chester Step Test submáximo se predice el VO2máx (VO2 de
            cada etapa con la ecuación ACSM de stepping, regresión
            contra la frecuencia cardiaca y extrapolación a la FCmáx
            estimada 220 − edad) y se convierte con el equivalente
            energético del oxígeno: `P (W/kg) = VO2máx × 20.9 / 60`.
            No se midió el consumo de oxígeno ni la contribución
            anaeróbica; por eso el tablero la etiqueta como estimada.
            El respaldo sit-to-stand de 30 s (Alcázar) estima potencia
            mecánica funcional y se muestra aparte, sin mezclarse con
            los valores Chester en la misma variable.

            **Limitaciones honestas (grupo pequeño y fuerza estimada).**
            La fuerza estimada se calcula desde la altura del salto, así
            que correlaciona fuerte con el CMJ en cm: no es una medición
            independiente, aporta la distancia de empuje de cada quien.
            Por eso el análisis incluye una comprobación de sensibilidad:
            el ranking se calcula también sin la fuerza estimada y se
            reporta si el orden cambia. Y con 2 o 3 participantes los Z
            describen solo a este grupo (con 2 personas valen ±1): el
            Índice ordena perfiles dentro del grupo evaluado, no contra
            una población externa.
            """
        )
        # Comprobación de sensibilidad: Índice sin la fuerza (plataforma
        # o estimada), para mostrar en la defensa si el orden depende
        # de esa prueba derivada del salto.
        columnas_sin_fuerza = [
            f"z_{c}" for c, _, _ in activas if c != "cmj_plataforma"
        ]
        if columnas_sin_fuerza and "z_cmj_plataforma" in ranking.columns:
            sensibilidad = ranking[["nombre", "indice"]].copy()
            sensibilidad["indice_sin_fuerza"] = ranking[
                columnas_sin_fuerza
            ].mean(axis=1, skipna=True)
            orden_con = sensibilidad.sort_values(
                "indice", ascending=False
            )["nombre"].tolist()
            orden_sin = sensibilidad.sort_values(
                "indice_sin_fuerza", ascending=False
            )["nombre"].tolist()
            st.markdown(
                "**Sensibilidad sin la fuerza:** el orden del ranking "
                + (
                    "no cambia"
                    if orden_con == orden_sin
                    else "cambia: " + " > ".join(orden_sin)
                )
                + " al excluir la prueba de fuerza del Índice."
            )
            st.dataframe(
                sensibilidad.rename(
                    columns={
                        "nombre": "Participante",
                        "indice": "Índice (todas)",
                        "indice_sin_fuerza": "Índice sin fuerza",
                    }
                ).style.format(
                    {"Índice (todas)": "{:.2f}", "Índice sin fuerza": "{:.2f}"}
                ),
                use_container_width=True, hide_index=True,
            )


if __name__ == "__main__":
    main()
