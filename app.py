import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from io import BytesIO


# ============================================================
# CONFIGURACION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Procesador de Matriz Forecast",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Procesador de matriz semanal con forecast")
st.write(
    "Carga tu archivo Excel, procesa las columnas semanales y descarga la matriz final con forecast."
)


# ============================================================
# FUNCIONES DEL PROCESO
# ============================================================

def detectar_formato_week(columna):
    """
    Detecta si la columna semanal tiene formato:
    - Week_01_2025
    - Week_2025_01
    """
    partes = str(columna).split("_")

    if len(partes) != 3 or partes[0] != "Week":
        raise ValueError(f"Formato invalido en columna semanal: {columna}")

    parte_1 = partes[1]

    if len(parte_1) == 4:
        return "year_week"   # Week_2025_01
    else:
        return "week_year"   # Week_01_2025


def extraer_week_year(columna):
    """
    Extrae Week y Year desde columnas tipo:
    - Week_01_2025
    - Week_2025_01
    """
    partes = str(columna).split("_")

    if len(partes) != 3 or partes[0] != "Week":
        raise ValueError(f"Formato invalido en columna semanal: {columna}")

    parte_1 = partes[1]
    parte_2 = partes[2]

    if len(parte_1) == 4:
        year = int(parte_1)
        week = int(parte_2)
    else:
        week = int(parte_1)
        year = int(parte_2)

    return week, year


def construir_nombre_week(year, week, formato_salida):
    """
    Construye el nombre de la columna semanal final,
    respetando el formato detectado en el archivo cargado.
    """
    if formato_salida == "year_week":
        return f"Week_{int(year)}_{str(int(week)).zfill(2)}"
    else:
        return f"Week_{str(int(week)).zfill(2)}_{int(year)}"


def ordenar_columnas_resultado(df_resultado):
    """
    Ordena las columnas semanales cronologicamente.

    Evita este orden incorrecto:
    Week_01_2025, Week_01_2026, Week_02_2025, Week_02_2026...

    Y fuerza este orden correcto:
    Week_01_2025, Week_02_2025, ..., Week_52_2025,
    Week_01_2026, Week_02_2026, ...
    """
    columnas_no_week = [
        col for col in df_resultado.columns
        if not str(col).startswith("Week_")
    ]

    columnas_week = [
        col for col in df_resultado.columns
        if str(col).startswith("Week_")
    ]

    def clave_orden(col):
        week, year = extraer_week_year(col)
        return year, week

    columnas_week_ordenadas = sorted(columnas_week, key=clave_orden)

    return df_resultado[columnas_no_week + columnas_week_ordenadas]


def preparar_base_larga(df):
    """
    Convierte la base de formato ancho a formato largo.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "Original_Index" in df.columns:
        df = df.drop(columns=["Original_Index"])

    df.insert(0, "Original_Index", df.index)

    week_cols = [
        col for col in df.columns
        if str(col).startswith("Week_")
    ]

    if len(week_cols) == 0:
        raise ValueError("No se encontraron columnas que empiecen con 'Week_'.")

    formato_detectado = detectar_formato_week(week_cols[0])

    other_cols = [
        col for col in df.columns
        if col not in week_cols
    ]

    df_long = df.melt(
        id_vars=other_cols,
        value_vars=week_cols,
        var_name="Week_Column",
        value_name="Value"
    )

    semanas = df_long["Week_Column"].apply(extraer_week_year)

    df_long["Week"] = semanas.apply(lambda x: x[0])
    df_long["Year"] = semanas.apply(lambda x: x[1])

    df_long["Week"] = pd.to_numeric(df_long["Week"], errors="coerce")
    df_long["Year"] = pd.to_numeric(df_long["Year"], errors="coerce")
    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

    df_long = df_long.sort_values(
        by=["Original_Index", "Year", "Week"]
    ).reset_index(drop=True)

    df_long["Nro_Fila_Original_Index"] = (
        df_long.groupby("Original_Index").cumcount() + 1
    )

    return df_long, formato_detectado


def tabla_forecast_mco_sin_tendencia(
    df,
    original_index,
    horizon=20,
    col_id="Original_Index",
    col_time="Nro_Fila_Original_Index",
    col_value="Value",
    col_year="Year",
    col_week="Week"
):
    """
    Genera forecast para una sola serie usando MCO:
    Value ~ Year + Week + Week^2 + Week^3
    """

    df_serie = (
        df.query(f"{col_id} == @original_index")
        .copy()
        .sort_values(col_time)
        .reset_index(drop=True)
    )

    if df_serie.empty:
        raise ValueError(f"No se encontro la serie {original_index}")

    columnas_necesarias = [
        col_id,
        col_time,
        col_value,
        col_year,
        col_week
    ]

    faltantes = [
        c for c in columnas_necesarias
        if c not in df_serie.columns
    ]

    if faltantes:
        raise ValueError(f"Faltan columnas: {faltantes}")

    df_serie[col_time] = pd.to_numeric(df_serie[col_time], errors="coerce")
    df_serie[col_value] = pd.to_numeric(df_serie[col_value], errors="coerce")
    df_serie[col_year] = pd.to_numeric(df_serie[col_year], errors="coerce")
    df_serie[col_week] = pd.to_numeric(df_serie[col_week], errors="coerce")

    df_modelo = df_serie.dropna(
        subset=[col_time, col_value, col_year, col_week]
    ).copy()

    if len(df_modelo) < 6:
        raise ValueError(
            f"La serie {original_index} tiene pocos datos validos para estimar el modelo."
        )

    df_serie["Week_2"] = df_serie[col_week] ** 2
    df_serie["Week_3"] = df_serie[col_week] ** 3

    formula = (
        f"{col_value} ~ "
        f"{col_year} + "
        f"{col_week} + I({col_week}**2) + I({col_week}**3)"
    )

    modelo = smf.ols(formula=formula, data=df_modelo).fit()

    df_serie["Tipo"] = "Historico"
    df_serie["Forecast_Raw"] = modelo.predict(df_serie)
    df_serie["Forecast"] = df_serie["Forecast_Raw"].clip(lower=0)

    ultima_fila = df_serie.iloc[-1]

    ultimo_tiempo = int(ultima_fila[col_time])
    ultimo_year = int(ultima_fila[col_year])
    ultimo_week = int(ultima_fila[col_week])

    registros_futuros = []

    for h in range(1, horizon + 1):
        nuevo_tiempo = ultimo_tiempo + h

        semana_acumulada = ultimo_week + h
        nuevo_year = ultimo_year + ((semana_acumulada - 1) // 52)
        nueva_week = ((semana_acumulada - 1) % 52) + 1

        registros_futuros.append({
            col_id: original_index,
            col_time: nuevo_tiempo,
            col_year: nuevo_year,
            col_week: nueva_week,
            col_value: np.nan,
            "Tipo": "Forecast"
        })

    df_futuro = pd.DataFrame(registros_futuros)

    df_futuro["Week_2"] = df_futuro[col_week] ** 2
    df_futuro["Week_3"] = df_futuro[col_week] ** 3

    df_futuro["Forecast_Raw"] = modelo.predict(df_futuro)
    df_futuro["Forecast"] = df_futuro["Forecast_Raw"].clip(lower=0)

    columnas_salida = [
        col_id,
        col_time,
        col_year,
        col_week,
        "Week_2",
        "Week_3",
        col_value,
        "Tipo",
        "Forecast_Raw",
        "Forecast"
    ]

    df_resultado = pd.concat(
        [
            df_serie[columnas_salida],
            df_futuro[columnas_salida]
        ],
        ignore_index=True
    )

    return df_resultado.reset_index(drop=True)


def procesar_matriz(
    df_original,
    horizon,
    conservar_columnas_base,
    progress_bar,
    status_text
):
    """
    Procesa todas las series de la matriz.
    """

    df_original = df_original.copy()
    df_long, formato_detectado = preparar_base_larga(df_original)

    ids = sorted(df_long["Original_Index"].dropna().unique())

    l_tablas = []
    errores = []

    total = len(ids)

    for i, original_index in enumerate(ids, start=1):

        try:
            df_forecast = tabla_forecast_mco_sin_tendencia(
                df=df_long,
                original_index=original_index,
                horizon=horizon
            )

            df_forecast["week_"] = df_forecast.apply(
                lambda row: construir_nombre_week(
                    row["Year"],
                    row["Week"],
                    formato_detectado
                ),
                axis=1
            )

            df_forecast["valor"] = np.where(
                df_forecast["Tipo"] == "Historico",
                df_forecast["Value"],
                df_forecast["Forecast"]
            )

            df_forecast = df_forecast[
                ["Original_Index", "week_", "valor"]
            ]

            l_tablas.append(df_forecast)

        except Exception as e:
            errores.append({
                "Original_Index": original_index,
                "Error": str(e)
            })

        progreso = i / total

        progress_bar.progress(
            progreso,
            text=f"Procesando serie {i} de {total}"
        )

        status_text.write(
            f"Procesando Original_Index: {original_index}"
        )

    if len(l_tablas) == 0:
        raise ValueError("No se pudo procesar ninguna serie.")

    unidos = pd.concat(l_tablas, ignore_index=True)

    df_resultado = unidos.pivot_table(
        index="Original_Index",
        columns="week_",
        values="valor",
        aggfunc="first",
        sort=False
    ).reset_index()

    df_resultado.columns.name = None

    if conservar_columnas_base:
        df_base = df_original.copy()
        df_base.columns = df_base.columns.str.strip()

        if "Original_Index" in df_base.columns:
            df_base = df_base.drop(columns=["Original_Index"])

        df_base.insert(0, "Original_Index", df_base.index)

        columnas_no_week = [
            col for col in df_base.columns
            if not str(col).startswith("Week_")
        ]

        df_base = df_base[columnas_no_week]

        df_resultado = df_base.merge(
            df_resultado,
            on="Original_Index",
            how="left"
        )

    # CAMBIO CLAVE:
    # Orden final cronologico de columnas semanales.
    df_resultado = ordenar_columnas_resultado(df_resultado)

    df_errores = pd.DataFrame(errores)

    return df_resultado, df_long, df_errores


def convertir_a_excel(df_resultado, df_errores=None):
    """
    Convierte el resultado a Excel descargable.
    """
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_resultado.to_excel(
            writer,
            index=False,
            sheet_name="resultado"
        )

        if df_errores is not None and not df_errores.empty:
            df_errores.to_excel(
                writer,
                index=False,
                sheet_name="errores"
            )

    return output.getvalue()


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================

st.sidebar.header("⚙️ Parametros")

horizon = st.sidebar.number_input(
    "Horizonte de forecast en semanas",
    min_value=1,
    max_value=104,
    value=20,
    step=1
)

conservar_columnas_base = st.sidebar.checkbox(
    "Conservar columnas descriptivas originales",
    value=True
)

uploaded_file = st.file_uploader(
    "Carga el archivo Excel",
    type=["xlsx"]
)

if uploaded_file is not None:

    try:
        archivo_bytes = uploaded_file.getvalue()

        df_preview = pd.read_excel(
            BytesIO(archivo_bytes),
            dtype={"UPC": str}
        )

        st.subheader("Vista previa del archivo cargado")
        st.dataframe(df_preview.head(10), use_container_width=True)

        st.write(f"Filas cargadas: **{df_preview.shape[0]}**")
        st.write(f"Columnas cargadas: **{df_preview.shape[1]}**")

        week_cols_preview = [
            col for col in df_preview.columns
            if str(col).strip().startswith("Week_")
        ]

        st.write(f"Columnas semanales detectadas: **{len(week_cols_preview)}**")

        procesar = st.button(
            "🚀 Procesar matriz",
            type="primary"
        )

        if procesar:

            progress_bar = st.progress(
                0,
                text="Iniciando procesamiento..."
            )

            status_text = st.empty()

            with st.spinner("Procesando matriz y generando forecast..."):

                df_resultado, df_long, df_errores = procesar_matriz(
                    df_original=df_preview,
                    horizon=horizon,
                    conservar_columnas_base=conservar_columnas_base,
                    progress_bar=progress_bar,
                    status_text=status_text
                )

                excel_resultado = convertir_a_excel(
                    df_resultado,
                    df_errores
                )

                st.session_state["df_resultado"] = df_resultado
                st.session_state["df_errores"] = df_errores
                st.session_state["excel_resultado"] = excel_resultado

            progress_bar.progress(
                1.0,
                text="Procesamiento terminado."
            )

            status_text.success("✅ Matriz procesada correctamente.")

        if "df_resultado" in st.session_state:

            st.subheader("Matriz de resultados")

            st.dataframe(
                st.session_state["df_resultado"].head(50),
                use_container_width=True
            )

            st.write(
                f"Resultado generado con "
                f"**{st.session_state['df_resultado'].shape[0]} filas** y "
                f"**{st.session_state['df_resultado'].shape[1]} columnas**."
            )

            if (
                "df_errores" in st.session_state
                and not st.session_state["df_errores"].empty
            ):
                st.warning(
                    "Algunas series no pudieron procesarse. "
                    "Se incluira una hoja llamada 'errores' en el Excel."
                )

                st.dataframe(
                    st.session_state["df_errores"],
                    use_container_width=True
                )

            st.download_button(
                label="⬇️ Descargar resultado.xlsx",
                data=st.session_state["excel_resultado"],
                file_name="resultado.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    except Exception as e:
        st.error("Ocurrio un error al procesar el archivo.")
        st.exception(e)

else:
    st.info("Carga un archivo Excel para iniciar el procesamiento.")
