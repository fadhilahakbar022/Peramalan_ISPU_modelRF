from __future__ import annotations

import math
import os
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# =========================================================
# KONFIGURASI
# =========================================================

st.set_page_config(
    page_title="AirPredict H+1",
    page_icon="🌬️",
    layout="wide",
)

FEATURES = [
    "pm10",
    "pm25",
    "so2",
    "co",
    "o3",
    "no2",
]

LABELS = {
    "pm10": "PM10",
    "pm25": "PM2.5",
    "so2": "SO₂",
    "co": "CO",
    "o3": "O₃",
    "no2": "NO₂",
}

PARAMETER_INFO = {
    "pm10": (
        "Partikel berukuran hingga 10 µm yang dapat berasal "
        "dari debu jalan, konstruksi, dan proses pembakaran."
    ),
    "pm25": (
        "Partikel sangat halus berukuran hingga 2,5 µm yang "
        "dapat masuk lebih dalam ke sistem pernapasan."
    ),
    "so2": (
        "Sulfur dioksida merupakan gas yang terutama berasal "
        "dari pembakaran bahan bakar yang mengandung sulfur."
    ),
    "co": (
        "Karbon monoksida terbentuk dari proses pembakaran "
        "tidak sempurna, termasuk emisi kendaraan."
    ),
    "o3": (
        "Ozon permukaan terbentuk melalui reaksi fotokimia "
        "dan pada konsentrasi tinggi dapat mengiritasi pernapasan."
    ),
    "no2": (
        "Nitrogen dioksida banyak berasal dari kendaraan "
        "bermotor dan proses pembakaran."
    ),
}

API_MAPPING = {
    "pm10": "pm10",
    "pm25": "pm2_5",
    "so2": "sulphur_dioxide",
    "co": "carbon_monoxide",
    "o3": "ozone",
    "no2": "nitrogen_dioxide",
}

ISPU_POINTS = [
    0,
    50,
    100,
    200,
    300,
    500,
]

BREAKPOINTS = {
    "pm10": [0, 50, 150, 350, 420, 500],
    "pm25": [0, 15.5, 55.4, 150.4, 250.4, 500],
    "so2": [0, 52, 180, 400, 800, 1200],
    "co": [0, 4000, 8000, 15000, 30000, 45000],
    "o3": [0, 120, 235, 400, 800, 1000],
    "no2": [0, 80, 200, 1130, 2260, 3000],
}


def get_setting(name, default=None):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass

    return os.getenv(name, default)


LATITUDE = float(
    get_setting(
        "LATITUDE",
        -6.2088,
    )
)

LONGITUDE = float(
    get_setting(
        "LONGITUDE",
        106.8456,
    )
)

LOCATION_NAME = str(
    get_setting(
        "LOCATION_NAME",
        "Jakarta",
    )
)

MODEL_PATH = str(
    get_setting(
        "MODEL_PATH",
        "model_parameter_h1.pkl",
    )
)

TIMEZONE_NAME = str(
    get_setting(
        "TIMEZONE",
        "Asia/Jakarta",
    )
)


# =========================================================
# ISPU
# =========================================================

def interpolate_ispu(
    concentration: float,
    parameter: str,
) -> float:
    value = float(concentration)

    points = BREAKPOINTS[
        parameter
    ]

    if value <= 0:
        return 0.0

    if value >= points[-1]:
        return 500.0

    for index in range(
        1,
        len(points),
    ):
        c_low = points[
            index - 1
        ]

        c_high = points[
            index
        ]

        if value <= c_high:
            i_low = ISPU_POINTS[
                index - 1
            ]

            i_high = ISPU_POINTS[
                index
            ]

            return (
                (
                    (i_high - i_low)
                    / (c_high - c_low)
                )
                * (value - c_low)
                + i_low
            )

    return 500.0


def convert_to_subindices(
    concentrations: dict,
) -> dict:
    return {
        parameter: int(
            math.floor(
                interpolate_ispu(
                    concentrations[
                        parameter
                    ],
                    parameter,
                )
                + 0.5
            )
        )
        for parameter in FEATURES
    }


def classify_ispu(value: float):
    if value <= 50:
        return {
            "category": "BAIK",
            "icon": "🟢",
            "message": (
                "Aktivitas luar ruangan dapat dilakukan seperti biasa."
            ),
            "box": "success",
        }

    if value <= 100:
        return {
            "category": "SEDANG",
            "icon": "🔵",
            "message": (
                "Kelompok sensitif sebaiknya membatasi aktivitas berat."
            ),
            "box": "info",
        }

    if value <= 200:
        return {
            "category": "TIDAK SEHAT",
            "icon": "🟠",
            "message": (
                "Kurangi aktivitas luar ruangan yang terlalu lama."
            ),
            "box": "warning",
        }

    if value <= 300:
        return {
            "category": "SANGAT TIDAK SEHAT",
            "icon": "🔴",
            "message": (
                "Hindari aktivitas luar ruangan yang tidak diperlukan."
            ),
            "box": "error",
        }

    return {
        "category": "BERBAHAYA",
        "icon": "⚫",
        "message": (
            "Disarankan menghindari aktivitas luar ruangan."
        ),
        "box": "error",
    }


def get_activity_recommendations(
    ispu_value: float,
) -> dict[str, str]:
    """
    Memberikan rekomendasi kegiatan berdasarkan
    kategori prediksi ISPU H+1.
    """

    value = float(
        ispu_value
    )

    if value <= 50:
        return {
            "olahraga": (
                "Aktivitas seperti jogging, bersepeda, "
                "dan olahraga luar ruang dapat dilakukan seperti biasa."
            ),
            "sekolah": (
                "Kegiatan lapangan dan aktivitas luar ruang "
                "dapat dilaksanakan seperti biasa."
            ),
            "sensitif": (
                "Aktivitas luar ruang dapat dilakukan seperti biasa "
                "dengan tetap memperhatikan kondisi tubuh."
            ),
        }

    if value <= 100:
        return {
            "olahraga": (
                "Aktivitas luar ruang masih dapat dilakukan, "
                "namun hindari aktivitas berat terlalu lama."
            ),
            "sekolah": (
                "Kegiatan luar ruang masih dapat dilakukan "
                "dengan durasi yang wajar."
            ),
            "sensitif": (
                "Sebaiknya mengurangi aktivitas berat "
                "atau terlalu lama di luar ruangan."
            ),
        }

    if value <= 200:
        return {
            "olahraga": (
                "Kurangi olahraga berat dan durasi aktivitas "
                "di luar ruangan."
            ),
            "sekolah": (
                "Kegiatan luar ruang sebaiknya dipersingkat "
                "atau dipindahkan ke dalam ruangan."
            ),
            "sensitif": (
                "Sebaiknya membatasi aktivitas di luar ruangan "
                "dan mengurangi paparan udara luar."
            ),
        }

    if value <= 300:
        return {
            "olahraga": (
                "Sebaiknya lakukan olahraga di dalam ruangan "
                "dan tunda aktivitas luar yang tidak diperlukan."
            ),
            "sekolah": (
                "Kegiatan lapangan sebaiknya ditunda "
                "atau dipindahkan ke dalam ruangan."
            ),
            "sensitif": (
                "Hindari aktivitas luar ruangan "
                "dan prioritaskan berada di dalam ruangan."
            ),
        }

    return {
        "olahraga": (
            "Hindari olahraga dan aktivitas fisik "
            "di luar ruangan."
        ),
        "sekolah": (
            "Kegiatan luar ruang sebaiknya dihentikan "
            "dan dipindahkan ke dalam ruangan."
        ),
        "sensitif": (
            "Hindari paparan udara luar "
            "dan prioritaskan aktivitas di dalam ruangan."
        ),
    }



# =========================================================
# OPEN-METEO
# =========================================================

@st.cache_data(
    ttl=900,
    show_spinner=False,
)
def fetch_openmeteo():
    url = (
        "https://air-quality-api.open-meteo.com"
        "/v1/air-quality"
    )

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(
            API_MAPPING[
                feature
            ]
            for feature in FEATURES
        ),
        "past_hours": 24,
        "forecast_hours": 1,
        "timezone": TIMEZONE_NAME,
        "domains": "cams_global",
    }

    response = requests.get(
        url,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()

    hourly = data[
        "hourly"
    ]

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                hourly[
                    "time"
                ],
                errors="coerce",
            )
        }
    )

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            hourly[
                API_MAPPING[
                    feature
                ]
            ],
            errors="coerce",
        )

    df = (
        df
        .dropna(
            subset=[
                "timestamp"
            ]
        )
        .sort_values(
            "timestamp"
        )
        .reset_index(
            drop=True
        )
    )

    now_local = pd.Timestamp.now(
        tz=TIMEZONE_NAME
    ).tz_localize(
        None
    )

    df = df[
        df[
            "timestamp"
        ]
        <= now_local
    ].copy()

    df = (
        df
        .tail(
            24
        )
        .reset_index(
            drop=True
        )
    )

    if len(df) < 20:
        raise ValueError(
            "Data kualitas udara 24 jam belum cukup."
        )

    concentrations = {
        feature: float(
            df[
                feature
            ]
            .dropna()
            .mean()
        )
        for feature in FEATURES
    }

    return {
        "hourly_df": df,
        "concentrations": concentrations,
        "start": df[
            "timestamp"
        ].min(),
        "end": df[
            "timestamp"
        ].max(),
    }


# =========================================================
# MODEL MULTI-OUTPUT
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_PATH
    )


def validate_model(model):
    if hasattr(
        model,
        "feature_names_in_",
    ):
        model_features = list(
            model.feature_names_in_
        )

        if model_features != FEATURES:
            raise ValueError(
                "Model tidak sesuai. "
                f"Fitur model: {model_features}"
            )

    if hasattr(
        model,
        "n_outputs_",
    ):
        if int(
            model.n_outputs_
        ) != 6:
            raise ValueError(
                "Model bukan model multi-output 6 parameter."
            )


def predict_parameters_h1(
    model,
    current_subindices: dict,
) -> dict:
    input_df = pd.DataFrame(
        [
            {
                feature:
                current_subindices[
                    feature
                ]
                for feature
                in FEATURES
            }
        ],
        columns=FEATURES,
    )

    raw_prediction = model.predict(
        input_df
    )[0]

    predictions = {}

    for feature, value in zip(
        FEATURES,
        raw_prediction,
    ):
        # Subindeks dipertahankan dalam rentang 0-500
        rounded = int(
            math.floor(
                float(value)
                + 0.5
            )
        )

        predictions[
            feature
        ] = max(
            0,
            min(
                rounded,
                500,
            ),
        )

    return predictions


# =========================================================
# GRAFIK
# =========================================================

def trend_chart(
    hourly_df: pd.DataFrame,
    parameter: str,
):
    chart_df = hourly_df[
        [
            "timestamp",
            parameter,
        ]
    ].dropna()

    fig = go.Figure(
        go.Scatter(
            x=chart_df[
                "timestamp"
            ],
            y=chart_df[
                parameter
            ],
            mode="lines+markers",
            name=LABELS[
                parameter
            ],
        )
    )

    average = float(
        chart_df[
            parameter
        ].mean()
    )

    fig.add_hline(
        y=average,
        line_dash="dash",
        annotation_text=(
            f"Rata-rata: {average:.2f}"
        ),
    )

    fig.update_layout(
        title=(
            f"Tren {LABELS[parameter]} "
            "24 Jam Terakhir"
        ),
        xaxis_title="Waktu",
        yaxis_title="µg/m³",
        height=390,
        showlegend=False,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20,
        ),
    )

    fig.update_xaxes(
        tickformat="%H:%M"
    )

    return fig


def prediction_chart(
    predictions: dict,
):
    sorted_features = sorted(
        FEATURES,
        key=lambda feature:
        predictions[
            feature
        ],
        reverse=True,
    )

    fig = go.Figure(
        go.Bar(
            x=[
                predictions[
                    feature
                ]
                for feature
                in sorted_features
            ],
            y=[
                LABELS[
                    feature
                ]
                for feature
                in sorted_features
            ],
            orientation="h",
            text=[
                str(
                    predictions[
                        feature
                    ]
                )
                for feature
                in sorted_features
            ],
            textposition="outside",
        )
    )

    fig.update_layout(
        title=(
            "Prediksi Subindeks Parameter H+1"
        ),
        xaxis_title=(
            "Prediksi Subindeks ISPU"
        ),
        yaxis_title=None,
        height=390,
        showlegend=False,
        margin=dict(
            l=20,
            r=80,
            t=60,
            b=20,
        ),
        yaxis=dict(
            autorange="reversed"
        ),
    )

    return fig


# =========================================================
# APP
# =========================================================

def main():
    st.title(
        "🌬️ AirPredict H+1"
    )

    st.caption(
        "Prediksi kualitas udara hari berikutnya di Jakarta."
    )

    try:
        model = load_model()

        validate_model(
            model
        )

    except Exception as exc:
        st.error(
            f"Model gagal dimuat: {exc}"
        )
        st.stop()

    # -----------------------------------------------------
    # SIDEBAR MINIMAL
    # -----------------------------------------------------

    with st.sidebar:
        st.header(
            "Informasi Sistem"
        )

        st.write(
            f"**Lokasi:** {LOCATION_NAME}"
        )

        st.write(
            "**Sumber Data:** Open-Meteo"
        )

        st.write(
            "**Model:** Random Forest Regression"
        )

        st.write(
            "**Target:** Prediksi ISPU H+1"
        )

        st.divider()

        has_data = (
            "result"
            in st.session_state
        )

        button_label = (
            "🔄 Perbarui Prediksi"
            if has_data
            else "📡 Ambil Data & Prediksi"
        )

        run = st.button(
            button_label,
            type="primary",
            use_container_width=True,
        )

    # -----------------------------------------------------
    # PREDIKSI
    # -----------------------------------------------------

    if run:
        with st.spinner(
            "Mengambil data dan menghitung prediksi..."
        ):
            try:
                fetch_openmeteo.clear()

                api_data = (
                    fetch_openmeteo()
                )

                current_concentrations = (
                    api_data[
                        "concentrations"
                    ]
                )

                current_subindices = (
                    convert_to_subindices(
                        current_concentrations
                    )
                )

                predicted_subindices = (
                    predict_parameters_h1(
                        model,
                        current_subindices,
                    )
                )

                # Inilah hubungan parameter dominan -> ISPU H+1
                dominant_h1 = max(
                    predicted_subindices,
                    key=predicted_subindices.get,
                )

                predicted_ispu_h1 = (
                    predicted_subindices[
                        dominant_h1
                    ]
                )

                classification = (
                    classify_ispu(
                        predicted_ispu_h1
                    )
                )

                st.session_state[
                    "result"
                ] = {
                    "api_data": api_data,
                    "current_concentrations": (
                        current_concentrations
                    ),
                    "current_subindices": (
                        current_subindices
                    ),
                    "predicted_subindices": (
                        predicted_subindices
                    ),
                    "dominant_h1": (
                        dominant_h1
                    ),
                    "predicted_ispu_h1": (
                        predicted_ispu_h1
                    ),
                    "classification": (
                        classification
                    ),
                }

            except Exception as exc:
                st.error(
                    f"Gagal memproses data: {exc}"
                )

    result = st.session_state.get(
        "result"
    )

    if not result:
        st.info(
            "Tekan **Ambil Data & Prediksi** pada sidebar."
        )
        st.stop()

    api_data = result[
        "api_data"
    ]

    predicted_ispu_h1 = (
        result[
            "predicted_ispu_h1"
        ]
    )

    dominant_h1 = result[
        "dominant_h1"
    ]

    classification = result[
        "classification"
    ]

    tomorrow = (
        api_data[
            "end"
        ]
        + timedelta(
            days=1
        )
    )

    # -----------------------------------------------------
    # HASIL PREDIKSI UTAMA
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(
        [1, 1, 1]
    )

    col1.metric(
        "Tanggal Prediksi",
        tomorrow.strftime(
            "%d-%m-%Y"
        ),
    )

    col2.metric(
        "Prediksi ISPU H+1",
        predicted_ispu_h1,
    )

    col3.metric(
        "Parameter Dominan H+1",
        LABELS[
            dominant_h1
        ],
    )

    box = getattr(
        st,
        classification[
            "box"
        ],
    )

    box(
        f"### "
        f"{classification['icon']} "
        f"{classification['category']}\n"
        f"{classification['message']}"
    )

    st.caption(
        f"Nilai ISPU H+1 sebesar "
        f"**{predicted_ispu_h1}** berasal dari "
        f"prediksi subindeks tertinggi, yaitu "
        f"**{LABELS[dominant_h1]} = "
        f"{result['predicted_subindices'][dominant_h1]}**."
    )

    # -----------------------------------------------------
    # REKOMENDASI KEGIATAN H+1
    # -----------------------------------------------------

    recommendations = get_activity_recommendations(
        predicted_ispu_h1
    )

    st.subheader(
        "Rekomendasi Kegiatan H+1"
    )

    rec1, rec2, rec3 = st.columns(
        3
    )

    with rec1:
        with st.container(
            border=True
        ):
            st.markdown(
                "### 🏃 Olahraga"
            )
            st.write(
                recommendations[
                    "olahraga"
                ]
            )

    with rec2:
        with st.container(
            border=True
        ):
            st.markdown(
                "### 🎓 Sekolah / Kampus"
            )
            st.write(
                recommendations[
                    "sekolah"
                ]
            )

    with rec3:
        with st.container(
            border=True
        ):
            st.markdown(
                "### 👥 Kelompok Sensitif"
            )
            st.write(
                recommendations[
                    "sensitif"
                ]
            )

    st.divider()

    # -----------------------------------------------------
    # KONDISI SAAT INI + PREDIKSI
    # -----------------------------------------------------

    st.subheader(
        "Kondisi Saat Ini dan Prediksi H+1"
    )

    comparison_df = pd.DataFrame(
        [
            {
                "Parameter": LABELS[
                    feature
                ],
                "Subindeks Saat Ini": result[
                    "current_subindices"
                ][
                    feature
                ],
                "Prediksi Subindeks H+1": result[
                    "predicted_subindices"
                ][
                    feature
                ],
            }
            for feature
            in FEATURES
        ]
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    st.plotly_chart(
        prediction_chart(
            result[
                "predicted_subindices"
            ]
        ),
        use_container_width=True,
    )

    # -----------------------------------------------------
    # TREN 24 JAM
    # -----------------------------------------------------

    st.subheader(
        "Tren Konsentrasi 24 Jam"
    )

    selected_parameter = st.selectbox(
        "Pilih parameter:",
        FEATURES,
        format_func=lambda x:
        LABELS[
            x
        ],
        index=1,
    )

    st.plotly_chart(
        trend_chart(
            api_data[
                "hourly_df"
            ],
            selected_parameter,
        ),
        use_container_width=True,
    )

    # -----------------------------------------------------
    # INFORMASI PARAMETER
    # -----------------------------------------------------

    st.subheader(
        "Informasi Parameter"
    )

    left, right = st.columns(
        2
    )

    for index, feature in enumerate(
        FEATURES
    ):
        target_column = (
            left
            if index % 2 == 0
            else right
        )

        with target_column:
            with st.expander(
                LABELS[
                    feature
                ]
            ):
                st.write(
                    PARAMETER_INFO[
                        feature
                    ]
                )


if __name__ == "__main__":
    main()