from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data import MODEL_FEATURES, engineer_features, load_raw_data
from src.fuzzy import mamdani_score, risk_label, sugeno_score
from src.model import build_model, load_model, save_model


st.set_page_config(
    page_title="Credit Default Risk",
    page_icon="CC",
    layout="wide",
)


@st.cache_resource
def get_ml_model():
    model_path = Path("models/random_forest.joblib")
    if model_path.exists():
        return load_model(model_path)
    Xy = engineer_features(load_raw_data())
    model = build_model()
    model.fit(Xy[MODEL_FEATURES], Xy["default payment next month"])
    save_model(model)
    return model


def make_feature_row(
    limit_bal,
    sex,
    education,
    marriage,
    age,
    pay_statuses,
    bill_amounts,
    payment_amounts,
):
    avg_bill = float(np.mean(bill_amounts))
    avg_payment = float(np.mean(payment_amounts))
    return pd.DataFrame(
        [
            {
                "LIMIT_BAL": limit_bal,
                "SEX": sex,
                "EDUCATION": education,
                "MARRIAGE": marriage,
                "AGE": age,
                "AVG_PAY_STATUS": float(np.mean(pay_statuses)),
                "MAX_PAY_STATUS": float(np.max(pay_statuses)),
                "AVG_BILL_AMT": avg_bill,
                "AVG_PAY_AMT": avg_payment,
                "CREDIT_UTILIZATION": min(max(avg_bill / max(limit_bal, 1), 0), 2),
                "PAYMENT_RATIO": min(max(avg_payment / max(avg_bill, 1), 0), 2),
            }
        ]
    )


st.title("Analisis Risiko Default Credit Card Clients")
st.caption("Perbandingan Fuzzy Mamdani, Fuzzy Sugeno, dan Random Forest")

with st.sidebar:
    st.header("Data Nasabah")
    limit_bal = st.number_input("Batas kredit (NT$)", 10000, 1_000_000, 200000, 10000)
    age = st.slider("Umur", 21, 79, 35)
    sex = st.selectbox("Jenis kelamin", [1, 2], format_func=lambda x: "Pria" if x == 1 else "Wanita")
    education = st.selectbox(
        "Pendidikan",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Pascasarjana",
            2: "Universitas",
            3: "SMA",
            4: "Lainnya",
        }[x],
    )
    marriage = st.selectbox(
        "Status pernikahan",
        [1, 2, 3],
        format_func=lambda x: {1: "Menikah", 2: "Lajang", 3: "Lainnya"}[x],
    )

st.subheader("Riwayat Enam Bulan")
st.info(
    "Status pembayaran: -2/-1 = lancar atau tidak ada konsumsi, 0 = penggunaan "
    "revolving, 1-8 = keterlambatan dalam bulan."
)
month_names = ["Sep", "Agu", "Jul", "Jun", "Mei", "Apr"]
columns = st.columns(6)
pay_statuses, bill_amounts, payment_amounts = [], [], []
for index, column in enumerate(columns):
    with column:
        st.markdown(f"**{month_names[index]}**")
        pay_statuses.append(
            st.number_input(
                "Status",
                min_value=-2,
                max_value=8,
                value=0,
                key=f"status_{index}",
            )
        )
        bill_amounts.append(
            st.number_input(
                "Tagihan",
                min_value=-500000,
                max_value=2_000_000,
                value=50000,
                step=5000,
                key=f"bill_{index}",
            )
        )
        payment_amounts.append(
            st.number_input(
                "Pembayaran",
                min_value=0,
                max_value=2_000_000,
                value=5000,
                step=1000,
                key=f"payment_{index}",
            )
        )

if st.button("Hitung Risiko", type="primary", width="stretch"):
    features = make_feature_row(
        limit_bal,
        sex,
        education,
        marriage,
        age,
        pay_statuses,
        bill_amounts,
        payment_amounts,
    )
    avg_delay = features.at[0, "AVG_PAY_STATUS"]
    utilization = features.at[0, "CREDIT_UTILIZATION"]
    payment_ratio = features.at[0, "PAYMENT_RATIO"]
    mamdani = mamdani_score(avg_delay, utilization, payment_ratio)
    sugeno = sugeno_score(avg_delay, utilization, payment_ratio)
    model = get_ml_model()
    ml_probability = float(model.predict_proba(features[MODEL_FEATURES])[0, 1]) * 100

    result_columns = st.columns(3)
    values = [
        ("Fuzzy Mamdani", mamdani),
        ("Fuzzy Sugeno", sugeno),
        ("Random Forest", ml_probability),
    ]
    for column, (name, value) in zip(result_columns, values):
        column.metric(name, f"{value:.2f}%")
        column.write(f"Kategori: **{risk_label(value)}**")
        column.progress(int(np.clip(value, 0, 100)))

    st.subheader("Ringkasan Faktor Risiko")
    st.dataframe(
        pd.DataFrame(
            {
                "Indikator": [
                    "Rata-rata status pembayaran",
                    "Status keterlambatan maksimum",
                    "Utilisasi kredit",
                    "Rasio pembayaran terhadap tagihan",
                ],
                "Nilai": [
                    f"{avg_delay:.2f}",
                    f"{features.at[0, 'MAX_PAY_STATUS']:.0f}",
                    f"{utilization:.2%}",
                    f"{payment_ratio:.2%}",
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Hasil ini adalah keluaran model akademik, bukan keputusan kredit yang "
        "siap digunakan pada sistem keuangan nyata."
    )
else:
    st.write("Masukkan profil nasabah lalu tekan **Hitung Risiko**.")
