import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="CKD Research Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# KONSTANTA
# ==============================================================================
MODEL_COLORS = {
    "Logistic Regression": "#378ADD",
    "Random Forest"      : "#2BAD7E",
    "XGBoost"            : "#E8A838",
    "FT-Transformer"     : "#D85A30",
}
FEATURES = [
    "RIDAGEYR", "RIAGENDR", "RIDRETH1", "BMXBMI", "BUN",
    "BPXSY1", "BPXDI1", "LBXGH", "LBXTC", "HDL"
]
NUM_COLS = [
    "RIDAGEYR", "BMXBMI", "BUN", "BPXSY1",
    "BPXDI1", "LBXGH", "LBXTC", "HDL"
]

# ==============================================================================
# LOAD DATA — cached agar tidak reload setiap interaksi
# ==============================================================================
@st.cache_data
def load_data():
    baseline_df        = pd.read_csv("data/baseline_metrics.csv")
    results_df         = pd.read_csv("data/results_df.csv")
    degradation_df     = pd.read_csv("data/degradation.csv")
    shap_df            = pd.read_csv("data/shap_baseline.csv")
    shapmcar_df        = pd.read_csv("data/shap_mcar.csv")
    shapmar_df         = pd.read_csv("data/shap_mar.csv")
    shap_consistency_df = pd.read_csv("data/shap_consistency.csv")
    return (baseline_df, results_df, degradation_df,
            shap_df, shapmcar_df, shapmar_df, shap_consistency_df)

@st.cache_resource
def load_models():
    scaler         = joblib.load("models/scaler.pkl")
    trained_models = joblib.load("models/trained_models_baseline.pkl")
    X_test         = joblib.load("models/X_test.pkl")
    y_test         = joblib.load("models/y_test.pkl")

    with open("data/preprocessing_config.json") as f:
        prep_config = json.load(f)
    return scaler, trained_models, X_test, y_test, prep_config

(baseline_df, results_df, degradation_df,
 shap_df, shapmcar_df, shapmar_df,
 shap_consistency_df) = load_data()

scaler, trained_models, X_test, y_test, prep_config = load_models()
xgb_model = trained_models["XGBoost"]

# Normalisasi nama kolom baseline_df agar selalu uppercase
baseline_df.columns = [
    c.upper() if c != "Model" else c
    for c in baseline_df.columns
]

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.image(
    "https://img.icons8.com/color/96/kidney.png", width=60
)
st.sidebar.title("CKD Research Dashboard")
st.sidebar.caption("Angelica Handaka · 2602071865")
st.sidebar.divider()

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "🏆 Baseline Model Comparison",
        "📉 Missing Data Robustness",
        "📈 XGBoost Evaluation",
        "🧠 SHAP Interpretation",
        "📝 Research Summary",
        "🩺 CKD Risk Prediction",
    ]
)

# ==============================================================================
# HOME
# ==============================================================================
if menu == "🏠 Home":
    st.title("🩺 Chronic Kidney Disease Research Dashboard")
    st.markdown("""
    Dashboard ini dibuat untuk mendukung penelitian:

    > **Evaluasi Robustness Model Machine Learning terhadap Missing Data pada Prediksi Chronic Kidney Disease**

    **Dibuat oleh Angelica Handaka (2602071865)**
    """)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Data", "4,626")
    with col2:
        st.metric("Jumlah Fitur", "10")
    with col3:
        st.metric("Model Dibandingkan", "4")
    with col4:
        st.metric("Total Eksperimen", "64")

    st.divider()
    st.subheader("Performa Baseline Semua Model")
    st.dataframe(
        baseline_df.set_index("Model").style.highlight_max(
            axis=0, color="#F8BBF0"
        ),
        use_container_width=True
    )

    st.divider()
    st.subheader("Model yang Dibandingkan")
    st.markdown("""
    - **Logistic Regression** — model klasik berbasis fungsi logistik
    - **Random Forest** — model ensemble berbasis pohon keputusan
    - **XGBoost** — gradient boosting dengan native missing value handling
    - **FT-Transformer** — model deep learning berbasis transformer untuk data tabular
    """)

# ==============================================================================
# DATASET OVERVIEW
# ==============================================================================
elif menu == "📊 Dataset Overview":
    st.title("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Data Sampel", "4,626")
        st.metric("Jumlah Fitur", "10")
    with col2:
        st.metric("CKD (label=1)", "2,313", "50%")
        st.metric("Non-CKD (label=0)", "2,313", "50%")
    with col3:
        st.metric("Sumber Data", "NHANES", "2009–2018")

    st.divider()

    col_pie, col_feat = st.columns([1, 2])
    with col_pie:
        fig = px.pie(
            values=[2313, 2313],
            names=["CKD", "Non-CKD"],
            title="Distribusi Kelas (50:50)",
            color_discrete_sequence=["#D85A30", "#378ADD"]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_feat:
        feature_df = pd.DataFrame({
            "Kode NHANES": FEATURES,
            "Keterangan (EN)": [
                "Age", "Gender", "Ethnicity", "BMI",
                "Blood Urea Nitrogen", "Systolic BP",
                "Diastolic BP", "HbA1c",
                "Total Cholesterol", "HDL Cholesterol"
            ],
            "Keterangan (ID)": [
                "Usia", "Jenis Kelamin", "Ras/Etnis", "BMI",
                "Nitrogen Urea Darah", "Tekanan Darah Sistolik",
                "Tekanan Darah Diastolik", "HbA1c",
                "Kolesterol Total", "Kolesterol HDL"
            ],
            "Tipe": [
                "Numerik", "Kategorik", "Kategorik", "Numerik",
                "Numerik", "Numerik", "Numerik", "Numerik",
                "Numerik", "Numerik"
            ]
        })
        feature_df.index = range(1, len(feature_df) + 1)
        st.dataframe(feature_df, use_container_width=True)

    st.divider()
    st.subheader("Desain Eksperimen Missing Value")
    exp_df = pd.DataFrame({
        "Dimensi": [
            "Mekanisme", "Level", "Teknik Penanganan",
            "Total Skenario", "Model", "Total Eksperimen"
        ],
        "Nilai": [
            "MCAR, MAR",
            "10%, 20%, 30%, 40%",
            "Imputasi median/modus, Listwise deletion",
            "2 × 4 × 2 = 16",
            "Logistic Regression, Random Forest, XGBoost, FT-Transformer",
            "16 × 4 = 64"
        ]
    })
    st.table(exp_df)

# ==============================================================================
# BASELINE MODEL COMPARISON
# ==============================================================================
elif menu == "🏆 Baseline Model Comparison":
    st.title("🏆 Baseline Model Comparison")
    st.markdown("Performa keempat model pada data baseline (0% missing).")

    st.dataframe(
        baseline_df.set_index("Model").style.highlight_max(
            axis=0, color="#689d73"
        ).highlight_min(axis=0, color="#B76A6A"),
        use_container_width=True
    )

    st.divider()
    st.subheader("Visualisasi per Metrik")

    # Satu bar chart gabungan — lebih informatif dari 5 chart terpisah
    metrics_available = [
        c for c in ["ACCURACY", "PRECISION", "RECALL", "F1", "AUC"]
        if c in baseline_df.columns
    ]
    baseline_melt = baseline_df.melt(
        id_vars="Model",
        value_vars=metrics_available,
        var_name="Metric",
        value_name="Score"
    )
    fig = px.bar(
        baseline_melt,
        x="Metric", y="Score",
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        text_auto=".3f",
        title="Perbandingan Semua Metrik — Baseline (0% Missing)"
    )
    fig.update_layout(yaxis_range=[0.4, 1.05])
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# MISSING DATA ROBUSTNESS
# ==============================================================================
elif menu == "📉 Missing Data Robustness":
    st.title("📉 Missing Data Robustness")

    # ── Filter interaktif ─────────────────────────────────────────────────────
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        sel_mech  = st.selectbox("Mekanisme", ["MCAR", "MAR", "Semua"])
    with col_f2:
        sel_strat = st.selectbox(
            "Teknik Penanganan", ["imputation", "listwise", "Semua"]
        )

    # Filter results_df
    filtered = results_df.copy()
    if sel_mech != "Semua":
        filtered = filtered[filtered["mechanism"] == sel_mech]
    if sel_strat != "Semua":
        filtered = filtered[filtered["strategy"] == sel_strat]

    st.divider()

    # ── Boxplot distribusi F1 ──────────────────────────────────────────────────
    st.subheader("Distribusi F1-Score (Boxplot)")
    fig, ax = plt.subplots(figsize=(10, 5))
    order = list(MODEL_COLORS.keys())
    palette = {k: v for k, v in MODEL_COLORS.items() if k in filtered["model"].unique()}
    sns.boxplot(
        data=filtered, x="model", y="f1",
        order=[m for m in order if m in filtered["model"].unique()],
        palette=palette, ax=ax,
        medianprops=dict(color="black", lw=2)
    )
    ax.set_xlabel("")
    ax.set_ylabel("F1-Score")
    ax.set_title(
        f"Distribusi F1-Score — {sel_mech} | {sel_strat}"
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.info("""
    Model dengan median tinggi dan distribusi sempit menunjukkan robustness
    terbaik terhadap missing data. Bandingkan lebar box FT-Transformer
    dengan model lain untuk melihat perbedaan stabilitas.
    """)

    st.divider()

    # ── Line chart degradasi per mekanisme ────────────────────────────────────
    for mechanism in (["MCAR", "MAR"] if sel_mech == "Semua" else [sel_mech]):
        for strategy in (
            ["imputation", "listwise"] if sel_strat == "Semua" else [sel_strat]
        ):
            st.subheader(
                f"Degradasi F1-Score — {mechanism} | {strategy.capitalize()}"
            )

            plot_rows = []
            for model_name in MODEL_COLORS:
                # Titik baseline (0%)
                base_val = (
                    baseline_df.loc[
                        baseline_df["Model"] == model_name, "F1"
                    ].values
                )
                if len(base_val) > 0:
                    plot_rows.append({
                        "Model": model_name,
                        "Missing Rate (%)": 0,
                        "F1-Score": float(base_val[0])
                    })
                # Titik 10%–40%
                for level in [0.10, 0.20, 0.30, 0.40]:
                    sub = results_df[
                        (results_df["model"]     == model_name) &
                        (results_df["mechanism"] == mechanism)  &
                        (results_df["level"]     == level)      &
                        (results_df["strategy"]  == strategy)
                    ]
                    val = float(sub["f1"].values[0]) if len(sub) > 0 else np.nan
                    plot_rows.append({
                        "Model": model_name,
                        "Missing Rate (%)": int(level * 100),
                        "F1-Score": val
                    })

            plot_df = pd.DataFrame(plot_rows)
            fig = px.line(
                plot_df,
                x="Missing Rate (%)", y="F1-Score",
                color="Model",
                color_discrete_map=MODEL_COLORS,
                markers=True,
                title=f"F1-Score vs Missing Rate — {mechanism} | {strategy.capitalize()}"
            )
            fig.update_layout(yaxis_range=[0.4, 1.05])
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Heatmap AUC ───────────────────────────────────────────────────────────
    st.subheader("Heatmap AUC (termasuk Baseline 0%)")
    for mechanism in (["MCAR", "MAR"] if sel_mech == "Semua" else [sel_mech]):
        st.markdown(f"**{mechanism}**")
        cols_heat = st.columns(2)
        for i, strategy in enumerate(
            ["imputation", "listwise"] if sel_strat == "Semua"
            else [sel_strat]
        ):
            with cols_heat[i if sel_strat == "Semua" else 0]:
                pivot = results_df[
                    (results_df["mechanism"] == mechanism) &
                    (results_df["strategy"]  == strategy)
                ].pivot_table(
                    index="model", columns="level_pct",
                    values="roc_auc", aggfunc="mean"
                )
                for name in MODEL_COLORS:
                    base_val = baseline_df.loc[
                        baseline_df["Model"] == name, "AUC"
                    ].values
                    if len(base_val) > 0:
                        pivot.loc[name, "0%"] = float(base_val[0])
                pivot = pivot.reindex(
                    columns=[c for c in ["0%","10%","20%","30%","40%"]
                             if c in pivot.columns]
                )
                fig_h, ax_h = plt.subplots(figsize=(6, 3))
                sns.heatmap(
                    pivot, annot=True, fmt=".3f",
                    cmap="RdYlGn", vmin=0.5, vmax=1.0,
                    ax=ax_h, linewidths=0.5
                )
                ax_h.set_title(
                    f"AUC — {mechanism} | {strategy.capitalize()}",
                    fontsize=10
                )
                ax_h.set_xlabel("Level Missing")
                ax_h.set_ylabel("")
                plt.tight_layout()
                st.pyplot(fig_h)
                plt.close()

    st.divider()

    # ── Tabel delta F1 ────────────────────────────────────────────────────────
    st.subheader("Rata-rata Delta F1 per Mekanisme Missing Data")

    delta_summary = (
        results_df.groupby(
            ["model", "mechanism"]
        )["delta_f1"]
        .mean()
        .round(4)
        .reset_index()
    )

    delta_summary.columns = [
        "Model",
        "Mekanisme",
        "Rata-rata Δ F1"
    ]

    delta_summary.index = range(1, len(delta_summary) + 1)

    st.dataframe(
        delta_summary,
        column_config={
            "Rata-rata Δ F1": st.column_config.NumberColumn(
                format="%.4f"
            )
        },
        use_container_width=True
    )

    st.caption(
        "Nilai Δ F1 yang semakin mendekati 0 menunjukkan model semakin robust terhadap missing data."
    )
# ==============================================================================
# XGBOOST EVALUATION
# ==============================================================================
elif menu == "📈 XGBoost Evaluation":
    st.title("📈 XGBoost — Evaluasi Detail")

    # ── Metrik baseline ───────────────────────────────────────────────────────
    xgb_row = baseline_df[baseline_df["Model"] == "XGBoost"]
    if len(xgb_row) > 0:
        r = xgb_row.iloc[0]
        cols = st.columns(5)
        for col, metric in zip(
            cols, ["ACCURACY", "PRECISION", "RECALL", "F1", "AUC"]
        ):
            with col:
                val = r[metric] if metric in r.index else "—"
                st.metric(metric, f"{val:.3f}" if isinstance(val, float) else val)

    st.divider()

    # ── Kurva ROC ─────────────────────────────────────────────────────────────
    st.subheader("Kurva ROC")
    y_prob    = xgb_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    fig = px.area(
        x=fpr, y=tpr,
        title=f"Kurva ROC XGBoost (AUC = {roc_auc_val:.3f})",
        labels={"x": "False Positive Rate", "y": "True Positive Rate"}
    )
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="gray", dash="dash"),
        name="Random (AUC=0.500)"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.info(f"""
    Nilai AUC sebesar {roc_auc_val:.3f} menunjukkan kemampuan diskriminasi
    yang sangat baik. Model memiliki probabilitas {roc_auc_val*100:.1f}%
    untuk memberikan skor lebih tinggi kepada pasien CKD dibandingkan
    Non-CKD yang dipilih secara acak.
    """)

    st.divider()

    # ── Confusion matrix ──────────────────────────────────────────────────────
    st.subheader("Confusion Matrix")
    y_pred = xgb_model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-CKD", "CKD"],
        yticklabels=["Non-CKD", "CKD"],
        ax=ax_cm, cbar=False
    )
    ax_cm.set_xlabel("Prediksi")
    ax_cm.set_ylabel("Aktual")
    ax_cm.set_title("Confusion Matrix — XGBoost Baseline")
    plt.tight_layout()
    st.pyplot(fig_cm)
    plt.close()

    tn, fp, fn, tp = cm.ravel()
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("True Negative",  str(tn))
    with col2: st.metric("False Positive", str(fp))
    with col3: st.metric("False Negative", str(fn))
    with col4: st.metric("True Positive",  str(tp))

    st.info(f"""
    Model berhasil mengklasifikasikan {tn + tp} dari {len(y_test)} sampel
    dengan benar (accuracy {(tn+tp)/len(y_test)*100:.1f}%). False Negative
    sebesar {fn} berarti {fn} pasien CKD tidak terdeteksi — nilai ini
    penting dalam konteks klinis karena missed diagnosis lebih berbahaya
    daripada false alarm.
    """)

    st.divider()

    # ── Degradasi XGBoost di semua skenario ───────────────────────────────────
    st.subheader("Degradasi Performa XGBoost (Semua Skenario)")
    xgb_scen = results_df[results_df["model"] == "XGBoost"].copy()
    xgb_scen["Label"] = (
        xgb_scen["mechanism"] + " | " + xgb_scen["strategy"]
    )
    fig_xgb = px.line(
        xgb_scen,
        x="level", y="f1",
        color="Label",
        markers=True,
        title="XGBoost F1-Score vs Missing Rate (Semua Kombinasi)",
        labels={"level": "Missing Rate", "f1": "F1-Score"}
    )
    fig_xgb.update_layout(yaxis_range=[0.4, 1.05])
    st.plotly_chart(fig_xgb, use_container_width=True)

# ==============================================================================
# SHAP INTERPRETATION
# ==============================================================================
elif menu == "🧠 SHAP Interpretation":
    st.title("🧠 SHAP Interpretation — XGBoost")
    st.markdown("""
    Analisis SHAP dilakukan pada model **XGBoost** untuk menjawab
    rumusan masalah keempat:
                
    Apakah fitur penting tetap konsisten
    pada berbagai tingkat missing value?
    """)

    def shap_bar(df, title, color="#E8A838"):
        fig = px.bar(
            df.sort_values("Mean_SHAP", ascending=True),
            x="Mean_SHAP", y="Feature",
            orientation="h",
            title=title,
            color_discrete_sequence=[color],
            labels={"Mean_SHAP": "Mean |SHAP Value|"}
        )
        return fig

    tab1, tab2, tab3 = st.tabs(
        ["Baseline (0%)", "MCAR 40%", "MAR 40%"]
    )

    with tab1:
        col1, col2 = st.columns([1, 2])
        with col1:
            disp = shap_df[["Rank", "Feature", "Mean_SHAP"]].copy()
            disp.index = range(1, len(disp) + 1)
            st.dataframe(disp, use_container_width=True)
        with col2:
            st.plotly_chart(
                shap_bar(shap_df, "SHAP Feature Importance — Baseline (0%)"),
                use_container_width=True
            )
        st.info("""
        Pada kondisi baseline, BUN dan usia merupakan dua fitur dengan
        kontribusi terbesar terhadap prediksi CKD. Hal ini konsisten
        dengan literatur klinis yang menunjukkan BUN sebagai biomarker
        langsung fungsi ginjal.
        """)

    with tab2:
        col1, col2 = st.columns([1, 2])
        with col1:
            disp = shapmcar_df[["Rank", "Feature", "Mean_SHAP"]].copy()
            disp.index = range(1, len(disp) + 1)
            st.dataframe(disp, use_container_width=True)
        with col2:
            st.plotly_chart(
                shap_bar(
                    shapmcar_df, "SHAP Feature Importance — MCAR 40%",
                    "#2BAD7E"
                ),
                use_container_width=True
            )
        st.info("""
        Pada MCAR 40%, ranking fitur relatif konsisten dibandingkan
        baseline. BUN dan usia tetap mendominasi, menunjukkan bahwa
        XGBoost mempertahankan interpretabilitas meskipun 40% data hilang
        secara acak.
        """)

    with tab3:
        col1, col2 = st.columns([1, 2])
        with col1:
            disp = shapmar_df[["Rank", "Feature", "Mean_SHAP"]].copy()
            disp.index = range(1, len(disp) + 1)
            st.dataframe(disp, use_container_width=True)
        with col2:
            st.plotly_chart(
                shap_bar(
                    shapmar_df, "SHAP Feature Importance — MAR 40%",
                    "#D85A30"
                ),
                use_container_width=True
            )
        st.info("""
        Pada MAR 40%, terjadi pergeseran kecil pada bobot beberapa fitur
        sekunder. Namun fitur utama (BUN, usia) tetap stabil di posisi
        teratas, menunjukkan robustness interpretabilitas.
        """)

    st.divider()
    st.subheader("Heatmap Konsistensi Ranking Fitur SHAP")
    st.caption(
        "Semakin konsisten warna per baris, semakin stabil fitur tersebut."
    )

    pivot_rank = shap_consistency_df.pivot_table(
        index="Level",
        columns="Feature",
        values="Rank",
        aggfunc="mean"
    )

    level_order = ["0%", "10%", "20%", "30%", "40%"]
    pivot_rank  = pivot_rank.reindex(
        [l for l in level_order if l in pivot_rank.index]
    )

    fig_heat, ax_heat = plt.subplots(figsize=(12, 4))

    sns.heatmap(
        pivot_rank, annot=True, fmt=".0f",
        cmap="YlOrRd_r", vmin=1, vmax=10,
        ax=ax_heat, linewidths=0.5,
        cbar_kws={"label": "Ranking (1=paling penting)"}
    )
    ax_heat.set_title(
        "Konsistensi Ranking Fitur SHAP — XGBoost (MCAR, Imputasi)"
    )
    ax_heat.set_xlabel("Fitur")
    ax_heat.set_ylabel("Level Missing Value")
    plt.tight_layout()
    st.pyplot(fig_heat)
    plt.close()

    st.divider()
    st.subheader("Perubahan Ranking Top Fitur seiring Missing Rate")

    # Top-5 fitur dari baseline
    top5_feats = (
        shap_consistency_df[shap_consistency_df["Level"] == "0%"]
        .sort_values("Rank")
        .head(5)["Feature"]
        .tolist()
    )
    lv_keys = ["0%", "10%", "20%", "30%", "40%"]
    lv_x    = [0, 10, 20, 30, 40]
    colors  = px.colors.qualitative.Set2

    fig_line = go.Figure()
    for i, feat in enumerate(top5_feats):
        feat_data = shap_consistency_df[
            shap_consistency_df["Feature"] == feat
        ]
        ranks = []
        for lbl in lv_keys:
            row = feat_data[feat_data["Level"] == lbl]
            ranks.append(
                int(row["Rank"].values[0]) if len(row) > 0 else np.nan
            )
        fig_line.add_trace(go.Scatter(
            x=lv_x, y=ranks,
            mode="lines+markers",
            name=feat,
            line=dict(width=2, color=colors[i]),
            marker=dict(size=8)
        ))
    fig_line.update_layout(
        title="Perubahan Ranking Top-5 Fitur SHAP — XGBoost (MCAR)",
        xaxis_title="Level Missing Value (%)",
        yaxis_title="Ranking (1=paling penting)",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(tickvals=lv_x)
    )
    st.plotly_chart(fig_line, use_container_width=True)
    st.info("""
    Garis yang relatif datar menunjukkan fitur tersebut konsisten
    penting di semua level missing. Garis yang berfluktuasi
    mengindikasikan fitur lebih sensitif terhadap hilangnya data.
    """)

# ==============================================================================
# RESEARCH SUMMARY
# ==============================================================================
elif menu == "📝 Research Summary":
    st.title("📝 Research Summary")

    st.subheader("Jawaban Rumusan Masalah")
    rq_data = pd.DataFrame([
        ["RQ1", "Performa model pada baseline",
         "XGBoost memperoleh F1-score tertinggi sebesar 0,8673, sedangkan Logistic Regression memperoleh AUC tertinggi sebesar 0,9471. Random Forest menunjukkan performa yang kompetitif dengan selisih yang sangat kecil. FT-Transformer memiliki performa terendah dengan F1-score 0,7789 dan AUC 0,8397"],
        ["RQ2", "Pengaruh mekanisme MCAR dan MAR pada model",
         "MCAR menghasilkan pola degradasi yang lebih gradual dan dapat diprediksi. MAR menghasilkan pola yang lebih kompleks, terutama pada listwise deletion yang dapat menyebabkan penurunan performa secara drastis. Pada beberapa skenario imputasi, MAR bahkan menghasilkan peningkatan performa dibandingkan baseline"],
        ["RQ3", "Model dengan robustness terbaik",
         "Logistic Regression menunjukkan tingkat robustness terbaik dengan rata-rata delta F1-score sebesar -0,0088. Random Forest berada pada posisi kedua (-0,0098), diikuti XGBoost (-0,0164). FT-Transformer memiliki robustness terendah dengan delta F1-score sebesar -0,0408"],
        ["RQ4", "Pola degradasi setiap model",
         "Logistic Regression menunjukkan pola degradasi yang paling stabil dan linier. Random Forest relatif stabil dengan fluktuasi kecil. XGBoost stabil pada imputasi tetapi lebih sensitif terhadap listwise deletion. FT-Transformer menunjukkan pola degradasi yang tidak linear dengan fenomena cliff effect pada MAR 30 listwise deletion"],
         ["RQ5", "Fitur klinis paling berpengaruh",
         "BUN dan usia (RIDAGEYR) secara konsisten menjadi dua fitur terpenting pada seluruh level missing value. Posisi ketiga mengalami pergeseran dari ras/etnis (RIDRETH1) menjadi HbA1c (LBXGH) pada level missing value yang lebih tinggi"]
    ], columns=["RQ", "Aspek", "Temuan"])
    rq_data.index = range(1, len(rq_data) + 1)
    st.table(rq_data)

    st.divider()
    robustness_tbl = (
        results_df.groupby("model")[["delta_f1", "delta_roc_auc"]]
        .mean()
        .round(4)
        .reset_index()
    )

    robustness_tbl["|Δ F1|"] = robustness_tbl["delta_f1"].abs()
    robustness_tbl["|Δ AUC|"] = robustness_tbl["delta_roc_auc"].abs()

    robustness_tbl = (
        robustness_tbl
        .sort_values("|Δ F1|", ascending=True)
        .reset_index(drop=True)
    )

    robustness_tbl = robustness_tbl[
        ["model", "delta_f1", "delta_roc_auc", "|Δ F1|", "|Δ AUC|"]
    ]

    robustness_tbl.columns = [
        "Model",
        "Mean Δ F1",
        "Mean Δ AUC",
        "|Δ F1|",
        "|Δ AUC|"
    ]

    robustness_tbl.index = range(1, len(robustness_tbl) + 1)

    st.dataframe(
        robustness_tbl,
        use_container_width=True
    )

    st.caption(
        "Model diurutkan berdasarkan |Δ F1|. Semakin mendekati 0, semakin robust terhadap missing data."
    )

    st.divider()
    st.subheader("Performa Terbaik dan Terburuk per Model")
    best_rows, worst_rows = [], []
    for model_name in MODEL_COLORS:
        sub = results_df[results_df["model"] == model_name]
        if len(sub) == 0:
            continue
        best  = sub.loc[sub["f1"].idxmax()]
        worst = sub.loc[sub["f1"].idxmin()]
        best_rows.append({
            "Model": model_name,
            "Skenario Terbaik": f"{best['mechanism']} {best['level_pct']} {best['strategy']}",
            "F1 Terbaik": round(best["f1"], 4)
        })
        worst_rows.append({
            "Model": model_name,
            "Skenario Terburuk": f"{worst['mechanism']} {worst['level_pct']} {worst['strategy']}",
            "F1 Terburuk": round(worst["f1"], 4)
        })

    col1, col2 = st.columns(2)
    with col1:
        best_df = pd.DataFrame(best_rows)
        best_df.index = range(1, len(best_df) + 1)
        st.markdown("**Skenario Terbaik per Model**")
        st.dataframe(best_df, use_container_width=True)
    with col2:
        worst_df = pd.DataFrame(worst_rows)
        worst_df.index = range(1, len(worst_df) + 1)
        st.markdown("**Skenario Terburuk per Model**")
        st.dataframe(worst_df, use_container_width=True)

    st.divider()
    st.info("""
    XGBoost dipilih sebagai model terbaik secara keseluruhan karena mencapai F1-score baseline tertinggi (0,8673) sekaligus mempertahankan performa yang stabil pada berbagai skenario missing data. Logistic Regression merupakan model paling robust berdasarkan rata-rata delta F1 terkecil (−0,0088), namun memiliki performa baseline yang sedikit lebih rendah. Random Forest menunjukkan hasil yang kompetitif pada kedua aspek tersebut. FT-Transformer memperoleh performa dan robustness terendah, yang diduga disebabkan oleh keterbatasan ukuran dataset yang belum memadai untuk mengoptimalkan arsitektur transformer.
    """)

# ==============================================================================
# CKD RISK PREDICTION
# ==============================================================================
elif menu == "🩺 CKD Risk Prediction":
    st.title("🩺 CKD Risk Prediction")
    st.markdown("""
    Masukkan data klinis pasien untuk memprediksi risiko CKD menggunakan
    model **XGBoost** terbaik hasil penelitian.
    """)
    st.warning(
        "⚠️ Alat ini hanya untuk keperluan riset, "
        "bukan pengganti diagnosis medis profesional."
    )

    with st.form("pred_form"):
        col1, col2 = st.columns(2)
        with col1:
            age   = st.number_input("Usia (tahun)", 1, 100, 40, 1)
            gender_label = st.selectbox(
                "Jenis Kelamin", ["Male (Laki-laki)", "Female (Perempuan)"]
            )
            ethnicity_label = st.selectbox(
                "Ras/Etnis (RIDRETH1)",
                ["Mexican American", "Other Hispanic",
                 "Non-Hispanic White", "Non-Hispanic Black", "Other Race"]
            )
            bmi = st.number_input("BMI (kg/m²)", 10.0, 60.0, 27.0, 0.1,
                                  format="%.1f")
            bun = st.number_input("BUN (mg/dL)", 1.0, 150.0, 18.0, 0.1)

        with col2:
            systolic  = st.number_input("Tekanan Darah Sistolik (mmHg)",
                                        60, 250, 125, 1)
            diastolic = st.number_input("Tekanan Darah Diastolik (mmHg)",
                                        30, 150, 78, 1)
            hba1c     = st.number_input("HbA1c (%)", 3.0, 15.0, 5.7, 0.1,
                                        format="%.1f")
            total_chol = st.number_input("Total Kolesterol (mg/dL)",
                                         50.0, 400.0, 190.0, 1.0)
            hdl       = st.number_input("HDL Kolesterol (mg/dL)",
                                        10.0, 150.0, 52.0, 0.1)

        submitted = st.form_submit_button(
            "🔍 Prediksi Risiko CKD", use_container_width=True
        )

    if submitted:
        # ── Preprocessing konsisten dengan training pipeline ──────────────────
        gender_raw    = 1 if "Male" in gender_label else 2
        ethnicity_map = {
            "Mexican American": 1, "Other Hispanic": 2,
            "Non-Hispanic White": 3, "Non-Hispanic Black": 4,
            "Other Race": 5
        }
        ethnicity_raw = ethnicity_map[ethnicity_label]

        # Step 1: buat raw sample
        sample_raw = pd.DataFrame([[
            age, gender_raw, ethnicity_raw, bmi, bun,
            systolic, diastolic, hba1c, total_chol, hdl
        ]], columns=FEATURES)

        # Step 2: encode RIAGENDR (1→0, 2→1) — konsisten dengan notebook
        sample_proc = sample_raw.copy()
        sample_proc["RIAGENDR"] = sample_proc["RIAGENDR"].map({1: 0, 2: 1})

        # Step 3: imputasi (tidak ada missing tapi tetap apply untuk konsistensi)
        impute_stats = prep_config.get("impute_stats", {})
        for col, stat in impute_stats.items():
            if col in sample_proc.columns:
                sample_proc[col] = sample_proc[col].fillna(stat["value"])

        # Step 4: scaling numerik
        sample_scaled = sample_proc.copy()
        sample_scaled[NUM_COLS] = scaler.transform(sample_proc[NUM_COLS])

        # Step 5: prediksi
        prob = float(xgb_model.predict_proba(sample_scaled)[0][1])
        pred = int(prob >= 0.5)

        # ── Tampilkan hasil ───────────────────────────────────────────────────
        st.divider()
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Probabilitas CKD", f"{prob * 100:.1f}%")
        with c2:
            st.metric("Prediksi", "CKD" if pred == 1 else "Non-CKD")
        with c3:
            risk = (
                "🔴 Tinggi" if prob >= 0.7
                else ("🟡 Sedang" if prob >= 0.3 else "🟢 Rendah")
            )
            st.metric("Tingkat Risiko", risk)

        st.progress(float(prob))

        if prob >= 0.7:
            st.error(
                "Model memprediksi **risiko CKD tinggi**. "
                "Disarankan pemeriksaan laboratorium lanjutan."
            )
        elif prob >= 0.3:
            st.warning(
                "Model memprediksi **risiko CKD sedang**. "
                "Pantau kondisi secara berkala."
            )
        else:
            st.success(
                "Model memprediksi **risiko CKD rendah** "
                "berdasarkan data yang dimasukkan."
            )

        st.divider()
        st.subheader("Fitur Terpenting untuk Prediksi CKD")
        top_shap = shap_df.head(5)[["Rank", "Feature", "Mean_SHAP"]]
        top_shap.index = range(1, len(top_shap) + 1)
        st.dataframe(top_shap, use_container_width=True, hide_index=True)

    st.info("""
    Model XGBoost dilatih menggunakan data NHANES 2009–2018 dengan
    F1-Score 0.8673 dan AUC 0.944 pada kondisi baseline.
    Hasil prediksi bersifat indikatif untuk keperluan skrining
    dan tidak menggantikan diagnosis medis profesional.
    """)