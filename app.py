import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

# ==========================================
# KONFIGURASI HALAMAN & LEBAR OPTIMAL (~1050px)
# ==========================================
st.set_page_config(
    page_title="Analisis Pengeluaran Fast-Fashion Gen Z",
    page_icon="📊",
    layout="wide"
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1050px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

plt.style.use("dark_background")
plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5
})

# ==========================================
# LOAD, PREPROCESS, TRAIN & EXPORT JOBLIB
# ==========================================
@st.cache_data
def load_raw_data():
    return pd.read_csv("data_kuesioner_mentah (1).csv", sep=";")

@st.cache_resource
def prepare_and_train():
    data = load_raw_data()
    df = data.copy()

    # 1. Feature Engineering (Pra-Split)
    df["age"] = 2024 - df["yearborn"]
    df["mean_OAP"] = df[["OAP1", "OAP2", "OAP3", "OAP4", "OAP5"]].mean(axis=1)
    df["mean_OAN"] = df[["OAN1", "OAN2", "OAN3", "OAN4", "OAN5"]].mean(axis=1)
    df["mean_SA"]  = df[["SA1", "SA2", "SA3"]].mean(axis=1)

    df["place_marketplace"] = df["shoppingplace"].str.contains("Marketplace online", na=False).astype(int)
    df["place_socmed"]      = df["shoppingplace"].str.contains("Toko di media sosial", na=False).astype(int)
    df["place_brand_web"]   = df["shoppingplace"].str.contains("Website/aplikasi brand", na=False).astype(int)
    df["place_dept_store"]  = df["shoppingplace"].str.contains("Department store fisik", na=False).astype(int)
    df["place_brand_store"] = df["shoppingplace"].str.contains("Toko brand fisik", na=False).astype(int)
    df["place_thrift"]      = df["shoppingplace"].str.contains("Thrift", case=False, na=False).astype(int)
    df["place_boutique"]    = df["shoppingplace"].str.contains("Butik", na=False).astype(int)

    place_cols = [
        "place_marketplace", "place_socmed", "place_brand_web",
        "place_dept_store", "place_brand_store", "place_thrift", "place_boutique"
    ]
    df["total_places"] = df[place_cols].sum(axis=1)

    jabodetabek = ["DKI Jakarta", "Banten"]
    jawa_lain = ["Jawa Barat", "Jawa Tengah", "Jawa Timur", "Daerah Istimewa Yogyakarta"]
    df["region"] = df["province"].apply(
        lambda p: "Jabodetabek" if p in jabodetabek else ("Jawa_Non_Jabodetabek" if p in jawa_lain else "Luar_Jawa")
    )

    status_map = {
        "Pelajar/Mahasiswa": "Mahasiswa",
        "Bekerja/Penuh Waktu": "Bekerja_Penuh_Waktu",
        "karyawan swasta": "Bekerja_Penuh_Waktu",
        "Pekerja Penuh Waktu + Mahasiswa": "Bekerja_Penuh_Waktu",
        "Bekerja/Paruh Waktu": "Bekerja_Paruh_Waktu_Freelance",
        "Freelancer": "Bekerja_Paruh_Waktu_Freelance",
        "Wiraswasta/Pengusaha": "Wiraswasta",
        "Tidak bekerja/Mencari kerja": "Tidak_Bekerja",
        "Ibu Rumah Tangga": "Tidak_Bekerja"
    }
    df["status_clean"] = df["current_status"].map(status_map)

    target_map = {
        "Kurang dari IDR 100,000": 0,
        "IDR 100,000 - IDR 249,999": 0,
        "IDR 250,000 - IDR 499,000": 1,
        "IDR 500,000 - IDR 999,999": 2,
        "IDR 1,000,000 atau lebih": 2
    }
    y = df["avgexpenses"].map(target_map)
    X = df.drop(columns=["avgexpenses", "yearborn", "shoppingplace", "province", "current_status"], errors="ignore")

    # 2. Train-Test Split (70:30, Stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # 3. Encoding Pasca-Split (Anti Data Leakage)
    gender_mapping = {"Perempuan": 0, "Laki-Laki": 1}
    freq_mapping = {
        "Kurang dari sebulan sekali": 0,
        "Sekitar sebulan sekali": 1,
        "2-3 kali sebulan": 2,
        "Seminggu sekali atau lebih": 3
    }
    income_mapping = {
        "Kurang dari IDR 1,000,000": 0,
        "IDR 1,000,000 - IDR 2,499,999": 1,
        "IDR 2,500,000 - IDR 4,999,999": 2,
        "IDR 5,000,000 - IDR 9,999,999": 3,
        "IDR 10,000,000 atau lebih": 4
    }
    edu_mapping = {
        "SMA/SMK atau sederajat": 0,
        "D1/D2/D2 (Diploma)": 1,
        "S1 (Bachelor's Degree)": 2,
        "S2 (Master's Degree)": 3
    }

    for df_part in [X_train, X_test]:
        df_part["gender"] = df_part["gender"].map(gender_mapping)
        df_part["shoppingfreq"] = df_part["shoppingfreq"].map(freq_mapping).astype(int)
        df_part["avg_income"] = df_part["avg_income"].map(income_mapping).astype(int)
        df_part["last_education"] = df_part["last_education"].map(edu_mapping).astype(int)

    cs_cols = [f"CS{i}" for i in range(1, 13)]
    nominal_cols = cs_cols + ["status_clean", "region"]

    X_train = pd.get_dummies(X_train, columns=nominal_cols, dtype=int)
    X_test  = pd.get_dummies(X_test, columns=nominal_cols, dtype=int)
    X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)

    # 4. Train Model Decision Tree & Random Forest
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred_dt_train = dt_model.predict(X_train)
    y_pred_dt_test  = dt_model.predict(X_test)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf_train = rf_model.predict(X_train)
    y_pred_rf_test  = rf_model.predict(X_test)

    # Simpan model terbaik (rf_model) beserta daftar fitur & nilai median ke joblib
    model_artifact = {
        "model": rf_model,
        "feature_columns": list(X_train.columns),
        "default_values": X_train.median(numeric_only=True).to_dict(),
        "class_names": ["Rendah (< IDR 250.000)", "Menengah (IDR 250.000 – 499.999)", "Tinggi (>= IDR 500.000)"]
    }
    joblib.dump(model_artifact, "rf_fastfashion_model.joblib")

    # 5. Stratified 5-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1_macro", "f1_weighted"]
    dt_cv = cross_validate(DecisionTreeClassifier(random_state=42), X_train, y_train, cv=skf, scoring=scoring)
    rf_cv = cross_validate(RandomForestClassifier(n_estimators=100, random_state=42), X_train, y_train, cv=skf, scoring=scoring)

    return {
        "df_fe": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "dt_model": dt_model,
        "rf_model": rf_model,
        "y_pred_dt_train": y_pred_dt_train,
        "y_pred_dt_test": y_pred_dt_test,
        "y_pred_rf_train": y_pred_rf_train,
        "y_pred_rf_test": y_pred_rf_test,
        "dt_cv": dt_cv,
        "rf_cv": rf_cv,
        "target_series": y,
        "artifact_path": "rf_fastfashion_model.joblib"
    }

raw_data = load_raw_data()
res = prepare_and_train()

# ==========================================
# HEADER MINIMALIS & RINGKASAN PROYEK
# ==========================================
st.markdown(
    """
    <div style="border-left: 5px solid #38bdf8; background-color: rgba(56, 189, 248, 0.10); padding: 20px 24px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="margin: 0 0 8px 0; font-size: 1.6rem; color: #f8fafc;">📊 Prediksi Tingkat Pengeluaran Fast-Fashion Generasi Z</h2>
        <p style="margin: 0; font-size: 0.98rem; color: #cbd5e1; line-height: 1.55;">
            Klasifikasi kategori pengeluaran bulanan konsumen Gen Z menggunakan algoritma <b>Decision Tree</b> dan <b>Random Forest</b>
            berdasarkan profil demografis, kebiasaan belanja, dan sikap psikologis.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Responden", f"{raw_data.shape[0]} Orang")
c2.metric("Fitur Akhir", f"{res['X_train'].shape[1]} Fitur")
c3.metric("Target Kelas", "3 Kelas")
c4.metric("Mean CV (RF)", f"{res['rf_cv']['test_accuracy'].mean()*100:.2f}%")

with st.expander("Ringkasan Metodologi & Definisi Fitur"):
    st.markdown(
        """
        * **Target Klasifikasi (`avgexpenses`):** Dikelompokkan menjadi 3 kelas ordinal: **Rendah** (`< IDR 250rb`), **Menengah** (`IDR 250rb–499rb`), dan **Tinggi** (`>= IDR 500rb`).
        * **Skema Evaluasi:** Pembagian data terstratifikasi **70:30** (214 latih, 93 uji) serta validasi silang **Stratified 5-Fold Cross-Validation**; seluruh *encoding* dilakukan pasca-*split* untuk mencegah *data leakage*.
        * **Fitur Utama:** `avg_income` (pendapatan bulanan), `shoppingfreq` (frekuensi belanja), `mean_OAP` (sikap positif), `mean_OAN` (sikap negatif), dan `mean_SA` (ambivalensi subjektif).
        """
    )

# ==========================================
# TIGA TAB UTAMA (EDA, PEMODELAN & SIMULASI)
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "Eksplorasi Data (EDA)",
    "Hasil Evaluasi Model",
    "Simulasi Prediksi Interaktif"
])

# ==========================================
# TAB 1: EKSPLORASI DATA (DATA UNDERSTANDING)
# ==========================================
with tab1:
    st.caption("Dataset bersih terdiri dari 307 baris dan 40 kolom awal tanpa nilai hilang maupun duplikat.")

    urutan_expenses = [
        "Kurang dari IDR 100,000",
        "IDR 100,000 - IDR 249,999",
        "IDR 250,000 - IDR 499,000",
        "IDR 500,000 - IDR 999,999",
        "IDR 1,000,000 atau lebih"
    ]
    label_exp_pendek = ["< 100rb", "100–249rb", "250–499rb", "500–999rb", ">= 1 Jt"]

    # 1. Distribusi Kategori Pengeluaran Awal & Setelah Penggabungan
    col_t1, col_t2 = st.columns(2)

    with col_t1:
        st.markdown("##### 1. Sebaran Pengeluaran Awal (5 Kategori)")
        exp_counts = raw_data["avgexpenses"].value_counts().reindex(urutan_expenses)

        fig1, ax1 = plt.subplots(figsize=(5.5, 3.6), dpi=140)
        fig1.patch.set_alpha(0.0)
        ax1.patch.set_alpha(0.0)
        bars = ax1.bar(label_exp_pendek, exp_counts.values, color="#38bdf8", width=0.55)
        ax1.set_ylabel("Responden")
        ax1.set_ylim(0, 145)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.grid(axis="y", linestyle="--", alpha=0.2)
        plt.xticks(rotation=12)
        for bar in bars:
            h = bar.get_height()
            pct = h / len(raw_data) * 100
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)}\n({pct:.1f}%)", ha="center", fontsize=8, color="#e2e8f0")
        plt.tight_layout()
        st.pyplot(fig1, use_container_width=True)
        st.caption("Kategori ekstrem (< 100rb dan >= 1 Jt) masing-masing di bawah 6%, sehingga digabung.")

    with col_t2:
        st.markdown("##### 2. Distribusi Target Baru (3 Kelas)")
        label_counts = res["target_series"].value_counts().sort_index()
        label_names = ["Rendah\n(< 250rb)", "Menengah\n(250–499rb)", "Tinggi\n(>= 500rb)"]

        fig2, ax2 = plt.subplots(figsize=(5.5, 3.6), dpi=140)
        fig2.patch.set_alpha(0.0)
        ax2.patch.set_alpha(0.0)
        bars2 = ax2.bar(label_names, label_counts.values, color=["#64748b", "#38bdf8", "#2dd4bf"], width=0.5)
        ax2.set_ylabel("Responden")
        ax2.set_ylim(0, 160)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="y", linestyle="--", alpha=0.2)
        for bar in bars2:
            h = bar.get_height()
            pct = h / len(raw_data) * 100
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)} ({pct:.1f}%)", ha="center", fontsize=8.5, color="#e2e8f0")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        st.caption("Penggabungan menjadi 3 kelas menghasilkan proporsi yang jauh lebih seimbang.")

    st.divider()

    # 2. Pengeluaran Berdasarkan Pendapatan & Frekuensi Belanja
    col_t3, col_t4 = st.columns(2)

    with col_t3:
        st.markdown("##### 3. Proporsi Pengeluaran per Pendapatan")
        urutan_income = [
            "Kurang dari IDR 1,000,000",
            "IDR 1,000,000 - IDR 2,499,999",
            "IDR 2,500,000 - IDR 4,999,999",
            "IDR 5,000,000 - IDR 9,999,999",
            "IDR 10,000,000 atau lebih"
        ]
        ct_inc = pd.crosstab(raw_data["avg_income"], res["target_series"], normalize="index") * 100
        ct_inc = ct_inc.reindex(index=urutan_income, columns=[0, 1, 2])
        ct_inc.index = ["< 1 Jt", "1–2,5 Jt", "2,5–5 Jt", "5–10 Jt", ">= 10 Jt"]

        fig3, ax3 = plt.subplots(figsize=(5.5, 3.6), dpi=140)
        fig3.patch.set_alpha(0.0)
        ax3.patch.set_alpha(0.0)
        ct_inc.plot(kind="bar", stacked=True, color=["#64748b", "#38bdf8", "#2dd4bf"], ax=ax3, width=0.55)
        ax3.set_ylabel("Persentase (%)")
        ax3.set_xlabel("")
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.xticks(rotation=0)
        ax3.legend(["Rendah", "Menengah", "Tinggi"], loc="upper right", frameon=True, facecolor="#0f172a")
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        st.caption("Pendapatan >= 5 Jt didominasi segmen pengeluaran Tinggi (hijau toska).")

    with col_t4:
        st.markdown("##### 4. Proporsi Pengeluaran per Frekuensi")
        urutan_freq = [
            "Kurang dari sebulan sekali",
            "Sekitar sebulan sekali",
            "2-3 kali sebulan",
            "Seminggu sekali atau lebih"
        ]
        ct_freq = pd.crosstab(raw_data["shoppingfreq"], res["target_series"], normalize="index") * 100
        ct_freq = ct_freq.reindex(index=urutan_freq, columns=[0, 1, 2])
        ct_freq.index = ["< 1x/bln", "1x/bln", "2–3x/bln", ">= 1x/mgg"]

        fig4, ax4 = plt.subplots(figsize=(5.5, 3.6), dpi=140)
        fig4.patch.set_alpha(0.0)
        ax4.patch.set_alpha(0.0)
        ct_freq.plot(kind="bar", stacked=True, color=["#64748b", "#38bdf8", "#2dd4bf"], ax=ax4, width=0.55)
        ax4.set_ylabel("Persentase (%)")
        ax4.set_xlabel("")
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)
        plt.xticks(rotation=0)
        ax4.get_legend().remove()
        plt.tight_layout()
        st.pyplot(fig4, use_container_width=True)
        st.caption("Belanja >= 2–3x/bln meningkatkan porsi pengeluaran Menengah & Tinggi.")

    st.divider()

    # 3. Heatmap Korelasi Fitur Utama
    st.markdown("##### 5. Korelasi Spearman Antar Fitur Utama")
    df_fe = res["df_fe"].copy()
    df_fe["target_3kelas"] = res["target_series"]
    df_fe["income_num"] = df_fe["avg_income"].map({
        "Kurang dari IDR 1,000,000": 0,
        "IDR 1,000,000 - IDR 2,499,999": 1,
        "IDR 2,500,000 - IDR 4,999,999": 2,
        "IDR 5,000,000 - IDR 9,999,999": 3,
        "IDR 10,000,000 atau lebih": 4
    })
    df_fe["freq_num"] = df_fe["shoppingfreq"].map({
        "Kurang dari sebulan sekali": 0,
        "Sekitar sebulan sekali": 1,
        "2-3 kali sebulan": 2,
        "Seminggu sekali atau lebih": 3
    })

    fitur_corr = ["target_3kelas", "income_num", "freq_num", "age", "mean_OAP", "mean_OAN", "mean_SA", "pricefashion"]
    fig5, ax5 = plt.subplots(figsize=(8.5, 4.0), dpi=140)
    fig5.patch.set_alpha(0.0)
    sns.heatmap(
        df_fe[fitur_corr].corr(method="spearman"),
        annot=True, fmt=".2f", cmap="GnBu", vmin=-0.3, vmax=0.6,
        ax=ax5, cbar=True, annot_kws={"size": 8.5}
    )
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig5, use_container_width=True)
    st.caption("Pendapatan (`income_num`, r = 0,31) dan frekuensi belanja (`freq_num`, r = 0,22) berkorelasi paling positif terhadap tingkat pengeluaran.")

# ==========================================
# TAB 2: HASIL EVALUASI MODEL
# ==========================================
with tab2:
    y_train = res["y_train"]
    y_test  = res["y_test"]
    y_pred_dt_train = res["y_pred_dt_train"]
    y_pred_dt_test  = res["y_pred_dt_test"]
    y_pred_rf_train = res["y_pred_rf_train"]
    y_pred_rf_test  = res["y_pred_rf_test"]
    dt_cv = res["dt_cv"]
    rf_cv = res["rf_cv"]

    # 1. Tabel Perbandingan Performa
    st.markdown("##### 1. Perbandingan Metrik Evaluasi")
    perf_df = pd.DataFrame({
        "Model": [
            "Decision Tree (Train)",
            "Decision Tree (Test)",
            "Random Forest (Train)",
            "Random Forest (Test)"
        ],
        "Accuracy": [
            f"{accuracy_score(y_train, y_pred_dt_train)*100:.2f}%",
            f"{accuracy_score(y_test, y_pred_dt_test)*100:.2f}%",
            f"{accuracy_score(y_train, y_pred_rf_train)*100:.2f}%",
            f"{accuracy_score(y_test, y_pred_rf_test)*100:.2f}%"
        ],
        "Precision": [
            f"{precision_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "Recall": [
            f"{recall_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "F1-Score": [
            f"{f1_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "Mean 5-Fold CV": [
            "—",
            f"{dt_cv['test_accuracy'].mean()*100:.2f}%",
            "—",
            f"{rf_cv['test_accuracy'].mean()*100:.2f}%"
        ]
    })
    st.dataframe(perf_df, use_container_width=True, hide_index=True)
    st.caption("Baseline kelas mayoritas (Rendah): 43,01% pada data uji. Metrik Precision, Recall, dan F1-Score dihitung menggunakan rata-rata Macro.")

    st.divider()

    # 2. Confusion Matrix Berdampingan
    st.markdown("##### 2. Confusion Matrix pada Data Uji (n = 93)")
    cm_dt = confusion_matrix(y_test, y_pred_dt_test)
    cm_rf = confusion_matrix(y_test, y_pred_rf_test)
    kelas_labels = ["Rendah", "Menengah", "Tinggi"]

    col_cm1, col_cm2 = st.columns(2)

    with col_cm1:
        st.caption("Decision Tree")
        fig_cm1, ax_cm1 = plt.subplots(figsize=(4.6, 3.5), dpi=140)
        fig_cm1.patch.set_alpha(0.0)
        sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Blues", xticklabels=kelas_labels, yticklabels=kelas_labels, cbar=False, ax=ax_cm1, annot_kws={"size": 12, "weight": "bold"})
        ax_cm1.set_xlabel("Prediksi")
        ax_cm1.set_ylabel("Aktual")
        plt.tight_layout()
        st.pyplot(fig_cm1, use_container_width=True)
        st.caption(f"Benar: {np.trace(cm_dt)} dari 93 responden (selisih train–test +49,46 poin).")

    with col_cm2:
        st.caption("Random Forest")
        fig_cm2, ax_cm2 = plt.subplots(figsize=(4.6, 3.5), dpi=140)
        fig_cm2.patch.set_alpha(0.0)
        sns.heatmap(cm_rf, annot=True, fmt="d", cmap="GnBu", xticklabels=kelas_labels, yticklabels=kelas_labels, cbar=False, ax=ax_cm2, annot_kws={"size": 12, "weight": "bold"})
        ax_cm2.set_xlabel("Prediksi")
        ax_cm2.set_ylabel("Aktual")
        plt.tight_layout()
        st.pyplot(fig_cm2, use_container_width=True)
        st.caption(f"Benar: {np.trace(cm_rf)} dari 93 responden (Recall Rendah 72,50%, Precision Tinggi 66,67%).")

    st.divider()

    # 3. Validasi Silang & Feature Importance Berdampingan
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown("##### 3. Stabilitas Stratified 5-Fold CV")
        fig_cv, ax_cv = plt.subplots(figsize=(5.2, 3.6), dpi=140)
        fig_cv.patch.set_alpha(0.0)
        ax_cv.patch.set_alpha(0.0)
        folds = [f"F{i}" for i in range(1, 6)]
        ax_cv.plot(folds, dt_cv["test_accuracy"] * 100, marker="o", label="Decision Tree (40,20%)", color="#94a3b8", linewidth=2.0)
        ax_cv.plot(folds, rf_cv["test_accuracy"] * 100, marker="s", label="Random Forest (51,88%)", color="#38bdf8", linewidth=2.2)
        ax_cv.set_ylabel("Accuracy (%)")
        ax_cv.set_ylim(25, 68)
        ax_cv.spines["top"].set_visible(False)
        ax_cv.spines["right"].set_visible(False)
        ax_cv.grid(True, linestyle="--", alpha=0.2)
        ax_cv.legend(loc="lower right", frameon=True, facecolor="#0f172a")
        plt.tight_layout()
        st.pyplot(fig_cv, use_container_width=True)
        st.caption("Random Forest lebih konsisten (+11,68 poin rata-rata akurasi CV).")

    with col_m2:
        st.markdown("##### 4. Top 7 Fitur Paling Berpengaruh (RF)")
        feat_imp = pd.Series(res["rf_model"].feature_importances_, index=res["X_train"].columns).sort_values(ascending=False).head(7) * 100
        feat_imp_plot = feat_imp.sort_values()

        fig_fi, ax_fi = plt.subplots(figsize=(5.2, 3.6), dpi=140)
        fig_fi.patch.set_alpha(0.0)
        ax_fi.patch.set_alpha(0.0)
        bars_fi = ax_fi.barh(feat_imp_plot.index, feat_imp_plot.values, color="#2dd4bf", height=0.55)
        ax_fi.set_xlabel("Importance (%)")
        ax_fi.set_xlim(0, feat_imp_plot.max() + 2.5)
        ax_fi.spines["top"].set_visible(False)
        ax_fi.spines["right"].set_visible(False)
        ax_fi.grid(axis="x", linestyle="--", alpha=0.2)
        for bar in bars_fi:
            w = bar.get_width()
            ax_fi.text(w + 0.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8, color="#e2e8f0")
        plt.tight_layout()
        st.pyplot(fig_fi, use_container_width=True)
        st.caption("Variabel sikap psikologis, usia, dan pendapatan mendominasi pemisahan.")

    st.divider()

    # 4. Kesimpulan Pemilihan Model & Visualisasi Struktur Decision Tree Kontras Tinggi
    st.markdown("##### 5. Model Terpilih & Struktur Pohon Keputusan")
    st.info(
        "**Model Terpilih: Random Forest.** Meskipun pohon tunggal (*Decision Tree*) mencatat akurasi 50,54% pada satu pembagian acak, "
        "model tersebut mengalami *overfitting* ekstrem (akurasi latih 100%). **Random Forest** jauh lebih stabil pada pengujian lintas lipatan "
        "(*Mean 5-Fold CV* **51,88%** vs **40,20%**)."
    )

    with st.expander("Lihat Visualisasi Struktur Decision Tree (Kedalaman 2)", expanded=True):
        st.caption("Setiap kotak menampilkan aturan pemisahan fitur, nilai Gini, jumlah sampel, distribusi kelas [Rendah, Menengah, Tinggi], dan kelas dominan.")
        fig_tree, ax_tree = plt.subplots(figsize=(15, 6.8), dpi=180)
        fig_tree.patch.set_facecolor("#f8fafc")
        ax_tree.set_facecolor("#f8fafc")

        annotations = plot_tree(
            res["dt_model"],
            feature_names=list(res["X_train"].columns),
            class_names=["Rendah", "Menengah", "Tinggi"],
            filled=True,
            rounded=True,
            max_depth=2,
            fontsize=10,
            impurity=True,
            ax=ax_tree
        )

        # Paksa warna teks, kotak, dan garis panah penghubung agar kontras maksimal
        for text_obj in annotations:
            text_obj.set_color("#0f172a")
            text_obj.set_fontweight("medium")
            bbox = text_obj.get_bbox_patch()
            if bbox is not None:
                bbox.set_edgecolor("#475569")
                bbox.set_linewidth(1.1)
            if text_obj.arrow_patch is not None:
                text_obj.arrow_patch.set_color("#1e293b")
                text_obj.arrow_patch.set_linewidth(1.3)

        plt.tight_layout(pad=1.2)
        st.pyplot(fig_tree, use_container_width=True)

# ==========================================
# TAB 3: SIMULASI PREDIKSI INTERAKTIF (JOBLIB)
# ==========================================
with tab3:
    st.markdown("##### Simulasi Prediksi Tingkat Pengeluaran Konsumen Gen Z")
    st.caption(
        "Masukkan profil demografis, kebiasaan belanja, dan rata-rata skor sikap psikologis konsumen. "
        "Prediksi diproses langsung menggunakan model terbaik **Random Forest** (`rf_fastfashion_model.joblib`)."
    )

    loaded_artifact = joblib.load(res["artifact_path"])
    rf_loaded = loaded_artifact["model"]
    feature_cols = loaded_artifact["feature_columns"]
    default_vals = loaded_artifact["default_values"]
    class_labels_full = loaded_artifact["class_names"]

    with st.form("form_prediksi_konsumen"):
        col_in1, col_in2 = st.columns(2)

        with col_in1:
            st.markdown("**A. Profil Demografis & Kebiasaan Belanja**")
            input_age = st.slider("Usia Responden (Tahun)", min_value=15, max_value=30, value=21)
            input_gender = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-Laki"])
            input_income = st.selectbox(
                "Rata-Rata Pendapatan / Uang Saku Bulanan",
                [
                    "Kurang dari IDR 1,000,000",
                    "IDR 1,000,000 - IDR 2,499,999",
                    "IDR 2,500,000 - IDR 4,999,999",
                    "IDR 5,000,000 - IDR 9,999,999",
                    "IDR 10,000,000 atau lebih"
                ],
                index=1
            )
            input_freq = st.selectbox(
                "Frekuensi Belanja Fast-Fashion",
                [
                    "Kurang dari sebulan sekali",
                    "Sekitar sebulan sekali",
                    "2-3 kali sebulan",
                    "Seminggu sekali atau lebih"
                ],
                index=1
            )
            input_edu = st.selectbox(
                "Pendidikan Terakhir",
                [
                    "SMA/SMK atau sederajat",
                    "D1/D2/D2 (Diploma)",
                    "S1 (Bachelor's Degree)",
                    "S2 (Master's Degree)"
                ],
                index=0
            )
            input_status = st.selectbox(
                "Status Saat Ini",
                [
                    "Mahasiswa",
                    "Bekerja_Penuh_Waktu",
                    "Bekerja_Paruh_Waktu_Freelance",
                    "Wiraswasta",
                    "Tidak_Bekerja"
                ],
                index=0
            )
            input_region = st.selectbox(
                "Wilayah Domisili",
                ["Jabodetabek", "Jawa_Non_Jabodetabek", "Luar_Jawa"],
                index=1
            )

        with col_in2:
            st.markdown("**B. Skor Sikap Psikologis & Kanal Belanja (Skala 1–7)**")
            input_oap = st.slider(
                "Rata-rata Sikap Positif terhadap Fast-Fashion (`mean_OAP`)",
                min_value=1.0, max_value=7.0, value=4.4, step=0.1,
                help="Skala 1 (Sangat Tidak Setuju) hingga 7 (Sangat Setuju) terhadap daya tarik tren & harga terjangkau."
            )
            input_oan = st.slider(
                "Rata-rata Sikap Negatif / Kepedulian Dampak (`mean_OAN`)",
                min_value=1.0, max_value=7.0, value=4.6, step=0.1,
                help="Kesadaran terhadap limbah tekstil, dampak lingkungan, dan etika produksi."
            )
            input_sa = st.slider(
                "Rata-rata Ambivalensi Subjektif (`mean_SA`)",
                min_value=1.0, max_value=7.0, value=4.3, step=0.1,
                help="Konflik batin antara keinginan mengikuti tren dan rasa bersalah terhadap dampak lingkungan."
            )
            input_pricefashion = st.slider(
                "Sensitivitas Harga (`pricefashion`)",
                min_value=1, max_value=7, value=5
            )
            input_places = st.multiselect(
                "Kanal Belanja yang Digunakan",
                [
                    "Marketplace online",
                    "Toko di media sosial",
                    "Website/aplikasi brand",
                    "Department store fisik",
                    "Toko brand fisik",
                    "Thrift",
                    "Butik"
                ],
                default=["Marketplace online", "Toko brand fisik"]
            )

        submitted = st.form_submit_button("Prediksi Kategori Pengeluaran", type="primary", use_container_width=True)

    if submitted:
        # Siapkan vektor fitur 79 kolom berdasarkan baseline median dataset latih
        input_row = default_vals.copy()

        income_map_in = {
            "Kurang dari IDR 1,000,000": 0,
            "IDR 1,000,000 - IDR 2,499,999": 1,
            "IDR 2,500,000 - IDR 4,999,999": 2,
            "IDR 5,000,000 - IDR 9,999,999": 3,
            "IDR 10,000,000 atau lebih": 4
        }
        freq_map_in = {
            "Kurang dari sebulan sekali": 0,
            "Sekitar sebulan sekali": 1,
            "2-3 kali sebulan": 2,
            "Seminggu sekali atau lebih": 3
        }
        edu_map_in = {
            "SMA/SMK atau sederajat": 0,
            "D1/D2/D2 (Diploma)": 1,
            "S1 (Bachelor's Degree)": 2,
            "S2 (Master's Degree)": 3
        }

        input_row["age"] = input_age
        input_row["gender"] = 1 if input_gender == "Laki-Laki" else 0
        input_row["avg_income"] = income_map_in[input_income]
        input_row["shoppingfreq"] = freq_map_in[input_freq]
        input_row["last_education"] = edu_map_in[input_edu]
        input_row["mean_OAP"] = input_oap
        input_row["mean_OAN"] = input_oan
        input_row["mean_SA"] = input_sa
        input_row["pricefashion"] = input_pricefashion

        # Update indikator OAP1-5, OAN1-5, SA1-3 agar konsisten dengan nilai rata-rata
        for i in range(1, 6):
            if f"OAP{i}" in input_row:
                input_row[f"OAP{i}"] = round(input_oap)
            if f"OAN{i}" in input_row:
                input_row[f"OAN{i}"] = round(input_oan)
        for i in range(1, 4):
            if f"SA{i}" in input_row:
                input_row[f"SA{i}"] = round(input_sa)

        # Update kanal belanja
        place_mapping_in = {
            "Marketplace online": "place_marketplace",
            "Toko di media sosial": "place_socmed",
            "Website/aplikasi brand": "place_brand_web",
            "Department store fisik": "place_dept_store",
            "Toko brand fisik": "place_brand_store",
            "Thrift": "place_thrift",
            "Butik": "place_boutique"
        }
        for label_p, col_p in place_mapping_in.items():
            if col_p in input_row:
                input_row[col_p] = 1 if label_p in input_places else 0
        if "total_places" in input_row:
            input_row["total_places"] = len(input_places)

        # Reset & set one-hot status dan region
        for col in feature_cols:
            if col.startswith("status_clean_"):
                input_row[col] = 1 if col == f"status_clean_{input_status}" else 0
            elif col.startswith("region_"):
                input_row[col] = 1 if col == f"region_{input_region}" else 0

        X_user = pd.DataFrame([input_row])[feature_cols]
        pred_idx = int(rf_loaded.predict(X_user)[0])
        pred_proba = rf_loaded.predict_proba(X_user)[0] * 100

        st.divider()
        st.markdown("##### Hasil Prediksi Model Random Forest")

        res_col1, res_col2 = st.columns([1.15, 1])

        with res_col1:
            st.success(f"**Kategori Prediksi:** {class_labels_full[pred_idx]}")
            st.markdown(
                f"""
                * **Probabilitas Rendah (`< IDR 250rb`):** `{pred_proba[0]:.1f}%`
                * **Probabilitas Menengah (`IDR 250rb–499rb`):** `{pred_proba[1]:.1f}%`
                * **Probabilitas Tinggi (`>= IDR 500rb`):** `{pred_proba[2]:.1f}%`
                """
            )
            st.caption("Catatan: Fitur kuesioner gaya hidup tambahan (CS1–CS12) diisi otomatis menggunakan nilai median data latih.")

        with res_col2:
            fig_prob, ax_prob = plt.subplots(figsize=(4.8, 2.8), dpi=140)
            fig_prob.patch.set_alpha(0.0)
            ax_prob.patch.set_alpha(0.0)
            p_labels = ["Rendah", "Menengah", "Tinggi"]
            p_colors = ["#64748b", "#38bdf8", "#2dd4bf"]
            bars_p = ax_prob.barh(p_labels, pred_proba, color=p_colors, height=0.5)
            ax_prob.set_xlim(0, 108)
            ax_prob.set_xlabel("Probabilitas (%)")
            ax_prob.spines["top"].set_visible(False)
            ax_prob.spines["right"].set_visible(False)
            ax_prob.grid(axis="x", linestyle="--", alpha=0.2)
            for bar in bars_p:
                w = bar.get_width()
                ax_prob.text(w + 1.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, color="#e2e8f0")
            plt.tight_layout()
            st.pyplot(fig_prob, use_container_width=True)
