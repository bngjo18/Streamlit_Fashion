import streamlit as st
import pandas as pd
import numpy as np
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
# KONFIGURASI HALAMAN & GAYA VISUAL
# ==========================================
st.set_page_config(
    page_title="Prediksi Pengeluaran Fast-Fashion Gen Z",
    page_icon="🛍️",
    layout="wide"
)

plt.style.use("dark_background")

# ==========================================
# LOAD & PREPROCESS DATA (CACHED)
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
        "target_series": y
    }

raw_data = load_raw_data()
res = prepare_and_train()

# ==========================================
# HEADER BANNER & METRIK RINGKAS (GAYA SUBBAB 3.4)
# ==========================================
st.markdown(
    """
    <div style="background: linear-gradient(90deg, #d97706 0%, #f59e0b 100%); padding: 24px 28px; border-radius: 12px; margin-bottom: 18px;">
        <h2 style="color: #ffffff; margin: 0 0 8px 0; font-size: 1.85rem;">🛍️ Prediksi Tingkat Pengeluaran Fast-Fashion Gen Z</h2>
        <p style="color: #fef3c7; margin: 0; font-size: 1rem;">
            Berapa kategori pengeluaran bulanan konsumen Generasi Z pada produk fast-fashion? Aplikasi ini mengklasifikasikan tingkat pengeluaran
            memakai algoritma <b>Decision Tree</b> dan <b>Random Forest</b> berdasarkan faktor demografis, perilaku belanja, serta sikap psikologis.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)
m1.metric("Data responden", f"{raw_data.shape[0]} orang")
m2.metric("Jumlah fitur akhir", f"{res['X_train'].shape[1]} fitur")
m3.metric("Mean CV Random Forest", f"{res['rf_cv']['test_accuracy'].mean()*100:.2f}%")

with st.expander("Tentang proyek: tujuan, alur, dan arti fitur"):
    st.markdown(
        """
        * **Tujuan:** Mengklasifikasikan tingkat pengeluaran rata-rata bulanan konsumen Generasi Z (`avgexpenses`) ke dalam 3 kelas ordinal (*Rendah*, *Menengah*, *Tinggi*) dan membandingkan stabilitas performa antara **Decision Tree** dan **Random Forest**.
        * **Alur CRISP-DM:** *Data Understanding* (pemeriksaan kualitas 307 baris & 40 kolom) $\\rightarrow$ *Data Preparation* (*feature engineering* skor rata-rata sikap `mean_OAP`, `mean_OAN`, `mean_SA`, ekstraksi kanal belanja, serta *encoding* pasca-*split* untuk mencegah *data leakage*) $\\rightarrow$ *Modeling & Evaluation* (*train-test split* 70:30 terstratifikasi dan *Stratified 5-Fold Cross-Validation*).
        * **Arti Fitur Utama:** `avg_income` (pendapatan/uang saku bulanan), `shoppingfreq` (frekuensi belanja), `mean_OAP` (sikap positif), `mean_OAN` (sikap negatif), dan `mean_SA` (ambivalensi subjektif).
        """
    )

# ==========================================
# DUA TAB UTAMA (SESUAI SUBBAB 3.4)
# ==========================================
tab1, tab2 = st.tabs(["Eksplorasi data", "Hasil pemodelan"])

# ==========================================
# TAB 1: EKSPLORASI DATA
# ==========================================
with tab1:
    st.caption(
        f"Data lengkap terdiri dari {raw_data.shape[0]} responden dan {raw_data.shape[1]} atribut awal (0 nilai hilang, 0 baris duplikat). "
        "Data dibagi secara acak terstratifikasi (70:30): 214 responden untuk latih dan 93 responden untuk uji."
    )

    urutan_expenses = [
        "Kurang dari IDR 100,000",
        "IDR 100,000 - IDR 249,999",
        "IDR 250,000 - IDR 499,000",
        "IDR 500,000 - IDR 999,999",
        "IDR 1,000,000 atau lebih"
    ]

    # Chart 1: Distribusi Kategori Pengeluaran Asli (Lebar Penuh)
    st.subheader("Distribusi pengeluaran fast-fashion responden")
    st.caption("Sebaran kategori rata-rata pengeluaran bulanan pada dataset mentah sebelum pengelompokan kelas.")

    exp_counts = raw_data["avgexpenses"].value_counts().reindex(urutan_expenses)
    exp_prop = (raw_data["avgexpenses"].value_counts(normalize=True).reindex(urutan_expenses) * 100).round(2)

    fig1, ax1 = plt.subplots(figsize=(10, 3.6))
    fig1.patch.set_alpha(0.0)
    ax1.patch.set_alpha(0.0)
    bars = ax1.bar(exp_counts.index, exp_counts.values, color="#f59e0b", width=0.55)
    ax1.set_ylabel("Jumlah responden")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    plt.xticks(rotation=12, ha="right")
    for bar, pct in zip(bars, exp_prop.values):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{int(h)} ({pct}%)", ha="center", fontsize=9, color="white")
    plt.tight_layout()
    st.pyplot(fig1)

    st.info(
        "Pengeluaran didominasi kategori menengah-bawah: IDR 250.000–499.999 (39,41%) dan IDR 100.000–249.999 (37,79%), "
        "sedangkan kategori ekstrem (< IDR 100.000 dan >= IDR 1.000.000) sangat sedikit (< 6%), sehingga target digabung menjadi 3 kelas ordinal."
    )

    st.markdown("---")

    # Chart 2 & 3 Berdampingan: Proporsi Pengeluaran per Pendapatan & per Frekuensi Belanja
    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.subheader("Pengeluaran menurut pendapatan")
        st.caption("Proporsi pengeluaran bulanan pada tiap tingkat pendapatan/uang saku.")

        urutan_income = [
            "Kurang dari IDR 1,000,000",
            "IDR 1,000,000 - IDR 2,499,999",
            "IDR 2,500,000 - IDR 4,999,999",
            "IDR 5,000,000 - IDR 9,999,999",
            "IDR 10,000,000 atau lebih"
        ]
        label_income_pendek = ["< 1 Jt", "1 - 2,49 Jt", "2,5 - 4,99 Jt", "5 - 9,99 Jt", ">= 10 Jt"]
        ct_inc = pd.crosstab(raw_data["avg_income"], raw_data["avgexpenses"], normalize="index") * 100
        ct_inc = ct_inc.reindex(index=urutan_income, columns=urutan_expenses)
        ct_inc.index = label_income_pendek

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_alpha(0.0)
        ax2.patch.set_alpha(0.0)
        ct_inc.plot(kind="bar", stacked=True, color=["#ef4444", "#f59e0b", "#3b82f6", "#10b981", "#8b5cf6"], ax=ax2)
        ax2.set_ylabel("Persentase (%)")
        ax2.set_xlabel("Pendapatan per bulan")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.xticks(rotation=0)
        ax2.legend(title="Pengeluaran", fontsize=7.5, title_fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.02))
        plt.tight_layout()
        st.pyplot(fig2)

        st.info("Kelompok berpendapatan >= IDR 5 juta memiliki porsi pengeluaran tinggi (>= IDR 500 ribu) jauh lebih besar dibanding kelompok < IDR 2,5 juta.")

    with col_e2:
        st.subheader("Pengeluaran menurut frekuensi belanja")
        st.caption("Proporsi pengeluaran berdasarkan seberapa sering responden berbelanja.")

        urutan_freq = [
            "Kurang dari sebulan sekali",
            "Sekitar sebulan sekali",
            "2-3 kali sebulan",
            "Seminggu sekali atau lebih"
        ]
        label_freq_pendek = ["< 1x/bln", "1x/bln", "2-3x/bln", ">= 1x/mgg"]
        ct_freq = pd.crosstab(raw_data["shoppingfreq"], raw_data["avgexpenses"], normalize="index") * 100
        ct_freq = ct_freq.reindex(index=urutan_freq, columns=urutan_expenses)
        ct_freq.index = label_freq_pendek

        fig3, ax3 = plt.subplots(figsize=(6, 4))
        fig3.patch.set_alpha(0.0)
        ax3.patch.set_alpha(0.0)
        ct_freq.plot(kind="bar", stacked=True, color=["#ef4444", "#f59e0b", "#3b82f6", "#10b981", "#8b5cf6"], ax=ax3)
        ax3.set_ylabel("Persentase (%)")
        ax3.set_xlabel("Frekuensi belanja")
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        plt.xticks(rotation=0)
        ax3.get_legend().remove()
        plt.tight_layout()
        st.pyplot(fig3)

        st.info("Semakin sering frekuensi belanja (2–3 kali sebulan atau lebih), semakin besar proporsi pengeluaran pada segmen menengah hingga tinggi.")

    st.markdown("---")

    # Chart 4 & 5 Berdampingan: Distribusi Label 3 Kelas & Korelasi Spearman
    col_e3, col_e4 = st.columns(2)

    with col_e3:
        st.subheader("Distribusi label (3 kelas)")
        label_counts = res["target_series"].value_counts().sort_index()
        label_names = ["Rendah\n(< 250rb)", "Menengah\n(250-499rb)", "Tinggi\n(>= 500rb)"]

        fig4, ax4 = plt.subplots(figsize=(5.5, 4.2))
        fig4.patch.set_alpha(0.0)
        ax4.patch.set_alpha(0.0)
        bars4 = ax4.bar(label_names, label_counts.values, color=["#e11d48", "#10b981", "#f59e0b"], width=0.55)
        ax4.set_ylabel("Jumlah responden")
        ax4.set_ylim(0, 160)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)
        for bar in bars4:
            h = bar.get_height()
            pct = h / len(raw_data) * 100
            ax4.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)} ({pct:.2f}%)", ha="center", fontsize=9, color="white")
        plt.tight_layout()
        st.pyplot(fig4)

        st.info("Penggabungan 5 kategori menjadi 3 kelas ordinal menghasilkan proporsi yang lebih seimbang dan layak untuk klasifikasi multi-kelas.")

    with col_e4:
        st.subheader("Korelasi antar fitur utama")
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
        fig5, ax5 = plt.subplots(figsize=(5.8, 4.2))
        fig5.patch.set_alpha(0.0)
        sns.heatmap(df_fe[fitur_corr].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdYlBu_r", center=0, ax=ax5, cbar=True)
        plt.xticks(rotation=30, ha="right", fontsize=8.5)
        plt.yticks(rotation=0, fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig5)

        st.info("Pendapatan (`income_num`, r = 0,31) dan frekuensi belanja (`freq_num`, r = 0,22) memiliki korelasi positif paling nyata terhadap kelas pengeluaran.")

# ==========================================
# TAB 2: HASIL PEMODELAN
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

    # 1. Tabel Perbandingan Performa (Gaya Tabel Subbab 3.4)
    st.subheader("Perbandingan performa")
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
        "Precision (Macro)": [
            f"{precision_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{precision_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "Recall (Macro)": [
            f"{recall_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{recall_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "F1-score (Macro)": [
            f"{f1_score(y_train, y_pred_dt_train, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_test, y_pred_dt_test, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_train, y_pred_rf_train, average='macro', zero_division=0)*100:.2f}%",
            f"{f1_score(y_test, y_pred_rf_test, average='macro', zero_division=0)*100:.2f}%"
        ],
        "Mean 5-Fold CV": [
            "-",
            f"{dt_cv['test_accuracy'].mean()*100:.2f}%",
            "-",
            f"{rf_cv['test_accuracy'].mean()*100:.2f}%"
        ]
    })
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.caption(
        "Acuan tambahan, selalu menebak kelas mayoritas data latih (Rendah < 250rb): 43,01% pada data test.\n"
        "**Arti tiap metrik:** **Accuracy** = proporsi tebakan benar dari seluruh responden uji; "
        "**Precision** = ketepatan prediksi pada tiap kelas pengeluaran; "
        "**Recall** = seberapa banyak responden aktual pada tiap kelas yang berhasil dikenali; "
        "**F1-score** = rata-rata harmonis antara precision dan recall."
    )

    st.markdown("---")

    # 2. Confusion Matrix (Data Test) Berdampingan + Ringkasan Angka (Gaya Gambar 3.13)
    st.subheader("Confusion matrix (data test)")
    st.caption("Kotak diagonal (kiri atas ke kanan bawah) adalah jumlah tebakan model yang benar.")

    cm_dt = confusion_matrix(y_test, y_pred_dt_test)
    cm_rf = confusion_matrix(y_test, y_pred_rf_test)
    kelas_labels = ["Rendah", "Menengah", "Tinggi"]

    col_cm1, col_cm2 = st.columns(2)

    with col_cm1:
        st.markdown("**Decision Tree**")
        fig_cm1, ax_cm1 = plt.subplots(figsize=(5.2, 4.2))
        fig_cm1.patch.set_alpha(0.0)
        sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Oranges", xticklabels=kelas_labels, yticklabels=kelas_labels, cbar=False, ax=ax_cm1, annot_kws={"size": 14, "weight": "bold"})
        ax_cm1.set_xlabel("Prediksi")
        ax_cm1.set_ylabel("Aktual")
        plt.tight_layout()
        st.pyplot(fig_cm1)

        benar_dt = np.trace(cm_dt)
        salah_dt = len(y_test) - benar_dt
        st.markdown(
            f"""
            * **{cm_dt[0,0]}** responden kelas Rendah ditebak benar.
            * **{cm_dt[1,1]}** responden kelas Menengah ditebak benar.
            * **{cm_dt[2,2]}** responden kelas Tinggi ditebak benar.
            * Total **{benar_dt}** tebakan benar dan **{salah_dt}** salah dari 93 data uji.
            * *Selisih accuracy train dan test: +49,46 poin (indikasi overfitting pada pohon tunggal).*
            """
        )

    with col_cm2:
        st.markdown("**Random Forest**")
        fig_cm2, ax_cm2 = plt.subplots(figsize=(5.2, 4.2))
        fig_cm2.patch.set_alpha(0.0)
        sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Oranges", xticklabels=kelas_labels, yticklabels=kelas_labels, cbar=False, ax=ax_cm2, annot_kws={"size": 14, "weight": "bold"})
        ax_cm2.set_xlabel("Prediksi")
        ax_cm2.set_ylabel("Aktual")
        plt.tight_layout()
        st.pyplot(fig_cm2)

        benar_rf = np.trace(cm_rf)
        salah_rf = len(y_test) - benar_rf
        st.markdown(
            f"""
            * **{cm_rf[0,0]}** responden kelas Rendah ditebak benar (Recall 72,50%).
            * **{cm_rf[1,1]}** responden kelas Menengah ditebak benar (Recall 35,14%).
            * **{cm_rf[2,2]}** responden kelas Tinggi ditebak benar (Precision 66,67%).
            * Total **{benar_rf}** tebakan benar dan **{salah_rf}** salah dari 93 data uji.
            * *Mean CV Accuracy naik ke 51,88% (+11,68 poin dibanding Decision Tree).*
            """
        )

    st.markdown("---")

    # 3. Validasi Silang (Stratified 5-Fold Cross-Validation)
    st.subheader("Validasi stabilitas model (Stratified 5-Fold Cross-Validation)")
    fig_cv, ax_cv = plt.subplots(figsize=(9, 3.4))
    fig_cv.patch.set_alpha(0.0)
    ax_cv.patch.set_alpha(0.0)
    folds = [f"Fold {i}" for i in range(1, 6)]
    ax_cv.plot(folds, dt_cv["test_accuracy"] * 100, marker="o", label="Decision Tree (Mean: 40,20%)", color="#60a5fa", linewidth=2.2)
    ax_cv.plot(folds, rf_cv["test_accuracy"] * 100, marker="s", label="Random Forest (Mean: 51,88%)", color="#f59e0b", linewidth=2.2)
    ax_cv.set_ylabel("Accuracy (%)")
    ax_cv.set_ylim(25, 70)
    ax_cv.spines["top"].set_visible(False)
    ax_cv.spines["right"].set_visible(False)
    ax_cv.grid(True, linestyle="--", alpha=0.25)
    ax_cv.legend()
    plt.tight_layout()
    st.pyplot(fig_cv)

    st.markdown("---")

    # 4. Model yang Dipilih & Feature Importance (Gaya Gambar 3.14)
    st.subheader("Model yang dipilih")
    st.success(
        "**Random Forest**, berdasarkan stabilitas generalisasi pada Stratified 5-Fold Cross-Validation "
        "(Mean Accuracy Random Forest **51,88%**, Decision Tree **40,20%**)."
    )
    st.warning(
        "Meskipun akurasi Decision Tree sedikit lebih tinggi pada satu pembagian acak (50,54% vs 47,31%), "
        "pohon tunggal rentan mengalami *overfitting* pada 79 fitur hasil *encoding*. Random Forest jauh lebih "
        "stabil di seluruh lipatan validasi (mencapai **58,14%** pada Fold 3 dan Fold 4)."
    )

    st.subheader("Fitur yang paling dipakai Random Forest")
    feat_imp = pd.Series(res["rf_model"].feature_importances_, index=res["X_train"].columns).sort_values(ascending=False).head(8) * 100
    feat_imp_plot = feat_imp.sort_values()

    fig_fi, ax_fi = plt.subplots(figsize=(9, 3.8))
    fig_fi.patch.set_alpha(0.0)
    ax_fi.patch.set_alpha(0.0)
    bars_fi = ax_fi.barh(feat_imp_plot.index, feat_imp_plot.values, color="#f59e0b", height=0.6)
    ax_fi.set_xlabel("Tingkat Kepentingan Fitur (%)")
    ax_fi.set_xlim(0, feat_imp_plot.max() + 2.5)
    ax_fi.spines["top"].set_visible(False)
    ax_fi.spines["right"].set_visible(False)
    ax_fi.grid(axis="x", linestyle="--", alpha=0.25)
    for bar in bars_fi:
        w = bar.get_width()
        ax_fi.text(w + 0.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, color="white")
    plt.tight_layout()
    st.pyplot(fig_fi)

    st.subheader("Struktur Decision Tree (ditampilkan sampai kedalaman 2)")
    fig_tree, ax_tree = plt.subplots(figsize=(14, 5.5))
    fig_tree.patch.set_alpha(0.0)
    plot_tree(
        res["dt_model"],
        feature_names=list(res["X_train"].columns),
        class_names=["Rendah", "Menengah", "Tinggi"],
        filled=True,
        rounded=True,
        max_depth=2,
        fontsize=8.5,
        ax=ax_tree
    )
    plt.tight_layout()
    st.pyplot(fig_tree)
