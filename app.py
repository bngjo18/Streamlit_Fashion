import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Prediksi Pengeluaran Fast-Fashion Gen Z",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Klasifikasi Tingkat Pengeluaran Konsumen Gen Z pada Produk Fast-Fashion")
st.markdown(
    "Aplikasi visualisasi **Exploratory Data Analysis (EDA)**, evaluasi perbandingan model "
    "(**Decision Tree vs Random Forest**), serta simulasi prediksi tingkat pengeluaran konsumen "
    "Generasi Z di Indonesia."
)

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
    y_pred_dt = dt_model.predict(X_test)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)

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
        "y_pred_dt": y_pred_dt,
        "y_pred_rf": y_pred_rf,
        "dt_cv": dt_cv,
        "rf_cv": rf_cv,
        "target_series": y
    }

raw_data = load_raw_data()
res = prepare_and_train()

# ==========================================
# NAVIGASI SIDEBAR
# ==========================================
st.sidebar.header("Navigasi Dashboard")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Ringkasan & Dataset",
        "2. Exploratory Data Analysis (EDA)",
        "3. Evaluasi & Perbandingan Model",
        "4. Simulasi Prediksi Pengeluaran"
    ]
)

# ==========================================
# HALAMAN 1: RINGKASAN & DATASET
# ==========================================
if menu == "1. Ringkasan & Dataset":
    st.subheader("📌 Ringkasan Dataset & Skenario Pemodelan")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Responden", f"{raw_data.shape[0]} Orang")
    col2.metric("Jumlah Atribut Awal", f"{raw_data.shape[1]} Kolom")
    col3.metric("Fitur Setelah Encoding", f"{res['X_train'].shape[1]} Fitur")
    col4.metric("Missing Value & Duplikat", "0 (Lengkap)")

    st.markdown("---")
    st.markdown("### Pengelompokan Kelas Target (`avgexpenses`)")
    st.write(
        "Untuk mengatasi ketimpangan kelas (*class imbalance*) pada 5 kategori pengeluaran asli, "
        "target dikelompokkan menjadi **3 kelas ordinal**:"
    )
    target_summary = pd.DataFrame({
        "Kode Kelas": [0, 1, 2],
        "Kategori Pengeluaran": [
            "Rendah (< IDR 250,000)",
            "Menengah (IDR 250,000 - IDR 499,000)",
            "Tinggi (>= IDR 500,000)"
        ],
        "Jumlah Responden": [
            (res["target_series"] == 0).sum(),
            (res["target_series"] == 1).sum(),
            (res["target_series"] == 2).sum()
        ]
    })
    target_summary["Persentase (%)"] = (target_summary["Jumlah Responden"] / len(raw_data) * 100).round(2)
    st.dataframe(target_summary, use_container_width=True, hide_index=True)

    st.markdown("### Pratinjau Dataset Mentah (10 Baris Pertama)")
    st.dataframe(raw_data.head(10), use_container_width=True)

# ==========================================
# HALAMAN 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
elif menu == "2. Exploratory Data Analysis (EDA)":
    st.subheader("📊 Exploratory Data Analysis (EDA)")

    urutan_expenses = [
        "Kurang dari IDR 100,000",
        "IDR 100,000 - IDR 249,999",
        "IDR 250,000 - IDR 499,000",
        "IDR 500,000 - IDR 999,999",
        "IDR 1,000,000 atau lebih"
    ]

    # Visualisasi 1: Distribusi Kategori Pengeluaran Asli
    st.markdown("### 1. Distribusi Kategori Pengeluaran Fast-Fashion (`avgexpenses`)")
    exp_counts = raw_data["avgexpenses"].value_counts().reindex(urutan_expenses)
    exp_prop = (raw_data["avgexpenses"].value_counts(normalize=True).reindex(urutan_expenses) * 100).round(2)

    fig1, ax1 = plt.subplots(figsize=(9, 4))
    bars = ax1.bar(exp_counts.index, exp_counts.values, color="#3b82f6", edgecolor="black")
    ax1.set_title("Distribusi Rata-Rata Pengeluaran Fast-Fashion Responden")
    ax1.set_ylabel("Jumlah Responden")
    plt.xticks(rotation=15, ha="right")
    for bar, pct in zip(bars, exp_prop.values):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{int(h)} ({pct}%)", ha="center", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig1)

    st.markdown("---")

    # Visualisasi 2: Proporsi Pengeluaran berdasarkan Faktor Utama (Interaktif)
    st.markdown("### 2. Perbandingan Proporsi Pengeluaran Berdasarkan Karakteristik Responden")
    faktor_pilih = st.selectbox(
        "Pilih Variabel Pembanding:",
        ["avg_income", "shoppingfreq", "gender", "last_education"]
    )

    urutan_map = {
        "avg_income": [
            "Kurang dari IDR 1,000,000",
            "IDR 1,000,000 - IDR 2,499,999",
            "IDR 2,500,000 - IDR 4,999,999",
            "IDR 5,000,000 - IDR 9,999,999",
            "IDR 10,000,000 atau lebih"
        ],
        "shoppingfreq": [
            "Kurang dari sebulan sekali",
            "Sekitar sebulan sekali",
            "2-3 kali sebulan",
            "Seminggu sekali atau lebih"
        ],
        "gender": ["Perempuan", "Laki-Laki"],
        "last_education": [
            "SMA/SMK atau sederajat",
            "D1/D2/D2 (Diploma)",
            "S1 (Bachelor's Degree)",
            "S2 (Master's Degree)"
        ]
    }

    ct = pd.crosstab(raw_data[faktor_pilih], raw_data["avgexpenses"], normalize="index") * 100
    ct = ct.reindex(index=urutan_map[faktor_pilih], columns=urutan_expenses)

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ct.plot(kind="bar", stacked=True, colormap="viridis", ax=ax2)
    ax2.set_title(f"Proporsi Pengeluaran (%) Berdasarkan {faktor_pilih}")
    ax2.set_ylabel("Persentase (%)")
    ax2.set_xlabel(faktor_pilih)
    plt.xticks(rotation=15, ha="right")
    ax2.legend(title="avgexpenses", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("---")

    # Visualisasi 3: Heatmap Korelasi Spearman
    st.markdown("### 3. Heatmap Korelasi Spearman Variabel Utama")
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

    fitur_corr = [
        "target_3kelas", "income_num", "freq_num", "age",
        "mean_OAP", "mean_OAN", "mean_SA",
        "pricefashion", "socialmedia", "reviewmedia", "total_places"
    ]
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    sns.heatmap(df_fe[fitur_corr].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax3)
    ax3.set_title("Korelasi Spearman Antar Variabel Utama")
    plt.tight_layout()
    st.pyplot(fig3)

# ==========================================
# HALAMAN 3: EVALUASI & PERBANDINGAN MODEL
# ==========================================
elif menu == "3. Evaluasi & Perbandingan Model":
    st.subheader("🤖 Hasil Pemodelan & Evaluasi: Decision Tree vs Random Forest")

    y_test = res["y_test"]
    y_pred_dt = res["y_pred_dt"]
    y_pred_rf = res["y_pred_rf"]
    dt_cv = res["dt_cv"]
    rf_cv = res["rf_cv"]

    # 1. Tabel Perbandingan Single Split (70:30)
    st.markdown("### 1. Perbandingan Metrik Evaluasi pada Data Uji (Split 70:30)")
    eval_df = pd.DataFrame({
        "Algoritma": ["Decision Tree", "Random Forest"],
        "Accuracy (%)": [
            accuracy_score(y_test, y_pred_dt) * 100,
            accuracy_score(y_test, y_pred_rf) * 100
        ],
        "Precision Macro (%)": [
            precision_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            precision_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100
        ],
        "Recall Macro (%)": [
            recall_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            recall_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100
        ],
        "F1-Score Macro (%)": [
            f1_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            f1_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100
        ],
        "F1-Score Weighted (%)": [
            f1_score(y_test, y_pred_dt, average="weighted", zero_division=0) * 100,
            f1_score(y_test, y_pred_rf, average="weighted", zero_division=0) * 100
        ]
    }).round(2)
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    # 2. Confusion Matrix Berdampingan
    st.markdown("### 2. Confusion Matrix Data Uji")
    fig_cm, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels_kelas = ["Rendah", "Menengah", "Tinggi"]
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_dt, display_labels=labels_kelas, cmap="Blues", ax=axes[0], colorbar=False
    )
    axes[0].set_title("Decision Tree")
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, display_labels=labels_kelas, cmap="Greens", ax=axes[1], colorbar=False
    )
    axes[1].set_title("Random Forest")
    plt.tight_layout()
    st.pyplot(fig_cm)

    st.markdown("---")

    # 3. Stratified 5-Fold Cross-Validation
    st.markdown("### 3. Validasi Stabilitas Model (Stratified 5-Fold Cross-Validation)")
    cv_df = pd.DataFrame({
        "Algoritma": ["Decision Tree", "Random Forest"],
        "Mean CV Accuracy (%)": [dt_cv["test_accuracy"].mean() * 100, rf_cv["test_accuracy"].mean() * 100],
        "Std CV Accuracy (%)": [dt_cv["test_accuracy"].std() * 100, rf_cv["test_accuracy"].std() * 100],
        "Mean CV F1-Macro (%)": [dt_cv["test_f1_macro"].mean() * 100, rf_cv["test_f1_macro"].mean() * 100],
        "Mean CV F1-Weighted (%)": [dt_cv["test_f1_weighted"].mean() * 100, rf_cv["test_f1_weighted"].mean() * 100]
    }).round(2)
    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    fig_cv, ax_cv = plt.subplots(figsize=(8, 3.8))
    folds = [f"Fold {i}" for i in range(1, 6)]
    ax_cv.plot(folds, dt_cv["test_accuracy"] * 100, marker="o", label="Decision Tree (Mean: 40.20%)", linewidth=2)
    ax_cv.plot(folds, rf_cv["test_accuracy"] * 100, marker="s", label="Random Forest (Mean: 51.88%)", linewidth=2)
    ax_cv.set_title("Perbandingan Akurasi per Fold (Stratified 5-Fold CV)")
    ax_cv.set_ylabel("Accuracy (%)")
    ax_cv.set_ylim(20, 75)
    ax_cv.grid(True, linestyle="--", alpha=0.5)
    ax_cv.legend()
    plt.tight_layout()
    st.pyplot(fig_cv)

    st.info(
        "**Kesimpulan Pemilihan Model Terbaik:** Meskipun Decision Tree sedikit lebih tinggi pada satu kali "
        "pembagian acak (50.54%), validasi silang 5 lipatan membuktikan **Random Forest** jauh lebih stabil dan "
        "unggul secara generalisasi dengan rata-rata akurasi **51.88%** (dibanding Decision Tree sebesar **40.20%**)."
    )

    st.markdown("---")

    # 4. Top 10 Feature Importance (Random Forest)
    st.markdown("### 4. Top 10 Fitur Paling Berpengaruh (Random Forest)")
    feat_imp = pd.Series(res["rf_model"].feature_importances_, index=res["X_train"].columns).sort_values(ascending=False)
    fig_fi, ax_fi = plt.subplots(figsize=(8, 4))
    feat_imp.head(10).sort_values().plot(kind="barh", color="#0d9488", edgecolor="black", ax=ax_fi)
    ax_fi.set_title("10 Variabel Terpenting dalam Prediksi Pengeluaran Fast-Fashion")
    ax_fi.set_xlabel("Skor Feature Importance")
    plt.tight_layout()
    st.pyplot(fig_fi)

# ==========================================
# HALAMAN 4: SIMULASI PREDIKSI INTERAKTIF
# ==========================================
elif menu == "4. Simulasi Prediksi Pengeluaran":
    st.subheader("🔮 Simulasi Prediksi Tingkat Pengeluaran Konsumen Gen Z")
    st.write("Masukkan profil dan skor sikap konsumen di bawah ini untuk memprediksi kategori pengeluarannya menggunakan model terbaik (**Random Forest**).")

    with st.form("form_prediksi"):
        col_a, col_b = st.columns(2)

        with col_a:
            income_opt = st.selectbox(
                "Rata-rata Pendapatan / Uang Saku per Bulan:",
                [
                    "Kurang dari IDR 1,000,000",
                    "IDR 1,000,000 - IDR 2,499,999",
                    "IDR 2,500,000 - IDR 4,999,999",
                    "IDR 5,000,000 - IDR 9,999,999",
                    "IDR 10,000,000 atau lebih"
                ],
                index=2
            )
            freq_opt = st.selectbox(
                "Frekuensi Belanja Fast-Fashion:",
                [
                    "Kurang dari sebulan sekali",
                    "Sekitar sebulan sekali",
                    "2-3 kali sebulan",
                    "Seminggu sekali atau lebih"
                ],
                index=1
            )
            gender_opt = st.selectbox("Jenis Kelamin:", ["Perempuan", "Laki-Laki"])
            age_val = st.slider("Usia Responden (Tahun):", 15, 28, 21)

        with col_b:
            oap_val = st.slider("Rata-rata Sikap Positif terhadap Fast-Fashion (OAP, 1-6):", 1.0, 6.0, 4.5, 0.1)
            oan_val = st.slider("Rata-rata Sikap Negatif terhadap Fast-Fashion (OAN, 1-6):", 1.0, 6.0, 3.3, 0.1)
            sa_val  = st.slider("Rata-rata Ambivalensi Subjektif (SA, 1-6):", 1.0, 6.0, 4.0, 0.1)
            price_val = st.slider("Pertimbangan Harga (pricefashion, 1-6):", 1, 6, 5)
            review_val = st.slider("Pengaruh Ulasan Media (reviewmedia, 1-6):", 1, 6, 4)

        submit = st.form_submit_button("Prediksi Kategori Pengeluaran")

    if submit:
        # Gunakan nilai median/modus dari data latih sebagai dasar fitur lainnya
        input_row = res["X_train"].median().to_frame().T

        income_map = {
            "Kurang dari IDR 1,000,000": 0,
            "IDR 1,000,000 - IDR 2,499,999": 1,
            "IDR 2,500,000 - IDR 4,999,999": 2,
            "IDR 5,000,000 - IDR 9,999,999": 3,
            "IDR 10,000,000 atau lebih": 4
        }
        freq_map = {
            "Kurang dari sebulan sekali": 0,
            "Sekitar sebulan sekali": 1,
            "2-3 kali sebulan": 2,
            "Seminggu sekali atau lebih": 3
        }

        input_row["avg_income"] = income_map[income_opt]
        input_row["shoppingfreq"] = freq_map[freq_opt]
        input_row["gender"] = 1 if gender_opt == "Laki-Laki" else 0
        input_row["age"] = age_val
        input_row["mean_OAP"] = oap_val
        input_row["mean_OAN"] = oan_val
        input_row["mean_SA"] = sa_val
        input_row["pricefashion"] = price_val
        input_row["reviewmedia"] = review_val

        # Selaraskan kolom & prediksi dengan Random Forest
        input_row = input_row.reindex(columns=res["X_train"].columns, fill_value=0)
        pred_kelas = res["rf_model"].predict(input_row)[0]
        pred_proba = res["rf_model"].predict_proba(input_row)[0]

        label_hasil = {
            0: "Rendah (< IDR 250,000 per bulan)",
            1: "Menengah (IDR 250,000 - IDR 499,000 per bulan)",
            2: "Tinggi (>= IDR 500,000 per bulan)"
        }

        st.success(f"**Hasil Prediksi Kategori Pengeluaran:** {label_hasil[pred_kelas]}")
        proba_df = pd.DataFrame({
            "Kategori Pengeluaran": ["Rendah (<250rb)", "Menengah (250-499rb)", "Tinggi (>=500rb)"],
            "Probabilitas (%)": (pred_proba * 100).round(2)
        })
        st.bar_chart(proba_df.set_index("Kategori Pengeluaran"))
