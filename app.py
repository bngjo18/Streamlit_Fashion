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
    classification_report, ConfusionMatrixDisplay
)

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Pengeluaran Fast-Fashion Gen Z",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Klasifikasi Tingkat Pengeluaran Konsumen Gen Z pada Produk Fast-Fashion")
st.markdown(
    "Aplikasi visualisasi **Exploratory Data Analysis (EDA)** serta analisis perbandingan kinerja "
    "model klasifikasi **Decision Tree** dan **Random Forest** pada konsumen Generasi Z di Indonesia."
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
        "3. Eksplorasi Detail per Model",
        "4. Komparasi & Kesimpulan Model",
        "5. Kesimpulan Akhir & Rekomendasi"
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
# HALAMAN 3: EKSPLORASI DETAIL PER MODEL (INTERAKTIF)
# ==========================================
elif menu == "3. Eksplorasi Detail per Model":
    st.subheader("🔍 Eksplorasi Hasil & Karakteristik Tiap Model")
    st.write("Pilih algoritma klasifikasi di bawah ini untuk melihat rincian metrik evaluasi, *Confusion Matrix*, struktur/fitur utama, serta penjelasan perilaku modelnya.")

    model_pilihan = st.selectbox(
        "Pilih Model Klasifikasi yang Ingin Ditampilkan:",
        ["Random Forest (Model Terbaik)", "Decision Tree (Model Baseline)"]
    )

    y_test = res["y_test"]
    labels_kelas = ["Rendah (<250rb)", "Menengah (250-499rb)", "Tinggi (>=500rb)"]

    if model_pilihan == "Decision Tree (Model Baseline)":
        y_pred = res["y_pred_dt"]
        cv_res = res["dt_cv"]
        model_obj = res["dt_model"]
        cmap_cm = "Blues"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (Test Split 70:30)", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
        m2.metric("Mean CV Accuracy (5-Fold)", f"{cv_res['test_accuracy'].mean()*100:.2f}%")
        m3.metric("F1-Score Macro (Test)", f"{f1_score(y_test, y_pred, average='macro')*100:.2f}%")
        m4.metric("F1-Score Weighted (Test)", f"{f1_score(y_test, y_pred, average='weighted')*100:.2f}%")

        st.markdown("---")
        st.markdown("### 📝 Penjelasan Karakteristik & Performa Decision Tree")
        st.info(
            "**Mengapa Hasil Decision Tree Berbeda dengan Random Forest?**\n\n"
            "1. **Unggul pada Satu Pecahan Acak (50,54%), namun Turun saat Validasi Silang (40,20%):** "
            "Decision Tree membangun satu pohon keputusan tunggal dengan membelah data berdasarkan aturan *if-else* "
            "hingga daun paling spesifik (`max_depth=None`). Pada pembagian data uji 70:30 awal, aturan tersebut kebetulan "
            "cocok dengan sampel uji dan masih mampu mengenali 31% kelas minoritas (`Tinggi >= 500rb`).\n"
            "2. **Rentan Overfitting pada Sampel Kecil:** Karena jumlah data latih hanya 214 responden dengan 79 fitur, "
            "perubahan kecil pada komposisi sampel di setiap lipatan *5-Fold Cross-Validation* membuat struktur pohon "
            "berubah drastis sehingga rata-rata akurasinya turun ke **40,20%**."
        )

        col_kiri, col_kanan = st.columns(2)
        with col_kiri:
            st.markdown("#### Confusion Matrix - Decision Tree")
            fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, display_labels=["Rendah", "Menengah", "Tinggi"],
                cmap=cmap_cm, ax=ax_cm, colorbar=False
            )
            ax_cm.set_title("Confusion Matrix (Decision Tree)")
            plt.tight_layout()
            st.pyplot(fig_cm)

        with col_kanan:
            st.markdown("#### Classification Report per Kelas")
            rep_dict = classification_report(y_test, y_pred, target_names=labels_kelas, output_dict=True, zero_division=0)
            rep_df = pd.DataFrame(rep_dict).T.iloc[:3, :3] * 100
            rep_df["Support"] = pd.DataFrame(rep_dict).T.iloc[:3, 3].astype(int)
            st.dataframe(rep_df.round(2), use_container_width=True)

            st.markdown("#### Akurasi per Lipatan (5-Fold CV)")
            fold_df = pd.DataFrame({
                "Fold": [f"Fold {i}" for i in range(1, 6)],
                "Accuracy (%)": (cv_res["test_accuracy"] * 100).round(2),
                "F1-Macro (%)": (cv_res["test_f1_macro"] * 100).round(2)
            })
            st.dataframe(fold_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Visualisasi Struktur Pohon Keputusan (Kedalaman Maksimal 3)")
        fig_tree, ax_tree = plt.subplots(figsize=(18, 8))
        plot_tree(
            model_obj,
            feature_names=res["X_train"].columns,
            class_names=["Rendah", "Menengah", "Tinggi"],
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=8,
            ax=ax_tree
        )
        plt.tight_layout()
        st.pyplot(fig_tree)

    else:
        y_pred = res["y_pred_rf"]
        cv_res = res["rf_cv"]
        model_obj = res["rf_model"]
        cmap_cm = "Greens"
        warna_bar = "#0d9488"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (Test Split 70:30)", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
        m2.metric("Mean CV Accuracy (5-Fold)", f"{cv_res['test_accuracy'].mean()*100:.2f}%", delta="+11.68% vs DT")
        m3.metric("Precision Macro (Test)", f"{precision_score(y_test, y_pred, average='macro', zero_division=0)*100:.2f}%", delta="+6.41% vs DT")
        m4.metric("Mean CV F1-Weighted", f"{cv_res['test_f1_weighted'].mean()*100:.2f}%", delta="+8.46% vs DT")

        st.markdown("---")
        st.markdown("### 📝 Mengapa Random Forest Lebih Baik & Berbeda dari Decision Tree?")
        st.success(
            "**Keunggulan Utama Random Forest pada Kasus Ini:**\n\n"
            "1. **Jauh Lebih Stabil pada Validasi Silang (51,88% vs 40,20%):** Random Forest menggabungkan **100 pohon keputusan** "
            "(`n_estimators=100`) melalui mekanisme *bootstrap aggregating (bagging)* dan pemilihan subset fitur acak di setiap node. "
            "Kesalahan tebakan dari satu pohon dinetralkan oleh suara terbanyak (*majority voting*) dari pohon lainnya.\n"
            "2. **Precision Lebih Tinggi (53,01%) namun Lebih Konservatif pada Kelas Minoritas:** Berbeda dengan Decision Tree yang "
            "agresif memecah cabang hingga daun kecil, Random Forest cenderung berhati-hati sehingga tebakannya pada kelas dominan "
            "(`Rendah < 250rb`) memiliki *recall* tinggi (72,5%), meskipun lebih sedikit memprediksi kelas minoritas (`Tinggi >= 500rb`).\n"
            "3. **Mampu Menangkap Pola Faktor Psikologis & Finansial:** Dengan menggabungkan 100 pohon, fitur utama seperti "
            "`avg_income`, `mean_OAN`, `mean_SA`, `shoppingfreq`, dan `mean_OAP` muncul secara konsisten sebagai penentu utama."
        )

        col_kiri, col_kanan = st.columns(2)
        with col_kiri:
            st.markdown("#### Confusion Matrix - Random Forest")
            fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, display_labels=["Rendah", "Menengah", "Tinggi"],
                cmap=cmap_cm, ax=ax_cm, colorbar=False
            )
            ax_cm.set_title("Confusion Matrix (Random Forest)")
            plt.tight_layout()
            st.pyplot(fig_cm)

        with col_kanan:
            st.markdown("#### Classification Report per Kelas")
            rep_dict = classification_report(y_test, y_pred, target_names=labels_kelas, output_dict=True, zero_division=0)
            rep_df = pd.DataFrame(rep_dict).T.iloc[:3, :3] * 100
            rep_df["Support"] = pd.DataFrame(rep_dict).T.iloc[:3, 3].astype(int)
            st.dataframe(rep_df.round(2), use_container_width=True)

            st.markdown("#### Akurasi per Lipatan (5-Fold CV)")
            fold_df = pd.DataFrame({
                "Fold": [f"Fold {i}" for i in range(1, 6)],
                "Accuracy (%)": (cv_res["test_accuracy"] * 100).round(2),
                "F1-Macro (%)": (cv_res["test_f1_macro"] * 100).round(2)
            })
            st.dataframe(fold_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Top 10 Fitur Paling Berpengaruh (Feature Importance - Random Forest)")
        feat_imp = pd.Series(model_obj.feature_importances_, index=res["X_train"].columns).sort_values(ascending=False)
        fig_fi, ax_fi = plt.subplots(figsize=(9, 4.2))
        feat_imp.head(10).sort_values().plot(kind="barh", color=warna_bar, edgecolor="black", ax=ax_fi)
        ax_fi.set_title("10 Variabel Terpenting dalam Prediksi Pengeluaran Fast-Fashion")
        ax_fi.set_xlabel("Skor Feature Importance")
        plt.tight_layout()
        st.pyplot(fig_fi)

# ==========================================
# HALAMAN 4: KOMPARASI HEAD-TO-HEAD & KESIMPULAN
# ==========================================
elif menu == "4. Komparasi & Kesimpulan Model":
    st.subheader("⚖️ Komparasi Head-to-Head: Decision Tree vs Random Forest")

    y_test = res["y_test"]
    y_pred_dt = res["y_pred_dt"]
    y_pred_rf = res["y_pred_rf"]
    dt_cv = res["dt_cv"]
    rf_cv = res["rf_cv"]

    st.markdown("### 1. Tabel Ringkasan Perbandingan Metrik Evaluasi")
    comp_df = pd.DataFrame({
        "Metrik Evaluasi": [
            "Test Accuracy (Split 70:30)",
            "Test Precision (Macro)",
            "Test Recall (Macro)",
            "Test F1-Score (Macro)",
            "Test F1-Score (Weighted)",
            "5-Fold CV Mean Accuracy",
            "5-Fold CV Mean F1-Macro",
            "5-Fold CV Mean F1-Weighted"
        ],
        "Decision Tree (%)": [
            accuracy_score(y_test, y_pred_dt) * 100,
            precision_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            recall_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            f1_score(y_test, y_pred_dt, average="macro", zero_division=0) * 100,
            f1_score(y_test, y_pred_dt, average="weighted", zero_division=0) * 100,
            dt_cv["test_accuracy"].mean() * 100,
            dt_cv["test_f1_macro"].mean() * 100,
            dt_cv["test_f1_weighted"].mean() * 100
        ],
        "Random Forest (%)": [
            accuracy_score(y_test, y_pred_rf) * 100,
            precision_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100,
            recall_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100,
            f1_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100,
            f1_score(y_test, y_pred_rf, average="weighted", zero_division=0) * 100,
            rf_cv["test_accuracy"].mean() * 100,
            rf_cv["test_f1_macro"].mean() * 100,
            rf_cv["test_f1_weighted"].mean() * 100
        ]
    }).round(2)
    comp_df["Selisih (RF - DT)"] = (comp_df["Random Forest (%)"] - comp_df["Decision Tree (%)"]).round(2)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("### 2. Perbandingan Metrik Utama")
        metrik_plot = comp_df.iloc[[0, 1, 5, 7]].set_index("Metrik Evaluasi")[["Decision Tree (%)", "Random Forest (%)"]]
        fig_bar, ax_bar = plt.subplots(figsize=(6.5, 4.3))
        metrik_plot.plot(kind="bar", ax=ax_bar, color=["#3b82f6", "#10b981"], edgecolor="black")
        ax_bar.set_title("Perbandingan Skor Decision Tree vs Random Forest")
        ax_bar.set_ylabel("Persentase (%)")
        ax_bar.set_ylim(0, 70)
        plt.xticks(rotation=15, ha="right")
        ax_bar.legend()
        plt.tight_layout()
        st.pyplot(fig_bar)

    with col_g2:
        st.markdown("### 3. Stabilitas Akurasi 5-Fold Cross-Validation")
        fig_cv, ax_cv = plt.subplots(figsize=(6.5, 4.3))
        folds = [f"Fold {i}" for i in range(1, 6)]
        ax_cv.plot(folds, dt_cv["test_accuracy"] * 100, marker="o", label="Decision Tree (Mean: 40.20%)", color="#3b82f6", linewidth=2)
        ax_cv.plot(folds, rf_cv["test_accuracy"] * 100, marker="s", label="Random Forest (Mean: 51.88%)", color="#10b981", linewidth=2)
        ax_cv.set_title("Akurasi per Fold (Stratified 5-Fold CV)")
        ax_cv.set_ylabel("Accuracy (%)")
        ax_cv.set_ylim(25, 70)
        ax_cv.grid(True, linestyle="--", alpha=0.5)
        ax_cv.legend()
        plt.tight_layout()
        st.pyplot(fig_cv)

    st.markdown("---")

    st.markdown("### 4. Sintesis Perbandingan & Keputusan Pemilihan Model Terbaik")
    sintesis_df = pd.DataFrame({
        "Aspek Evaluasi": [
            "Mekanisme Kerja",
            "Performa Single Split (70:30)",
            "Generalisasi (5-Fold CV)",
            "Perilaku terhadap Kelas Minoritas",
            "Keputusan Akhir"
        ],
        "Decision Tree": [
            "Pohon keputusan tunggal (1 struktur aturan if-else).",
            "Akurasi 50,54%, F1-Macro 46,62% (unggul di satu pecahan acak).",
            "Turun ke rata-rata 40,20% karena rentan overfitting pada 79 fitur.",
            "Lebih agresif memprediksi kelas Tinggi (Recall 31,25%), namun Precision rendah (29,41%).",
            "Digunakan sebagai model baseline pembanding."
        ],
        "Random Forest": [
            "Ensemble 100 pohon keputusan dengan bagging & subsampling fitur acak.",
            "Akurasi 47,31%, Precision Macro 53,01%.",
            "Naik & jauh lebih unggul di rata-rata 51,88% (puncak 58,14% di Fold 3 & 4).",
            "Lebih hati-hati memprediksi kelas Tinggi (Precision 66,67%, Recall 12,50%), sangat kuat di kelas Rendah (Recall 72,50%).",
            "Dipilih sebagai MODEL TERBAIK karena stabilitas generalisasi lebih tinggi (+11,68% pada CV)."
        ]
    })
    st.table(sintesis_df)

# ==========================================
# HALAMAN 5: KESIMPULAN AKHIR & REKOMENDASI
# ==========================================
elif menu == "5. Kesimpulan Akhir & Rekomendasi":
    st.subheader("🏁 Kesimpulan Akhir Proyek & Implikasi Bisnis")
    st.markdown(
        "Halaman ini merangkum seluruh temuan utama dari **Halaman 1 hingga Halaman 4**, mulai dari "
        "karakteristik dataset, wawasan *Exploratory Data Analysis (EDA)*, hingga evaluasi model klasifikasi terbaik."
    )

    # Ringkasan Metrik Kunci dalam 4 Kartu
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sampel Valid", "307 Responden", "0 Missing Value")
    k2.metric("Segmen Terbesar", "Menengah (39,41%)", "IDR 250rb - 499rb")
    k3.metric("Model Terbaik", "Random Forest", "Mean CV: 51,88%")
    k4.metric("Faktor Paling Dominan", "Pendapatan (avg_income)", "Korelasi: +0,31")

    st.markdown("---")

    # 1. Rangkuman Hasil Data Understanding & EDA (Halaman 1 & 2)
    st.markdown("### 1. Rangkuman Hasil Data Understanding & EDA (Halaman 1 – 2)")
    col_eda1, col_eda2 = st.columns(2)

    with col_eda1:
        st.info(
            "**A. Karakteristik Data & Ketimpangan Kelas Target**\n\n"
            "* Dataset empiris terdiri dari **307 responden Gen Z** dengan **40 atribut awal** yang bersih (tanpa duplikat maupun *missing value*).\n"
            "* Distribusi pengeluaran asli didominasi oleh kelompok menengah-bawah: **IDR 250.000 – 499.999 (39,41%)** dan **IDR 100.000 – 249.999 (37,79%)**, sedangkan kategori ekstrem (`< IDR 100.000` dan `>= IDR 1.000.000`) masing-masing kurang dari 6%.\n"
            "* Pengelompokan target menjadi **3 kelas ordinal** (*Rendah*: 43,32%, *Menengah*: 39,41%, *Tinggi*: 17,26%) membuat distribusi kelas jauh lebih proporsional untuk pemodelan."
        )

    with col_eda2:
        st.info(
            "**B. Pola Hubungan Variabel dari Analisis Visual & Korelasi**\n\n"
            "* **Pendapatan & Frekuensi Belanja:** `avg_income` memiliki korelasi positif tertinggi terhadap tingkat pengeluaran (`r = 0,31`), diikuti oleh frekuensi belanja `shoppingfreq` (`r = 0,22`). Semakin tinggi pendapatan dan intensitas belanja bulanan, semakin besar proporsi konsumen di kelas pengeluaran *Tinggi (>= IDR 500rb)*.\n"
            "* **Peran Sikap Ambivalensi & Harga:** Responden menunjukkan pertimbangan harga (`pricefashion`, rata-rata 4,97/6) dan sikap positif (`mean_OAP`, rata-rata 4,44/6) yang tinggi, namun tetap disertai konflik sikap ambivalensi (`mean_SA`, rata-rata 4,01/6) terkait dampak lingkungan/tenaga kerja *fast-fashion*."
        )

    st.markdown("---")

    # 2. Rangkuman Hasil Pemodelan & Evaluasi (Halaman 3 & 4)
    st.markdown("### 2. Rangkuman Perbandingan Model Klasifikasi (Halaman 3 – 4)")
    col_mod1, col_mod2 = st.columns(2)

    with col_mod1:
        st.warning(
            "**Decision Tree (Model Baseline)**\n\n"
            "* Pada satu kali pembagian acak (*train-test split* 70:30), Decision Tree mencatat akurasi **50,54%** dan *F1-Score Macro* **46,62%**.\n"
            "* Namun, saat diuji stabilitasnya melalui **Stratified 5-Fold Cross-Validation**, rata-rata akurasinya turun menjadi **40,20%** (± 2,87%).\n"
            "* **Penyebab:** Pohon keputusan tunggal tanpa batasan kedalaman cenderung *overfitting* pada 79 fitur hasil *encoding* ketika ukuran sampel latih terbatas (214 baris)."
        )

    with col_mod2:
        st.success(
            "**Random Forest (Model Terbaik Terpilih)**\n\n"
            "* Meskipun akurasi pada *single split* 70:30 tercatat **47,31%** dengan *Precision Macro* **53,01%**, Random Forest terbukti jauh lebih unggul dan konsisten pada **Stratified 5-Fold Cross-Validation** dengan rata-rata akurasi **51,88%** (mencapai **58,14%** pada Fold 3 dan Fold 4).\n"
            "* **Penyebab:** Mekanisme *ensemble bagging* (100 pohon) dan pemilihan fitur acak efektif menekan *overfitting* serta menjaga generalisasi pola data survei."
        )

    st.markdown("---")

    # 3. Faktor Penentu & Saran Pengembangan
    st.markdown("### 3. Faktor Utama Penentu Pengeluaran & Saran Pengembangan")
    st.markdown(
        "Berdasarkan skor **Feature Importance** dari model **Random Forest**, lima faktor paling berpengaruh dalam "
        "menentukan besar pengeluaran *fast-fashion* konsumen Gen Z secara berurutan adalah:\n"
        "1. **Rata-rata Pendapatan/Uang Saku (`avg_income`)** — faktor finansial utama penentu daya beli.\n"
        "2. **Skor Sikap Negatif (`mean_OAN`)** — persepsi dampak buruk *fast-fashion* yang mengerem belanja berlebih.\n"
        "3. **Skor Ambivalensi Subjektif (`mean_SA`)** — konflik batin antara keinginan mengikuti tren murah dan kesadaran etis.\n"
        "4. **Frekuensi Belanja (`shoppingfreq`)** — kebiasaan berbelanja rutin bulanan.\n"
        "5. **Skor Sikap Positif (`mean_OAP`)** — ketertarikan terhadap variasi model dan keterjangkauan harga."
    )

    with st.expander("💡 Saran Pengembangan untuk Penelitian & Pemodelan Selanjutnya"):
        st.markdown(
            "* **Penambahan Ukuran Sampel:** Memperluas jumlah responden (> 500–1.000 sampel) terutama pada segmen pengeluaran tinggi (`>= IDR 500.000`) agar model dapat mempelajari pola kelas minoritas dengan *recall* lebih tinggi.\n"
            "* **Eksplorasi Algoritma & Penyeimbangan Kelas:** Menguji teknik *oversampling* seperti **SMOTE** pada data latih maupun algoritma *gradient boosting* (seperti XGBoost/LightGBM) disertai *hyperparameter tuning* (`GridSearchCV`) untuk meningkatkan akurasi di atas 60%."
        )
