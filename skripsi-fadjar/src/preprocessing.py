"""
Modul Preprocessing untuk Pipeline PCR
=======================================
Modul ini berisi fungsi untuk memuat dan memproses dataset kamera
sebelum analisis PCA dan regresi.

Metode penanganan missing values: dropna (hapus baris)
Metode standardisasi: Z-score (StandardScaler)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant


def compute_multicollinearity_diagnostics(X: pd.DataFrame) -> dict:
    """
    Diagnostik multikolinearitas pada variabel independen SEBELUM PCA (Scenario 1).

    Fungsi ini menghitung matriks korelasi Pearson dan Variance Inflation Factor (VIF)
    untuk seluruh variabel independen dalam bentuk mentah (sebelum standardisasi).
    Tujuannya adalah memberikan gambaran tingkat multikolinearitas antar variabel
    sebagai justifikasi penggunaan PCA pada Scenario 1.

    PENTING:
    - Fungsi ini adalah tahap DIAGNOSTIK murni dan TIDAK mengubah data apapun.
    - Berbeda dari ``select_high_correlation_features()`` yang digunakan khusus
      untuk SELEKSI variabel pada Scenario 2.

    Parameters
    ----------
    X : pd.DataFrame
        DataFrame variabel independen SEBELUM standardisasi.

    Returns
    -------
    dict
        Dictionary dengan key:
        - ``"corr_matrix"``: pd.DataFrame matriks korelasi Pearson lengkap
        - ``"vif_df"``: pd.DataFrame dengan kolom ``Variable`` dan ``VIF``
    """
    # --- Matriks Korelasi Pearson ---
    corr_matrix = X.corr(method='pearson')

    # --- Variance Inflation Factor (VIF) ---
    # Tambahkan kolom konstanta (intercept) sebelum menghitung VIF
    X_const = add_constant(X)

    vif_data = []
    for i in range(X_const.shape[1]):
        vif_val = variance_inflation_factor(X_const.values, i)
        vif_data.append({
            'Variable': X_const.columns[i],
            'VIF': vif_val
        })

    vif_df = pd.DataFrame(vif_data)

    # Buang baris untuk kolom konstanta, hanya simpan variabel asli
    vif_df = vif_df[vif_df['Variable'] != 'const'].reset_index(drop=True)

    return {
        "corr_matrix": corr_matrix,
        "vif_df": vif_df
    }


def load_data(filepath: str) -> pd.DataFrame:
    """
    Memuat dataset dari file CSV.
    
    Parameters
    ----------
    filepath : str
        Path ke file CSV dataset
        
    Returns
    -------
    pd.DataFrame
        DataFrame yang berisi data kamera
        
    Notes
    -----
    - Dataset menggunakan semicolon (;) sebagai delimiter
    - Empty strings dikonversi ke NaN untuk konsistensi
    """
    df = pd.read_csv(filepath, sep=";")
    
    # Konversi empty strings ke NaN untuk penanganan yang konsisten
    df = df.replace("", np.nan)
    
    return df


def check_missing_values(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Memeriksa dan menampilkan jumlah missing values per kolom.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame yang akan diperiksa
    columns : list
        Daftar kolom yang akan diperiksa
        
    Returns
    -------
    pd.DataFrame
        Tabel jumlah missing values per kolom
    """
    # Seleksi kolom yang relevan (termasuk Price)
    cols_to_check = columns + ["Price"]
    subset = df[cols_to_check].copy()
    
    # Konversi ke numerik untuk mendeteksi non-numeric sebagai NaN
    for col in cols_to_check:
        subset[col] = pd.to_numeric(subset[col], errors='coerce')
    
    missing_count = subset.isnull().sum()
    missing_pct = (missing_count / len(subset)) * 100
    
    missing_df = pd.DataFrame({
        'Variabel': missing_count.index,
        'Jumlah Missing': missing_count.values,
        'Persentase (%)': missing_pct.values.round(2)
    })
    
    return missing_df


def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Melakukan preprocessing data: seleksi fitur, penanganan missing values,
    dan standardisasi.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mentah hasil load_data()
        
    Returns
    -------
    tuple
        (X_scaled, y, feature_names, scaler)
        - X_scaled: Array fitur yang sudah di-standardisasi
        - y: Series variabel dependen (Price)
        - feature_names: List nama fitur
        - scaler: Objek StandardScaler yang sudah di-fit
        
    Notes
    -----
    Tahapan preprocessing sesuai metodologi skripsi:
    a) Seleksi fitur numerik (11 variabel independen)
    b) Pemeriksaan missing values dan tampilkan jumlahnya
    c) Tangani missing values dengan dropna
    d) Pisahkan variabel independen (X) dan dependen (y)
    e) Standardisasi dengan Z-score (StandardScaler)
    """
    # ===== (a) SELEKSI FITUR NUMERIK =====
    # 11 variabel independen
    feature_columns = [
        "Release date",             
        "Max resolution",           
        "Low resolution",           
        "Effective pixels",       
        "Zoom wide (W)",            
        "Zoom tele (T)",           
        "Normal focus range",      
        "Macro focus range",        
        "Storage included",         
        "Weight (inc. batteries)",  
        "Dimensions"                
    ]
    
    # ===== (b) PEMERIKSAAN MISSING VALUES =====
    missing_df = check_missing_values(df, feature_columns)
    
    print("\n     --- Pemeriksaan Missing Values ---")
    print(missing_df.to_string(index=False))
    total_missing = missing_df['Jumlah Missing'].sum()
    print(f"\n     Total missing values: {total_missing}")
    
    # ===== (c) PENANGANAN MISSING VALUES DENGAN dropna =====
    # Seleksi kolom yang dibutuhkan
    cols_needed = feature_columns + ["Price"]
    data = df[cols_needed].copy()
    
    # Konversi semua kolom ke numerik
    for col in cols_needed:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # Jumlah data sebelum dropna
    n_before = len(data)
    
    # Hapus baris dengan missing values
    data = data.dropna()
    
    n_after = len(data)
    n_dropped = n_before - n_after
    print(f"     Baris dihapus (dropna): {n_dropped}")
    print(f"     Data tersisa: {n_after} dari {n_before} observasi")
    
    # ===== (d) PISAHKAN VARIABEL INDEPENDEN (X) DAN DEPENDEN (y) =====
    X = data[feature_columns].copy()
    y = data["Price"].copy()
    
    # Reset index setelah dropna
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    # ===== (e) STANDARDISASI (Z-SCORE) =====
    # Rumus: z = (x - μ) / σ
    # Diperlukan sebelum PCA karena PCA sensitif terhadap skala variabel
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    feature_names = feature_columns
    
    return X_scaled, y, feature_names, scaler


def get_preprocessing_summary(X_scaled: np.ndarray, feature_names: list) -> pd.DataFrame:
    """
    Menghasilkan ringkasan statistik deskriptif data setelah preprocessing.
    
    Parameters
    ----------
    X_scaled : np.ndarray
        Data yang sudah di-standardisasi
    feature_names : list
        Nama-nama fitur
        
    Returns
    -------
    pd.DataFrame
        Tabel statistik deskriptif (mean, std, min, max)
    """
    df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
    
    summary = df_scaled.describe().T[['mean', 'std', 'min', 'max']]
    summary.columns = ['Mean', 'Std Dev', 'Min', 'Max']
    
    return summary


# =====================================================================
# FUNGSI TAMBAHAN UNTUK SCENARIO 2 DAN SCENARIO 3
# =====================================================================

def select_high_correlation_features(X: pd.DataFrame, 
                                      threshold: float = 0.5) -> tuple:
    """
    [SCENARIO 2] Memilih variabel independen yang memiliki korelasi tinggi
    dengan setidaknya satu variabel independen lain.
    
    Logika:
    - Hitung matriks korelasi Pearson absolut antar semua variabel independen
    - Untuk setiap variabel, cek apakah ia memiliki |korelasi| >= threshold
      dengan setidaknya satu variabel lain (bukan dirinya sendiri)
    - Variabel yang memenuhi kriteria dimasukkan ke daftar terpilih
    - Variabel yang tidak memenuhi tidak diikutkan sama sekali
    
    PENTING: Nilai default threshold HARUS konsisten dengan
    THRESHOLD_CORRELATION di main.py. Nilai threshold sebenarnya
    selalu diteruskan dari main.py saat pemanggilan fungsi.
    
    Parameters
    ----------
    X : pd.DataFrame
        DataFrame variabel independen (sebelum standardisasi)
    threshold : float, default=0.5
        Threshold korelasi absolut. Variabel yang memiliki |korelasi| >= threshold
        dengan setidaknya satu variabel lain akan terpilih.
        
    Returns
    -------
    tuple
        (selected_features, corr_matrix)
        - selected_features: list nama variabel yang terpilih
        - corr_matrix: pd.DataFrame matriks korelasi lengkap
    """
    # Hitung matriks korelasi Pearson
    corr_matrix = X.corr(method='pearson')
    
    # Ambil nilai absolut korelasi
    abs_corr = corr_matrix.abs()
    
    selected_features = []
    
    for col in abs_corr.columns:
        # Cek korelasi dengan variabel lain (bukan dirinya sendiri)
        # Jika ada setidaknya satu pasangan dengan |korelasi| >= threshold,
        # maka variabel ini terpilih
        other_corrs = abs_corr[col].drop(col)  # Hapus korelasi dengan diri sendiri
        if (other_corrs >= threshold).any():
            selected_features.append(col)
    
    return selected_features, corr_matrix


def preprocess_data_scenario2(df: pd.DataFrame, 
                               threshold: float = 0.5) -> tuple:
    """
    [SCENARIO 2] Preprocessing khusus Scenario 2 — pendekatan MIX:
    Pisahkan 11 variabel independen menjadi 2 kelompok berdasarkan
    korelasi Pearson antar sesama variabel independen.
    
    - Kelompok korelasi TINGGI (|r| >= threshold) → standardisasi → PCA
    - Kelompok korelasi RENDAH (|r| < threshold)  → standardisasi terpisah → raw predictor
    
    Tidak ada variabel yang dibuang.
    
    Pipeline:
    a) Seleksi fitur numerik (sama dengan Scenario 1)
    b) Pemeriksaan missing values
    c) Penanganan missing values (dropna)
    d) Hitung matriks korelasi → partisi variabel ke 2 kelompok
    e) Standardisasi kelompok korelasi tinggi (untuk PCA)
    f) Standardisasi kelompok korelasi rendah (untuk raw predictor)
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mentah hasil load_data()
    threshold : float, default=0.5
        Threshold korelasi untuk seleksi variabel
        
    Returns
    -------
    tuple
        (X_scaled, y, selected_features, scaler, corr_matrix,
         all_feature_names, feature_selection_summary,
         X_mix_df, mix_features, scaler_mix)
        - X_scaled: Array fitur korelasi tinggi yang sudah di-standardisasi (untuk PCA)
        - y: Series variabel dependen (Price)
        - selected_features: List nama fitur korelasi tinggi (untuk PCA)
        - scaler: StandardScaler untuk kelompok korelasi tinggi
        - corr_matrix: Matriks korelasi lengkap (untuk pelaporan)
        - all_feature_names: List semua nama fitur asli (11 variabel)
        - feature_selection_summary: DataFrame ringkasan seleksi fitur
        - X_mix_df: DataFrame variabel korelasi rendah yang sudah distandardisasi
        - mix_features: List nama variabel korelasi rendah
        - scaler_mix: StandardScaler untuk kelompok korelasi rendah
    """
    # ===== (a) SELEKSI FITUR NUMERIK (SAMA DENGAN SCENARIO 1) =====
    feature_columns = [
        "Release date",             
        "Max resolution",           
        "Low resolution",           
        "Effective pixels",       
        "Zoom wide (W)",            
        "Zoom tele (T)",           
        "Normal focus range",      
        "Macro focus range",        
        "Storage included",         
        "Weight (inc. batteries)",  
        "Dimensions"                
    ]
    
    # ===== (b) PEMERIKSAAN MISSING VALUES =====
    missing_df = check_missing_values(df, feature_columns)
    
    print("\n     --- Pemeriksaan Missing Values ---")
    print(missing_df.to_string(index=False))
    total_missing = missing_df['Jumlah Missing'].sum()
    print(f"\n     Total missing values: {total_missing}")
    
    # ===== (c) PENANGANAN MISSING VALUES DENGAN dropna =====
    cols_needed = feature_columns + ["Price"]
    data = df[cols_needed].copy()
    
    for col in cols_needed:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    n_before = len(data)
    data = data.dropna()
    n_after = len(data)
    n_dropped = n_before - n_after
    print(f"     Baris dihapus (dropna): {n_dropped}")
    print(f"     Data tersisa: {n_after} dari {n_before} observasi")
    
    # ===== (d) HITUNG MATRIKS KORELASI DAN PARTISI VARIABEL =====
    X_all = data[feature_columns].copy()
    y = data["Price"].copy()
    
    X_all = X_all.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    # Seleksi variabel berdasarkan korelasi tinggi
    selected_features, corr_matrix = select_high_correlation_features(
        X_all, threshold=threshold
    )
    
    # Identifikasi variabel korelasi rendah (MIX — raw predictor)
    mix_features = [f for f in feature_columns if f not in selected_features]
    
    print(f"\n     --- Partisi Variabel (threshold={threshold}) ---")
    print(f"     Kelompok Korelasi TINGGI → PCA ({len(selected_features)} variabel):")
    for i, feat in enumerate(selected_features, 1):
        print(f"       {i:2d}. {feat}")
    
    if mix_features:
        print(f"\n     Kelompok Korelasi RENDAH → Raw Predictor ({len(mix_features)} variabel):")
        for i, feat in enumerate(mix_features, 1):
            print(f"       {i:2d}. {feat}")
    
    # ===== (e) VALIDASI JUMLAH VARIABEL KORELASI TINGGI =====
    if len(selected_features) < 2:
        raise ValueError(
            f"\n{'='*60}\n"
            f"ERROR: Tidak cukup variabel untuk dilakukan PCA.\n"
            f"Variabel terpilih: {len(selected_features)} (minimal 2 diperlukan).\n"
            f"Turunkan nilai THRESHOLD_CORRELATION (saat ini: {threshold}).\n"
            f"{'='*60}"
        )
    
    # ===== (f) BUAT TABEL RINGKASAN SELEKSI FITUR =====
    # Tabel ini berguna untuk Bab 4 skripsi: menjelaskan klasifikasi
    # setiap variabel ke kelompok PCA atau Mix (Raw)
    abs_corr = corr_matrix.abs()
    summary_rows = []
    for feat in feature_columns:
        other_corrs = abs_corr[feat].drop(feat)
        max_corr = other_corrs.max()
        max_pair = other_corrs.idxmax()
        status = "Selected (PCA)" if feat in selected_features else "Mix (Raw, non-PCA)"
        summary_rows.append({
            'Feature': feat,
            'Max |r| dengan fitur lain': round(max_corr, 3),
            'Pasangan Terdekat': max_pair,
            'Status': status
        })
    feature_selection_summary = pd.DataFrame(summary_rows)
    
    # ===== (g) STANDARDISASI KELOMPOK KORELASI TINGGI (untuk PCA) =====
    X_selected = X_all[selected_features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)
    
    # ===== (h) STANDARDISASI KELOMPOK KORELASI RENDAH (untuk raw predictor) =====
    if mix_features:
        X_mix = X_all[mix_features].copy()
        scaler_mix = StandardScaler()
        X_mix_scaled = scaler_mix.fit_transform(X_mix)
        X_mix_df = pd.DataFrame(X_mix_scaled, columns=mix_features)
    else:
        scaler_mix = None
        X_mix_df = pd.DataFrame()
    
    return (X_scaled, y, selected_features, scaler, corr_matrix,
            feature_columns, feature_selection_summary,
            X_mix_df, mix_features, scaler_mix)


def preprocess_data_scenario3(df: pd.DataFrame) -> tuple:
    """
    Scenario 3 TIDAK menggunakan standardisasi karena tidak ada PCA.
    Regresi linear sederhana langsung pada variabel asli.
    """
    feature_columns = ["Max resolution", "Low resolution", "Effective pixels"]
    
    # ===== (b) PEMERIKSAAN MISSING VALUES =====
    missing_df = check_missing_values(df, feature_columns)
    
    print("\n     --- Pemeriksaan Missing Values ---")
    print(missing_df.to_string(index=False))
    total_missing = missing_df['Jumlah Missing'].sum()
    print(f"\n     Total missing values: {total_missing}")
    
    # ===== (c) PENANGANAN MISSING VALUES DENGAN dropna =====
    cols_needed = feature_columns + ["Price"]
    data = df[cols_needed].copy()
    
    for col in cols_needed:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    n_before = len(data)
    data = data.dropna()
    n_after = len(data)
    n_dropped = n_before - n_after
    print(f"     Baris dihapus (dropna): {n_dropped}")
    print(f"     Data tersisa: {n_after} dari {n_before} observasi")
    
    # ===== (d) PISAHKAN X DAN y (TANPA STANDARDISASI) =====
    X = data[feature_columns].copy()
    y = data["Price"].copy()
    
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    return X, y, feature_columns
