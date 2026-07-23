"""
Principal Component Regression (PCR) Pipeline
==============================================
Analisis Harga Kamera Digital berdasarkan Spesifikasi Teknis
menggunakan PCA dan Linear Regression.

Pipeline:
load_data --> preprocess_data --> run_pca --> build_regression_model --> evaluate_model

Mendukung 3 skenario:
- Scenario 1: Semua variabel --> PCA --> Regresi (default, tidak berubah)
- Scenario 2: MIX — Variabel berkorelasi tinggi --> PCA + Variabel berkorelasi rendah (raw) --> Regresi
- Scenario 3: Max Resolution, Low Resolution, Effective Pixels --> Regresi Berganda (tanpa PCA)

"""

# ===== KONFIGURASI SKENARIO =====
# Ubah nilai SCENARIO untuk memilih skenario yang diinginkan:
#   SCENARIO = 1 : Semua variabel independen --> PCA --> Regresi (default)
#   SCENARIO = 2 : MIX — Korelasi tinggi --> PCA + Korelasi rendah (raw) --> Regresi
#   SCENARIO = 3 : Max Resolution, Low Resolution, Effective Pixels --> Regresi Berganda (tanpa PCA)
SCENARIO = 3

# Threshold korelasi untuk Scenario 2
# Variabel dengan |korelasi| >= threshold terhadap variabel lain akan terpilih
THRESHOLD_CORRELATION = 0.5

# ===== IMPORT MODULES =====
from src.preprocessing import (
    load_data, 
    preprocess_data, 
    get_preprocessing_summary,
    # [SCENARIO 1] Diagnostik multikolinearitas sebelum PCA
    compute_multicollinearity_diagnostics,
    # [SCENARIO 2] Fungsi baru untuk seleksi korelasi
    preprocess_data_scenario2,
    # [SCENARIO 3] Fungsi baru untuk preprocessing Max Resolution saja
    preprocess_data_scenario3
)
from src.pca_model import run_pca, analyze_feature_contribution, get_pca_summary
from src.regression_model import (
    build_regression_model, 
    get_regression_equation,
    # [SCENARIO 3] Fungsi baru untuk regresi sederhana tanpa PCA
    build_simple_regression_model
)
from src.evaluation import evaluate_model, save_metrics, print_evaluation_report
from src.visualization import (
    plot_scree, 
    plot_cumulative_variance, 
    plot_pca_loadings,
    plot_pca_scatter,
    plot_regression_results,
    plot_residuals
)
from src.utils import ensure_output_folders

import pandas as pd
import warnings
warnings.filterwarnings('ignore')


# =====================================================================
# SCENARIO 1: Semua Variabel --> PCA --> Regresi (TIDAK BERUBAH)
# =====================================================================
def run_scenario_1(df, output_base):
    """
    [SCENARIO 1] Pipeline PCR dengan semua variabel independen.
    
    Ini adalah pipeline ASLI yang TIDAK DIUBAH dari implementasi sebelumnya.
    Semua 11 variabel independen --> Standardisasi --> PCA --> Linear Regression.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mentah hasil load_data()
    output_base : str
        Base path untuk output (misalnya "outputs/scenario_1")
    """
    # ===================================================================
    # TAHAP 2: PREPROCESSING
    # ===================================================================
    print("\n[2/5] PREPROCESSING DATA...")
    print("      a) Seleksi 11 fitur numerik")
    print("      b) Pemeriksaan missing values")
    print("      c) Penanganan missing values (dropna)")
    print("      d) Pemisahan variabel independen (X) dan dependen (y)")
    print("      e) Standardisasi (StandardScaler)")
    
    X_scaled, y, feature_names, scaler = preprocess_data(df)
    
    print(f"\n      Fitur yang digunakan ({len(feature_names)} variabel):")
    for i, name in enumerate(feature_names, 1):
        print(f"        {i:2d}. {name}")
    print(f"      Variabel dependen: Price")
    print(f"      Standardisasi: Z-score (StandardScaler)")
    print(f"      Jumlah data setelah preprocessing: {len(y)}")
    
    # Simpan statistik preprocessing
    preprocessing_summary = get_preprocessing_summary(X_scaled, feature_names)
    preprocessing_summary.to_csv(f"{output_base}/tables/preprocessing_summary.csv")
    
    # ===================================================================
    # TAHAP 2b: DIAGNOSTIK MULTIKOLINEARITAS (SEBELUM PCA)
    # ===================================================================
    # Rekonstruksi X mentah (sebelum standardisasi) dari data yang sudah
    # di-clean oleh preprocess_data, menggunakan inverse_transform scaler.
    # Ini menjamin data yang sama persis digunakan tanpa mengubah pipeline.
    print("\n[2b] DIAGNOSTIK MULTIKOLINEARITAS (sebelum PCA)...")
    print("      Menghitung matriks korelasi Pearson dan VIF...")
    
    X_raw = pd.DataFrame(
        scaler.inverse_transform(X_scaled),
        columns=feature_names
    )
    
    multicol_diag = compute_multicollinearity_diagnostics(X_raw)
    corr_matrix_full = multicol_diag["corr_matrix"]
    vif_df = multicol_diag["vif_df"]
    
    # Simpan ke CSV
    corr_matrix_full.to_csv(f"{output_base}/tables/correlation_matrix_full.csv")
    vif_df.to_csv(f"{output_base}/tables/vif_full.csv", index=False)
    
    # --- Cetak pasangan variabel dengan |korelasi| > 0.8 ---
    print("\n      --- Pasangan Variabel dengan |Korelasi| > 0.8 ---")
    high_corr_pairs = []
    cols = corr_matrix_full.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix_full.iloc[i, j]
            if abs(r) > 0.8:
                high_corr_pairs.append((cols[i], cols[j], r))
    if high_corr_pairs:
        for var1, var2, r in high_corr_pairs:
            print(f"        {var1}  <-->  {var2}  |r| = {abs(r):.4f}")
    else:
        print("        (tidak ada pasangan dengan |korelasi| > 0.8)")
    
    # --- Cetak variabel dengan VIF > 10 ---
    print("\n      --- Variabel dengan VIF > 10 ---")
    high_vif = vif_df[vif_df['VIF'] > 10]
    if len(high_vif) > 0:
        for _, row in high_vif.iterrows():
            print(f"        {row['Variable']:30s}  VIF = {row['VIF']:.2f}")
    else:
        print("        (tidak ada variabel dengan VIF > 10)")
    
    print(f"\n      Hasil diagnostik disimpan ke:")
    print(f"        - {output_base}/tables/correlation_matrix_full.csv")
    print(f"        - {output_base}/tables/vif_full.csv")
    
    # ===================================================================
    # TAHAP 3: PRINCIPAL COMPONENT ANALYSIS (PCA)
    # ===================================================================
    print("\n[3/5] PRINCIPAL COMPONENT ANALYSIS...")
    print("      f) Terapkan PCA pada data yang telah distandardisasi")
    
    pca_scores, pca, variance_df, loadings_df, n_components = run_pca(
        X_scaled, 
        feature_names, 
        variance_threshold=0.90
    )
    
    # Tampilkan explained variance ratio
    print("\n      --- Explained Variance Ratio per Komponen ---")
    for _, row in variance_df.iterrows():
        marker = " <-- selected" if row['Selected'] else ""
        print(f"        {row['Component']}: "
              f"{row['Explained Variance Ratio']*100:6.2f}%  "
              f"(Kumulatif: {row['Cumulative Variance']*100:6.2f}%){marker}")
    
    total_variance = variance_df[variance_df['Selected']]['Cumulative Variance'].iloc[-1]
    print(f"\n      Jumlah komponen terpilih: {n_components} "
          f"(cumulative variance >= 90%)")
    print(f"      Cumulative Variance Explained: {total_variance*100:.2f}%")
    
    # Simpan hasil PCA
    variance_df.to_csv(f"{output_base}/tables/pca_variance.csv", index=False)
    loadings_df.to_csv(f"{output_base}/tables/pca_loadings.csv")
    
    # PCA Summary
    pca_summary = get_pca_summary(n_components, variance_df, loadings_df)

    # ===== SINKRONISASI: ANALISIS KONTRIBUSI FITUR UTAMA SKRIPSI =====
    print("\n[+] Menganalisis Kontribusi Fitur: Max resolution...")
    contribution_df = analyze_feature_contribution(loadings_df, "Max resolution")

    print("\n      --- Hasil Analisis Tingkat Kontribusi Max Resolution ---")
    print(contribution_df.to_string(index=False))

    # Simpan tabel kontribusi fitur utama ke dalam format CSV
    contribution_df.to_csv(f"{output_base}/tables/max_resolution_contribution.csv", index=False)
    
    # Visualisasi PCA
    plot_scree(variance_df, f"{output_base}/figures")
    plot_cumulative_variance(variance_df, f"{output_base}/figures")
    plot_pca_loadings(loadings_df, f"{output_base}/figures")
    plot_pca_scatter(pca_scores, y, f"{output_base}/figures")
    print("      Visualisasi PCA disimpan ke", f"{output_base}/figures/")
    
    # ===================================================================
    # TAHAP 4: REGRESI LINEAR (PCR)
    # ===================================================================
    print("\n[4/5] MEMBANGUN MODEL REGRESI LINEAR (PCR)...")
    print("      Input regresi: Skor PCA (PC1, PC2, ...)")
    print("      BUKAN fitur asli - sesuai metodologi PCR")
    print("      Metode: LinearRegression (sklearn) + OLS (statsmodels)")
    
    model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary = \
        build_regression_model(
            pca_scores, 
            y,
            test_size=0.20,
            random_state=42
        )
    
    print(f"\n      Data Training: {len(X_train)} sampel (80%)")
    print(f"      Data Testing:  {len(X_test)} sampel (20%)")
    
    # Persamaan regresi
    equation = get_regression_equation(coef_df)
    print(f"\n      Persamaan Regresi PCR:")
    print(f"      {equation}")
    
    # Tampilkan OLS Summary
    print("\n      --- OLS Regression Summary (statsmodels) ---")
    print(ols_summary)
    
    # Simpan koefisien
    coef_df.to_csv(f"{output_base}/metrics/regression_coefficients.csv", index=False)
    
    # ===================================================================
    # TAHAP 5: EVALUASI MODEL
    # ===================================================================
    print("\n[5/5] EVALUASI MODEL...")
    metrics = evaluate_model(y_test, y_pred)
    
    # Simpan metrik
    save_metrics(metrics, f"{output_base}/metrics")
    
    # Print report
    print_evaluation_report(metrics)
    
    # Visualisasi regresi
    plot_regression_results(y_test, y_pred, f"{output_base}/figures", metrics)
    plot_residuals(y_test, y_pred, f"{output_base}/figures")
    print("      Visualisasi regresi disimpan ke", f"{output_base}/figures/")
    
    # ===================================================================
    # RINGKASAN AKHIR
    # ===================================================================
    print("\n" + "="*70)
    print("RINGKASAN HASIL ANALISIS - SCENARIO 1")
    print("="*70)
    print(f"\n[OK] Dataset: {len(y)} kamera (setelah dropna) dengan "
          f"{len(feature_names)} fitur")
    print(f"[OK] PCA: {n_components} komponen menjelaskan "
          f"{total_variance*100:.2f}% variansi (threshold >= 90%)")
    print(f"[OK] Regresi PCR: R-squared = {metrics['R2']['value']:.4f}")
    print(f"[OK] Prediksi: RMSE = {metrics['RMSE']['value']:.2f}")
    
    _print_output_files(output_base, scenario=1)
    
    return {
        'pca_scores': pca_scores,
        'variance_df': variance_df,
        'loadings_df': loadings_df,
        'model': model,
        'metrics': metrics,
        'coef_df': coef_df,
        'ols_summary': ols_summary
    }


# =====================================================================
# SCENARIO 2: MIX — Korelasi Tinggi → PCA + Korelasi Rendah → Raw
# =====================================================================
def run_scenario_2(df, output_base, threshold):
    """
    [SCENARIO 2] Pipeline MIX: gabungan PCA + raw predictor.
    
    Variabel dengan korelasi tinggi antar sesama → standardisasi → PCA.
    Variabel dengan korelasi rendah → standardisasi terpisah → raw predictor.
    Keduanya digabungkan menjadi satu set prediktor untuk regresi linear.
    
    Model akhir: Y = β0 + Σ(βi·Xi_mix_raw) + Σ(βj·PCj)
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mentah hasil load_data()
    output_base : str
        Base path untuk output
    threshold : float
        Threshold korelasi untuk partisi variabel
    """
    # ===================================================================
    # TAHAP 2: PREPROCESSING + PARTISI KORELASI (MIX)
    # ===================================================================
    print("\n[2/5] PREPROCESSING DATA + PARTISI KORELASI (MIX)...")
    print("      a) Seleksi 11 fitur numerik")
    print("      b) Pemeriksaan missing values")
    print("      c) Penanganan missing values (dropna)")
    print("      d) Hitung matriks korelasi antar variabel independen")
    print(f"      e) Partisi variabel: korelasi tinggi (|r| >= {threshold}) → PCA")
    print(f"         Korelasi rendah (|r| < {threshold}) → raw predictor")
    print("      f) Standardisasi kedua kelompok (StandardScaler terpisah)")
    
    X_scaled, y, selected_features, scaler, corr_matrix, all_features, \
        feature_selection_summary, X_mix_df, mix_features, scaler_mix = \
        preprocess_data_scenario2(df, threshold=threshold)
    
    # === Laporan partisi fitur untuk transparansi ===
    print(f"\n{'='*50}")
    print(f"SCENARIO 2 FEATURE PARTITION (MIX)")
    print(f"{'='*50}")
    print(f"")
    print(f"Threshold Correlation : {threshold:.2f}")
    print(f"")
    print(f"Total Features        : {len(all_features)}")
    print(f"PCA Features          : {len(selected_features)}")
    print(f"Raw (Mix) Features    : {len(mix_features)}")
    print(f"")
    print(f"Kelompok Korelasi TINGGI → PCA:")
    for feat in selected_features:
        print(f"  [PCA] {feat}")
    if mix_features:
        print(f"")
        print(f"Kelompok Korelasi RENDAH → Raw Predictor:")
        for feat in mix_features:
            print(f"  [MIX] {feat}")
    print(f"{'='*50}")
    
    print(f"\n      Variabel dependen: Price")
    print(f"      Standardisasi: Z-score (StandardScaler) — terpisah per kelompok")
    print(f"      Jumlah data setelah preprocessing: {len(y)}")
    
    # Simpan matriks korelasi (untuk lampiran skripsi)
    corr_matrix.to_csv(f"{output_base}/tables/correlation_matrix.csv")
    
    # Simpan tabel ringkasan seleksi fitur (untuk Bab 4 skripsi)
    feature_selection_summary.to_csv(
        f"{output_base}/tables/feature_selection_summary.csv", index=False
    )
    print(f"\n      Tabel partisi fitur disimpan ke:")
    print(f"        - {output_base}/tables/correlation_matrix.csv")
    print(f"        - {output_base}/tables/feature_selection_summary.csv")
    
    # Simpan statistik preprocessing
    preprocessing_summary = get_preprocessing_summary(X_scaled, selected_features)
    preprocessing_summary.to_csv(f"{output_base}/tables/preprocessing_summary.csv")
    
    # ===================================================================
    # TAHAP 3: PRINCIPAL COMPONENT ANALYSIS (PCA)
    # ===================================================================
    print("\n[3/5] PRINCIPAL COMPONENT ANALYSIS...")
    print(f"      Terapkan PCA pada {len(selected_features)} variabel korelasi tinggi")
    if mix_features:
        print(f"      ({len(mix_features)} variabel korelasi rendah TIDAK masuk PCA, dipakai langsung)")
    
    pca_scores, pca, variance_df, loadings_df, n_components = run_pca(
        X_scaled, 
        selected_features, 
        variance_threshold=0.90
    )
    
    # Tampilkan explained variance ratio
    print("\n      --- Explained Variance Ratio per Komponen ---")
    for _, row in variance_df.iterrows():
        marker = " <-- selected" if row['Selected'] else ""
        print(f"        {row['Component']}: "
              f"{row['Explained Variance Ratio']*100:6.2f}%  "
              f"(Kumulatif: {row['Cumulative Variance']*100:6.2f}%){marker}")
    
    total_variance = variance_df[variance_df['Selected']]['Cumulative Variance'].iloc[-1]
    print(f"\n      Jumlah komponen terpilih: {n_components} "
          f"(cumulative variance >= 90%)")
    print(f"      Cumulative Variance Explained: {total_variance*100:.2f}%")
    
    # Simpan hasil PCA
    variance_df.to_csv(f"{output_base}/tables/pca_variance.csv", index=False)
    loadings_df.to_csv(f"{output_base}/tables/pca_loadings.csv")
    
    # PCA Summary
    pca_summary = get_pca_summary(n_components, variance_df, loadings_df)
    
    # Analisis kontribusi Max resolution (jika ada di variabel PCA)
    if "Max resolution" in selected_features:
        print("\n[+] Menganalisis Kontribusi Fitur: Max resolution...")
        contribution_df = analyze_feature_contribution(loadings_df, "Max resolution")
        print("\n      --- Hasil Analisis Tingkat Kontribusi Max Resolution ---")
        print(contribution_df.to_string(index=False))
        contribution_df.to_csv(f"{output_base}/tables/max_resolution_contribution.csv", index=False)
    else:
        print("\n[!] Max resolution tidak termasuk variabel PCA, "
              "analisis kontribusi dilewati.")
    
    # Visualisasi PCA
    plot_scree(variance_df, f"{output_base}/figures")
    plot_cumulative_variance(variance_df, f"{output_base}/figures")
    plot_pca_loadings(loadings_df, f"{output_base}/figures")
    plot_pca_scatter(pca_scores, y, f"{output_base}/figures")
    print("      Visualisasi PCA disimpan ke", f"{output_base}/figures/")
    
    # ===================================================================
    # TAHAP 4: REGRESI LINEAR MIX (PCA + Raw Predictor)
    # ===================================================================
    print("\n[4/5] MEMBANGUN MODEL REGRESI LINEAR MIX (PCA + Raw)...")
    
    # Gabungkan skor PCA dengan variabel raw (korelasi rendah)
    if len(mix_features) > 0:
        # Reset index pca_scores agar sejajar dengan X_mix_df
        pca_scores_reset = pca_scores.reset_index(drop=True)
        X_mix_df_reset = X_mix_df.reset_index(drop=True)
        X_combined = pd.concat([pca_scores_reset, X_mix_df_reset], axis=1)
        print(f"      Input regresi: {n_components} Skor PCA + {len(mix_features)} variabel raw (terstandardisasi)")
        print(f"      Variabel PCA: {list(pca_scores.columns)}")
        print(f"      Variabel Raw: {mix_features}")
    else:
        X_combined = pca_scores
        print(f"      Input regresi: {n_components} Skor PCA (tidak ada variabel raw)")
    
    print("      Metode: LinearRegression (sklearn) + OLS (statsmodels)")
    
    model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary = \
        build_regression_model(
            X_combined, 
            y,
            test_size=0.20,
            random_state=42
        )
    
    print(f"\n      Data Training: {len(X_train)} sampel (80%)")
    print(f"      Data Testing:  {len(X_test)} sampel (20%)")
    
    # Persamaan regresi
    equation = get_regression_equation(coef_df)
    print(f"\n      Persamaan Regresi MIX (PCA + Raw):")
    print(f"      {equation}")
    
    # Tampilkan OLS Summary
    print("\n      --- OLS Regression Summary (statsmodels) ---")
    print(ols_summary)
    
    # Simpan koefisien
    coef_df.to_csv(f"{output_base}/metrics/regression_coefficients.csv", index=False)
    
    # ===================================================================
    # TAHAP 5: EVALUASI MODEL
    # ===================================================================
    print("\n[5/5] EVALUASI MODEL...")
    metrics = evaluate_model(y_test, y_pred)
    
    # Simpan metrik
    save_metrics(metrics, f"{output_base}/metrics")
    
    # Print report
    print_evaluation_report(metrics)
    
    # Visualisasi regresi
    plot_regression_results(y_test, y_pred, f"{output_base}/figures", metrics)
    plot_residuals(y_test, y_pred, f"{output_base}/figures")
    print("      Visualisasi regresi disimpan ke", f"{output_base}/figures/")
    
    # ===================================================================
    # RINGKASAN AKHIR
    # ===================================================================
    print("\n" + "="*70)
    print("RINGKASAN HASIL ANALISIS - SCENARIO 2 (MIX)")
    print("="*70)
    print(f"\n[OK] Dataset: {len(y)} kamera (setelah dropna)")
    print(f"[OK] Partisi korelasi: {len(selected_features)} variabel → PCA, "
          f"{len(mix_features)} variabel → raw (threshold={threshold})")
    print(f"     Variabel PCA: {selected_features}")
    if mix_features:
        print(f"     Variabel Raw: {mix_features}")
    print(f"[OK] PCA: {n_components} komponen menjelaskan "
          f"{total_variance*100:.2f}% variansi (threshold >= 90%)")
    print(f"[OK] Regresi MIX: R-squared = {metrics['R2']['value']:.4f}")
    print(f"[OK] Prediksi: RMSE = {metrics['RMSE']['value']:.2f}")
    
    _print_output_files(output_base, scenario=2)
    
    return {
        'pca_scores': pca_scores,
        'variance_df': variance_df,
        'loadings_df': loadings_df,
        'model': model,
        'metrics': metrics,
        'coef_df': coef_df,
        'ols_summary': ols_summary,
        'corr_matrix': corr_matrix,
        'selected_features': selected_features,
        'mix_features': mix_features
    }


# =====================================================================
# SCENARIO 3: Regresi Berganda — Max Resolution, Low Resolution,
#              Effective Pixels (Tanpa PCA)
# =====================================================================
def run_scenario_3(df, output_base):
    """
    [SCENARIO 3] Pipeline regresi linear berganda menggunakan
    3 variabel independen: Max Resolution, Low Resolution, Effective Pixels.
    
    Pipeline:
    3 Variabel Resolusi --> Linear Regression --> Evaluasi
    TANPA PCA, TANPA Standardisasi.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mentah hasil load_data()
    output_base : str
        Base path untuk output
    """
    # ===================================================================
    # TAHAP 2: PREPROCESSING
    # ===================================================================
    print("\n[2/4] PREPROCESSING DATA...")
    print("      a) Seleksi variabel: Max Resolution, Low Resolution, Effective Pixels")
    print("      b) Pemeriksaan missing values")
    print("      c) Penanganan missing values (dropna)")
    print("      d) Pemisahan variabel independen (X) dan dependen (y)")
    print("      [!] TANPA standardisasi (tidak ada PCA)")
    
    X, y, feature_names = preprocess_data_scenario3(df)
    
    print(f"\n      Variabel independen: {feature_names}")
    print(f"      Variabel dependen: Price")
    print(f"      Jumlah data setelah preprocessing: {len(y)}")
    
    # ===================================================================
    # TAHAP 3: REGRESI LINEAR BERGANDA (TANPA PCA)
    # ===================================================================
    print("\n[3/4] MEMBANGUN MODEL REGRESI LINEAR BERGANDA...")
    print(f"      Input regresi: {', '.join(feature_names)} (variabel asli)")
    print("      TANPA PCA - regresi linear berganda")
    print("      Metode: LinearRegression (sklearn) + OLS (statsmodels)")
    
    model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary = \
        build_simple_regression_model(
            X,
            y,
            test_size=0.20,
            random_state=42
        )
    
    print(f"\n      Data Training: {len(X_train)} sampel (80%)")
    print(f"      Data Testing:  {len(X_test)} sampel (20%)")
    
    # Persamaan regresi
    equation = get_regression_equation(coef_df)
    print(f"\n      Persamaan Regresi Berganda:")
    print(f"      {equation}")
    
    # Tampilkan OLS Summary
    print("\n      --- OLS Regression Summary (statsmodels) ---")
    print(ols_summary)
    
    # Simpan koefisien
    coef_df.to_csv(f"{output_base}/metrics/regression_coefficients.csv", index=False)
    
    # ===================================================================
    # TAHAP 4: EVALUASI MODEL
    # ===================================================================
    print("\n[4/4] EVALUASI MODEL...")
    metrics = evaluate_model(y_test, y_pred)
    
    # Simpan metrik
    save_metrics(metrics, f"{output_base}/metrics")
    
    # Print report
    print_evaluation_report(metrics)
    
    # Visualisasi regresi (tanpa visualisasi PCA karena tidak ada PCA)
    plot_regression_results(y_test, y_pred, f"{output_base}/figures", metrics)
    plot_residuals(y_test, y_pred, f"{output_base}/figures")
    print("      Visualisasi regresi disimpan ke", f"{output_base}/figures/")
    
    # ===================================================================
    # RINGKASAN AKHIR
    # ===================================================================
    print("\n" + "="*70)
    print("RINGKASAN HASIL ANALISIS - SCENARIO 3")
    print("="*70)
    print(f"\n[OK] Dataset: {len(y)} kamera (setelah dropna)")
    print(f"[OK] Variabel independen: {', '.join(feature_names)} (tanpa PCA)")
    print(f"[OK] Regresi Berganda: R-squared = {metrics['R2']['value']:.4f}")
    print(f"[OK] Prediksi: RMSE = {metrics['RMSE']['value']:.2f}")
    
    _print_output_files(output_base, scenario=3)
    
    return {
        'model': model,
        'metrics': metrics,
        'coef_df': coef_df,
        'ols_summary': ols_summary
    }


# =====================================================================
# HELPER: Cetak daftar output files
# =====================================================================
def _print_output_files(output_base, scenario):
    """Mencetak daftar file output yang dihasilkan."""
    print("\nOUTPUT FILES:")
    print("   Tables:")
    print(f"   - {output_base}/tables/preprocessing_summary.csv")
    
    if scenario in [1, 2]:
        print(f"   - {output_base}/tables/pca_variance.csv")
        print(f"   - {output_base}/tables/pca_loadings.csv")
        if scenario == 1:
            print(f"   - {output_base}/tables/correlation_matrix_full.csv")
            print(f"   - {output_base}/tables/vif_full.csv")
            print(f"   - {output_base}/tables/max_resolution_contribution.csv")
        elif scenario == 2:
            print(f"   - {output_base}/tables/correlation_matrix.csv")
            print(f"   - {output_base}/tables/feature_selection_summary.csv")
    
    print("   Metrics:")
    print(f"   - {output_base}/metrics/regression_coefficients.csv")
    print(f"   - {output_base}/metrics/regression_scores.json")
    print(f"   - {output_base}/metrics/regression_metrics.csv")
    print("   Figures:")
    
    if scenario in [1, 2]:
        print(f"   - {output_base}/figures/scree_plot.png")
        print(f"   - {output_base}/figures/cumulative_variance.png")
        print(f"   - {output_base}/figures/pca_loading_barplot.png")
        print(f"   - {output_base}/figures/pca_plot.png")
    
    print(f"   - {output_base}/figures/actual_vs_predicted.png")
    print(f"   - {output_base}/figures/residuals_plot.png")


# =====================================================================
# FUNGSI UTAMA
# =====================================================================
def main():
    """
    Fungsi utama untuk menjalankan seluruh pipeline PCR.
    
    Skenario ditentukan oleh variabel SCENARIO di bagian atas file:
    - SCENARIO = 1: Semua variabel --> PCA --> Regresi (default)
    - SCENARIO = 2: Variabel berkorelasi tinggi --> PCA --> Regresi
    - SCENARIO = 3: Max Resolution saja --> Regresi Sederhana
    """
    # [SCENARIO] Deskripsi skenario
    scenario_desc = {
        1: "Semua variabel independen --> PCA --> Regresi Linear",
        2: f"MIX — Korelasi tinggi → PCA + Korelasi rendah → Raw (threshold={THRESHOLD_CORRELATION}) --> Regresi Linear",
        3: "Max Resolution, Low Resolution, Effective Pixels --> Regresi Linear Berganda (tanpa PCA)"
    }
    
    print("="*70)
    print("PRINCIPAL COMPONENT REGRESSION (PCR) PIPELINE")
    print("Analisis Harga Kamera Digital berdasarkan Spesifikasi Teknis")
    print("="*70)
    print(f"\n>>> SCENARIO {SCENARIO}: {scenario_desc.get(SCENARIO, 'TIDAK DIKENAL')}")
    print("="*70)
    
    # Validasi skenario
    if SCENARIO not in [1, 2, 3]:
        raise ValueError(f"SCENARIO harus 1, 2, atau 3. Diterima: {SCENARIO}")
    
    # ===== SETUP OUTPUT FOLDERS =====
    # [SCENARIO] Output disimpan ke subfolder per skenario
    output_base = ensure_output_folders(scenario=SCENARIO)
    
    # ===================================================================
    # TAHAP 1: LOAD DATA (SAMA UNTUK SEMUA SKENARIO)
    # ===================================================================
    print("\n[1/5] MEMUAT DATASET..." if SCENARIO != 3 else "\n[1/4] MEMUAT DATASET...")
    df = load_data("data/camera_dataset.csv")
    print(f"      Dataset berhasil dimuat: {len(df)} observasi")
    
    # ===================================================================
    # JALANKAN SKENARIO YANG DIPILIH
    # ===================================================================
    if SCENARIO == 1:
        results = run_scenario_1(df, output_base)
    elif SCENARIO == 2:
        results = run_scenario_2(df, output_base, THRESHOLD_CORRELATION)
    elif SCENARIO == 3:
        results = run_scenario_3(df, output_base)
    
    return results


if __name__ == "__main__":
    results = main()
