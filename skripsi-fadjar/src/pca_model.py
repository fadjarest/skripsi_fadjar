"""
Modul Principal Component Analysis (PCA)
=========================================
Modul ini mengimplementasikan PCA untuk reduksi dimensi
dan analisis kontribusi fitur terhadap komponen utama.

Kriteria pemilihan komponen: Cumulative Explained Variance ≥ 90%
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def run_pca(X_scaled: np.ndarray, 
            feature_names: list, 
            variance_threshold: float = 0.90) -> tuple:
    """
    Melakukan Principal Component Analysis pada data yang sudah di-standardisasi.
    
    Parameters
    ----------
    X_scaled : np.ndarray
        Data fitur yang sudah di-standardisasi (hasil StandardScaler)
    feature_names : list
        Nama-nama fitur asli
    variance_threshold : float, default=0.90
        Threshold cumulative explained variance untuk menentukan jumlah PC
        Default 90% sesuai standar literatur PCA
        
    Returns
    -------
    tuple
        (pca_scores, pca, variance_df, loadings_df, n_components)
        - pca_scores: DataFrame berisi skor PC1, PC2, ...
        - pca: Objek PCA yang sudah di-fit
        - variance_df: DataFrame explained variance per komponen
        - loadings_df: DataFrame loading matrix (kontribusi fitur)
        - n_components: Jumlah komponen yang dipilih
        
    Notes
    -----
    METODOLOGI:
    1. Jalankan PCA dengan semua komponen untuk analisis variance
    2. Tentukan jumlah komponen berdasarkan cumulative variance ≥ threshold
    3. Transformasi data ke skor PC yang akan digunakan untuk regresi
    """
    n_features = X_scaled.shape[1]
    
    # ===== TAHAP 1: PCA PENUH UNTUK ANALISIS VARIANCE =====
    pca_full = PCA(n_components=n_features)
    pca_full.fit(X_scaled)
    
    # Hitung cumulative explained variance
    explained_var = pca_full.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    # ===== TAHAP 2: TENTUKAN JUMLAH KOMPONEN =====
    # Kriteria: Cumulative variance ≥ threshold (default 90%)
    n_components = np.argmax(cumulative_var >= variance_threshold) + 1
    
    # Minimal 1 komponen, maksimal jumlah fitur
    n_components = max(1, min(n_components, n_features))
    
    # ===== TAHAP 3: PCA DENGAN KOMPONEN TERPILIH =====
    pca = PCA(n_components=n_components)
    pca_transformed = pca.fit_transform(X_scaled)
    
    # DataFrame skor PCA (input untuk regresi)
    pc_columns = [f"PC{i+1}" for i in range(n_components)]
    pca_scores = pd.DataFrame(pca_transformed, columns=pc_columns)
    
    # ===== TABEL EXPLAINED VARIANCE =====
    variance_df = pd.DataFrame({
        'Component': [f'PC{i+1}' for i in range(n_features)],
        'Explained Variance Ratio': explained_var,
        'Cumulative Variance': cumulative_var,
        'Selected': [i < n_components for i in range(n_features)]
    })
    
    # ===== LOADING MATRIX =====
    # Loading menunjukkan kontribusi setiap fitur terhadap setiap PC
    loadings_df = pd.DataFrame(
        pca.components_.T,
        columns=pc_columns,
        index=feature_names
    )
    
    return pca_scores, pca, variance_df, loadings_df, n_components


def analyze_feature_contribution(loadings_df: pd.DataFrame, 
                                  target_feature: str = "Max resolution") -> pd.DataFrame:
    """
    Menganalisis kontribusi fitur tertentu (default: Max resolution)
    terhadap setiap principal component.
    
    Parameters
    ----------
    loadings_df : pd.DataFrame
        Loading matrix dari run_pca()
    target_feature : str, default="Max resolution"
        Nama fitur yang ingin dianalisis kontribusinya
        
    Returns
    -------
    pd.DataFrame
        Tabel kontribusi fitur target terhadap setiap PC
        dengan interpretasi kontribusi (tinggi/sedang/rendah)
        
    Notes
    -----
    Interpretasi nilai loading:
    - |loading| ≥ 0.5: Kontribusi TINGGI
    - 0.3 ≤ |loading| < 0.5: Kontribusi SEDANG
    - |loading| < 0.3: Kontribusi RENDAH
    """
    if target_feature not in loadings_df.index:
        raise ValueError(f"Fitur '{target_feature}' tidak ditemukan dalam loading matrix")
    
    target_loadings = loadings_df.loc[target_feature]
    
    # Interpretasi kontribusi berdasarkan nilai absolut loading
    def interpret_loading(val):
        abs_val = abs(val)
        if abs_val >= 0.5:
            return "TINGGI"
        elif abs_val >= 0.3:
            return "SEDANG"
        else:
            return "RENDAH"
    
    contribution_df = pd.DataFrame({
        'Principal Component': target_loadings.index,
        'Loading Value': target_loadings.values,
        'Absolute Loading': np.abs(target_loadings.values),
        'Contribution Level': [interpret_loading(v) for v in target_loadings.values]
    })
    
    return contribution_df


def get_pca_summary(n_components: int, 
                    variance_df: pd.DataFrame, 
                    loadings_df: pd.DataFrame) -> dict:
    """
    Menghasilkan ringkasan hasil analisis PCA untuk keperluan pelaporan.
    
    Parameters
    ----------
    n_components : int
        Jumlah komponen yang dipilih
    variance_df : pd.DataFrame
        DataFrame explained variance
    loadings_df : pd.DataFrame
        Loading matrix
        
    Returns
    -------
    dict
        Dictionary berisi ringkasan PCA
    """
    selected_variance = variance_df[variance_df['Selected']]['Cumulative Variance'].iloc[-1]
    
    # Fitur dominan per PC (loading tertinggi)
    dominant_features = {}
    for pc in loadings_df.columns:
        top_feature = loadings_df[pc].abs().idxmax()
        top_loading = loadings_df.loc[top_feature, pc]
        dominant_features[pc] = (top_feature, top_loading)
    
    summary = {
        'n_components': n_components,
        'total_variance_explained': selected_variance,
        'dominant_features': dominant_features
    }
    
    return summary
