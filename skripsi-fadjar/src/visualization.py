"""
Modul Visualisasi untuk Pipeline PCR
=====================================
Modul ini berisi fungsi untuk membuat visualisasi akademik
hasil analisis PCA dan regresi.

Visualisasi:
- Scree Plot (Explained Variance)
- Cumulative Variance Bar Plot
- PCA Loading Plot
- Actual vs Predicted Scatter Plot
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


def plot_scree(variance_df: pd.DataFrame, save_path: str) -> None:
    """
    Membuat Scree Plot untuk menampilkan explained variance setiap komponen.
    
    Parameters
    ----------
    variance_df : pd.DataFrame
        DataFrame explained variance dari run_pca()
    save_path : str
        Path folder untuk menyimpan grafik
        
    Notes
    -----
    Scree plot membantu menentukan jumlah komponen optimal dengan
    melihat "elbow" (titik dimana penurunan variance mulai landai).
    """
    os.makedirs(save_path, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_components = len(variance_df)
    x = range(1, n_components + 1)
    y = variance_df['Explained Variance Ratio'].values * 100
    
    # Bar plot
    bars = ax.bar(x, y, color='steelblue', alpha=0.7, edgecolor='navy')
    
    # Line plot
    ax.plot(x, y, 'o-', color='red', linewidth=2, markersize=8)
    
    # Highlight komponen terpilih
    selected = variance_df['Selected'].values
    for i, (bar, sel) in enumerate(zip(bars, selected)):
        if sel:
            bar.set_color('forestgreen')
            bar.set_alpha(0.8)
    
    ax.set_xlabel('Principal Component', fontsize=12)
    ax.set_ylabel('Explained Variance (%)', fontsize=12)
    ax.set_title('Scree Plot - Explained Variance per Principal Component', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'PC{i}' for i in x])
    ax.grid(axis='y', alpha=0.3)
    
    # Tambah nilai di atas bar
    for i, v in enumerate(y):
        ax.text(i + 1, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/scree_plot.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_cumulative_variance(variance_df: pd.DataFrame, 
                              save_path: str,
                              threshold: float = 0.90) -> None:
    """
    Membuat plot cumulative explained variance dengan threshold line.
    
    Parameters
    ----------
    variance_df : pd.DataFrame
        DataFrame explained variance dari run_pca()
    save_path : str
        Path folder untuk menyimpan grafik
    threshold : float, default=0.80
        Nilai threshold cumulative variance (ditampilkan sebagai garis)
    """
    os.makedirs(save_path, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    n_components = len(variance_df)
    x = range(1, n_components + 1)
    y = variance_df['Cumulative Variance'].values * 100
    
    # Bar plot cumulative
    colors = ['forestgreen' if sel else 'steelblue' 
              for sel in variance_df['Selected'].values]
    bars = ax.bar(x, y, color=colors, alpha=0.7, edgecolor='navy')
    
    # Line plot
    ax.plot(x, y, 'o-', color='red', linewidth=2, markersize=8)
    
    # Threshold line
    ax.axhline(y=threshold * 100, color='orange', linestyle='--', 
               linewidth=2, label=f'Threshold {threshold*100:.0f}%')
    
    ax.set_xlabel('Number of Principal Components', fontsize=12)
    ax.set_ylabel('Cumulative Explained Variance (%)', fontsize=12)
    ax.set_title('Cumulative Explained Variance by Principal Components', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'1-{i}' for i in x])
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower right')
    
    # Tambah nilai di atas bar
    for i, v in enumerate(y):
        ax.text(i + 1, v + 1, f'{v:.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/cumulative_variance.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_pca_loadings(loadings_df: pd.DataFrame, save_path: str) -> None:
    """
    Membuat bar plot untuk PCA loadings (kontribusi fitur terhadap PC).
    
    Parameters
    ----------
    loadings_df : pd.DataFrame
        Loading matrix dari run_pca()
    save_path : str
        Path folder untuk menyimpan grafik
    """
    os.makedirs(save_path, exist_ok=True)
    
    n_components = len(loadings_df.columns)
    n_features = len(loadings_df.index)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(n_features)
    width = 0.8 / n_components
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_components))
    
    for i, pc in enumerate(loadings_df.columns):
        offset = (i - n_components/2 + 0.5) * width
        bars = ax.bar(x + offset, loadings_df[pc], width, 
                     label=pc, color=colors[i], edgecolor='gray')
    
    ax.set_xlabel('Features', fontsize=12)
    ax.set_ylabel('Loading Value', fontsize=12)
    ax.set_title('PCA Loading Matrix - Kontribusi Fitur terhadap Principal Components', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(loadings_df.index, rotation=45, ha='right')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.legend(title='Component')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/pca_loading_barplot.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_pca_scatter(pca_scores: pd.DataFrame, 
                     y: pd.Series, 
                     save_path: str) -> None:
    """
    Membuat scatter plot PCA (PC1 vs PC2) dengan warna berdasarkan price.
    
    Parameters
    ----------
    pca_scores : pd.DataFrame
        Skor PCA dari run_pca()
    y : pd.Series
        Variabel dependen (Price)
    save_path : str
        Path folder untuk menyimpan grafik
    """
    os.makedirs(save_path, exist_ok=True)
    
    if pca_scores.shape[1] < 2:
        print("Warning: Tidak cukup komponen untuk scatter plot PC1 vs PC2")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(pca_scores['PC1'], pca_scores['PC2'], 
                         c=y.values, cmap='viridis', alpha=0.7, 
                         edgecolors='white', linewidth=0.5)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Price ($)', fontsize=11)
    
    ax.set_xlabel('Principal Component 1 (PC1)', fontsize=12)
    ax.set_ylabel('Principal Component 2 (PC2)', fontsize=12)
    ax.set_title('PCA Visualization - Distribusi Kamera berdasarkan PC1 dan PC2', fontsize=14)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/pca_plot.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_regression_results(y_test: pd.Series, 
                            y_pred: np.ndarray, 
                            save_path: str,
                            metrics: dict = None) -> None:
    """
    Membuat scatter plot Actual vs Predicted dengan diagonal line.
    
    Parameters
    ----------
    y_test : pd.Series
        Nilai aktual harga pada data test
    y_pred : np.ndarray
        Nilai prediksi dari model
    save_path : str
        Path folder untuk menyimpan grafik
    metrics : dict, optional
        Dictionary metrik untuk ditampilkan di plot
    """
    os.makedirs(save_path, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='white', 
               linewidth=0.5, color='steelblue', s=50)
    
    # Diagonal line (perfect prediction)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
            linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Price ($)', fontsize=12)
    ax.set_ylabel('Predicted Price ($)', fontsize=12)
    ax.set_title('Actual vs Predicted Camera Prices', fontsize=14)
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    
    # Tambah informasi metrik jika tersedia
    if metrics:
        textstr = f"R² = {metrics['R2']['value']:.4f}\nRMSE = {metrics['RMSE']['value']:.2f}"
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.95, 0.05, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/actual_vs_predicted.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_residuals(y_test: pd.Series, 
                   y_pred: np.ndarray, 
                   save_path: str) -> None:
    """
    Membuat plot residual untuk diagnostik model.
    
    Parameters
    ----------
    y_test : pd.Series
        Nilai aktual
    y_pred : np.ndarray
        Nilai prediksi
    save_path : str
        Path folder untuk menyimpan grafik
    """
    os.makedirs(save_path, exist_ok=True)
    
    residuals = y_test.values - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='white', 
                    linewidth=0.5, color='steelblue')
    axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Predicted Price ($)', fontsize=11)
    axes[0].set_ylabel('Residual', fontsize=11)
    axes[0].set_title('Residuals vs Predicted Values', fontsize=12)
    axes[0].grid(alpha=0.3)
    
    # Histogram of residuals
    axes[1].hist(residuals, bins=30, color='steelblue', edgecolor='white', alpha=0.7)
    axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Residual', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title('Distribution of Residuals', fontsize=12)
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/residuals_plot.png", dpi=150, bbox_inches='tight')
    plt.close()
