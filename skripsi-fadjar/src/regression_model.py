"""
Modul Regresi Linear untuk Principal Component Regression (PCR)
================================================================
Modul ini mengimplementasikan regresi linear menggunakan skor PCA
sebagai variabel independen (bukan fitur asli).

Model: Ordinary Least Squares (OLS) Linear Regression
  - sklearn.linear_model.LinearRegression
  - statsmodels.api.OLS (untuk ringkasan statistik)
Split: 80% training, 20% testing
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm


def build_regression_model(pca_scores: pd.DataFrame, 
                           y: pd.Series, 
                           test_size: float = 0.20,
                           random_state: int = 42) -> tuple:
    """
    Membangun model regresi linear menggunakan skor PCA sebagai prediktor.
    
    PENTING: Fungsi ini menggunakan SKOR PCA (PC1, PC2, ...) sebagai input,
    BUKAN fitur asli yang sudah di-standardisasi. Ini sesuai dengan 
    metodologi Principal Component Regression (PCR).
    
    Parameters
    ----------
    pca_scores : pd.DataFrame
        DataFrame berisi skor PCA (PC1, PC2, ...) dari run_pca()
    y : pd.Series
        Variabel dependen (Price)
    test_size : float, default=0.20
        Proporsi data untuk testing (20%)
    random_state : int, default=42
        Seed untuk reproduksibilitas
        
    Returns
    -------
    tuple
        (model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary)
        - model: Objek LinearRegression yang sudah di-fit
        - X_train, X_test: Data training dan testing
        - y_train, y_test: Target training dan testing
        - y_pred: Prediksi pada data test
        - coef_df: DataFrame koefisien regresi untuk setiap PC
        - ols_summary: Ringkasan OLS dari statsmodels
        
    Notes
    -----
    METODOLOGI PCR:
    Model regresi: Y = β₀ + β₁·PC1 + β₂·PC2 + ... + βₙ·PCn + ε
    
    Di mana:
    - Y = Price (variabel dependen)
    - PC1, PC2, ... = Skor Principal Component (variabel independen)
    - β₀ = Intercept
    - β₁, β₂, ... = Koefisien regresi untuk setiap PC
    - ε = Error term
    """
    # Reset index untuk konsistensi
    y = y.reset_index(drop=True)
    
    # ===== SPLIT DATA: 80% TRAINING, 20% TESTING =====
    X_train, X_test, y_train, y_test = train_test_split(
        pca_scores, 
        y, 
        test_size=test_size, 
        random_state=random_state
    )
    
    # ===== MODEL 1: sklearn LinearRegression =====
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Prediksi pada data test
    y_pred = model.predict(X_test)
    
    # ===== KOEFISIEN REGRESI (sklearn) =====
    coef_df = pd.DataFrame({
        'Variable': ['Intercept'] + pca_scores.columns.tolist(),
        'Coefficient': [model.intercept_] + model.coef_.tolist()
    })
    
    # ===== MODEL 2: statsmodels OLS (untuk ringkasan statistik) =====
    # Tambahkan konstanta (intercept) ke data training
    X_train_ols = sm.add_constant(X_train)
    ols_model = sm.OLS(y_train, X_train_ols).fit()
    ols_summary = ols_model.summary()
    
    return model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary


def get_regression_equation(coef_df: pd.DataFrame) -> str:
    """
    Menghasilkan persamaan regresi dalam format string untuk pelaporan.
    
    Parameters
    ----------
    coef_df : pd.DataFrame
        DataFrame koefisien dari build_regression_model()
        
    Returns
    -------
    str
        String persamaan regresi, contoh:
        "Price = 450.25 + 120.50·PC1 + (-30.20)·PC2 + 15.80·PC3"
    """
    intercept = coef_df.loc[coef_df['Variable'] == 'Intercept', 'Coefficient'].values[0]
    
    equation = f"Price = {intercept:.4f}"
    
    for _, row in coef_df.iterrows():
        if row['Variable'] != 'Intercept':
            coef = row['Coefficient']
            var = row['Variable']
            if coef >= 0:
                equation += f" + {coef:.4f}·{var}"
            else:
                equation += f" - {abs(coef):.4f}·{var}"
    
    return equation


# =====================================================================
# FUNGSI TAMBAHAN UNTUK SCENARIO 3
# =====================================================================

def build_simple_regression_model(X: pd.DataFrame,
                                   y: pd.Series,
                                   test_size: float = 0.20,
                                   random_state: int = 42) -> tuple:
    """
    [SCENARIO 3] Membangun model regresi linear sederhana TANPA PCA.
    
    Digunakan untuk Scenario 3 dimana hanya satu variabel independen
    (Max Resolution) digunakan langsung sebagai prediktor.
    
    Parameters
    ----------
    X : pd.DataFrame
        DataFrame variabel independen (misalnya hanya Max Resolution)
    y : pd.Series
        Variabel dependen (Price)
    test_size : float, default=0.20
        Proporsi data untuk testing (20%)
    random_state : int, default=42
        Seed untuk reproduksibilitas
        
    Returns
    -------
    tuple
        (model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary)
        Format output SAMA dengan build_regression_model() agar
        fungsi evaluasi dan visualisasi tetap kompatibel.
        
    Notes
    -----
    METODOLOGI:
    Model regresi sederhana: Y = β₀ + β₁·X + ε
    
    Di mana:
    - Y = Price (variabel dependen)
    - X = Max Resolution (variabel independen tunggal)
    - β₀ = Intercept
    - β₁ = Koefisien regresi
    - ε = Error term
    """
    # Reset index untuk konsistensi
    y = y.reset_index(drop=True)
    
    # ===== SPLIT DATA: 80% TRAINING, 20% TESTING =====
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )
    
    # ===== MODEL 1: sklearn LinearRegression =====
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Prediksi pada data test
    y_pred = model.predict(X_test)
    
    # ===== KOEFISIEN REGRESI (sklearn) =====
    coef_df = pd.DataFrame({
        'Variable': ['Intercept'] + X.columns.tolist(),
        'Coefficient': [model.intercept_] + model.coef_.tolist()
    })
    
    # ===== MODEL 2: statsmodels OLS (untuk ringkasan statistik) =====
    X_train_ols = sm.add_constant(X_train)
    ols_model = sm.OLS(y_train, X_train_ols).fit()
    ols_summary = ols_model.summary()
    
    return model, X_train, X_test, y_train, y_test, y_pred, coef_df, ols_summary
