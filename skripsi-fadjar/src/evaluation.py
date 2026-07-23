"""
Modul Evaluasi Model Regresi
============================
Modul ini berisi fungsi untuk mengevaluasi performa model regresi
menggunakan metrik standar dan interpretasi akademik.

Metrik: MAE, MSE, RMSE, R²
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_test: pd.Series, y_pred: np.ndarray) -> dict:
    """
    Mengevaluasi performa model regresi dengan metrik standar.
    
    Parameters
    ----------
    y_test : pd.Series
        Nilai aktual variabel dependen (Price) pada data test
    y_pred : np.ndarray
        Nilai prediksi dari model
        
    Returns
    -------
    dict
        Dictionary berisi nilai metrik dan interpretasinya
        
    Notes
    -----
    METRIK EVALUASI:
    
    1. MAE (Mean Absolute Error)
       - Rata-rata kesalahan absolut prediksi
       - Mudah diinterpretasi dalam satuan asli (harga)
       - Rumus: MAE = (1/n) × Σ|yᵢ - ŷᵢ|
       
    2. MSE (Mean Squared Error)
       - Memberikan penalti lebih besar pada error besar
       - Rumus: MSE = (1/n) × Σ(yᵢ - ŷᵢ)²
       
    3. RMSE (Root Mean Squared Error)
       - Akar dari MSE, dalam satuan asli
       - Rumus: RMSE = √MSE
       
    4. R² (Coefficient of Determination)
       - Proporsi variansi yang dijelaskan model
       - Rentang: 0-1 (semakin tinggi semakin baik)
       - Rumus: R² = 1 - (SSres/SStot)
    """
    # ===== HITUNG METRIK =====
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    # ===== INTERPRETASI METRIK =====
    def interpret_r2(val):
        if val >= 0.75:
            return "SANGAT BAIK - Model menjelaskan mayoritas variansi harga"
        elif val >= 0.50:
            return "BAIK - Model menjelaskan sebagian besar variansi harga"
        elif val >= 0.25:
            return "CUKUP - Model menjelaskan sebagian variansi harga"
        else:
            return "LEMAH - Model kurang mampu menjelaskan variansi harga"
    
    # Hitung rata-rata harga untuk konteks error
    mean_price = np.mean(y_test)
    mae_percentage = (mae / mean_price) * 100
    rmse_percentage = (rmse / mean_price) * 100
    
    metrics = {
        'MAE': {
            'value': float(mae),
            'interpretation': f"Rata-rata kesalahan prediksi: ${mae:.2f} ({mae_percentage:.1f}% dari rata-rata harga)"
        },
        'MSE': {
            'value': float(mse),
            'interpretation': f"Squared error rata-rata: {mse:.2f}"
        },
        'RMSE': {
            'value': float(rmse),
            'interpretation': f"Deviasi tipikal prediksi: ${rmse:.2f} ({rmse_percentage:.1f}% dari rata-rata harga)"
        },
        'R2': {
            'value': float(r2),
            'interpretation': interpret_r2(r2)
        },
        'summary': {
            'mean_actual_price': float(mean_price),
            'r2_percentage': float(r2 * 100)
        }
    }
    
    return metrics


def get_metrics_dataframe(metrics: dict) -> pd.DataFrame:
    """
    Mengkonversi dictionary metrik ke DataFrame untuk ekspor.
    
    Parameters
    ----------
    metrics : dict
        Dictionary metrik dari evaluate_model()
        
    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom Metric, Value, Interpretation
    """
    rows = []
    for metric_name in ['MAE', 'MSE', 'RMSE', 'R2']:
        if metric_name in metrics:
            rows.append({
                'Metric': metric_name,
                'Value': metrics[metric_name]['value'],
                'Interpretation': metrics[metric_name]['interpretation']
            })
    
    return pd.DataFrame(rows)


def save_metrics(metrics: dict, save_path: str) -> None:
    """
    Menyimpan metrik evaluasi ke file JSON dan CSV.
    
    Parameters
    ----------
    metrics : dict
        Dictionary metrik dari evaluate_model()
    save_path : str
        Path folder untuk menyimpan output
    """
    import json
    import os
    
    os.makedirs(save_path, exist_ok=True)
    
    # Simpan ke JSON (untuk pengolahan lanjutan)
    simple_metrics = {
        'MAE': metrics['MAE']['value'],
        'MSE': metrics['MSE']['value'],
        'RMSE': metrics['RMSE']['value'],
        'R2': metrics['R2']['value']
    }
    
    with open(f"{save_path}/regression_scores.json", 'w') as f:
        json.dump(simple_metrics, f, indent=4)
    
    # Simpan ke CSV dengan interpretasi
    df = get_metrics_dataframe(metrics)
    df.to_csv(f"{save_path}/regression_metrics.csv", index=False)


def print_evaluation_report(metrics: dict) -> None:
    """
    Mencetak laporan evaluasi model ke console.
    
    Parameters
    ----------
    metrics : dict
        Dictionary metrik dari evaluate_model()
    """
    print("\n" + "="*60)
    print("EVALUASI MODEL REGRESI")
    print("="*60)
    
    print(f"\n>> Mean Absolute Error (MAE):")
    print(f"   Nilai: {metrics['MAE']['value']:.4f}")
    print(f"   {metrics['MAE']['interpretation']}")
    
    print(f"\n>> Mean Squared Error (MSE):")
    print(f"   Nilai: {metrics['MSE']['value']:.4f}")
    print(f"   {metrics['MSE']['interpretation']}")
    
    print(f"\n>> Root Mean Squared Error (RMSE):")
    print(f"   Nilai: {metrics['RMSE']['value']:.4f}")
    print(f"   {metrics['RMSE']['interpretation']}")
    
    print(f"\n>> Coefficient of Determination (R2):")
    print(f"   Nilai: {metrics['R2']['value']:.4f} ({metrics['summary']['r2_percentage']:.1f}%)")
    print(f"   {metrics['R2']['interpretation']}")
    
    print("\n" + "="*60)
