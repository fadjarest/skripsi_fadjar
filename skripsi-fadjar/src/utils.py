import os


def ensure_output_folders(scenario: int = None) -> str:
    """
    Membuat folder output yang diperlukan.
    
    Parameters
    ----------
    scenario : int, optional
        Nomor skenario (1, 2, atau 3). Jika diberikan, folder output
        akan dibuat di bawah subfolder skenario: outputs/scenario_N/
        Jika None, menggunakan folder outputs/ langsung (backward compatible).
        
    Returns
    -------
    str
        Base path output yang digunakan (misalnya "outputs" atau "outputs/scenario_1")
    """
    # [SCENARIO] Tentukan base path berdasarkan skenario
    if scenario is not None:
        base = f"outputs/scenario_{scenario}"
    else:
        base = "outputs"
    
    folders = [
        f"{base}/figures",
        f"{base}/metrics",
        f"{base}/tables"
    ]
    for f in folders:
        os.makedirs(f, exist_ok=True)
    
    return base
