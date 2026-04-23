import pandas as pd
import numpy as np
from pathlib import Path
from src.evaluation import compute_hexagon_residuals

def test_compute_hexagon_residuals(tmp_path):
    df_rel = pd.DataFrame({"incidence_wave1": [100, 200], "incidence_wave2": [110, 190]})
    df_unrel = pd.DataFrame({"incidence_wave1": [10, 5], "x центра ячейки": [0, 1]})
    X_test = pd.DataFrame({"feature1": [1, 2]})
    y_test = pd.Series([105, 210])
    y_pred = np.array([108, 205])

    metrics = {
        "RF_R2": 0.65, "RF_MAE": 250, "RF_RMSE": 320, "RF_MAPE": 18.5, "RF_Acc±100": 0.72,
        "Persistence_R2": 0.40, "Persistence_MAE": 450, "Persistence_RMSE": 580, "Persistence_MAPE": 25.0, "Persistence_Acc±100": 0.55,
        "Dummy_R2": 0.0, "Dummy_MAE": 600, "Dummy_RMSE": 750, "Dummy_MAPE": 30.0, "Dummy_Acc±100": 0.40
    }

    result = compute_hexagon_residuals(
        df_rel=df_rel, df_unrel=df_unrel, X_test=X_test,
        y_test=y_test, y_pred=y_pred,
        m_rf=metrics, m_pers=metrics, m_dummy=metrics,
        output_dir=str(tmp_path), district_col=None
    )

    assert "df_final" in result
    assert "score" in result
    assert "verdict" in result
    assert isinstance(result["df_final"], pd.DataFrame)
    assert (tmp_path / "covid_residuals_by_hexagon_full.xlsx").exists()
    assert (tmp_path / "covid_metrics_summary.xlsx").exists()
