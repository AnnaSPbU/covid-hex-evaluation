import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict

def compute_hexagon_residuals(
    df_rel: pd.DataFrame,
    df_unrel: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    m_rf: Dict,
    m_pers: Dict,
    m_dummy: Dict,
    output_dir: str = "results",
    district_col: str = "Район"
) -> Dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if len(df_unrel) > 0:
        global_ratio = df_rel['incidence_wave2'].mean() / df_rel['incidence_wave1'].clip(lower=1).mean()
        df_unrel = df_unrel.copy()
        df_unrel['predicted'] = (df_unrel['incidence_wave1'] * global_ratio).clip(lower=0)
        df_unrel['actual'] = df_unrel['incidence_wave2']
        df_unrel['method'] = 'heuristic_small_pop'
        df_unrel['residual'] = df_unrel['actual'] - df_unrel['predicted']
    else:
        df_unrel = pd.DataFrame(columns=['actual', 'predicted', 'method', 'residual'])

    df_pred_rel = X_test.copy()
    df_pred_rel['actual'] = y_test.values
    df_pred_rel['predicted'] = y_pred
    df_pred_rel['residual'] = y_test.values - y_pred
    df_pred_rel['method'] = 'RF_weighted_log'

    df_final = pd.concat([df_pred_rel, df_unrel], ignore_index=True)
    df_final['abs_error'] = np.abs(df_final['actual'] - df_final['predicted'])
    df_final['rel_error_pct'] = np.where(
        df_final['actual'] != 0,
        np.abs(df_final['residual'] / df_final['actual']) * 100,
        np.nan
    )

    export_cols = [c for c in [district_col, 'x центра ячейки', 'y центра ячейки', 'Жителей 2024', 'density',
                               'actual', 'predicted', 'residual', 'abs_error', 'rel_error_pct', 'method']
                   if c in df_final.columns]

    df_final[export_cols].to_excel(out / 'covid_residuals_by_hexagon_full.xlsx', index=False)
    df_final[export_cols].sort_values('abs_error', ascending=False).head(100).to_excel(
        out / 'covid_residuals_top100.xlsx', index=False)

    if district_col in df_final.columns:
        district_stats = df_final.groupby(district_col).agg(
            Avg_Actual=('actual', 'mean'), Avg_Pred=('predicted', 'mean'),
            Bias=('residual', 'mean'), MAE=('abs_error', 'mean'),
            MAPE_pct=('rel_error_pct', 'mean'), N_hex=(district_col, 'count')
        ).round(1).sort_values('MAE', ascending=False).head(10)
        district_stats.to_excel(out / 'covid_residuals_by_district.xlsx')

    pd.DataFrame({
        'Model': ['RF (log+weight)', 'Persistence', 'Dummy'],
        'R2': [m_rf['RF_R2'], m_pers['Persistence_R2'], m_dummy['Dummy_R2']],
        'MAE': [m_rf['RF_MAE'], m_pers['Persistence_MAE'], m_dummy['Dummy_MAE']],
        'RMSE': [m_rf['RF_RMSE'], m_pers['Persistence_RMSE'], m_dummy['Dummy_RMSE']],
        'MAPE_%': [m_rf['RF_MAPE'], m_pers['Persistence_MAPE'], m_dummy['Dummy_MAPE']],
        'Acc_±100_%': [m_rf['RF_Acc±100'], m_pers['Persistence_Acc±100'], m_dummy['Dummy_Acc±100']]
    }).to_excel(out / 'covid_metrics_summary.xlsx', index=False)

    score = 0
    if m_rf['RF_R2'] >= 0.5: score += 3
    elif m_rf['RF_R2'] >= 0.3: score += 2
    elif m_rf['RF_R2'] >= 0.1: score += 1

    if m_rf['RF_MAE'] <= 300: score += 3
    elif m_rf['RF_MAE'] <= 600: score += 2
    elif m_rf['RF_MAE'] <= 1000: score += 1

    if m_rf['RF_R2'] > m_pers['Persistence_R2'] + 0.1: score += 2
    elif m_rf['RF_R2'] > m_pers['Persistence_R2']: score += 1

    if abs(df_final['residual'].mean()) < m_rf['RF_RMSE'] * 0.2: score += 2
    else: score += 1

    return {
        'df_final': df_final,
        'score': score
    }
