import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from scipy.stats import spearmanr, pearsonr, kendalltau, chi2_contingency, kruskal, mannwhitneyu
from itertools import combinations
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')
from matplotlib.ticker import ScalarFormatter, MaxNLocator

def get_threshold_by_time(pollution_type, time_type):
    """
    Return the appropriate high-concentration threshold for a given
    pollutant and temporal resolution.
    If no threshold exists, return None.
    """
    who_high_value = {
    'pm25_annual': 5,
    'pm25_24h': 15,
    'pm10_annual': 15,
    'pm10_24h': 45,
    'no2_annual': 10,
    'no2_24h': 25,
    'o3_8h': 100,
    'o3_peak': 60
    }
    # PM2.5
    if "PM2.5" in pollution_type:
        if time_type == "D":      # 24h mean
            return who_high_value["pm25_24h"]
        if time_type == "A":      # annual mean
            return who_high_value["pm25_annual"]
        return None

    # PM10
    if "PM10" in pollution_type:
        if time_type == "D":
            return who_high_value["pm10_24h"]
        if time_type == "A":
            return who_high_value["pm10_annual"]
        return None

    # NO2
    if "NO2" in pollution_type:
        if time_type == "D":
            return who_high_value["no2_24h"]
        if time_type == "A":
            return who_high_value["no2_annual"]
        return None

    # O3
    if "O3" in pollution_type:
        if time_type == "DMA8_D":
            return who_high_value["o3_8h"]
        if time_type == "DMA8_M":
            return who_high_value["o3_peak"]
        return None
    
    if "O3" in pollution_type:
        if time_type == "D":
            return who_high_value["o3_8h"]
        if time_type == "M":
            return who_high_value["o3_peak"]
        return None

    return None


def event_metrics(y_true, y_pred, threshold):
    """
    Compute event detection metrics:
    - precision
    - recall
    - f1
    - accuracy
    - prevalence of true events
    - prevalence of predicted events
    """
    true_event = (y_true >= threshold).astype(int)
    pred_event = (y_pred >= threshold).astype(int)

    # Core metrics
    precision = precision_score(true_event, pred_event, zero_division=0)
    recall = recall_score(true_event, pred_event, zero_division=0)
    f1 = f1_score(true_event, pred_event, zero_division=0)
    accuracy = accuracy_score(true_event, pred_event)

    # Additional metrics to evaluate reasonableness
    true_prevalence = true_event.mean()           # fraction of real exceedances
    pred_prevalence = pred_event.mean()           # fraction of predicted exceedances
    event_count_true = true_event.sum()           # number of real events
    event_count_pred = pred_event.sum()           # number of predicted events

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "true_prevalence": true_prevalence,
        "pred_prevalence": pred_prevalence,
        "event_count_true": event_count_true,
        "event_count_pred": event_count_pred
    }

def NMB_metric(y_true, y_pred):
    NMB = 100 * (y_pred - y_true).sum() / y_true.sum()
    return NMB

def NRMSE_metric(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    iqr_obs = np.max(y_true) - np.min(y_true)
    nrmse = (rmse / iqr_obs) * 100
    return nrmse

def mean_bias_metric(y_true, y_pred):
    mean_bias = np.mean(np.abs(y_pred - y_true))
    return mean_bias

def NME_metric(y_true, y_pred):
    NME = 100 * ((y_pred - y_true).abs()).sum() / y_true.sum()
    return NME

# time calculate
def date_cal(df, date_type):
    def add_suffix(df, suffix):
        return df.add_suffix(suffix)

    # get all numeric columns except 'station' and convert them to float
    float_cols = df.columns.drop('station')
    df[float_cols] = df[float_cols].astype(float)
    results = pd.DataFrame()

    for station in df['station'].unique():
        station_df = df[df['station'] == station].drop('station', axis=1)

        if date_type == 'D':
            mean = add_suffix(station_df.resample('D').mean(), '_mean')
            std = add_suffix(station_df.resample('D').std(), '_std')
        elif date_type == 'W':
            mean = add_suffix(station_df.resample('W').mean(), '_mean')
            std = add_suffix(station_df.resample('W').std(), '_std')
        elif date_type == 'M':
            mean = add_suffix(station_df.resample('M').mean(), '_mean')
            std = add_suffix(station_df.resample('M').std(), '_std')
        elif date_type == 'Q':
            mean = add_suffix(station_df.resample('Q').mean(), '_mean')
            std = add_suffix(station_df.resample('Q').std(), '_std')
        elif date_type == 'DMA8_D':
            station_df = station_df.copy()
            station_df = station_df.reset_index()
            station_df['Date/time'] = pd.to_datetime(station_df['Date/time'])
            station_df = station_df.set_index('Date/time')
            dma8 = station_df.rolling('8H', min_periods=6).mean()
            dma8_daily_max = dma8.resample('D').max()
            mean = dma8_daily_max.add_suffix('_DMA8')
            std = None
        elif date_type == 'DMA8_W':
            data_temp = station_df.rolling(window=8, min_periods=6).mean()
            data_temp = data_temp.resample('D').max()
            data_temp = data_temp.reset_index()
            data_temp = data_temp.set_index('Date/time')
            mean = add_suffix(data_temp.resample('W').mean(), '_mean')
            std = add_suffix(data_temp.resample('W').std(), '_std')
        elif date_type == 'DMA8_M':
            data_temp = station_df.rolling(window=8, min_periods=6).mean()
            data_temp = data_temp.resample('D').max()
            data_temp = data_temp.reset_index()
            data_temp = data_temp.set_index('Date/time')
            mean = add_suffix(data_temp.resample('M').mean(), '_mean')
            std = add_suffix(data_temp.resample('M').std(), '_std')
        elif date_type == 'A':
            mean = add_suffix(station_df.resample('A').mean(), '_mean')
            std = add_suffix(station_df.resample('A').std(), '_std')
        
        station_results = pd.concat([mean, std], axis=1)
        station_results['station'] = station  # 添加站点标识
        results = pd.concat([results, station_results])

    results = results.reset_index().set_index(['Date/time', 'station'])
    # sort by 'Date/time' and 'station'
    results.sort_index(level=['Date/time', 'station'], inplace=True)
    
    return results

# def get_results(data_file, time, pollution_type, cal_cams_Flag=False):
#     data = pd.read_csv(data_file)
#     data = data.drop(['Unnamed: 0'], axis=1)

#     data['Date/time'] = pd.to_datetime(data['Date/time'])
#     data = data[data['Date/time'] < '2023-01-01 01:00']

#     if time == None:
#         data = data
#     else:
#         data = data.set_index('Date/time')
#         data = date_cal(data, time)
#         data.dropna(inplace=True)
#         data.reset_index(inplace=True)
        
#     pred_columns = ['linear_pred', 'lasso_pred', 'knn_pred', 'tree_pred',
#                 'rf_pred', 'ada_pred', 'gbr_pred', 'lgb_pred', 'xgb_pred', 'stack_pred']
    
#     results_df = pd.DataFrame(columns=['Model', 'MSE', 'MAE', 'R2', 'EVS', 'RMSE', 'NMB',
#                                        'Mean bias', 'NRMSE', 'Spearman r', 'Pearson r',
#                                        'Kendall r', 'Precision', 'Recall', 'F1', 'Accuracy'])

#     for pred_col in pred_columns:
#         if time == None:
#             true_col_name = pollution_type
#             pred_col_name = pred_col
#         elif time == 'DMA8_D':
#             true_col_name = pollution_type + '_DMA8'
#             pred_col_name = pred_col+'_DMA8'
#         else:
#             true_col_name = pollution_type + '_mean'
#             pred_col_name = pred_col+'_mean'
#         try:
#             mse = mean_squared_error(data[true_col_name], data[pred_col_name])
#             mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
#             r2 = r2_score(data[true_col_name], data[pred_col_name])
#             evs = explained_variance_score(data[true_col_name], data[pred_col_name])
#             rmse = mse ** 0.5
#             nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
#             NMB = NMB_metric(data[true_col_name], data[pred_col_name])
#             m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
#             spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])
#             pearson_corr, _ = pearsonr(data[true_col_name], data[pred_col_name])
#             kendall_corr, _ = kendalltau(data[true_col_name], data[pred_col_name])
#             threshold = get_threshold_by_time(pollution_type, time)
#             if threshold is not None:
#                 event_result = event_metrics(data[true_col_name],
#                                              data[pred_col_name], threshold)
#                 precision = event_result["precision"]
#                 recall    = event_result["recall"]
#                 f1        = event_result["f1"]
#                 accuracy  = event_result["accuracy"]
#                 true_prev = event_result["true_prevalence"]
#                 pred_prev = event_result["pred_prevalence"]
#                 count_true = event_result["event_count_true"]
#                 count_pred = event_result["event_count_pred"]
#             else:
#                 precision = recall = f1 = accuracy = None
#                 true_prev = pred_prev = None
#                 count_true = count_pred = None


#         except:
#             mse = mae = r2 = evs = rmse = nrmse = NMB = m_bias = 0
#             spearman_corr = pearson_corr = kendall_corr = 0
#             precision = recall = f1 = accuracy = None
#             true_prev = pred_prev = count_true = count_pred = None
#         new_row = pd.DataFrame({
#             "Model": [pred_col],
#             "MSE": mse,
#             "MAE": mae,
#             "R2": r2,
#             "EVS": evs,
#             "RMSE": rmse,
#             "NMB": NMB,
#             "Mean bias": m_bias,
#             "NRMSE": nrmse,
#             "Spearman r": spearman_corr,
#             "Pearson r": pearson_corr,
#             "Kendall r": kendall_corr,

#             # EVENT METRICS
#             "Precision": precision,
#             "Recall": recall,
#             "F1": f1,
#             "Accuracy": accuracy,
#             "True prevalence": true_prev,
#             "Pred prevalence": pred_prev,
#             "Event count (true)": count_true,
#             "Event count (pred)": count_pred
#         })
#         results_df = pd.concat([results_df, new_row], ignore_index=True)
        
#     return results_df

def get_results(data_file, time, pollution_type, cal_cams_Flag=False,
                cal_ghap_Flag=False):
    data = pd.read_csv(data_file)
    data = data.drop(['Unnamed: 0'], axis=1)

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] < '2023-01-01 01:00']

    # TIME AGGREGATION
    if time == None:
        data = data
    else:
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)

    pred_columns = [
        'linear_pred', 'lasso_pred', 'knn_pred', 'tree_pred',
        'rf_pred', 'ada_pred', 'gbr_pred', 'lgb_pred', 'xgb_pred', 'stack_pred'
    ]

    # results container
    results_df = pd.DataFrame(columns=[
        'Model', 'MSE', 'MAE', 'R2', 'EVS', 'RMSE', 'NMB',
        'Mean bias', 'NRMSE', 'Spearman r', 'Pearson r', 'Kendall r',
        'Precision', 'Recall', 'F1', 'Accuracy',
        'True prevalence', 'Pred prevalence',
        'Event count (true)', 'Event count (pred)'
    ])

    # INTERNAL FUNCTION to compute all metrics
    def compute_all_metrics(y_true, y_pred, model_name):
        try:
            mse = mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            r2  = r2_score(y_true, y_pred)
            evs = explained_variance_score(y_true, y_pred)
            rmse = mse ** 0.5
            nrmse = NRMSE_metric(y_true, y_pred)
            NMB = NMB_metric(y_true, y_pred)
            m_bias = mean_bias_metric(y_true, y_pred)
            spearman_corr, _ = spearmanr(y_true, y_pred)
            pearson_corr, _  = pearsonr(y_true, y_pred)
            kendall_corr, _  = kendalltau(y_true, y_pred)

            # EVENT METRICS
            threshold = get_threshold_by_time(pollution_type, time)
            if threshold is not None:
                event_result = event_metrics(y_true, y_pred, threshold)
                precision = event_result["precision"]
                recall    = event_result["recall"]
                f1        = event_result["f1"]
                accuracy  = event_result["accuracy"]
                true_prev = event_result["true_prevalence"]
                pred_prev = event_result["pred_prevalence"]
                count_true = event_result["event_count_true"]
                count_pred = event_result["event_count_pred"]
            else:
                precision = recall = f1 = accuracy = None
                true_prev = pred_prev = None
                count_true = count_pred = None

        except:
            mse = mae = r2 = evs = rmse = nrmse = NMB = m_bias = 0
            spearman_corr = pearson_corr = kendall_corr = 0
            precision = recall = f1 = accuracy = None
            true_prev = pred_prev = count_true = count_pred = None

        return pd.DataFrame({
            "Model": [model_name],
            "MSE": mse,
            "MAE": mae,
            "R2": r2,
            "EVS": evs,
            "RMSE": rmse,
            "NMB": NMB,
            "Mean bias": m_bias,
            "NRMSE": nrmse,
            "Spearman r": spearman_corr,
            "Pearson r": pearson_corr,
            "Kendall r": kendall_corr,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Accuracy": accuracy,
            "True prevalence": true_prev,
            "Pred prevalence": pred_prev,
            "Event count (true)": count_true,
            "Event count (pred)": count_pred
        })

    # ===================================================
    # PART 1 — NORMAL MODELS
    # ===================================================
    for pred_col in pred_columns:

        # true column
        if time == None:
            true_col_name = pollution_type
            pred_col_name = pred_col
        elif time == 'DMA8_D':
            true_col_name = pollution_type + '_DMA8'
            pred_col_name = pred_col + '_DMA8'
        else:
            true_col_name = pollution_type + '_mean'
            pred_col_name = pred_col + '_mean'

        y_true = data[true_col_name]
        y_pred = data[pred_col_name]

        results_df = pd.concat(
            [results_df, compute_all_metrics(y_true, y_pred, pred_col)],
            ignore_index=True
        )

    # ===================================================
    # PART 2 — CAMS metrics
    # ===================================================
    if cal_cams_Flag:
        cams_map = {
            'PM2.5 [ug/m3]': 'pm25_cams',
            'PM10 [ug/m3]' : 'pm10_cams',
            'O3 [ug/m3]'   : 'o3_cams',
            'NO2 [ug/m3]'  : 'no2_cams'
        }

        if pollution_type in cams_map:
            base_cams_col = cams_map[pollution_type]

            # determine real column based on time aggregation
            if time is None:
                cams_col = base_cams_col
            elif time == "DMA8_D":
                cams_col = base_cams_col + "_DMA8"
            else:
                cams_col = base_cams_col + "_mean"

            # ----------- SAFETY CHECK ----------
            # If date_cal removed some column, try fallback
            if cams_col not in data.columns:
                # fallback candidate names
                fallback_cols = [
                    base_cams_col,
                    base_cams_col + "_mean",
                    base_cams_col + "_DMA8"
                ]
                for fc in fallback_cols:
                    if fc in data.columns:
                        cams_col = fc
                        break
                else:
                    print(f"[WARN] CAMS column {cams_col} not found in data.")
                    print("Available columns:", data.columns)
                    # skip CAMS calculation gracefully
                    return results_df
            # -----------------------------------

            cams_pred = data[cams_col]

            results_df = pd.concat(
                [
                    results_df,
                    compute_all_metrics(data[true_col_name], cams_pred, f'CAMS ({cams_col})')
                ],
                ignore_index=True
            )


    if cal_ghap_Flag:
        ghap_map = {'PM2.5 [ug/m3]': 'PM25',
                    'PM10 [ug/m3]' : 'PM10',
                    'O3 [ug/m3]' : 'O3',
                    'NO2 [ug/m3]' : 'NO2' }

        if pollution_type in ghap_map:
            base_ghap_col = ghap_map[pollution_type]

            if time is None:
                ghap_col = base_ghap_col
            elif time == "DMA8_D":
                ghap_col = base_ghap_col + "_DMA8"
            else:
                ghap_col = base_ghap_col + "_mean"

            if ghap_col not in data.columns:
                for fc in [base_ghap_col, base_ghap_col + "_mean", base_ghap_col + "_DMA8"]:
                    if fc in data.columns:
                        ghap_col = fc
                        break
                else:
                    print(f"[WARN] GHAP column not found: {ghap_col}")
                    print("Available columns:", data.columns)
                    return results_df

            ghap_pred = data[ghap_col]

            results_df = pd.concat(
                [
                    results_df,
                    compute_all_metrics(
                        data[true_col_name],
                        ghap_pred,
                        f"GHAP ({ghap_col})"
                    )
                ],
                ignore_index=True
            )

    return results_df


def get_train_results(data_file, time, pollution_type):
    data = pd.read_csv(data_file)
    pred_col = 'stack_pred'

    # get train time data
    pollution_data = pd.read_csv('../code/pncEstimator-main/data/NABEL/feature_eng/feature_data_PM_all_2.csv')
    pollution_data = pollution_data.dropna() # drop the rows with missing values
    pollution_data['Date/time'] = pd.to_datetime(pollution_data['Date/time']) # convert the date column to datetime
    pollution_data_train = pollution_data[(pollution_data['Date/time']>='2017-01-01 01:00') &
                                        (pollution_data['Date/time']<'2021-01-01 01:00')]
    time_data = pollution_data_train[['Date/time', 'station']]

    data = pd.concat([data, time_data], axis=1)
    data = data.dropna()

    if time == None:
        data = data
        true_col_name = 'Actual'
        pred_col_name = pred_col
    else:
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = 'Actual' + '_mean'
        pred_col_name = pred_col+'_mean'
    
    results_df = pd.DataFrame(columns=['Model', 'MSE', 'MAE', 'R2', 'EVS', 'RMSE', 'NMB',
                                       'Mean Bias', 'NRMSE', 'Spearman r', 'Pearson r',
                                       'Kendall r'])
   
    mse = mean_squared_error(data[true_col_name], data[pred_col_name])
    mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
    r2 = r2_score(data[true_col_name], data[pred_col_name])
    evs = explained_variance_score(data[true_col_name], data[pred_col_name])
    rmse = mse ** 0.5
    nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
    NMB = NMB_metric(data[true_col_name], data[pred_col_name])
    NME = NME_metric(data[true_col_name], data[pred_col_name])
    m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
    spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])
    pearson_corr, _ = pearsonr(data[true_col_name], data[pred_col_name])
    kendall_corr, _ = kendalltau(data[true_col_name], data[pred_col_name])
    threshold = get_threshold_by_time(pollution_type, time)
    if threshold is not None:
        event_result = event_metrics(data[true_col_name],
                                        data[pred_col_name], threshold)
        precision = event_result["precision"]
        recall    = event_result["recall"]
        f1        = event_result["f1"]
        accuracy  = event_result["accuracy"]
        true_prev = event_result["true_prevalence"]
        pred_prev = event_result["pred_prevalence"]
        count_true = event_result["event_count_true"]
        count_pred = event_result["event_count_pred"]
    else:
        precision = recall = f1 = accuracy = None
        true_prev = pred_prev = None
        count_true = count_pred = None

    new_row = pd.DataFrame({'Model': 'stack_pred',
                        'MSE': mse, 'MAE': mae, 'R2': r2,
                        'EVS': evs, 'RMSE': rmse, 'NMB': NMB, 'NME': NME,
                        'Mean Bias': m_bias, 'NRMSE': nrmse,
                        'Spearman r': spearman_corr, 'Pearson r': pearson_corr,
                        'Kendall r': kendall_corr,
                        # EVENT METRICS
                        "Precision": precision,
                        "Recall": recall,
                        "F1": f1,
                        "Accuracy": accuracy,
                        "True prevalence": true_prev,
                        "Pred prevalence": pred_prev,
                        "Event count (true)": count_true,
                        "Event count (pred)": count_pred},
                       index=[0])
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    return results_df

def get_results_all(data_file, train_file, pollution_type):
    if pollution_type == 'PM2.5 [ug/m3]':
        cal_ghap_Flag = True
    elif pollution_type == 'O3 [ug/m3]':
        cal_ghap_Flag = True
    else:
        cal_ghap_Flag = False
    pollution_results_hourly = get_results(data_file, None, pollution_type,
                                           cal_cams_Flag=True, cal_ghap_Flag=False)
    pollution_results_daily = get_results(data_file, 'D', pollution_type,
                                          cal_cams_Flag=True, cal_ghap_Flag=cal_ghap_Flag)
    pollution_results_weekly = get_results(data_file, 'W', pollution_type,
                                           cal_cams_Flag=True, cal_ghap_Flag=False)
    pollution_results_monthly = get_results(data_file, 'M', pollution_type,
                                            cal_cams_Flag=True, cal_ghap_Flag=False)
    pollution_results_annual = get_results(data_file, 'A', pollution_type,
                                           cal_cams_Flag=True, cal_ghap_Flag=False)
    
    pollution_train_hourly= get_train_results(train_file, None, pollution_type)
    pollution_train_daily = get_train_results(train_file, 'D', pollution_type)
    pollution_train_weekly = get_train_results(train_file, 'W', pollution_type)
    pollution_train_monthly = get_train_results(train_file, 'M', pollution_type)
    pollution_train_annual = get_train_results(train_file, 'A', pollution_type)

    if pollution_type == 'O3 [ug/m3]':
        pollution_results_daily_dma8 = get_results(data_file, 'DMA8_D', pollution_type,
                                                   cal_cams_Flag=True, cal_ghap_Flag=True)
        pollution_results_weekly_dma8 = get_results(data_file, 'DMA8_W', pollution_type,
                                                    cal_cams_Flag=True)
        pollution_results_monthly_dma8 = get_results(data_file, 'DMA8_M', pollution_type,
                                                     cal_cams_Flag=True)
        
        return (pollution_results_hourly, pollution_results_daily, pollution_results_weekly,
            pollution_results_monthly, pollution_results_annual,
            pollution_train_hourly, pollution_train_daily,
            pollution_train_weekly, pollution_train_monthly, pollution_train_annual,
            pollution_results_daily_dma8,
            pollution_results_weekly_dma8, pollution_results_monthly_dma8)
    else:
        return (pollution_results_hourly, pollution_results_daily, pollution_results_weekly,
            pollution_results_monthly, pollution_results_annual,
            pollution_train_hourly, pollution_train_daily,
            pollution_train_weekly, pollution_train_monthly, pollution_train_annual)


def compute_daily_station_metrics(data_file, pollution_type):
    """
    ----
    data_file : str
        ex './pollution/model_stack/pm25_data_pred_stack_3.csv'

    pollution_type : str
        'PM2.5 [ug/m3]', 'PM10 [ug/m3]', 'NO2 [ug/m3]', 'O3 [ug/m3]'
    """

    data = pd.read_csv(data_file)
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data.set_index('Date/time')
    if "O3" in pollution_type:
        date_type = 'DMA8_D'
        suffix = '_DMA8'
        threshold_time_type = 'DMA8_D'
    else:
        date_type = 'D'
        suffix = '_mean'
        threshold_time_type = 'D'
    data_daily = date_cal(data, date_type).reset_index()
    true_col = pollution_type + suffix

    model_dict = {
        'linear_pred': 'Linear Regression',
        'lasso_pred': 'Lasso Regression',
        'knn_pred': 'KNN',
        'tree_pred': 'Decision Tree',
        'rf_pred': 'Random Forest',
        'ada_pred': 'AdaBoost',
        'gbr_pred': 'Gradient Boosting',
        'lgb_pred': 'LightGBM',
        'xgb_pred': 'XGBoost',
        'stack_pred': 'Stem-PM',
    }

    if "PM2.5" in pollution_type:
        model_dict.update({
            'pm25_cams': 'CAMS',
            'PM25':      'GHAP',
        })
    elif "PM10" in pollution_type:
        model_dict.update({
            'pm10_cams': 'CAMS',
        })
    elif "NO2" in pollution_type:
        model_dict.update({
            'no2_cams': 'CAMS',
        })
    elif "O3" in pollution_type:
        model_dict.update({
            'o3_cams': 'CAMS',
            'O3':      'O3',
        })

    results = []

    stations = sorted(data_daily['station'].unique())

    for stn in stations:
        stn_df = data_daily[data_daily['station'] == stn]

        if true_col not in stn_df.columns:
            print(f"[WARN] true column {true_col} not in daily data for station {stn}")
            continue

        y_true_all = stn_df[true_col]

        for base_col, model_name in model_dict.items():
            pred_col = base_col + suffix

            if pred_col not in stn_df.columns:
                continue

            y_pred_all = stn_df[pred_col]

            df_valid = pd.DataFrame({
                'y_true': y_true_all,
                'y_pred': y_pred_all
            }).dropna()

            if df_valid.empty:
                continue

            y_true = df_valid['y_true']
            y_pred = df_valid['y_pred']

            mse = mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            r2  = r2_score(y_true, y_pred)
            evs = explained_variance_score(y_true, y_pred)
            rmse = np.sqrt(mse)
            nrmse = NRMSE_metric(y_true, y_pred)
            nmb = NMB_metric(y_true, y_pred)
            bias = mean_bias_metric(y_true, y_pred)
            spearman_corr, _ = spearmanr(y_true, y_pred)
            pearson_corr, _ = pearsonr(y_true, y_pred)
            kendall_corr, _ = kendalltau(y_true, y_pred)

            if "O3" in pollution_type:
                threshold = get_threshold_by_time(pollution_type, "DMA8_D")
            else:
                threshold = get_threshold_by_time(pollution_type, "D")
            if threshold is not None:
                event_result = event_metrics(y_true, y_pred, threshold)
            else:
                event_result = {k: None for k in
                                ["precision", "recall", "f1", "accuracy",
                                 "true_prevalence", "pred_prevalence",
                                 "event_count_true", "event_count_pred"]}

            results.append({
                "station": stn,
                "Model": model_name,
                "MSE": mse, "MAE": mae, "R2": r2, "EVS": evs,
                "RMSE": rmse, "NRMSE": nrmse, "NMB": nmb,
                "Mean Bias": bias,
                "Spearman r": spearman_corr,
                "Pearson r": pearson_corr,
                "Kendall r": kendall_corr,

                "Precision": event_result["precision"],
                "Recall": event_result["recall"],
                "F1": event_result["f1"],
                "Accuracy": event_result["accuracy"],

                "True prevalence": event_result["true_prevalence"],
                "Pred prevalence": event_result["pred_prevalence"],
                "Event count (true)": event_result["event_count_true"],
                "Event count (pred)": event_result["event_count_pred"],
            })

    results_df = pd.DataFrame(results)
    return results_df

def compute_group_daily_station_metrics(daily_station_results, station_dict,
                                        model_name="Stem-PM",
                                        fillna_f1=True):
    results = []
    stem_pm_df = daily_station_results[daily_station_results["Model"] == model_name]

    if fillna_f1:
        stem_pm_df = stem_pm_df.copy()
        stem_pm_df["F1"] = stem_pm_df["F1"].fillna(0)
        stem_pm_df["Precision"] = stem_pm_df["Precision"].fillna(0)
        stem_pm_df["Recall"] = stem_pm_df["Recall"].fillna(0)

    for group_name, station_list in station_dict.items():

        group_df = stem_pm_df[stem_pm_df["station"].isin(station_list)]

        if group_df.empty:
            print(f"[WARN] No data for group {group_name}")
            continue

        results.append({
            "Group": group_name,
            "Stations": ", ".join(station_list),
            "Mean F1": group_df["F1"].mean(),
            "Mean Precision": group_df["Precision"].mean(),
            "Mean Recall": group_df["Recall"].mean(),

            "Mean R2": group_df["R2"].mean(),
            "Mean RMSE": group_df["RMSE"].mean(),
            "Mean MAE": group_df["MAE"].mean(),

            "Avg True Prevalence": group_df["True prevalence"].mean(),
            "Avg Pred Prevalence": group_df["Pred prevalence"].mean(),
            "Avg Event Count (true)": group_df["Event count (true)"].mean(),
            "Avg Event Count (pred)": group_df["Event count (pred)"].mean(),

            "Sample Size": len(group_df)
        })

    return pd.DataFrame(results)

def plot_rado_stack():
    # daily_results_pm25 = compute_daily_station_metrics(
    #     "./pollution/model_stack/pm25_data_pred_stack_3.csv",
    #     "PM2.5 [ug/m3]"
    # )
    daily_results_o3 = compute_daily_station_metrics(
        "./pollution/model_stack/o3_data_pred_stack_3.csv",
        "O3 [ug/m3]"
    )

    station_dict = {
        'Urban': ['BER', 'LAU', 'LUG', 'ZUE'],
        'Suburban': ['BAS', 'DUE'],
        'Rural': ['PAY', 'MAG', 'RIG', 'SIO', 'TAE', 'HAE']
    }
    station_dict_id = {
        'BER': ['BER'],
        'LAU': ['LAU'],
        'LUG': ['LUG'],
        'ZUE': ['ZUE'],
        'BAS': ['BAS'],
        'DUE': ['DUE'],
        'PAY': ['PAY'],
        'MAG': ['MAG'],
        'RIG': ['RIG'],
        'SIO': ['SIO'],
        'TAE': ['TAE'],
        'HAE': ['HAE']
    }

    # group_f1_pm25 =  compute_group_daily_station_metrics(daily_results_pm25, station_dict,
    #                                                 model_name="Stem-PM")
    group_f1_o3 =  compute_group_daily_station_metrics(daily_results_o3, station_dict_id,
                                                    model_name="Stem-PM")

    group_f1_o3
    station_dict = {
        'Urban': ['BER', 'LAU', 'LUG', 'ZUE'],
        'Suburban': ['BAS', 'DUE'],
        'Rural': ['PAY', 'MAG', 'RIG', 'SIO', 'TAE', 'HAE']
    }
    station_dict_id = {st: [st] for stlist in station_dict.values() for st in stlist}
    daily_results_o3 = compute_daily_station_metrics(
        "./pollution/model_stack/o3_data_pred_stack_3.csv",
        "O3 [ug/m3]"
    )
    group_f1_o3 = compute_group_daily_station_metrics(daily_results_o3, station_dict_id, model_name="Stem-PM")

    station_category = {}
    for cat, lst in station_dict.items():
        for st in lst:
            station_category[st] = cat

    df = group_f1_o3.copy()
    df['category'] = df['Stations'].map(station_category)
    category_order = ['Urban','Suburban','Rural']
    df['cat_rank'] = df['category'].apply(lambda x: category_order.index(x))
    df = df.sort_values(['cat_rank','Stations'])

    stations = df['Stations'].values
    values   = df['Mean F1'].values
    categories = df['category'].values
    group_avg_f1 = df.groupby('category')['Mean F1'].mean().to_dict()

    color_map = {
        'Urban': "#e9ddc7",
        'Suburban': "#e7c8e1",
        'Rural': "#b4b5d8"
    }
    edge_map = {
        'Urban': "#CF7B47",
        'Suburban': "#6A2A6C",
        'Rural': "#302CA2"
    }

    colors = [color_map[c] for c in categories]
    edgecolors = [edge_map[c] for c in categories]

    N = len(stations)
    theta = np.linspace(0, 2*np.pi, N, endpoint=False)

    fig = plt.figure(figsize=(9, 6), dpi=300)
    ax = fig.add_subplot(111, polar=True)

    for r in [0.25, 0.5, 0.75, 1.0]:
        ax.plot(np.linspace(0,2*np.pi,400), [r]*400, color="gray", alpha=0.1, linewidth=0.6)

    bars = ax.bar(
        theta, values,
        width=2*np.pi/N*0.88,
        color=colors,
        edgecolor=edgecolors,
        linewidth=1.0,
        alpha=0.75
    )

    for ang, lab in zip(theta, stations):
        ax.text(ang, 1.35, lab, ha='center', va='center')

    for ang, val in zip(theta, values):
        ax.text(ang, val+0.04, f"{val:.2f}",
                ha='center', va='bottom')
    for ang, val, cat in zip(theta, values, categories):
        ax.plot(
            [ang, ang],
            [0, val],
            color=edge_map[cat],
            linewidth=1.2,
            alpha=0.45,
            zorder=0
        )
    ax.set_ylim(0, 1.20)
    ax.set_xticks([])
    ax.set_yticks([])

    handles = []
    labels = []
    for cat in category_order:
        patch = plt.Rectangle((0,0), 1, 1, color=color_map[cat], ec=edge_map[cat], linewidth=1)
        handles.append(patch)
        labels.append(f"{cat}: {group_avg_f1[cat]:.2f}")

    plt.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(1.42, 0.65),
        frameon=False,
        title=r"O$_{3}$ Average F1 Score"
    )

    plt.tight_layout()
    plt.show()

def plot_histogram_stack(pollutant, time, ax_dicts, model_dict, bbox_dict,
                         save_flag=False):
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 24
    colors = ['#CDB0D3', '#E4D9E6', '#EAAAAC', '#F9CA7D']
    colors_map = {
        'PM2.5': colors[0],
        'PM10': colors[1],
        'O3': colors[2],
        'NO2': colors[3]
    }
    all_results_pred = pd.read_csv('./dataset/results/all_results_pred_allmodel2.csv')
    all_results_pred_time = all_results_pred[(all_results_pred['Frequency']==time) &
                                            (all_results_pred['Pollutant']==pollutant)]
    all_results_pred_time['ModelName'] = all_results_pred_time['Model'].map(model_dict)
    round_cols = [col for col in all_results_pred.columns if all_results_pred[col].dtype == 'float64']
    hist_plot_data = all_results_pred_time.sort_values(by='R2', ascending=True)
    hist_plot_data = hist_plot_data.reset_index(drop=True)
    hist_plot_data = hist_plot_data.round({col: 3 for col in round_cols})
    fig, ax1 = plt.subplots(dpi=100, figsize=(22, 12))

    # R2 plot
    bars = ax1.bar(hist_plot_data['ModelName'], hist_plot_data['R2'], 
                alpha=0.9, color=colors_map[pollutant],
                label=r'${R^2}$', edgecolor=colors_map[pollutant], linewidth=1.5)

    # Adding data labels for the bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, height, '{:.3f}'.format(height),
                ha='center', va='bottom', color='black', zorder=100,
                rotation=75)
    ax1.set_xticks(hist_plot_data['ModelName'])
    ax1.set_xticklabels(hist_plot_data['ModelName'], rotation=90)
    ax1.set_ylabel(r'${R^2}$')
    ax1.set_ylim(ax_dicts['ax1']['min'], ax_dicts['ax1']['max'])

    # Bias plot
    ax2 = ax1.twinx()
    # ax2.plot(hist_plot_data['ModelName'], hist_plot_data['Mean bias'],
    #         linestyle='-', color='r', markeredgecolor='k',
    #         marker='o', linewidth=1.5, alpha=0.8, label='Mean Bias', markersize=10)
    # RMSE plot
    ax2.plot(hist_plot_data['ModelName'], hist_plot_data['RMSE'],
            linestyle='--', color='green', markeredgecolor='k',
            marker='p', linewidth=1.5, alpha=0.6, label='RMSE', markersize=11)
    # MAE plot
    ax2.plot(hist_plot_data['ModelName'], hist_plot_data['MAE'],
            linestyle='-.', color='blue', markeredgecolor='k',
            marker='s', linewidth=1.5, alpha=0.7, label='MAE', markersize=10)


    xlim = ax2.get_xlim()
    x = np.linspace(xlim[0], xlim[1], len(hist_plot_data['ModelName']))
    ax2.plot(x, np.zeros_like(x), 'k--', linewidth=2, alpha=0.5)
    # ax2.plot(model_type_means['model_type'], np.zeros((len(model_type_means['model_type']), 1)), 'k--', linewidth=1, alpha=0.5)
    ax2.set_ylabel(f'{time} Metric Values')
    # ax2.legend(loc='upper center', frameon=False)
    ax2.set_ylim(ax_dicts['ax2']['min'], ax_dicts['ax2']['max'])

    ax3 = ax1.twinx()
    ax3.tick_params(axis='y', labelcolor='m', color='m',
                    left=True, right=False)
    ax3.plot(hist_plot_data['ModelName'], hist_plot_data['Spearman r'],
            color='m', linestyle='-.', markeredgecolor='k',
            marker='^', linewidth=1.5, alpha=0.7, label='Spearman R', markersize=10)
    ax3.set_ylabel('Spearman R', color='m')
    ax3.xaxis.set_visible(False)
    ax3.spines['left'].set_position(('axes', -0.09))
    ax3.spines['left'].set_color('m')
    ax3.yaxis.set_label_position('left')
    ax3.yaxis.set_ticks_position('left')
    ax3.yaxis.set_tick_params(color='m', width=1)
    ax3.set_ylim(ax_dicts['ax3']['min'], ax_dicts['ax3']['max'])

    ax4 = ax1.twinx()
    ax4.tick_params(axis='y', labelcolor='orange', color='orange',
                    left=False, right=True)
    ax4.plot(hist_plot_data['ModelName'], hist_plot_data['MSE'], 
            color='orange', linestyle=':', markeredgecolor='k',
            marker='v', linewidth=1.5, alpha=0.7, label='MSE', markersize=11)
    ax4.set_ylabel('Mean Squared Error', color='orange')
    ax4.xaxis.set_visible(False)
    ax4.spines['right'].set_position(('axes', 1.09))
    ax4.spines['right'].set_color('orange')
    ax4.yaxis.set_label_position('right')
    ax4.yaxis.set_ticks_position('right')
    ax4.yaxis.set_tick_params(color='orange', width=1)
    ax4.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax4.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    ax4.yaxis.get_offset_text().set_x(0.92)
    ax4.set_ylim(ax_dicts['ax4']['min'], ax_dicts['ax4']['max'])

    if time == 'Daily' or time == 'Daily DMA8':
        ax5 = ax1.twinx()
        color5 = "#65509F"
        ax5.tick_params(axis='y', labelcolor=color5, color=color5,
                        left=True, right=False)
        ax5.plot(hist_plot_data['ModelName'], hist_plot_data['F1'],
                color=color5, linestyle='-.', markeredgecolor='k',
                marker='*', linewidth=1.5, alpha=0.7, label='F1 Score', markersize=10)
        ax5.set_ylabel('F1 Score', color=color5)
        ax5.xaxis.set_visible(False)
        ax5.spines['left'].set_position(('axes', -0.20))
        ax5.spines['left'].set_color(color5)
        ax5.yaxis.set_label_position('left')
        ax5.yaxis.set_ticks_position('left')
        ax5.yaxis.set_tick_params(color=color5, width=1)
        ax5.set_ylim(ax_dicts['ax5']['min'], ax_dicts['ax5']['max'])

        ax6 = ax1.twinx()
        color6 = "#74DBE9"
        ax6.tick_params(axis='y', labelcolor=color6, color=color6,
                        left=True, right=False)
        ax6.plot(hist_plot_data['ModelName'], hist_plot_data['Precision'],
                color=color6, linestyle='-.', markeredgecolor='k',
                marker='o', linewidth=1.5, alpha=0.7, label='Precision', markersize=10)
        ax6.set_ylabel('Precision', color=color6)
        ax6.xaxis.set_visible(False)
        ax6.spines['left'].set_position(('axes', -0.29))
        ax6.spines['left'].set_color(color6)
        ax6.yaxis.set_label_position('left')
        ax6.yaxis.set_ticks_position('left')
        ax6.yaxis.set_tick_params(color=color6, width=1)
        ax6.set_ylim(ax_dicts['ax6']['min'], ax_dicts['ax6']['max'])


    # Combining the legends from both the plots and placing it on top of the figure
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines4, labels4 = ax4.get_legend_handles_labels()
    if time == 'Daily' or time == 'Daily DMA8':
        lines5, labels5 = ax5.get_legend_handles_labels()
        lines6, labels6 = ax6.get_legend_handles_labels()
        ax4.legend(
            lines + lines2 + lines3 + lines4 + lines5 + lines6,
            labels + labels2 + labels3 + labels4 + labels5 + labels6,
                loc='upper center', ncol=bbox_dict['ncol'],
                bbox_to_anchor=bbox_dict['bbox_to_anchor'],
                frameon=False)
    else:
        ax4.legend(
                lines + lines2 + lines3 + lines4,
                labels + labels2 + labels3 + labels4,
                    loc='upper center', ncol=bbox_dict['ncol'],
                    bbox_to_anchor=bbox_dict['bbox_to_anchor'],
                    frameon=False)
    plt.tight_layout()
    if save_flag:   
        plt.savefig(f'./figure/stack/SI/hist_plot_{pollutant}_{time}_allmetrics.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'./figure/stack/SI/hist_plot_{pollutant}_{time}_allmetrics.svg', dpi=300, bbox_inches='tight', format='svg')
    else:
        pass
    plt.show()

def chi_square_analysis_on_prediction(
    data_file,
    pollution_type,
    station_dict,
    model_col="stack_pred",
    verbose=True):

    data = pd.read_csv(data_file)
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data.set_index('Date/time')

    if "O3" in pollution_type:
        date_type = "DMA8_D"
        suffix = "_DMA8"
        time_for_th = "DMA8_D"
    else:
        date_type = "D"
        suffix = "_mean"
        time_for_th = "D"

    data_daily = date_cal(data, date_type).reset_index()

    true_col = pollution_type + suffix
    pred_col = model_col + suffix

    if pred_col not in data_daily.columns:
        raise ValueError(f"Pred Col {pred_col} not found in data columns")

    threshold = get_threshold_by_time(pollution_type, time_for_th)
    station_category = {
        s: g for g, lst in station_dict.items() for s in lst
    }
    records = []
    for stn in data_daily["station"].unique():
        if stn not in station_category:
            continue

        stn_df = data_daily[data_daily["station"] == stn][["Date/time", pred_col]].dropna()
        if stn_df.empty:
            continue

        pred_event = (stn_df[pred_col] >= threshold).astype(int)
        group = station_category[stn]

        for pe in pred_event:
            records.append({"Group": group, "Pred_Event": int(pe)})

    event_df = pd.DataFrame(records)

    if event_df.empty:
        raise ValueError("No valid data for chi-square analysis")

    cont_table = (
        event_df.groupby(["Group", "Pred_Event"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "Pred_0", 1: "Pred_1"})
    )

    obs = cont_table.values
    chi2, p, dof, expected = chi2_contingency(obs)
    n = obs.sum()
    k = min(obs.shape)
    cramers_v = np.sqrt(chi2 / (n * (k - 1)))

    global_test = {
        "chi2": chi2,
        "p_value": p,
        "dof": dof,
        "expected": expected,
        "cramers_v": cramers_v
    }

    rows = []
    groups = cont_table.index.tolist()

    for g1, g2 in combinations(groups, 2):
        sub = cont_table.loc[[g1, g2], ["Pred_0", "Pred_1"]].values
        chi2, p, dof, _ = chi2_contingency(sub)
        n = sub.sum()
        k = min(sub.shape)
        cramers_v = np.sqrt(chi2 / (n * (k - 1)))

        rows.append({
            "Group_1": g1,
            "Group_2": g2,
            "Chi2": chi2,
            "p_value": p,
            "Cramers_V": cramers_v
        })

    pairwise_df = pd.DataFrame(rows)
    if not pairwise_df.empty:
        m = len(pairwise_df)
        pairwise_df["p_bonferroni"] = (pairwise_df["p_value"] * m).clip(upper=1.0)

    if verbose:
        print("Contingency Table:")
        print(cont_table)
        print("\nGlobal Chi-Square Test:")
        for k, v in global_test.items():
            if k != "expected":
                print(f"  {k}: {v}")
        print("\nPairwise Group Comparisons:")
        print(pairwise_df)

    return cont_table, global_test, pairwise_df

def f1_uniformity_analysis(data_file, pollution_type, station_dict,
                           model_col="stack_pred", verbose=True):

    data = pd.read_csv(data_file)
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])

    data["Date/time"] = pd.to_datetime(data["Date/time"])
    data = data.set_index("Date/time")
    if "O3" in pollution_type:
        date_type = "DMA8_D"
        suffix = "_DMA8"
        time_for_th = "DMA8_D"
    else:
        date_type = "D"
        suffix = "_mean"
        time_for_th = "D"

    daily = date_cal(data, date_type).reset_index()

    true_col = pollution_type + suffix
    pred_col = model_col + suffix
    th = get_threshold_by_time(pollution_type, time_for_th)

    daily = daily[["Date/time", "station", true_col, pred_col]].dropna()
    daily["true_event"] = (daily[true_col] >= th).astype(int)
    daily["pred_event"] = (daily[pred_col] >= th).astype(int)
    station_category = {
        s: g for g, lst in station_dict.items() for s in lst
    }
    daily["Group"] = daily["station"].map(station_category)

    records = []
    for stn, sub in daily.groupby("station"):
        grp = sub["Group"].iloc[0]
        if pd.isna(grp):
            continue

        y_true = sub["true_event"].values
        y_pred = sub["pred_event"].values

        if len(np.unique(y_true)) < 2:
            continue

        f1 = f1_score(y_true, y_pred, zero_division=0)

        records.append({
            "station": stn,
            "Group": grp,
            "n_days": len(sub),
            "F1": f1
        })

    f1_df = pd.DataFrame(records)

    groups = sorted(f1_df["Group"].unique())
    data_by_group = [f1_df.loc[f1_df["Group"] == g, "F1"].values for g in groups]

    H, p_kw = kruskal(*data_by_group)
    global_test = {
        "groups": groups,
        "kruskal_H": H,
        "kruskal_p": p_kw
    }

    rows = []
    for g1, g2 in combinations(groups, 2):
        x = f1_df.loc[f1_df["Group"] == g1, "F1"].values
        y = f1_df.loc[f1_df["Group"] == g2, "F1"].values

        U, p = mannwhitneyu(x, y, alternative="two-sided")

        rows.append({
            "Group_1": g1,
            "Group_2": g2,
            "U": U,
            "p_value": p,
            "F1_mean_1": x.mean(),
            "F1_mean_2": y.mean(),
            "F1_median_1": np.median(x),
            "F1_median_2": np.median(y)
        })

    pairwise_df = pd.DataFrame(rows)
    if len(pairwise_df) > 0:
        m = len(pairwise_df)
        pairwise_df["p_bonferroni"] = (pairwise_df["p_value"] * m).clip(upper=1.0)
    if verbose:
        print("F1 Score by Station:")
        print(f1_df)
        print("\nGlobal Kruskal-Wallis Test:")
        for k, v in global_test.items():
            print(f"  {k}: {v}")
        print("\nPairwise Group Comparisons:")
        print(pairwise_df)

    return f1_df, global_test, pairwise_df

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score

def get_results_cv(data_file, time, pollution_type, station):
    data = pd.read_csv(data_file)
    # data = data.drop(['Unnamed: 0'], axis=1)

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] < '2023-01-01 01:00']
    if time == None:
        data = data
    else:
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
    pred_columns = [f'stack_pred_{station}']
    
    # results_df = pd.DataFrame(columns=['Model', 'MSE', 'MAE', 'R2', 'EVS', 'RMSE', 'NMB'])
    results_df = pd.DataFrame(columns=['Model', 'R2'])

    for pred_col in pred_columns:
        if time == None:
            true_col_name = pollution_type
            pred_col_name = pred_col
        else:
            true_col_name = pollution_type + '_mean'
            pred_col_name = pred_col+'_mean'
        mse = mean_squared_error(data[true_col_name], data[pred_col_name])
        mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
        r2 = r2_score(data[true_col_name], data[pred_col_name])
        evs = explained_variance_score(data[true_col_name], data[pred_col_name])
        rmse = mse ** 0.5
        nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
        spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])
        pearson_corr, _ = pearsonr(data[true_col_name], data[pred_col_name])
        kendall, _ = kendalltau(data[true_col_name], data[pred_col_name])
        NMB = NMB_metric(data[true_col_name], data[pred_col_name])
        m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
        new_row = pd.DataFrame({'Model': [pred_col],
                                'MSE': mse, 'MAE': mae, 'R2': r2,
                                'EVS': evs, 'RMSE': rmse, 'NMB': NMB,
                                'Mean bias': m_bias, 'NRMSE': nrmse,
                                'Spearman r': spearman_corr, 'Pearson r': pearson_corr,
                                'Kendall r': kendall})
        # new_row = pd.DataFrame({'Model': [pred_col], 'R2': r2})
        results_df = pd.concat([results_df, new_row], ignore_index=True)
    return results_df

def get_train_results_cv(data_file, time, station, pollution_type):
    data = pd.read_csv(data_file)
    pred_col = f'stack_pred_{station}'

    # get train time data
    pollution_data = pd.read_csv('../code/pncEstimator-main/data/NABEL/feature_eng/feature_data_PM_all_2.csv')
    pollution_data = pollution_data.dropna() # drop the rows with missing values
    pollution_data['Date/time'] = pd.to_datetime(pollution_data['Date/time']) # convert the date column to datetime
    pollution_data_train = pollution_data[(pollution_data['Date/time']>='2017-01-01 01:00') &
                                        (pollution_data['Date/time']<'2021-01-01 01:00')]
    time_data = pollution_data_train[['Date/time', 'station']]

    data = pd.concat([data, time_data], axis=1)
    data = data.dropna()

    if time == None:
        data = data
        true_col_name = 'Actual'
        pred_col_name = pred_col
    else:
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        if pollution_type == 'O3':
            true_col_name = 'Actual'
            pred_col_name = pred_col
        else:
            true_col_name = 'Actual' + '_mean'
            pred_col_name = pred_col+'_mean'
    
    # results_df = pd.DataFrame(columns=['Model', 'MSE', 'MAE', 'R2', 'EVS', 'RMSE', 'NMB'])
    results_df = pd.DataFrame(columns=['Model', 'R2'])
        
    mse = mean_squared_error(data[true_col_name], data[pred_col_name])
    mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
    r2 = r2_score(data[true_col_name], data[pred_col_name])
    evs = explained_variance_score(data[true_col_name], data[pred_col_name])
    rmse = mse ** 0.5
    nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
    NMB = NMB_metric(data[true_col_name], data[pred_col_name])
    NME = NME_metric(data[true_col_name], data[pred_col_name])
    m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
    spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])
    pearson_corr, _ = pearsonr(data[true_col_name], data[pred_col_name])
    kendall_corr, _ = kendalltau(data[true_col_name], data[pred_col_name])
    new_row = pd.DataFrame({'Model': [pred_col],
                            'MSE': mse, 'MAE': mae, 'R2': r2,
                            'EVS': evs, 'RMSE': rmse, 'NMB': NMB, 'NME': NME,
                            'Mean bias': m_bias, 'nrmse': nrmse,
                            'spearman r': spearman_corr, 'pearson r': pearson_corr,
                            'kendall r': kendall_corr,}, index=[0])
    # new_row = pd.DataFrame({'Model': [pred_col], 'R2': r2}, index=[0])
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    return results_df

def get_results_all_cv(data_file, train_file, pollution_type, station, time):
    if time == 'D':
        if pollution_type == 'O3':
            pollution_results = get_results_cv(data_file, 'DMA8_D', pollution_type, station)
        else:
            pollution_results = get_results_cv(data_file, 'D', pollution_type, station)
    elif time == 'M':
        if pollution_type == 'O3':
            pollution_results = get_results_cv(data_file, 'DMA8_M', pollution_type, station)
        else:
            pollution_results = get_results_cv(data_file, 'M', pollution_type, station)
    # pollution_results_hourly = get_results_cv(data_file, None, pollution_type, station)
    # pollution_results_daily = get_results_cv(data_file, 'D', pollution_type, station)
    # pollution_results_weekly = get_results_cv(data_file, 'W', pollution_type, station)
    # pollution_results_monthly = get_results_cv(data_file, 'M', pollution_type, station)

    # pollution_train_hourly= get_train_results_cv(train_file, None, pollution_type, station)
    # pollution_train_daily = get_train_results_cv(train_file, 'D', pollution_type, station)
    # pollution_train_weekly = get_train_results_cv(train_file, 'W', pollution_type, station)
    # pollution_train_monthly = get_train_results_cv(train_file, 'M', pollution_type, station)

    # return (pollution_results_hourly, pollution_results_daily, pollution_results_weekly, pollution_results_monthly,
            # pollution_train_hourly, pollution_train_daily, pollution_train_weekly, pollution_train_monthly)
    return pollution_results

def get_cv_data(data_file, time, station, pollution_type):
    data = pd.read_csv(data_file)
    # data = data.drop(['Unnamed: 0'], axis=1)

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] < '2023-01-01 01:00']
    if time == None:
        data = data
    else:
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
    pred_columns = [f'stack_pred_{station}']
    for pred_col in pred_columns:
        if time == None:
            true_col_name = pollution_type
            pred_col_name = pred_col
        elif time == 'DMA8_D':
            true_col_name = pollution_type + '_DMA8'
            pred_col_name = pred_col + '_DMA8'
        else:
            true_col_name = pollution_type + '_mean'
            pred_col_name = pred_col+'_mean'
    select_df = data[(data['station'] == station)]
    select_columns = ['Date/time', 'station', true_col_name, pred_col_name]
    select_df_new = select_df[select_columns]
    return select_df_new

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 24
from scipy.stats import gaussian_kde
import statsmodels.api as sm
def log_plot(pollution_file, pollution_type, time_type='Daily', num_text:str='(a)'):
    min_temp, max_temp = 0, 100
    pred_col = 'stack_pred'

    # Define the mapping dictionary
    pollution_mapping = {
        'PM2.5': 'PM2.5 [ug/m3]',
        'PM10': 'PM10 [ug/m3]',
        'NO2': 'NO2 [ug/m3]',
        'O3': 'O3 [ug/m3]'
    }

    color_mapping = {
        'PM2.5': 'red',
        'PM10': 'blue',
        'NO2': 'orange',
        'O3': 'green'
    }

    marker_mapping = {
        'PM2.5': 'o',
        'PM10': 's',
        'NO2': '^',
        'O3': 'v'
    }

    pollution_name_mapping = {
        'PM2.5': 'PM$_{2.5}$',
        'PM10': 'PM$_{10}$',
        'NO2': 'NO$_{2}$',
        'O3': 'DMA8 O$_{3}$'
    }

    
    data = pd.read_csv(pollution_file)
    data = data.drop(['Unnamed: 0'], axis=1)

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] <= '2021-12-31 23:00']

    if time_type == 'Daily':
        time = 'D'
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Hourly':
        pred_col_name = pred_col
        pm_num = 1
        nums = len(data)
    elif time_type == 'Weekly':
        time = 'W'
        data['Date/time'] = pd.to_datetime(data['Date/time'])
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Monthly':
            if pollution_type == 'O3':
                time = 'DMA8_M'
            else:
                time = 'M'
            data = data.set_index('Date/time')
            data = date_cal(data, time)
            # data.dropna(inplace=True)
            data.reset_index(inplace=True)
            true_col_name = pollution_mapping[pollution_type] + '_mean'
            pred_col_name = pred_col + '_mean'
            pm_num = 2
            nums = len(data)
    else:
        print('Invalid time type')
        return
    
    if pollution_type == 'O3':
        # min_temp, max_temp = 10, 1000
        # xticks = [10, 100, 1000]
        # yticks = [10, 100, 1000]
        min_temp, max_temp = 1, pow(10, 2.9)
        xticks = [1, 10, 100, pow(10, 2.9)]  # 默认刻度
        yticks = [1, 10, 100, pow(10, 2.9)]
    else:
        min_temp, max_temp = 1, 100
        xticks = [1, 10, 100]  # 默认刻度
        yticks = [1, 10, 100]
        
    marker_size = 200
    pollution_name =  pollution_name_mapping[pollution_type]

    # plt.figure(figsize=(7, 7), dpi=300)
    # plt.scatter(data[true_col_name], data[pred_col_name], color=color_mapping[pollution_type],
    #             alpha=0.5, edgecolors='k', s=marker_size,
    #             marker=marker_mapping[pollution_type], label=pollution_name)
    # # plt.vlines(data[true_col_name], data[true_col_name], data[pred_col_name],
    # #            color='grey', linestyle='dotted', lw=0.5)

    x = data[true_col_name].values
    y = data[pred_col_name].values
    # 计算二维核密度估计
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    z = (z - z.min()) / (z.max() - z.min())
    # 根据密度排序，让高密度的点在上面
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    plt.figure(figsize=(9, 8), dpi=300)
    # sc = plt.scatter(x, y, c=z, s=20,
    #                  cmap='viridis', edgecolors='none')
    sc = plt.scatter(x, y, c=z, s=30,
                     cmap='inferno', edgecolors='none')

    # 添加 colorbar
    cb = plt.colorbar(sc, pad=0.02)
    cb.set_label('Normalized Density')

    plt.xscale('log')
    plt.yscale('log')
    plt.xticks(xticks)
    plt.yticks(yticks)
    
    # Linear fit with logarithmic scale
    X = data[true_col_name]
    y = data[pred_col_name]
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    mse = mean_squared_error(data[true_col_name], data[pred_col_name])
    mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
    coefficients = r2_score(data[true_col_name], data[pred_col_name])
    evs = explained_variance_score(data[true_col_name], data[pred_col_name])
    rmse = mse ** 0.5
    nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
    NMB = NMB_metric(data[true_col_name], data[pred_col_name])
    NME = NME_metric(data[true_col_name], data[pred_col_name])
    m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
    spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])

    # y=x line on log-log scale
    plt.plot([min_temp, max_temp], [min_temp, max_temp], 'k', label='1:1 Line')

    # Add upper and lower bounds, usually twice the actual value and half the actual value
    upper_bound = 2 * np.array([min_temp, max_temp])
    lower_bound = 0.5 * np.array([min_temp, max_temp])
    plt.plot([min_temp, max_temp], upper_bound, 'r--')
    plt.plot([min_temp, max_temp], lower_bound, 'r--', label='2:1 Line')

    plt.xlabel(r"Measurement " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=24)
    plt.ylabel(r"Prediction " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=24)
    plt.xlim(min_temp, max_temp)
    plt.ylim(min_temp, max_temp)
    plt.legend(loc='lower right', frameon=False, handlelength=1, handletextpad=0.5, ncol=1)
    ax = plt.gca()
    plt.text(x=0.05, y=0.96, s = f'{pollution_name} {time_type} Results',
                verticalalignment='top', horizontalalignment='left',
            fontsize=24, transform=ax.transAxes)
    plt.text(x=0.05, y=0.88, s = f'$R^2$ = {coefficients:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.05, y=0.82, s = f'Spearman $r$ = {spearman_corr:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.05, y=0.75, s = f'NMB = {NMB:.1f}%', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.05, y=0.68, s = f'RMSE = {rmse:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.05, y=0.61, s = f'MAE = {mae:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.05, y=0.54, s = f'$N$ = {nums}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes)
    plt.text(x=0.94, y=0.25, s = f'Test Set', verticalalignment='top',
                horizontalalignment='right',
            fontsize=24, transform=ax.transAxes)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'./figure/stack/{pollution_type}_{time_type}_log_scatter2.png', dpi=100, bbox_inches='tight')
    plt.savefig(f'./figure/stack/{pollution_type}_{time_type}_log_scatter2.svg', dpi=300, bbox_inches='tight', format='svg')
    plt.show()
    return data

def log_plot_hourly(pollution_file, pollution_type, time_type='Daily', num_text:str='(a)'):
    min_temp, max_temp = 0, 100
    pred_col = 'stack_pred'

    # Define the mapping dictionary
    pollution_mapping = {
        'PM2.5': 'PM2.5 [ug/m3]',
        'PM10': 'PM10 [ug/m3]',
        'NO2': 'NO2 [ug/m3]',
        'O3': 'O3 [ug/m3]'
    }

    color_mapping = {
        'PM2.5': 'red',
        'PM10': 'blue',
        'NO2': 'orange',
        'O3': 'green'
    }

    marker_mapping = {
        'PM2.5': 'o',
        'PM10': 's',
        'NO2': '^',
        'O3': 'v'
    }

    pollution_name_mapping = {
        'PM2.5': 'PM$_{2.5}$',
        'PM10': 'PM$_{10}$',
        'NO2': 'NO$_{2}$',
        'O3': 'DMA8 O$_{3}$'
    }

    
    data = pd.read_csv(pollution_file)
    data = data.drop(['Unnamed: 0'], axis=1)

    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] <= '2021-12-31 23:00']

    if time_type == 'Daily':
        time = 'D'
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Hourly':
        pred_col_name = pred_col
        true_col_name = pollution_mapping[pollution_type]
        pm_num = 1
        nums = len(data)
    elif time_type == 'Weekly':
        time = 'W'
        data['Date/time'] = pd.to_datetime(data['Date/time'])
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Monthly':
            if pollution_type == 'O3':
                time = 'DMA8_M'
            else:
                time = 'M'
            data = data.set_index('Date/time')
            data = date_cal(data, time)
            # data.dropna(inplace=True)
            data.reset_index(inplace=True)
            true_col_name = pollution_mapping[pollution_type] + '_mean'
            pred_col_name = pred_col + '_mean'
            pm_num = 2
            nums = len(data)
    else:
        print('Invalid time type')
        return
    
    if pollution_type == 'O3':
        # min_temp, max_temp = 10, 1000
        # xticks = [10, 100, 1000]
        # yticks = [10, 100, 1000]
        min_temp, max_temp = 1, pow(10, 2.9)
        xticks = [1, 10, 100, pow(10, 2.9)]  # 默认刻度
        yticks = [1, 10, 100, pow(10, 2.9)]
    else:
        min_temp, max_temp = 1, 100
        xticks = [1, 10, 100]  # 默认刻度
        yticks = [1, 10, 100]
        
    marker_size = 200
    pollution_name =  pollution_name_mapping[pollution_type]

    # plt.figure(figsize=(7, 7), dpi=300)
    # plt.scatter(data[true_col_name], data[pred_col_name], color=color_mapping[pollution_type],
    #             alpha=0.5, edgecolors='k', s=marker_size,
    #             marker=marker_mapping[pollution_type], label=pollution_name)
    # # plt.vlines(data[true_col_name], data[true_col_name], data[pred_col_name],
    # #            color='grey', linestyle='dotted', lw=0.5)

    x = data[true_col_name].values
    y = data[pred_col_name].values
    # 计算二维核密度估计
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    z = (z - z.min()) / (z.max() - z.min())
    # 根据密度排序，让高密度的点在上面
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    plt.figure(figsize=(9, 8), dpi=300)
    # sc = plt.scatter(x, y, c=z, s=20,
    #                  cmap='viridis', edgecolors='none')
    sc = plt.scatter(x, y, c=z, s=10,
                     cmap='inferno', edgecolors='none')

    # 添加 colorbar
    cb = plt.colorbar(sc, pad=0.02)
    cb.set_label('Normalized Density')

    plt.xscale('log')
    plt.yscale('log')
    plt.xticks(xticks)
    plt.yticks(yticks)
    
    # Linear fit with logarithmic scale
    X = data[true_col_name]
    y = data[pred_col_name]
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    mse = mean_squared_error(data[true_col_name], data[pred_col_name])
    mae = mean_absolute_error(data[true_col_name], data[pred_col_name])
    coefficients = r2_score(data[true_col_name], data[pred_col_name])
    evs = explained_variance_score(data[true_col_name], data[pred_col_name])
    rmse = mse ** 0.5
    nrmse = NRMSE_metric(data[true_col_name], data[pred_col_name])
    NMB = NMB_metric(data[true_col_name], data[pred_col_name])
    NME = NME_metric(data[true_col_name], data[pred_col_name])
    m_bias = mean_bias_metric(data[true_col_name], data[pred_col_name])
    spearman_corr, _ = spearmanr(data[true_col_name], data[pred_col_name])

    # y=x line on log-log scale
    plt.plot([min_temp, max_temp], [min_temp, max_temp], 'k', label='1:1 Line')

    # Add upper and lower bounds, usually twice the actual value and half the actual value
    upper_bound = 2 * np.array([min_temp, max_temp])
    lower_bound = 0.5 * np.array([min_temp, max_temp])
    plt.plot([min_temp, max_temp], upper_bound, 'r--')
    plt.plot([min_temp, max_temp], lower_bound, 'r--', label='2:1 Line')

    plt.xlabel(r"Measurement " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
    plt.ylabel(r"Prediction " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
    plt.xlim(min_temp, max_temp)
    plt.ylim(min_temp, max_temp)
    plt.legend(loc='lower right', frameon=False, handlelength=1, handletextpad=0.5, ncol=1)
    ax = plt.gca()
    plt.text(x=0.05, y=0.96, s = f'{pollution_name} {time_type} Results',
                verticalalignment='top', horizontalalignment='left',
            fontsize=24, transform=ax.transAxes, 
            color='red', zorder=10)
    plt.text(x=0.05, y=0.88, s = f'$R^2$ = {coefficients:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.05, y=0.82, s = f'Spearman $r$ = {spearman_corr:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.05, y=0.75, s = f'NMB = {NMB:.1f}%', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.05, y=0.68, s = f'RMSE = {rmse:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.05, y=0.61, s = f'MAE = {mae:.2f}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.05, y=0.54, s = f'$N$ = {nums}', verticalalignment='top',
                horizontalalignment='left',
            fontsize=22, transform=ax.transAxes,
            color='red', zorder=10)
    plt.text(x=0.94, y=0.25, s = f'Test Set', verticalalignment='top',
                horizontalalignment='right',
            fontsize=24, transform=ax.transAxes)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'./figure/stack/SI/{pollution_type}_{time_type}_log_scatter2.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'./figure/stack/SI/{pollution_type}_{time_type}_log_scatter2.svg', dpi=300, bbox_inches='tight', format='svg')
    plt.show()
    return data

def line_plot_for_stations(pollution_file, pollution_type, time_type='Daily', num_text: str = '(a)'):
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 20
    pred_col = 'stack_pred'

    # Define the mapping dictionary
    pollution_mapping = {
        'PM2.5': 'PM2.5 [ug/m3]',
        'PM10': 'PM10 [ug/m3]',
        'NO2': 'NO2 [ug/m3]',
        'O3': 'O3 [ug/m3]'
    }

    color_mapping = {
        'PM2.5': 'red',
        'PM10': 'blue',
        'NO2': 'orange',
        'O3': 'green'
    }

    marker_mapping = {
        'PM2.5': 'o',
        'PM10': 's',
        'NO2': '^',
        'O3': 'v'
    }

    pollution_name_mapping = {
        'PM2.5': 'PM$_{2.5}$',
        'PM10': 'PM$_{10}$',
        'NO2': 'NO$_{2}$',
        'O3': 'DMA8 O$_{3}$'
    }

    
    data = pd.read_csv(pollution_file)
    data = data.drop(['Unnamed: 0'], axis=1)
    data['Date/time'] = pd.to_datetime(data['Date/time'])
    data = data[data['Date/time'] < '2023-01-01 01:00']

    if time_type == 'Daily':
        time = 'D'
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Hourly':
        pred_col_name = pred_col
        pm_num = 1
        nums = len(data)
    elif time_type == 'Weekly':
        time = 'W'
        data['Date/time'] = pd.to_datetime(data['Date/time'])
        data = data.set_index('Date/time')
        data = date_cal(data, time)
        data.dropna(inplace=True)
        data.reset_index(inplace=True)
        true_col_name = pollution_mapping[pollution_type] + '_mean'
        pred_col_name = pred_col + '_mean'
        pm_num = 2
        nums = len(data)
    elif time_type == 'Monthly':
            if pollution_type == 'O3':
                time = 'DMA8_M'
            else:
                time = 'M'
            data = data.set_index('Date/time')
            data = date_cal(data, time)
            data.dropna(inplace=True)
            data.reset_index(inplace=True)
            true_col_name = pollution_mapping[pollution_type] + '_mean'
            pred_col_name = pred_col + '_mean'
            pm_num = 2
            nums = len(data)
    else:
        print('Invalid time type')
        return
    
    if pollution_type == 'O3':
        min_temp, max_temp = 0, 180
    elif pollution_type == 'NO2':
        min_temp, max_temp = 0, 80
    elif pollution_type == 'PM10':
        min_temp, max_temp = 0, 80
    elif pollution_type == 'PM2.5':
        min_temp, max_temp = 0, 50
    else:
        min_temp, max_temp = 0, 100
        
    marker_size = 8
    pollution_name =  pollution_name_mapping[pollution_type]
    color = color_mapping[pollution_type]
    stations = data['station'].unique()
    

    # 确定子图的行数和列数
    n_cols = 2
    n_rows = -(-len(stations) // n_cols)  # 向上取整

    # 创建子图
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9* n_cols, n_rows * 5), dpi=100)
    axes = axes.flatten()

    for i, station in enumerate(stations):
        ax = axes[i]
        station_data = data[data['station'] == station]
        station_data['10per_std_pred'] = station_data[pred_col_name] * 0.1
        station_data['10per_std_true'] = station_data[true_col_name] * 0.1
        spearman_corr, _ = spearmanr(station_data[true_col_name], station_data[pred_col_name])
        r2 = r2_score(station_data[true_col_name], station_data[pred_col_name])
        mse = mean_squared_error(station_data[true_col_name], station_data[pred_col_name])
        mae = mean_absolute_error(station_data[true_col_name], station_data[pred_col_name])
        rmse = mse ** 0.5
        nmb = NMB_metric(station_data[true_col_name], station_data[pred_col_name])

        # 绘制测量值折线图（使用污染物特定颜色）
        ax.plot(station_data['Date/time'], station_data[true_col_name],
                label='Measurement', color=color, linewidth=1,
                marker=marker_mapping[pollution_type], markersize=marker_size,
                alpha=0.4)

        # 绘制预测值折线图（使用黑色虚线）
        ax.plot(station_data['Date/time'], station_data[pred_col_name],
                label='Prediction', color='black', linestyle='--', linewidth=1,
                alpha=0.6, marker = 'x', markersize=marker_size)
        
        # Compute upper and lower bounds and plot uncertainty
        upper_bound_pred = station_data[pred_col_name] + station_data['10per_std_pred']
        lower_bound_pred = station_data[pred_col_name] - station_data['10per_std_pred']
        ax.fill_between(station_data['Date/time'], lower_bound_pred, upper_bound_pred,
                        color='gray', alpha=0.3)
        
        upper_bound_true = station_data[true_col_name] + station_data['10per_std_true']
        lower_bound_true = station_data[true_col_name] - station_data['10per_std_true']
        ax.fill_between(station_data['Date/time'], lower_bound_true, upper_bound_true,
                        color=color, alpha=0.2)

        # 设置标题、标签和图例
        ax.set_ylabel(f"{pollution_name} ($\mathrm{{μg \cdot m^{-3}}}$)")
        ax.grid(True, linestyle='--', alpha=0.5)

        # Add station name inside the plot
        ax.text(0.02, 0.95, f"{station} {pollution_name} {time_type} Average",
                transform=ax.transAxes, verticalalignment='top',
                fontweight='bold')
        ax.text(0.02, 0.85, f'$R^2$ = {r2:.2f}, Spearman $r$ = {spearman_corr:.2f}',
                transform=ax.transAxes, verticalalignment='top')
        ax.text(0.02, 0.72, f'RMSE = {rmse:.2f}, MAE = {mae:.2f}, NMB = {nmb:.1f}%',
                transform=ax.transAxes, verticalalignment='top')
        # ax.text(0.02, 0.60, f'NMB = {nmb:.1f}%', transform=ax.transAxes, verticalalignment='top')
        
        
        # Format X-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha='center')
        ax.set_xlabel('Date')
        ax.set_ylim(min_temp, max_temp)

        ax.legend(loc='upper right', frameon=False, handlelength=1, handletextpad=0.5)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(f'./figure/stack/SI/{pollution_type}_{time_type}_line_plot.png',
                dpi=100, bbox_inches='tight')
    plt.savefig(f'./figure/stack/SI/{pollution_type}_{time_type}_line_plot.svg',
                dpi=300, bbox_inches='tight', format='svg')
    plt.show()


# def log_plot_cv(result_cv_data, time_type='Daily', num_text:str='(a)', part:str='1'):
#     min_temp, max_temp = 0, 100
#     true_col_name = 'True'
#     pred_col_name = 'Pred'
#     time_type = 'Daily'
#     alpha_list = [0.5] *12

#     color_mapping = {
#         'PM2.5': 'red',
#         'PM10': 'blue',
#         'NO2': 'orange',
#         'DMA8 O3': 'green'
#     }

#     marker_mapping = {
#         'PM2.5': 'o',
#         'PM10': 's',
#         'NO2': '^',
#         'DMA8 O3': 'v'
#     }

#     pollution_name_mapping = {
#         'PM2.5': 'PM$_{2.5}$',
#         'PM10': 'PM$_{10}$',
#         'NO2': 'NO$_{2}$',
#         'DMA8 O3': 'DMA8 O$_{3}$'}

#     marker_size = 200
#     if part == '1':
#         stations = result_cv_data['station'].unique()[0:3]
#     elif part == '2':
#         stations = result_cv_data['station'].unique()[3:6]
#     elif part == '3':
#         stations = result_cv_data['station'].unique()[6:9]
#     elif part == '4':
#         stations = result_cv_data['station'].unique()[9:12]
#     else:
#         print('Invalid part')
# #     stations = result_cv_data['station'].unique()
#     pollutants = ['PM2.5', 'PM10', 'NO2', 'DMA8 O3']
#     ncols=4
#     nrows=3
# #     fig, axes = plt.subplots(nrows=12, ncols=4, figsize=(28, 80), dpi=100)
#     fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(ncols*7, nrows*6.7), dpi=100)
#     fig.subplots_adjust(hspace=0.4, wspace=0.3)

#     for i, station in enumerate(stations):
#         for j, pollution_type in enumerate(pollutants):
#             ax = axes[i, j]
#             data = result_cv_data[(result_cv_data['station'] == station) & (result_cv_data['Pollution'] == pollution_type)]
            
#             if data.empty:
#                 continue
#             if data['Pollution'].iloc[0] == 'DMA8 O3':
#                 min_temp, max_temp = 10, 1000
#                 xticks = [10, 100, 1000]
#                 yticks = [10, 100, 1000]
#             else:
#                 min_temp, max_temp = 1, 100
#                 xticks = [1, 10, 100]
#                 yticks = [1, 10, 100]

#             pollution_name = pollution_name_mapping[pollution_type]

#             ax.scatter(data[true_col_name], data[pred_col_name], color=color_mapping[pollution_type],
#                     alpha=alpha_list[i], s=marker_size, edgecolors='k', 
#                     marker=marker_mapping[pollution_type], label=f'{station} {pollution_name}')
#             ax.vlines(data[true_col_name], data[true_col_name], data[pred_col_name],
#                     color='grey', linestyle='dotted', lw=0.5)

#             ax.set_xscale('log')
#             ax.set_yscale('log')
#             ax.set_xticks(xticks)
#             ax.set_yticks(yticks)
#             ax.set_xlim(min_temp, max_temp)
#             ax.set_ylim(min_temp, max_temp)
#             ax.set_xlabel(r"Measurement " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
#             ax.set_ylabel(r"Prediction " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
            

#             X = sm.add_constant(data[true_col_name])
#             model = sm.OLS(data[pred_col_name], X).fit()
#             mae = result_cv_mae[(result_cv_mae['Pollution'] == pollution_name)][station].values[0]
#             r2 = result_cv_r2[(result_cv_r2['Pollution'] == pollution_name)][station].values[0]
#             rmse = result_cv_rmse[(result_cv_rmse['Pollution'] == pollution_name)][station].values[0]
#             NMB = result_cv_nmb[(result_cv_nmb['Pollution'] == pollution_name)][station].values[0]
#             spearmanr_corr = result_cv_r[(result_cv_r['Pollution'] == pollution_name)][station].values[0]
#             ax.plot([min_temp, max_temp], [min_temp, max_temp], 'k', label='1:1 Line')
#             upper_bound = 2 * np.array([min_temp, max_temp])
#             lower_bound = 0.5 * np.array([min_temp, max_temp])
#             ax.plot([min_temp, max_temp], upper_bound, 'r--')
#             ax.plot([min_temp, max_temp], lower_bound, 'r--', label='2:1 Line')

#             ax.text(0.05, 0.95, f'{station} {pollution_name} {time_type} results', verticalalignment='top', horizontalalignment='left',
#                     fontsize=24, transform=ax.transAxes)
#             ax.text(0.05, 0.87, f'$R^2$ = {r2:.2f}', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.text(0.05, 0.80, f'Spearman $r$ = {spearmanr_corr:.2f}', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.text(0.05, 0.73, f'NMB = {NMB:.1f}%', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.text(0.05, 0.66, f'RMSE = {rmse:.2f}', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.text(0.05, 0.59, f'MAE = {mae:.2f}', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.text(0.05, 0.52, f'$N$ = {len(data)}', verticalalignment='top',
#                     horizontalalignment='left', fontsize=20, transform=ax.transAxes)
#             ax.grid(True, linestyle='--', alpha=0.5)
#             ax.legend(loc='lower right', frameon=False, handlelength=1, handletextpad=0.5, ncol=1)
#     plt.tight_layout()
#     plt.savefig(f'./figure/stack/SI/{time_type}_log_scatter_cv2_{part}.png', dpi=100, bbox_inches='tight')
#     plt.savefig(f'./figure/stack/SI/{time_type}_log_scatter_cv2_{part}.svg', dpi=300, bbox_inches='tight', format='svg')
#     plt.show()

def log_plot_cv(result_cv_data, time_type='Daily', num_text:str='(a)', part:str='1'):
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 20
    result_cv_r2_daily = pd.read_csv('./dataset/results/cv/daily_cv_r2_stack.csv')
    result_cv_rmse_daily = pd.read_csv('./dataset/results/cv/daily_cv_rmse_stack.csv')
    result_cv_mae_daily = pd.read_csv('./dataset/results/cv/daily_cv_mae_stack.csv')
    result_cv_nmb_daily = pd.read_csv('./dataset/results/cv/daily_cv_nmb_stack.csv')
    result_cv_r_daily = pd.read_csv('./dataset/results/cv/daily_cv_spearmanr_stack.csv')
    result_cv_data = pd.read_csv('./dataset/results/cv/result_cv_data.csv')
    min_temp, max_temp = 0, 100
    true_col_name = 'True'
    pred_col_name = 'Pred'
    time_type = 'Daily'
    alpha_list = [0.5] *12

    color_mapping = {
        'PM2.5': 'red',
        'PM10': 'blue',
        'NO2': 'orange',
        'DMA8 O3': 'green'
    }

    marker_mapping = {
        'PM2.5': 'o',
        'PM10': 's',
        'NO2': '^',
        'DMA8 O3': 'v'
    }

    pollution_name_mapping = {
        'PM2.5': 'PM$_{2.5}$',
        'PM10': 'PM$_{10}$',
        'NO2': 'NO$_{2}$',
        'DMA8 O3': 'DMA8 O$_{3}$'}

    marker_size = 200
    if part == '1':
        stations = result_cv_data['station'].unique()[0:3]
    elif part == '2':
        stations = result_cv_data['station'].unique()[3:6]
    elif part == '3':
        stations = result_cv_data['station'].unique()[6:9]
    elif part == '4':
        stations = result_cv_data['station'].unique()[9:12]
    else:
        print('Invalid part')
#     stations = result_cv_data['station'].unique()
    pollutants = ['PM2.5', 'PM10', 'NO2', 'DMA8 O3']
    ncols=4
    nrows=3
#     fig, axes = plt.subplots(nrows=12, ncols=4, figsize=(28, 80), dpi=100)
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(ncols*7, nrows*6.7), dpi=100)
    fig.subplots_adjust(hspace=0.4, wspace=0.3)

    for i, station in enumerate(stations):
        for j, pollution_type in enumerate(pollutants):
            ax = axes[i, j]
            data = result_cv_data[(result_cv_data['station'] == station) & (result_cv_data['Pollution'] == pollution_type)]
            
            if data.empty:
                continue
            if data['Pollution'].iloc[0] == 'DMA8 O3':
                min_temp, max_temp = 10, 1000
                xticks = [10, 100, 1000]
                yticks = [10, 100, 1000]
            else:
                min_temp, max_temp = 1, 100
                xticks = [1, 10, 100]
                yticks = [1, 10, 100]

            pollution_name = pollution_name_mapping[pollution_type]

            ax.scatter(data[true_col_name], data[pred_col_name], color=color_mapping[pollution_type],
                    alpha=alpha_list[i], s=marker_size, edgecolors='k', 
                    marker=marker_mapping[pollution_type], label=f'{station} {pollution_name}')
            ax.vlines(data[true_col_name], data[true_col_name], data[pred_col_name],
                    color='grey', linestyle='dotted', lw=0.5)

            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_xlim(min_temp, max_temp)
            ax.set_ylim(min_temp, max_temp)
            ax.set_xlabel(r"Measurement " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
            ax.set_ylabel(r"Prediction " + pollution_name + r" ($\mathrm{μg \cdot m^{-3}}$)", fontsize=20)
            

            X = sm.add_constant(data[true_col_name])
            model = sm.OLS(data[pred_col_name], X).fit()
            mae = result_cv_mae_daily[(result_cv_mae_daily['Pollution'] == pollution_name)][station].values[0]
            r2 = result_cv_r2_daily[(result_cv_r2_daily['Pollution'] == pollution_name)][station].values[0]
            rmse = result_cv_rmse_daily[(result_cv_rmse_daily['Pollution'] == pollution_name)][station].values[0]
            NMB = result_cv_nmb_daily[(result_cv_nmb_daily['Pollution'] == pollution_name)][station].values[0]
            spearmanr_corr = result_cv_r_daily[(result_cv_r_daily['Pollution'] == pollution_name)][station].values[0]
            ax.plot([min_temp, max_temp], [min_temp, max_temp], 'k', label='1:1 Line')
            upper_bound = 2 * np.array([min_temp, max_temp])
            lower_bound = 0.5 * np.array([min_temp, max_temp])
            ax.plot([min_temp, max_temp], upper_bound, 'r--')
            ax.plot([min_temp, max_temp], lower_bound, 'r--', label='2:1 Line')

            ax.text(0.05, 0.95, f'{station} {pollution_name} {time_type} results', verticalalignment='top', horizontalalignment='left',
                    fontsize=24, transform=ax.transAxes)
            ax.text(0.05, 0.87, f'$R^2$ = {r2:.2f}', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.text(0.05, 0.80, f'Spearman $r$ = {spearmanr_corr:.2f}', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.text(0.05, 0.73, f'NMB = {NMB:.1f}%', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.text(0.05, 0.66, f'RMSE = {rmse:.2f}', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.text(0.05, 0.59, f'MAE = {mae:.2f}', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.text(0.05, 0.52, f'$N$ = {len(data)}', verticalalignment='top',
                    horizontalalignment='left', fontsize=20, transform=ax.transAxes)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='lower right', frameon=False, handlelength=1, handletextpad=0.5, ncol=1)
    plt.tight_layout()
    plt.savefig(f'./figure/stack/SI/{time_type}_log_scatter_cv2_{part}_2.png', dpi=100, bbox_inches='tight')
    plt.savefig(f'./figure/stack/SI/{time_type}_log_scatter_cv2_{part}_2.svg', dpi=300, bbox_inches='tight', format='svg')
    plt.show()