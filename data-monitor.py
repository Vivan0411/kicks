import pandas as pd
df=pd.read_csv('sample_dataset.csv')
# 1. Convert Date and sort chronologically from oldest to newest
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# 2. Split into Historical (80% for learning baselines) and New Incoming Data (20% for testing)
split_index = int(len(df) * 0.8)
historical_df = df.iloc[:split_index]
new_df = df.iloc[split_index:]
error_threshold={'Customer ID':0.0,
                   'Name':0.0,
                   'Surname':0.0,
                   'Gender':15.0,
                   'Birthdate':0.0,
                   'Transaction Amount':0.0,
                   'Date':0.0,
                   'Merchant Name':0.0,
                   'Category':0.0,}
key_threshold=0.5
max_unique=50
def missing_value_check(df, missing_threshold,alerts):
    for col in df.columns:
        miss_count=df[col].isnull().sum()
        miss_percent=(miss_count/len(df))*100
        limit=missing_threshold.get(col, 0.0)
        if miss_percent>limit:
            alert=f"Column '{col}' has {miss_percent:.2f}% missing values, which exceeds the threshold of {limit}%."
            alerts.append(alert)

def duplicate_check(df,duplicate_alerts,threshold):
    duplicate=df.duplicated().sum()
    if duplicate>0:
        alert=f"ALERT: There are {duplicate} duplicate rows in the dataset."
        duplicate_alerts.append(alert)
    key_columns=['Customer ID', 'Date', 'Merchant Name', 'Transaction Amount']
    key_duplicates=df.duplicated(subset=key_columns).sum()
    dup_percent=key_duplicates/len(df)*100
    if dup_percent>threshold:
        alert=f"ALERT: There are {key_duplicates} duplicate rows, with a percentage of {dup_percent:.2f}% which exceeds the threshold of {threshold}%."
        duplicate_alerts.append(alert)

def unique_categories(df, max_unique):
    baseline={}
    text_columns=df.select_dtypes(include=['object','string']).columns
    for col in text_columns:
        unique_values=df[col].dropna().unique().tolist()
        if 1<len(unique_values)<=max_unique:
            baseline[col]=unique_values
    return baseline

def category_check(df, baseline, alerts):
    for col, valid in baseline.items():
        if col not in df.columns:
            alerts.append(f"Column '{col}' is missing from the dataset.")
            continue
        actual_values=df[col].dropna().unique()
        unexpected=[]
        for val in actual_values:
            if val not in valid:
                unexpected.append(val)
        if unexpected:
            alert=f"ALERT: Column '{col}' has unexpected values: {unexpected}."
            alerts.append(alert)

def volume_baseline(df,date_col='Date',thresh=3.0):
    temp_df=df.copy()
    temp_df[date_col]=pd.to_datetime(temp_df[date_col])
    monthly_counts=temp_df.groupby(temp_df[date_col].dt.date).size()
    mean_count=monthly_counts.mean()
    std_count=monthly_counts.std()
    return {
        'date_col':date_col,
        'mean':mean_count,
        'std':std_count,
        'min_expected':max(0, mean_count - thresh * std_count),
        'max_expected':mean_count + thresh * std_count
    }


def volume_shift(df,alerts,baseline):
    date_col=baseline['date_col']
    if date_col not in df.columns:
        alerts.append(f"Column '{date_col}' is missing from the dataset.")
        return
    temp_df=df.copy()
    temp_df[date_col]=pd.to_datetime(temp_df[date_col])
    monthly_counts=temp_df.groupby(temp_df[date_col].dt.date).size()
    for day, count in monthly_counts.items():
        if count<baseline['min_expected'] or count>baseline['max_expected']:
            alert=f"ALERT: Date '{day}' has {count} transactions, which is outside the expected range of {baseline['min_expected']} to {baseline['max_expected']}."
            alerts.append(alert)


def amount_baseline(df, col='Transaction Amount', thresh=4.5):
    if col not in df.columns:
        return None
    mean=df[col].mean()
    std=df[col].std()
    return {
        'col':col,
        'min_expected':0.01,
        'max_expected':mean + thresh * std
    }

def amount_anomaly(df, alerts, baseline):
    if baseline is None:
        return
    col=baseline['col']
    if col not in df.columns:
        alerts.append(f"Column '{col}' is missing from the dataset.")
        return
    anomalies=df[(df[col]<baseline['min_expected']) | (df[col]>baseline['max_expected'])]
    if len(anomalies)>0:
        alert=f"ALERT: There are {len(anomalies)} transactions in column '{col}' that are outside the expected range of {baseline['min_expected']} to {baseline['max_expected']}."
        alerts.append(alert)


def learn_baselines(historical_df, max_unique,thresh1=3.0,thresh2=4.5):
    baseline={}
    baseline['categories']=unique_categories(historical_df, max_unique)
    baseline['volume']=volume_baseline(historical_df, thresh=thresh1)
    baseline['amount']=amount_baseline(historical_df, thresh=thresh2)
    return baseline

def run_monitoring(new_df, historical_df, error_threshold, key_threshold, max_unique):
    alerts=[]
    missing_value_check(new_df, error_threshold,alerts)
    duplicate_check(new_df, alerts, key_threshold)
    baseline=learn_baselines(historical_df, max_unique)
    category_check(new_df, baseline['categories'], alerts)
    volume_shift(new_df, alerts, baseline['volume'])
    amount_anomaly(new_df, alerts, baseline['amount'])
    return alerts

learn_baselines(historical_df, max_unique)
alerts=run_monitoring(new_df, historical_df, error_threshold, key_threshold, max_unique)

if not alerts:
    print("No missing value alerts.")
else:
    print("Missing value alerts:")
    for alert in alerts:
        print(alert)







