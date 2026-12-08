"""第 11–17 题。业务编号随数据划分，目标保持原单位。"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import DATA, exam, save_json, save_text, work

STAGE = '02_ml'
FEATURES = [DATA['x1'], 'rain', 'temp_c', DATA['x4']]
CLUSTER_FEATURES = [DATA['quantity'], 'peak_per_min', DATA['load']]


def q11():
    clean = pd.read_csv(work('01_data_prepare', DATA['clean']))
    columns = [DATA['rowid']] + FEATURES + [DATA['target']]
    train, test = train_test_split(clean[columns], test_size=0.2, random_state=42)
    train.to_csv(work(STAGE, 'reg_train.csv'), index=False)
    test.to_csv(work(STAGE, 'reg_test.csv'), index=False)


def q12():
    train = pd.read_csv(work(STAGE, 'reg_train.csv'))
    test = pd.read_csv(work(STAGE, 'reg_test.csv'))
    imputer = SimpleImputer(strategy='median')
    train_filled = imputer.fit_transform(train[FEATURES])
    test_filled = imputer.transform(test[FEATURES])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_filled)
    test_scaled = scaler.transform(test_filled)
    for index, feature in enumerate(FEATURES):
        train[feature] = train_scaled[:, index]
        test[feature] = test_scaled[:, index]
    train.to_csv(work(STAGE, 'reg_train_ready.csv'), index=False)
    test.to_csv(work(STAGE, 'reg_test_ready.csv'), index=False)
    save_json(work(STAGE, 'reg_preprocess.json'), {
        'columns': FEATURES, 'medians': imputer.statistics_.tolist(),
        'means_after_impute': scaler.mean_.tolist(), 'scales': scaler.scale_.tolist(),
    })


def q13():
    train = pd.read_csv(work(STAGE, 'reg_train_ready.csv'))
    test = pd.read_csv(work(STAGE, 'reg_test_ready.csv'))
    x_train = train[FEATURES]
    y_train = train[DATA['target']]
    x_test = test[FEATURES]
    linear = LinearRegression()
    linear.fit(x_train, y_train)
    ridge = Ridge(alpha=1.0)
    ridge.fit(x_train, y_train)
    predictions = pd.DataFrame({
        DATA['rowid']: test[DATA['rowid']], 'actual': test[DATA['target']],
        'linear_pred': linear.predict(x_test), 'ridge_pred': ridge.predict(x_test),
    })
    predictions.to_csv(work(STAGE, 'regression_predictions.csv'), index=False)


def q14():
    predictions = pd.read_csv(work(STAGE, 'regression_predictions.csv'))
    results = []
    actual = predictions['actual']
    for model in ('linear', 'ridge'):
        score = predictions[model + '_pred']
        results.append({'model': model, 'mae': mean_absolute_error(actual, score),
                        'rmse': root_mean_squared_error(actual, score), 'r2': r2_score(actual, score)})
    metrics = pd.DataFrame(results)
    metrics.to_csv(work(STAGE, 'regression_metrics.csv'), index=False)
    # 表先放 linear，idxmin 同分时返回第一行。
    winner = metrics.loc[metrics['rmse'].idxmin()]
    details = '、'.join(f'{row.model} {row.rmse:.6f}' for row in metrics.itertuples())
    text = f'按题设的测试 RMSE 口径选 {winner.model}。两项 RMSE 分别为 {details}。\n'
    save_text(work(STAGE, 'regression_choice.md'), text)
    print(text, end='')


def cluster_data():
    batches = pd.read_csv(exam('tables', DATA['batches']))
    scaler = StandardScaler()
    data = scaler.fit_transform(batches[CLUSTER_FEATURES])
    return batches, data


def q15():
    _, data = cluster_data()
    rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        groups = model.fit_predict(data)
        rows.append({'k': k, 'inertia': model.inertia_, 'silhouette': silhouette_score(data, groups)})
    pd.DataFrame(rows).to_csv(work(STAGE, 'cluster_scores.csv'), index=False)


def q16():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scores = pd.read_csv(work(STAGE, 'cluster_scores.csv')).sort_values('k')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for axis, column in zip(axes, ('inertia', 'silhouette')):
        axis.plot(scores['k'], scores[column], marker='o')
        axis.set_xticks(scores['k'])
        axis.set_xlabel('K')
        axis.set_ylabel(column)
        axis.grid(alpha=0.25)
    fig.savefig(work(STAGE, 'cluster_plot.png'), dpi=130)
    plt.close(fig)


def q17():
    batches, data = cluster_data()
    scores = pd.read_csv(work(STAGE, 'cluster_scores.csv')).sort_values('k')
    # 此参考解以最高轮廓系数为主，再检查惯性曲线的相邻降幅。
    winner = scores.loc[scores['silhouette'].idxmax()]
    k = int(winner['k'])
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    batches['cluster'] = model.fit_predict(data)
    batches.to_csv(work(STAGE, 'cluster_members.csv'), index=False)
    groups = batches.groupby('cluster')
    profile = groups[CLUSTER_FEATURES].mean()
    profile.insert(0, 'n_batches', groups.size())
    profile.reset_index().to_csv(work(STAGE, 'cluster_profiles.csv'), index=False)
    with open(work(STAGE, 'regression_choice.md'), encoding='utf-8') as f:
        regression = f.read().strip()
    gains = scores['inertia'].shift(1) - scores['inertia']
    drops = []
    for i in range(1, len(scores)):
        drops.append(f'{int(scores.iloc[i-1]["k"])}→{int(scores.iloc[i]["k"])} 下降 {gains.iloc[i]:.2f}')
    lines = ['# 基础算法分析', '## 回归', regression, '## 聚类',
             f'参考选择为 K={k}。它的轮廓系数在本次扫描中最高（{winner.silhouette:.6f}）。',
             '图中的相邻 K 与簇内平方和降幅依次为 ' + '、'.join(drops) + '。',
             '轮廓系数用来比较簇内紧密与簇间分离，平方和随 K 增大通常下降，图上同时看降幅。', '',
             '簇画像用未标准化的业务列。可在同一个字段内比较各簇均值。']
    for label, row in profile.iterrows():
        items = []
        for col in CLUSTER_FEATURES:
            relative = '高于' if row[col] > batches[col].mean() else '不高于'
            items.append(f'{col} {row[col]:.2f}（{relative}全表均值）')
        lines.append(f'- 簇 {label}，{int(row["n_batches"])} 批，' + '、'.join(items) + '。')
    save_text(work(STAGE, 'analysis.md'), '\n'.join(lines) + '\n')
