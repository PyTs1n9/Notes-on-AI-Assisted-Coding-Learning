from paper_core import Task, csv, ml_setup

EZ = [
Task('四段成绩与校内分母', '原始 CSV',
     '按学校统计有效 `G3` 的 0–5、6–10、11–15、16–20 四个闭区间。占比分母为本校有效成绩数，百分数截断到两位小数。零人数段也保留。打印各校四段人数之和与本校有效人数的对账结果。',
     '`J01_bins.csv`，列为 `school, band, count, pct`。', '分段统计改用校内分母；GP 的 11–15 分段可区分截断与普通四舍五入。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     grades = pd.to_numeric(raw['G3'], errors='coerce')
     valid = @1@
     groups = raw.assign(G3=grades).loc[valid].groupby('school')
     rows = []
     for school, block in groups:
         for low, high in [(0, 5), (6, 10), (11, 15), (16, 20)]:
             count = @2@
             pct = @3@
             rows.append((school, f'{low}--{high}', count, pct))
         total = sum(row[2] for row in rows if row[0] == school)
         print(school, 'four_bins_match=', total == len(block))
     result = pd.DataFrame(rows, columns=['school', 'band', 'count', 'pct'])
     result.to_csv(output / 'J01_bins.csv', index=False, float_format='%.2f')
     print(result.to_string(index=False))
     ''', (('有效成绩条件，0–20 的整数', "grades.between(0, 20) & grades.mod(1).eq(0)"), ('当前学校、当前闭区间人数', "int(block['G3'].between(low, high).sum())"), ('按本校人数作分母并截断百分数', '(count * 10000 // len(block)) / 100'))),
Task('缺勤替换与 9/10 标签', '原始 CSV、`J02_缺勤_模拟.csv`',
     '两张表共用同一函数。先删 `G3` 缺失整行，保留 0 分。框架用缺勤均值填空，再取整列中位数。严格超过 30 才替换为中位数，新增整型 `risk_label`。',
     '`J02_check.csv`、`J02_raw.csv`，核对 30/31 次缺勤及 0/9/10 分。', '将缺勤与标签的边界放在一张样例里，核验删行后的高风险记录。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@

     def clean(frame):
         clean_rows = @1@
         count = clean_rows['absences'].astype(float)
         count = count.fillna(count.mean())
         median = count.median()
         unusual = @2@
         clean_rows['absences'] = count.mask(unusual, median)
         clean_rows['risk_label'] = @3@
         return clean_rows

     for name, table in [('raw', raw), ('check', pd.read_csv(data / 'J02_缺勤_模拟.csv', sep=';'))]:
         result = clean(table)
         result.to_csv(output / f'J02_{name}.csv', index=False)
         print(name, 'rows=', len(result), 'high=', result['risk_label'].sum())
     ''', (('删除 G3 缺失整行并复制', "frame.dropna(subset=['G3']).copy()"), ('严格超过 30 的位置', 'count.gt(30)'), ('小于 10 为 1，其余为 0', "clean_rows['G3'].lt(10).astype(int)"))),
Task('分层划分与标准化', '原始 CSV',
     '用 `studytime、failures、traveltime、age` 四列预测 `risk_label`，划出四分之一测试集并维持类别比例。标准化参数从训练特征学习，再转换测试特征。观察两边标准化后均值。',
     '控制台和 `J03_split.json`，包含训练及测试人数、正类数、两边特征均值。', '用两边均值辨别测试特征是否被重新拟合。', '''
     import json
     import pandas as pd
     from sklearn.model_selection import train_test_split
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_train, X_test, y_train, y_test = train_test_split(
         X, y, test_size=0.25, random_state=23, stratify=@1@
     )
     scaler = StandardScaler()
     train_scaled = scaler.fit_transform(@2@)
     test_scaled = @3@
     result = {'train_rows': len(X_train), 'test_rows': len(X_test),
               'train_positive': int(y_train.sum()), 'test_positive': int(y_test.sum()),
               'train_center': train_scaled.mean(axis=0).tolist(),
               'test_center': test_scaled.mean(axis=0).tolist()}
     (output / 'J03_split.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
     print(result)
     ''', (('分层所依据的标签', 'y'), ('用来拟合并转换的特征表', 'X_train'), ('用同一标准化器变换测试特征', 'scaler.transform(X_test)'))),
Task('逻辑回归与正类召回率', '原始 CSV',
     '补全模型训练和测试类别预测。除了准确率，计算高风险正类的召回率，即实际高风险中被正确预警的比例。固定训练切分已给出。',
     '`J04_metrics.json` 和控制台的 `accuracy`、`recall`。', '用同一测试集对照总体准确率与高风险召回率。', ml_setup(17) + '''
import json
from sklearn.metrics import accuracy_score, recall_score

@@PATHS@@
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(@1@)
prediction = @2@
result = {'accuracy': accuracy_score(y_test, prediction), 'recall': @3@}
(output / 'J04_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(result)
''', (('拟合时传入的训练特征和标签', 'X_train, y_train'), ('预测测试集类别', 'model.predict(X_test)'), ('标签 1 的召回率', 'recall_score(y_test, prediction, pos_label=1)'))),
Task('阈值、漏报与误报', '原始 CSV、`J05_概率_模拟.csv`',
     '对同一个已训练模型提取标签 1 的概率。对真实测试集和核验表各应用固定阈值 0.35、0.50，达到阈值（含相等）即预警。混淆矩阵按 `[0, 1]` 排列，行是真实类别，列是预测类别。填出漏报数，观察它与误报数如何变化。',
     '`J05_thresholds.csv`，每种来源各两行，含阈值、预警数、漏报数和误报数。', '新增恰好等于两档阈值的概率及两类错例，比较固定策略。', ml_setup(31) + '''
from sklearn.metrics import confusion_matrix

@@PATHS@@
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
test_prob = @1@
check = pd.read_csv(data / 'J05_概率_模拟.csv', sep=';')
rows = []
for name, truth, proba in [('test', y_test, test_prob), ('check', check['actual'], check['probability'])]:
    for threshold in (0.35, 0.50):
        pred = @2@
        matrix = confusion_matrix(truth, pred, labels=[0, 1])
        false_negative = @3@
        rows.append((name, threshold, int(pred.sum()), false_negative, matrix[0, 1]))
result = pd.DataFrame(rows, columns=['source', 'threshold', 'alerts', 'false_negative', 'false_positive'])
result.to_csv(output / 'J05_thresholds.csv', index=False)
print(result.to_string(index=False))
''', (('每条记录对应标签 1 的概率', 'model.predict_proba(X_test)[:, 1]'), ('把达到当前阈值的样本标为 1', '(proba >= threshold).astype(int)'), ('混淆矩阵中实际 1、预测 0 的人数', 'matrix[1, 0]'))),
Task('加载 Qwen2 并提取助手文本', '本机 Qwen2 GGUF、`J06_画像_模拟.json`',
     '给定一条匿名风险画像，用现有 `llama_cpp` 在 CPU 上加载指定模型，提交单轮用户消息，取第一条助手回复。只传学习档位和历史挂科次数。',
     '`J06_chat.json`，记下消息、原始回复、结束原因。回复措辞由本机模型生成。', '把单独提供的匿名画像和真实回复一并保存，核对输入经过了聊天接口。', '''
     import json

     @@PATHS@@
     @@LLM@@
     profile = json.loads((data / 'J06_画像_模拟.json').read_text(encoding='utf-8'))
     prompt = f"学习时间档位 {profile['studytime']}，曾挂科 {profile['failures']} 次。请给一句中文复习建议。"
     messages = [{'role': 'user', 'content': prompt}]
     llm = Llama(@1@, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
     response = llm.@2@(messages=messages, temperature=0.0, max_tokens=84)
     reply = @3@
     result = {'messages': messages, 'reply': reply, 'finish_reason': response['choices'][0]['finish_reason']}
     (output / 'J06_chat.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
     print(reply)
     ''', (('将指定权重路径作为模型路径参数', 'model_path=model_path'), ('模型单轮聊天生成方法', 'create_chat_completion'), ('第一条助手回复的文本', "response['choices'][0]['message']['content']"))),
]
EZ_DATA = {
    'J02_缺勤_模拟.csv': csv('''
        case_id;absences;G3
        A;4;0
        B;30;9
        C;31;10
        D;6;20
        E;;13
        F;100;
        '''),
    'J05_概率_模拟.csv': csv('''
        actual;probability
        1;0.35
        1;0.50
        1;0.20
        0;0.50
        0;0.36
        0;0.10
        '''),
    'J06_画像_模拟.json': {'studytime': 2, 'failures': 1},
}

S02 = [
Task('按缺失量整理字段', '原始 CSV、`S01_缺失_模拟.csv`',
     '逐列统计缺失数与缺失百分数。字段按缺失数降序，缺失数并列时保持 CSV 原字段顺序。保留零缺失字段，两张表各用自己的行数作分母。',
     '`S01_missing.csv`，列为 `source, field, count, pct`。', '排名新增稳定并列规则，检验缺失量相等时是否仍保留原字段顺序。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'S01_缺失_模拟.csv', sep=';')
     rows = []
     for name, table in [('raw', raw), ('check', check)]:
         counts = @1@
         ordered = @2@
         for field, count in ordered.items():
             rows.append((name, field, count, @3@))
     result = pd.DataFrame(rows, columns=['source', 'field', 'count', 'pct'])
     result.to_csv(output / 'S01_missing.csv', index=False)
     print(result.loc[result['source'].eq('check')].to_string(index=False))
     ''', (('逐列缺失数', 'table.isna().sum()'), ('缺失数降序、并列保留字段原顺序', "counts.sort_values(ascending=False, kind='stable')"), ('当前字段空值占当前表行数的百分数', 'count * 100 / len(table)'))),
Task('先删目标缺失，再按列填补', '原始 CSV、`S02_填补_模拟.csv`',
     '先删 `G3` 缺失整行，保留 0 分。仅对给定的 `studytime` 用删行后非空均值填补，对 `school` 用删行后第一个众数填补。保留数值精度。',
     '`S02_filled.csv` 落盘核验表，控制台打印两表删行数和选定列的剩余空值。', '以明确列集合代替全表 dtype 循环，样例包含会影响均值的待删极端行和并列众数。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@

     def fill(table):
         kept = @1@
         kept['studytime'] = @2@
         kept['school'] = @3@
         return kept

     for name, table in [('raw', raw), ('check', pd.read_csv(data / 'S02_填补_模拟.csv', sep=';'))]:
         filled = fill(table)
         print(name, 'deleted=', len(table) - len(filled), 'left=', filled[['studytime', 'school']].isna().sum().sum())
         if name == 'check':
             filled.to_csv(output / 'S02_filled.csv', index=False)
     ''', (('仅删目标缺失整行并复制', "table.dropna(subset=['G3']).copy()"), ('用剩余行的学习档位均值填补', "kept['studytime'].fillna(kept['studytime'].mean())"), ('学校类别用第一个众数填补', "kept['school'].fillna(kept['school'].mode().iloc[0])"))),
Task('分列预处理与未知类别', '原始 CSV、`S03_新校_模拟.csv`',
     '从正式训练部分学习数值缩放和 `school` 的独热编码，每个已见类别各占一列。将核验样例当成未见数据，遇到新学校时该行的学校独热列全为 0，其余数值列仍按训练参数转换。',
     '`S03_unseen.csv`，首列为 `case_id`，其后是转换后的所有特征。', '用未见类别区分忽略未知值、报错和提前把核验表并入拟合。', '''
     import pandas as pd
     from sklearn.compose import ColumnTransformer
     from sklearn.model_selection import train_test_split
     from sklearn.preprocessing import OneHotEncoder, StandardScaler

     @@PATHS@@
     @@RAW@@
     features = ['studytime', 'traveltime', 'school']
     X_train, _ = train_test_split(raw[features], test_size=0.25, random_state=32,
                                   stratify=raw['G3'].lt(10))
     encoder = OneHotEncoder(handle_unknown=@1@, sparse_output=False)
     prep = ColumnTransformer([('num', StandardScaler(), ['studytime', 'traveltime']),
                               ('cat', encoder, ['school'])])
     prep.fit(@2@)
     check = pd.read_csv(data / 'S03_新校_模拟.csv', sep=';')
     matrix = @3@
     result = pd.DataFrame(matrix, columns=prep.get_feature_names_out())
     result.insert(0, 'case_id', check['case_id'])
     result.to_csv(output / 'S03_unseen.csv', index=False)
     print(result.to_string(index=False))
     ''', (('让未知类别产生全零编码的参数值', "'ignore'"), ('预处理器拟合所用特征表', 'X_train'), ('转换核验表的指定特征列', 'prep.transform(check[features])'))),
Task('逻辑回归与 LightGBM 同场比较', '原始 CSV',
     '给定同一份分层训练/测试集。新增「历史挂过科」二值特征，历史挂科次数大于 0 为 1。两个模型都使用训练集拟合，逻辑回归的缩放已在管道里。比较两模型测试集的正类 F1（综合精确率和召回率）与召回率。',
     '`S04_metrics.csv`，两个模型各一行，含 F1、召回率、测试样本数与正类人数。', '同一切分比较两个模型且使用衍生特征，避免把不同样本的分数直接比较。', '''
     import pandas as pd
     from lightgbm import LGBMClassifier
     from sklearn.linear_model import LogisticRegression
     from sklearn.metrics import f1_score, recall_score
     from sklearn.model_selection import train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     X = raw[['studytime', 'traveltime', 'age']].assign(ever_failed=@1@)
     y = raw['G3'].lt(10).astype(int)
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=29)
     models = {'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
               'LightGBM': LGBMClassifier(n_estimators=50, num_leaves=7, random_state=29, n_jobs=1, verbosity=-1)}
     rows = []
     for name, model in models.items():
         model.fit(@2@)
         pred = model.predict(X_test)
         rows.append((name, @3@, recall_score(y_test, pred, zero_division=0), len(y_test), int(y_test.sum())))
     result = pd.DataFrame(rows, columns=['model', 'f1', 'recall', 'n_test', 'positive_test'])
     result.to_csv(output / 'S04_metrics.csv', index=False)
     print(result.to_string(index=False))
     ''', (('历史挂过科的整型标记', "raw['failures'].gt(0).astype(int)"), ('两个模型共同使用的训练特征和标签', 'X_train, y_train'), ('计算正类 F1 分数', 'f1_score(y_test, pred, zero_division=0)'))),
Task('LightGBM 按分裂增益排前三', '原始 CSV',
     '在给定训练集训练 LightGBM。读取按分裂总增益计算的特征重要性。与特征名一一对齐，再按增益降序取前三，同分时按特征名升序。',
     '`S05_gain_top3.csv`，列为 `feature, gain`。', '将特征排名依据设为分裂总增益，可区分默认按分裂次数统计的结果。', '''
     import pandas as pd
     from lightgbm import LGBMClassifier
     from sklearn.model_selection import train_test_split

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=37)
     model = LGBMClassifier(n_estimators=40, num_leaves=7, n_jobs=1, verbosity=-1, importance_type=@1@)
     model.fit(X_train, y_train)
     scores = pd.DataFrame({'feature': X_train.columns, 'gain': @2@})
     top = @3@
     top.to_csv(output / 'S05_gain_top3.csv', index=False)
     print(top.to_string(index=False))
     ''', (('按分裂总增益统计的参数值', "'gain'"), ('训练后与特征顺序对应的重要性数组', 'model.feature_importances_'), ('按要求排序并取前三行', "scores.sort_values(['gain', 'feature'], ascending=[False, True]).head(3)"))),
Task('把风险画像传进聊天消息', '本机 Qwen2 GGUF、`S06_画像_模拟.json`',
     '将匿名画像以 JSON 文本放进用户消息，保留中文原文。系统消息约束用中文给一条具体可执行的建议。发送两条消息并保存原始回复和结束原因，供人工核对。',
     '`S06_chat.json`，含两条实际消息、助手原文和结束原因。', '协调 system 与 user 消息，并通过保存的用户消息回查所传画像字段。', '''
     import json

     @@PATHS@@
     @@LLM@@
     profile = json.loads((data / 'S06_画像_模拟.json').read_text(encoding='utf-8'))
     payload = @1@
     messages = [
         {'role': 'system', 'content': '仅根据所给画像，用中文给一条简短可执行的学习建议。'},
         {'role': @2@, 'content': '学业画像如下：\\n' + payload},
     ]
     llm = @@WEIGHT@@
     response = llm.create_chat_completion(messages=@3@, temperature=0.0, max_tokens=84)
     result = {'messages': messages, 'reply': @@REPLY@@,
               'finish_reason': response['choices'][0]['finish_reason']}
     (output / 'S06_chat.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
     print(result['reply'])
     ''', (('将画像转为 JSON 字符串并保留中文', 'json.dumps(profile, ensure_ascii=False)'), ('提供画像的消息角色', "'user'"), ('聊天调用接收的消息列表', 'messages'))),
]
S02_DATA = {
    'S01_缺失_模拟.csv': csv('''
        school;studytime;absences;G3
        GP;;4;9
        ;2;;10
        MS;;3;11
        GP;1;7;0
        '''),
    'S02_填补_模拟.csv': csv('''
        school;studytime;G3
        GP;1;9
        MS;3;10
        ;;0
        GP;4;12
        MS;2;20
        GP;99;
        '''),
    'S03_新校_模拟.csv': csv('''
        case_id;school;studytime;traveltime
        A;GP;2;1
        B;UNSEEN;3;2
        C;MS;1;4
        '''),
    'S06_画像_模拟.json': {'sample_id': 'P02', '学情': '最近测验基础题失分', 'studytime': 2, 'failures': 1},
}
