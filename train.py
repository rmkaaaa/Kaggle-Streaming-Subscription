from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
target, key = 'target', 'user_id'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Check template order | Порядок строк шаблона
submission = pd.read_csv('data/sample_submission.csv')
assert submission.columns[1]==target and len(submission)==len(test)
assert np.array_equal(submission.ID,np.arange(len(test)))
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = (train[target]=='yes').astype(int)
print(y.dtype)
# %% Fix the sampling scheme | Схема разбиения
def split(rows,seed):
    return train_test_split(rows,test_size=.2,random_state=seed,stratify=y.loc[rows])
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training targets | Распределение цели
print(y.loc[fit].value_counts(normalize=True))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target])
future = raw.index[len(train):]
x = raw.copy()
print(x.shape)
# %% Derive paid | Новый признак — дата платежа
x['paid'] = pd.to_datetime(x.pop("last_payment_date"),errors="coerce").dt.to_period("M").astype(str)
print('Missing',x.loc[fit,'paid'].isna().sum())
# %% Derive contact | Новый признак — последний контакт
x['contact'] = pd.to_datetime(x.pop("last_contact_date"),errors="coerce").dt.to_period("M").astype(str)
print('Missing',x.loc[fit,'contact'].isna().sum())
# %% Derive per_device | Новый признак — часы на устройство
x['per_device'] = x.watching_hours/x.num_devices.clip(lower=1)
print('Missing',x.loc[fit,'per_device'].isna().sum())
# %% Derive gap | Новый признак — интервал в днях
x['gap'] = (pd.to_datetime(raw.last_payment_date,errors='coerce')-pd.to_datetime(raw.last_contact_date,errors='coerce')).dt.days
print('Missing',x.loc[fit,'gap'].isna().sum())
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(float).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return accuracy_score(y.loc[rows],p>=t)
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    model.fit(frame.loc[rows,columns],labels)
    return model.predict_proba(frame.loc[dest,columns])[:,1]

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyClassifier())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)))
# %% Account for class imbalance | Баланс классов
run('balanced',make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=400)))
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeClassifier(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test age alone | Отдельный признак age
probe('age')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeClassifier(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeClassifier(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeClassifier(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = max([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Select classification cutoff | Выбор порога
grid = np.arange(.05,.96,.01)
threshold = float(grid[np.argmax([metric(val,preds[best],t) for t in grid])])
print('Threshold',round(threshold,2))
log('tuned',metric(val,preds[best],threshold))
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print(confusion_matrix(y.loc[rows],p>=threshold))
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p,threshold))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = np.where(test_p>=threshold,'yes','no')
submission.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
