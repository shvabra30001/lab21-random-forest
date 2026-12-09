import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


df = pd.read_csv('robots.csv')
X = df.drop(columns='service')
y = df['service']

X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42
)
print('Размеры:', len(X_train), len(X_val), len(X_test))

models = {
    'tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'forest_10': RandomForestClassifier(
        n_estimators=10, max_depth=2, random_state=42
    ),
    'forest_20': RandomForestClassifier(
        n_estimators=20, max_depth=3, random_state=42
    ),
    'forest_80': RandomForestClassifier(
        n_estimators=80, max_depth=6, random_state=42
    ),
}

scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = accuracy_score(y_val, model.predict(X_val))
    print(name, round(scores[name], 3))

best = max(scores, key=scores.get)
print('Выбран:', best)
print(
    'Test:',
    round(accuracy_score(y_test, models[best].predict(X_test)), 3),
)

forest = models['forest_80']
importance = pd.Series(forest.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))
print('Сумма:', round(importance.sum(), 3))
importance.sort_values().plot.barh(color='teal')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('importance.png', dpi=140)
plt.close()

print('\nЗадание 2')
overfit_models = {
    'forest_depth_2': RandomForestClassifier(
        n_estimators=50, max_depth=2, random_state=42
    ),
    'forest_depth_none': RandomForestClassifier(
        n_estimators=50, max_depth=None, random_state=42
    ),
}
for name, model in overfit_models.items():
    model.fit(X_train, y_train)
    train_score = accuracy_score(y_train, model.predict(X_train))
    val_score = accuracy_score(y_val, model.predict(X_val))
    print(
        name,
        'train=', round(train_score, 3),
        'val=', round(val_score, 3),
        'разница=', round(train_score - val_score, 3),
    )

print('\nЗадание 3')
least_important = importance.idxmin()
print('Самый важный:', importance.idxmax())
print('Наименее важный:', least_important)

X_train_reduced = X_train.drop(columns=[least_important])
X_val_reduced = X_val.drop(columns=[least_important])
forest_reduced = RandomForestClassifier(
    n_estimators=80, max_depth=6, random_state=42
)
forest_reduced.fit(X_train_reduced, y_train)

original_val_score = accuracy_score(y_val, forest.predict(X_val))
reduced_val_score = accuracy_score(
    y_val, forest_reduced.predict(X_val_reduced)
)
print('Исходный forest_80:', round(original_val_score, 3))
print(
    'Без',
    least_important + ':',
    round(reduced_val_score, 3),
)
print(
    'Изменение:',
    round(reduced_val_score - original_val_score, 3),
)

print('\nМини-челлендж')
boundary_case = pd.DataFrame(
    [[50, 50, 4]],
    columns=['battery', 'temperature', 'errors'],
)
print('Пограничный случай:', boundary_case.to_dict('records')[0])
print('Прогноз леса:', int(forest.predict(boundary_case)[0]))
print(
    'Вероятности классов:',
    dict(zip(forest.classes_, forest.predict_proba(boundary_case)[0].round(3))),
)
