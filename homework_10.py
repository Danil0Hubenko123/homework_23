import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

import warnings
warnings.filterwarnings('ignore')

script_dir = os.path.dirname(os.path.abspath(__file__))

print('Пакети імпортовано!')

# ══════════════════════════════════════════════════════════════════════════════
# 1. ЗАВАНТАЖЕННЯ НАБОРУ ДАНИХ
# ══════════════════════════════════════════════════════════════════════════════
PKL_URL = ('https://raw.githubusercontent.com/goitacademy/'
           'MACHINE-LEARNING-NEO/main/datasets/mod_05_topic_10_various_data.pkl')

try:
    import urllib.request
    pkl_path = os.path.join(script_dir, 'mod_05_topic_10_various_data.pkl')
    if not os.path.exists(pkl_path):
        urllib.request.urlretrieve(PKL_URL, pkl_path)
        print(f'Файл завантажено з GitHub → {pkl_path}')
    else:
        print(f'Файл знайдено локально → {pkl_path}')
except Exception as e:
    pkl_path = '/tmp/mod_05_topic_10_various_data.pkl'
    print(f'Використовуємо локальну копію: {pkl_path}')

with open(pkl_path, 'rb') as f:
    datasets = pickle.load(f)

autos = datasets['autos']

print(f'\nНабір даних Autos: {autos.shape}')
print('\nПерші 5 рядків:')
print(autos.head())
print('\nТипи даних:')
print(autos.dtypes)

# ══════════════════════════════════════════════════════════════════════════════
# 2. ВИЗНАЧЕННЯ ДИСКРЕТНИХ ОЗНАК
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('ВИЗНАЧЕННЯ ДИСКРЕТНИХ ОЗНАК')
print('='*60)

# Дискретні ознаки (в широкому розумінні):
#   - всі категоріальні (object) ознаки
#   - цілочисельні ознаки з невеликою кількістю унікальних значень
#     (num_of_doors=2 знач., num_of_cylinders=6 знач., compression_ratio=8 знач.)
# Решта цілочисельних (curb_weight, engine_size, horsepower, peak_rpm,
# city_mpg, highway_mpg) — по суті безперервні, хоча й записані як int.

discrete_features = (
    autos.select_dtypes('object').columns.tolist()          # категоріальні
    + ['num_of_doors', 'num_of_cylinders', 'compression_ratio']  # справді дискретні int
)

print(f'\nДискретні ознаки ({len(discrete_features)}):')
for f in discrete_features:
    nu = autos[f].nunique()
    print(f'  {f:<22} (nunique={nu})')

continuous_features = [c for c in autos.columns
                       if c != 'price' and c not in discrete_features]
print(f'\nБезперервні ознаки ({len(continuous_features)}):')
print(' ', continuous_features)

# ══════════════════════════════════════════════════════════════════════════════
# 3. РОЗРАХУНОК ВЗАЄМНОЇ ІНФОРМАЦІЇ (MI)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('ВЗАЄМНА ІНФОРМАЦІЯ (MI)')
print('='*60)

X = autos.drop('price', axis=1).copy()
y = autos['price']

# Кодуємо категоріальні ознаки (необхідно для mutual_info_regression)
X_encoded = X.copy()
for col in X_encoded.select_dtypes('object').columns:
    X_encoded[col] = LabelEncoder().fit_transform(X_encoded[col].astype(str))

# Булева маска дискретних ознак (у тому ж порядку, що й колонки X)
discrete_mask = [col in discrete_features for col in X_encoded.columns]

mi_scores = mutual_info_regression(
    X_encoded, y,
    discrete_features=discrete_mask,
    random_state=42
)

mi_series = pd.Series(mi_scores, index=X_encoded.columns, name='MI')
print('\nПоказники взаємної інформації (відсортовано):')
print(mi_series.sort_values(ascending=False).round(4).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# 4. РЕГРЕСІЙНА МОДЕЛЬ — RandomForestRegressor
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('МОДЕЛЬ — RandomForestRegressor')
print('='*60)

# Для RandomForest тих самих закодованих даних достатньо
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_encoded, y)

fi_series = pd.Series(
    rf.feature_importances_,
    index=X_encoded.columns,
    name='Feature Importance'
)

r2_train = rf.score(X_encoded, y)
print(f'\nR² на тренувальних даних: {r2_train:.4f}')
print('\nВажливість ознак (відсортовано):')
print(fi_series.sort_values(ascending=False).round(4).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# 5. МАСШТАБУВАННЯ — rank(pct=True)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('МАСШТАБУВАННЯ ЧЕРЕЗ rank(pct=True)')
print('='*60)

scores = pd.DataFrame({
    'MI':                 mi_series,
    'Feature Importance': fi_series,
})

# .rank(pct=True) перетворює абсолютні значення на перцентильні ранги [0, 1]
scores_ranked = scores.rank(pct=True)
scores_ranked.index.name = 'Feature'

print('\nПерцентильні ранги (топ-10 за MI):')
print(scores_ranked.sort_values('MI', ascending=False).round(3).head(10))

# ══════════════════════════════════════════════════════════════════════════════
# 6. ВІЗУАЛІЗАЦІЯ — grouped barplot (catplot)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('ВІЗУАЛІЗАЦІЯ')
print('='*60)

# Переформатування для catplot через .melt()
scores_melted = (
    scores_ranked
    .reset_index()
    .melt(id_vars='Feature', var_name='Metric', value_name='Percentile Rank')
)

print('\nФормат даних для catplot (перші 6 рядків):')
print(scores_melted.head(6))

# Сортуємо ознаки за середнім рангом для наочності
feature_order = (
    scores_ranked
    .mean(axis=1)
    .sort_values(ascending=False)
    .index.tolist()
)

sns.set_theme(style='whitegrid', font_scale=0.85)

g = sns.catplot(
    data=scores_melted,
    x='Percentile Rank',
    y='Feature',
    hue='Metric',
    kind='bar',
    order=feature_order,
    height=8,
    aspect=1.3,
    palette=['#4c9be8', '#e07b54'],
    alpha=0.9,
)
g.set_axis_labels('Перцентильний ранг', 'Ознака')
g.legend.set_title('')
g._legend.set_bbox_to_anchor((1.01, 0.5))
g.figure.suptitle(
    'Порівняння взаємної інформації та важливості ознак\n(Autos dataset)',
    fontsize=13, fontweight='bold', y=1.01
)
plt.tight_layout()
out_path = os.path.join(script_dir, 'hw10_mi_vs_fi.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nГрафік збережено → {out_path}')

# ══════════════════════════════════════════════════════════════════════════════
# 7. АНАЛІЗ ТА ВИСНОВКИ
# ══════════════════════════════════════════════════════════════════════════════
# Знаходимо ознаки з найбільшим розривом між показниками
scores_ranked['delta'] = (
    scores_ranked['Feature Importance'] - scores_ranked['MI']
).abs()

top_divergent = scores_ranked['delta'].sort_values(ascending=False).head(5)
top_aligned   = scores_ranked['delta'].sort_values(ascending=True).head(5)

print('\n' + '='*60)
print('ВИСНОВКИ')
print('='*60)
print(f"""
1. Взаємна інформація (MI) та важливість ознак у RandomForest
   вимірюють «корисність» ознак по-різному:
   - MI оцінює статистичний зв'язок кожної ознаки з ціновою змінною
     незалежно від інших ознак.
   - Feature Importance оцінює реальний внесок ознаки в прогностичну
     точність моделі з урахуванням взаємодії між ознаками.

2. Ознаки з НАЙБІЛЬШИМ розривом між MI та Feature Importance:
{top_divergent.to_string()}

   Це ознаки, «корисність» яких суттєво переоцінена або недооцінена 
   показником MI порівняно з їхньою реальною роллю у моделі.

3. Ознаки, де обидва показники узгоджені:
{top_aligned.drop(columns='delta').to_string()}

4. Ключовий висновок: ознаки з низьким MI (наприклад, fuel_type,
   aspiration, engine_location) можуть мати значний вплив на модель,
   оскільки вони взаємодіють з іншими ознаками. І навпаки — ознаки
   з високим MI (city_mpg, highway_mpg) можуть бути менш важливими
   для моделі через мультиколінеарність з horsepower чи engine_size.
   
5. Метод rank(pct=True) дозволив уніфікувати обидва показники
   (різних масштабів) у єдину перцентильну шкалу [0, 1] для
   коректного візуального порівняння.
""")

print('Скрипт виконано успішно! ✅')
