import numpy as np

# Вспомогательная функция для добавления поля в структурированный массив
def add_field(array, name, values, dtype):
    old_dtype = array.dtype
    new_dtype = np.dtype(old_dtype.descr + [(name, dtype)])
    new_array = np.empty(array.shape, dtype=new_dtype)
    for n in old_dtype.names:
        new_array[n] = array[n]
    new_array[name] = values
    return new_array

# 1. Загрузка и подготовка типов
dtype = np.dtype([
    ('ts',      np.int32),
    ('elev_id', np.int16),
    ('floors',  np.int16),
    ('door_t',  np.float32),
    ('vib',     np.float32),
    ('load',    np.float32)
])

data = np.genfromtxt('data.csv', delimiter=',', dtype=dtype, skip_header=1)

n_rows = data.shape[0]
memory_bytes = data.nbytes
memory_mb = memory_bytes / (1024**2)
print(f'Количество строк: {n_rows}')
print(f'Объём памяти: {memory_bytes} байт ({memory_mb:.2f} МБ)')

float_fields = ['door_t', 'vib', 'load']
nan_count = 0
inf_count = 0
for field in float_fields:
    vals = data[field]
    nan_count += np.isnan(vals).sum()
    inf_count += np.isinf(vals).sum()
total_vals = n_rows * len(float_fields)
nan_pct = nan_count / total_vals * 100
inf_pct = inf_count / total_vals * 100
if nan_pct > 3 or inf_pct > 3:
    print(f'ПРЕДУПРЕЖДЕНИЕ: NaN: {nan_count} ({nan_pct:.2f}%), Inf: {inf_count} ({inf_pct:.2f}%)')
else:
    print(f'NaN: {nan_count}, Inf: {inf_count} (доля менее 3%)')

original_data = np.copy(data)

# 2. Векторизованная фильтрация и очистка
mask_floors_neg = data['floors'] < 0
mask_door_low   = data['door_t'] < 0.5
mask_load_high  = data['load'] > 100

total_anomalies = (mask_floors_neg | mask_door_low | mask_load_high).sum()
print(f'Строк с аномалиями: {total_anomalies} ({total_anomalies/n_rows*100:.2f}%)')

data['floors'] = np.clip(data['floors'], 0, None)
data['door_t'] = np.clip(data['door_t'], 0.5, None)
data['load']   = np.clip(data['load'], None, 100)

# 3. Группировка и нормализация
elev_ids = data['elev_id']
unique_ids, inverse, counts = np.unique(elev_ids, return_inverse=True, return_counts=True)
n_groups = len(unique_ids)
print(f'Количество групп (лифтов): {n_groups}')
print(f'Мощность групп (пример первых 5): {counts[:5]}')

mean_door = np.zeros(n_groups, dtype=np.float32)
max_floors = np.zeros(n_groups, dtype=np.float32)
group_stds = np.zeros(n_rows, dtype=np.float32)

for i in range(n_groups):
    mask = inverse == i
    group_vals = data['door_t'][mask]
    mean_door[i] = np.nanmean(group_vals) # игнорируем NaN
    max_floors[i] = data['floors'][mask].max()
    std_i = np.nanstd(group_vals) # игнорируем NaN
    if std_i == 0:
        std_i = 1.0
    group_stds[mask] = std_i

print(f'Среднее door_t (первые 5 групп): {mean_door[:5]}')
print(f'Макс. этаж (первые 5 групп): {max_floors[:5]}')

group_means_expanded = mean_door[inverse]
door_z = (data['door_t'] - group_means_expanded) / group_stds
data = add_field(data, 'door_z', door_z, np.float32)

# 4. Скользящее окно и разница
k = 50
door_t = data['door_t'].astype(np.float64)
cumsum = np.cumsum(np.insert(door_t, 0, 0))
moving_avg = (cumsum[k:] - cumsum[:-k]) / k
moving_avg_full = np.empty(n_rows, dtype=np.float32)
moving_avg_full[:k-1] = np.nan
moving_avg_full[k-1:] = moving_avg

vib_diff = np.diff(data['vib'])
vib_diff_field = np.zeros(n_rows, dtype=np.float32)
vib_diff_field[:-1] = vib_diff

data = add_field(data, 'moving_avg_door', moving_avg_full, np.float32)
data = add_field(data, 'vib_diff', vib_diff_field, np.float32)

# 5. Создание производных признаков (Feature Engineering)
# безопасное деление
load_per_floor = data['load'] / (data['floors'].astype(np.float32) + 1)
ratio_vib_load = data['vib'] / (data['load'] + 1e-8)

load_per_floor = np.where(np.isfinite(load_per_floor), load_per_floor, 0)
ratio_vib_load = np.where(np.isfinite(ratio_vib_load), ratio_vib_load, 0)

data = add_field(data, 'load_per_floor', load_per_floor, np.float32)
data = add_field(data, 'vib_load_ratio', ratio_vib_load, np.float32)

# 6. Условная агрегация по группам
condition = data['floors'] > 0
grouped_cond_mean = np.zeros(n_groups, dtype=np.float32)
grouped_cond_median = np.zeros(n_groups, dtype=np.float32)
grouped_cond_p90 = np.zeros(n_groups, dtype=np.float32)

for i in range(n_groups):
    mask_group = inverse == i
    mask_cond = mask_group & condition
    if mask_cond.any():
        door_vals = data['door_t'][mask_cond]
        grouped_cond_mean[i] = np.nanmean(door_vals)
        grouped_cond_median[i] = np.nanmedian(door_vals)
        grouped_cond_p90[i] = np.nanpercentile(door_vals, 90)
    else:
        grouped_cond_mean[i] = np.nan
        grouped_cond_median[i] = np.nan
        grouped_cond_p90[i] = np.nan

cond_stats = np.column_stack((unique_ids, grouped_cond_mean, grouped_cond_median))
print('Первые 5 строк условной агрегации (ID, среднее, медиана) при движении:')
print(cond_stats[:5])

# 7. Лаговые признаки и анализ временных сдвигов
lag = 1
door_lag = np.empty_like(data['door_t'])
door_lag[lag:] = data['door_t'][:-lag]
door_lag[:lag] = data['door_t'][:lag]

door_diff = data['door_t'] - door_lag

door_diff_no_nan = np.where(np.isnan(door_diff), 0, door_diff)
signs = np.sign(door_diff_no_nan)
sign_counts = np.bincount(signs.astype(np.int8) + 1, minlength=3)
total_signs = len(door_diff)
print(f'Распределение знаков разницы: упало={sign_counts[0]}, без изменений={sign_counts[1]}, выросло={sign_counts[2]}')
print(f'Доля выросло: {sign_counts[2]/total_signs*100:.2f}%, упало: {sign_counts[0]/total_signs*100:.2f}%')

# 8. Групповая робастная замена выбросов (IQR)
field_to_clean = 'vib'
replaced_count = np.zeros(n_groups, dtype=int)
total_replaced = 0

vib_clean = data[field_to_clean].copy()

for i in range(n_groups):
    mask = inverse == i
    group_vals = data[field_to_clean][mask]
    q1 = np.nanpercentile(group_vals, 25) # игнорируем NaN
    q3 = np.nanpercentile(group_vals, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    median = np.nanmedian(group_vals)
    outliers = (group_vals < lower) | (group_vals > upper)
    replaced_count[i] = outliers.sum()
    total_replaced += replaced_count[i]
    vib_clean[mask] = np.where(outliers, median, group_vals)

data[field_to_clean] = vib_clean
print(f'Заменено выбросов по группам (первые 5): {replaced_count[:5]}')
print(f'Общая доля изменённых записей: {total_replaced/n_rows*100:.2f}%')

# 9. Проверка согласованности и логической целостности
rule_mask = data['door_t'] > 10.0
violations = rule_mask.sum()
print(f'Нарушений правила door_t > 10: {violations} ({violations/n_rows*100:.2f}%)')

median_door = np.nanmedian(data['door_t'])
data['door_t'] = np.where(rule_mask, median_door, data['door_t'])

# 10. Частотный анализ и сжатие редких категорий
elev_values, elev_counts = np.unique(data['elev_id'], return_counts=True)
threshold = 0.01 * n_rows
rare_mask = elev_counts < threshold
rare_ids = elev_values[rare_mask]
print(f'Редких категорий (менее 1%): {len(rare_ids)}')

new_elev_cat = np.where(np.isin(data['elev_id'], rare_ids), 0, data['elev_id'])
data = add_field(data, 'elev_id_cat', new_elev_cat, np.int16)

print('Обработка завершена. Итоговый dtype:')
print(data.dtype)