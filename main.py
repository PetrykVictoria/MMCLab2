import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import sys
import io

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


data = {
    'x1': [2, 8, 10, 9, 11, 14, 9, 13, 19, 21, 7, 9, 2, 7, 10, 12, 31, 33, 34, 38],
    'x2': [6, 7, 9, 9, 11, 12, 7, 10, 11, 5, 10, 14, 5, 8, 10, 11, 31, 34, 35, 36],
    'x3': [1, 6, 8, 10, 3, 7, 12, 14, 17, 19, 7, 8, 17, 29, 31, 32, 16, 18, 19, 23],
    'y':  [75, 18, 28, 33, 138, 76, 91, 84, 200, 690, 49, 122, 340, 950, 965, 980, 550, 568, 600, 412]
}
df = pd.DataFrame(data)
n = len(df)
m_vars = 3 # кількість незалежних змінних (x1, x2, x3)
alpha = 0.05 # рівень значимості

print("=== 1. Перевірка на мультиколінеарність (Алгоритм Фаррара-Глобера) ===")
X_orig = df[['x1', 'x2', 'x3']].values

# Крок 1-2: Кореляційна матриця
r_matrix = np.corrcoef(X_orig, rowvar=False)
print("Кореляційна матриця r:")
print(np.round(r_matrix, 4))

# Крок 3: Перевірка для всього масиву (Критерій Пірсона)
det_r = np.linalg.det(r_matrix)
chi2_stat = -(n - 1 - (2 * m_vars + 5) / 6) * np.log(det_r)
chi2_crit = stats.chi2.ppf(1 - alpha, m_vars * (m_vars - 1) / 2)
print(f"\nВизначник матриці r: {det_r:.4f}")
print(f"Критерій Пірсона (chi^2): розрахований = {chi2_stat:.4f}, критичний = {chi2_crit:.4f}")
if chi2_stat > chi2_crit:
    print("Висновок: chi^2 > chi^2_кр, у масиві змінних ІСНУЄ мультиколінеарність.")
else:
    print("Висновок: chi^2 < chi^2_кр, мультиколінеарності немає.")

# Крок 4-5: Перевірка кожної змінної (Критерій Фішера)
C_matrix = np.linalg.inv(r_matrix)
print("\nМатриця C (обернена до r):")
print(np.round(C_matrix, 4))

F_crit = stats.f.ppf(1 - alpha, n - m_vars, m_vars - 1)
print(f"\nКритичне значення F-критерію: {F_crit:.4f}")
for i in range(m_vars):
    F_stat = (C_matrix[i, i] - 1) * ((n - m_vars) / (m_vars - 1))
    status = "мультиколінеарна" if F_stat > F_crit else "не мультиколінеарна"
    print(f"F-статистика для x{i+1}: {F_stat:.4f} -> Змінна {status}")

# Крок 6-7: Перевірка пар змінних (Критерій Стьюдента)
t_crit_fg = stats.t.ppf(1 - alpha/2, n - m_vars)
print(f"\nКритичне значення t-критерію (Фаррар-Глобер): {t_crit_fg:.4f}")
for i in range(m_vars):
    for j in range(i + 1, m_vars):
        r_partial = -C_matrix[i, j] / np.sqrt(C_matrix[i, i] * C_matrix[j, j])
        t_stat_fg = abs(r_partial) * np.sqrt(n - m_vars) / np.sqrt(1 - r_partial**2)
        status = "ІСНУЄ зв'язок" if t_stat_fg > t_crit_fg else "зв'язку немає"
        print(f"Пара x{i+1}-x{j+1}: r_частк = {r_partial:.4f}, t-стат = {t_stat_fg:.4f} -> {status}")


print("\n=== 2. Ідентифікація об'єкта (МНК) ===")
# Формування нових ознак згідно з формулою
df['f1'] = (df['x1'] - df['x2'])**2
df['f2'] = (df['x2'] - df['x3'])**2
df['f3'] = df['x3']
df['f0'] = 1 # Стовпець одиниць для b0

# Матриця плану X та вектор Y
X_model = df[['f0', 'f1', 'f2', 'f3']].values
Y = df['y'].values

# МНК: b = (X^T * X)^-1 * X^T * Y
X_T_X_inv = np.linalg.inv(X_model.T @ X_model)
b = X_T_X_inv @ X_model.T @ Y

print("Знайдені параметри моделі:")
print(f"b0 = {b[0]:.4f}")
print(f"b1 = {b[1]:.4f}")
print(f"b2 = {b[2]:.4f}")
print(f"b3 = {b[3]:.4f}")
print(f"Функція: y = {b[0]:.4f} + {b[1]:.4f}*(x1-x2)^2 + {b[2]:.4f}*(x2-x3)^2 + {b[3]:.4f}*x3")


print("\n=== 3. Таблиця спостережуваних та розрахованих значень ===")
Y_calc = X_model @ b
results_df = pd.DataFrame({
    'Спостереження (y)': Y,
    'Розраховані (y_calc)': Y_calc,
    'Похибка (e)': Y - Y_calc
})
print(results_df.round(2).to_string())


print("\n=== 4. Обчислення критерію найменших квадратів ===")
# Критерій найменших квадратів 
SSE = np.sum((Y - Y_calc)**2)
print(f"Критерій МНК (Сума квадратів похибок, Ф): {SSE:.4f}")


print("\n=== 6. Кореляційно-регресійний аналіз ===")
m_model = 3 # кількість незалежних параметрів (без b0)
Y_mean = np.mean(Y)

# 1) Коефіцієнт детермінації R^2
SST = np.sum((Y - Y_mean)**2) # Загальна сума квадратів
SSR = np.sum((Y_calc - Y_mean)**2) # Факторна сума квадратів
R_squared = 1 - (SSE / SST)
print(f"Коефіцієнт детермінації R^2: {R_squared:.4f}")

# 2) Індекс кореляції r
r_index = np.sqrt(R_squared)
print(f"Індекс кореляції r: {r_index:.4f}")
if r_index >= 0.9: relation = "дуже сильний"
elif r_index >= 0.7: relation = "сильний"
elif r_index >= 0.5: relation = "помітний"
elif r_index >= 0.3: relation = "помірний"
else: relation = "слабкий"
print(f"За шкалою Чеддока зв'язок оцінюється як: {relation}")

# 3) Адекватність моделі (F-критерій)
F_model_stat = (R_squared / m_model) / ((1 - R_squared) / (n - m_model - 1))
F_model_crit = stats.f.ppf(1 - alpha, m_model, n - m_model - 1)
print(f"\nКритерій Фішера (адекватність): розрахований = {F_model_stat:.4f}, критичний = {F_model_crit:.4f}")
if F_model_stat > F_model_crit:
    print("Висновок: F > F_kp, модель АДЕКВАТНА.")
else:
    print("Висновок: F < F_kp, модель неадекватна.")

# 4) Статистична значимість коефіцієнтів (t-критерій)
s_squared = SSE / (n - m_model - 1) # дисперсія залишків
S_b_squared = s_squared * np.diag(X_T_X_inv) # дисперсія коефіцієнтів
S_b = np.sqrt(S_b_squared) # похибка коефіцієнтів

t_crit_model = stats.t.ppf(1 - alpha/2, n - m_model - 1)
print(f"\nКритичне значення t-критерію для коефіцієнтів: {t_crit_model:.4f}")

for i in range(len(b)):
    t_stat_b = abs(b[i]) / S_b[i]
    status = "ЗНАЧИМИЙ" if t_stat_b > t_crit_model else "незначимий"
    ci_lower = b[i] - t_crit_model * S_b[i]
    ci_upper = b[i] + t_crit_model * S_b[i]
    print(f"Коефіцієнт b{i}: t-стат = {t_stat_b:.4f} -> {status}. Довірчий інтервал: [{ci_lower:.4f}; {ci_upper:.4f}]")



plt.figure(figsize=(10, 6))
plt.plot(range(1, n + 1), Y, marker='o', linestyle='-', color='blue', label='Спостережувані дані (y)')
plt.plot(range(1, n + 1), Y_calc, marker='x', linestyle='--', color='red', label='Розраховані дані (y_calc)')
plt.title('Порівняння спостережуваних та розрахованих значень')
plt.xlabel('Номер спостереження')
plt.ylabel('Значення вихідної змінної')
plt.xticks(range(1, n + 1))
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()