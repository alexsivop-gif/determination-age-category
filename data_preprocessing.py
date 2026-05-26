
import pandas as pd
import numpy as np

def metrics_processor_redused(X): # Функкция для создания дополнительных признаков
    X = X.copy()
    
    X['date_dt'] = pd.to_datetime(X['date'], errors='coerce')
    
    # Функция для заполнения пропусков модой (сначала по юзеру, если нет - по датасету)
    def fillna_with_mode(df, col, global_default):
        # Находим моду для каждого юзера
        user_modes = (
            df.groupby("user_id")[col]
            .apply(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
        )
        # Если у юзера нет данных, берем глобальную моду
        global_mode = (
            df[col].mode().iloc[0] if not df[col].mode().empty else global_default
        )
        user_modes = user_modes.fillna(global_mode)
        # Заполняем пропуски
        df[col] = df[col].fillna(df["user_id"].map(user_modes))
    
    # Заполняем пропуски модами
    fillna_with_mode (X, 'date_dt', pd.to_datetime('2025-11-13'))
    fillna_with_mode (X, 'website_category', 'Category 03')
    fillna_with_mode (X, 'daytime', 'день')
    
    # 1. Расчет среднего количества сессий и среднего количества уникальных категорий посещаемых сайтов на 1 активный день
    daily_user_stats = X.groupby(['user_id', 'date']).agg(categories_this_day=('website_category', 'nunique')).reset_index()

    user_features = daily_user_stats.groupby('user_id').agg(avg_categories_per_active_day=('categories_this_day', 'mean'))
    
    # 2. Считаем долю активных дней в общем периоде активности
  
    #3. заменяем дату на день недели
    X['day_of_week'] = X['date_dt'].dt.dayofweek+1
    X['day_of_week'] = X['day_of_week'].fillna(4).astype(int)
    X = X.drop(columns=['date'])
    
    #4. Создаем таблицу активности по категориям сайтов
    X_temp_1 = pd.crosstab(
    index=X['user_id'], 
    columns=X['website_category'], 
    normalize='index')
    X_temp_1.columns = [col for col in X_temp_1.columns]
        
    #5. Создаем таблицу активности по дням недели и времени суток
    X_temp_2 = pd.crosstab(
    index=X['user_id'], 
    columns=[X['day_of_week'], X['daytime']], 
    normalize='index')
    X_temp_2.columns = [f"day_{day}_{time}" for day, time in X_temp_2.columns]
       
    #6. Соединяем активности в одну таблицу
    X = X_temp_1.join([X_temp_2, user_features], how='inner')
    X = X.reset_index()
    
    #7. Защищаем датасет от отсутствия данных/лишних данных    
    X_FEATURES = ['user_id','Category 01', 'Category 02', 'Category 03', 'Category 04', 'Category 05', 'Category 06',
                      'Category 07', 'Category 08', 'Category 09', 'Category 10', 'Category 11', 'Category 12', 'Category 13',
                      'Category 14', 'Category 15', 'Category 16', 'Category 17', 'Category 18', 'Category 19', 'Category 20',
                      'day_1_вечер', 'day_1_день', 'day_1_ночь', 'day_1_утро', 'day_2_вечер', 'day_2_день', 'day_2_ночь',
                      'day_2_утро', 'day_3_вечер', 'day_3_день', 'day_3_ночь', 'day_3_утро', 'day_4_вечер', 'day_4_день',
                      'day_4_ночь', 'day_4_утро', 'day_5_вечер', 'day_5_день', 'day_5_ночь', 'day_5_утро', 'day_6_вечер',
                      'day_6_день', 'day_6_ночь', 'day_6_утро', 'day_7_вечер', 'day_7_день', 'day_7_ночь', 'day_7_утро',
                      'avg_categories_per_active_day']
    
    X = X.reindex(columns=X_FEATURES, fill_value=0)
    
    return X

def full_processor_ext(*dfs, main_processor_func=metrics_processor_redused): # Функция, формирующая единый датасет
    """
    1. Принимает на вход 5 датасетов (через позиционные аргументы).
    2. Удаляет полные дубликаты строк.
    3. Удаляет строки с пустыми user_id.
    4. Определяет датасет для metrics_processor по колонке 'session_id'.
    5. Передает его в metrics_processor и получает результат.
    6. Присоединяет к нему остальные 4 датасета по user_id.
    """
    # Проверяем, что передано ровно 5 датасетов
    if len(dfs) != 5:
        raise ValueError(f"Функция ожидает ровно 5 датасетов, передано: {len(dfs)}")
    
    cleaned_dfs = []
    target_df = None
    
    # Шаги 2 и 3: Очистка всех входящих датасетов
    for df in dfs:
        df_copy = df.copy()
        
        # Удаляем полные дубликаты строк
        df_copy = df_copy.drop_duplicates()
        
        # Удаляем строки, где user_id пустой (NaN)
        df_copy = df_copy.dropna(subset=['user_id'])
        
        # Шаг 4: Ищем целевой датасет по наличию 'session_id'
        if 'session_id' in df_copy.columns:
            target_df = df_copy
        else:
            cleaned_dfs.append(df_copy)
            
    # Проверка на случай, если датасет с сессиями не был найден
    if target_df is None:
        raise KeyError("Ни один из 5 датасетов не содержит обязательный столбец 'session_id'")

    # Шаг 5: Передаем целевой датасет в metrics_processor
    processed_main_df = main_processor_func(target_df)
    
    # Шагу 6
    # Ставим user_id в индекс у обработанного датасета
    processed_main_df = processed_main_df.set_index('user_id')
    
    # Ставим user_id в индекс у остальных 4 датасетов для быстрого слияния
    other_prepared_dfs = []
    for i, df in enumerate(cleaned_dfs):
        # На случай, если в остальных датасетах есть неполные дубликаты по user_id просто удаляем эти дубликаты
        df_unique_users = df.drop_duplicates(subset=['user_id']).set_index('user_id')
        other_prepared_dfs.append(df_unique_users)
        
    # Шаг 6: Присоединяем 4 остальных датасетов к основному в один шаг
    final_dataset = processed_main_df.join(other_prepared_dfs, how='left')
    
    # Шаг 7: Удаляем 'user_id
    final_dataset = final_dataset.reset_index()
    final_dataset = final_dataset.drop(columns='user_id')
      
    return final_dataset
