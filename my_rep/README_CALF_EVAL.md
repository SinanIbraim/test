# CALF Evaluation - Ручной запуск

Скрипт для ручного запуска CALF evaluation (Mixed Policy: Neural Network + MPC).

## Использование

```bash
bash my_rep/eval_calf_manual.sh <путь_к_папке_тренировки> [relax_prob]
```

### Параметры

- `<путь_к_папке_тренировки>` - папка с тренировкой (обязательно)
- `[relax_prob]` - вероятность relax (опционально, по умолчанию 0.5)

### Примеры

```bash
# С дефолтным relax_prob=0.5 (fallback ~50%)
bash my_rep/eval_calf_manual.sh run/map_runs/2025-11-12/calf_arcs_008_seed23

# С кастомным relax_prob=0.3 (fallback ~70%)
bash my_rep/eval_calf_manual.sh run/map_runs/2025-11-12/calf_arcs_008_seed23 0.3

# С низким fallback (relax_prob=0.9, fallback ~10%)
bash my_rep/eval_calf_manual.sh run/map_runs/2025-11-12/calf_arcs_008_seed23 0.9
```

## Структура результатов

Скрипт создает следующую структуру:

```
calf_arcs_XXX_seed23/
├── evals/                           # TD3 evaluations (только нейронка)
│   └── eval_001/
│       ├── trajectories.png
│       └── results.json
├── evals_calf/                      # CALF evaluations (NN + MPC) ← НОВОЕ
│   └── eval_calf_001/
│       ├── trajectories_calf.png
│       └── results.json
├── latest_trajectories_calf.png         # последний TD3 eval
└── latest_trajectories_calf_mixed.png   # последний CALF eval ← НОВОЕ
```

## Что делает скрипт

1. Находит модель в `latest_eval/model.pt`
2. Загружает конфигурацию из `train_config.json`
3. Запускает CALF evaluation на сетке 5×5 (25 точек)
4. Создает график траекторий с:
   - Q-value heatmap фоном (тепловая карта)
   - Траекториями (зеленые = успех, красные = неудача)
   - Точками старта для каждой траектории
   - Статистикой успеха и фактическим fallback rate
5. Сохраняет результаты в папку `evals_calf/`
6. Копирует последний график в корень как `latest_trajectories_calf_mixed.png`

## Параметры по умолчанию

- **Сетка**: 5×5 = 25 точек (~2 минуты)
- **Timeout**: 40 секунд на точку
- **Relax prob**: 0.5 (fallback ~50%)
- **Threshold**: 0.01 (порог улучшения Q)

## Отличия от TD3 evaluation

| Параметр | TD3 (только NN) | CALF (NN + MPC) |
|----------|-----------------|-----------------|
| Сетка    | 9×9 = 81 точка  | 5×5 = 25 точек  |
| Время    | ~3 минуты       | ~2 минуты       |
| Действия | 100% от нейронки | Микс: NN + MPC |
| Показывает | Чистая способность NN | Реальное поведение с fallback |

## Relax Probability

`relax_prob` контролирует вероятность принять действие нейронки без проверки Q:

- `0.1` → fallback ~90% (почти всё MPC)
- `0.3` → fallback ~70%
- `0.5` → fallback ~50% (по умолчанию)
- `0.7` → fallback ~30%
- `0.9` → fallback ~10% (почти всё NN)

Фактический fallback может отличаться, если Q-value улучшается!

## Стиль графика

- **Фон**: Q-value heatmap (синий = низкие Q, красный = высокие Q)
- **Успешные траектории**: Яркий зеленый (#00CC00), толще, более прозрачные
- **Неудачные траектории**: Бледный красный (#FF6666), тоньше, менее прозрачные
- **Точки старта**: Маленькие кружочки того же цвета
- **Заголовок**: Показывает Success rate и Fallback rate (ожидаемый vs фактический)

