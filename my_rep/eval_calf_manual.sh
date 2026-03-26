#!/usr/bin/env bash
set -euo pipefail

# Скрипт для ручного запуска CALF evaluation (микс NN + MPC)
# Использование: bash my_rep/eval_calf_manual.sh run/map_runs/2025-11-12/calf_arcs_XXX_seedYY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Определяем папку тренировки
if [ $# -eq 0 ]; then
    echo "🔍 Ищем последнюю тренировку..."
    
    # Находим последнюю дату
    LATEST_DATE=$(ls -1 "$REPO_ROOT/run/map_runs/" | grep -E "^[0-9]{4}-[0-9]{2}-[0-9]{2}" | sort -r | head -1)
    
    if [ -z "$LATEST_DATE" ]; then
        echo "❌ Ошибка: Не найдено папок с тренировками в run/map_runs/"
        exit 1
    fi
    
    # Находим последнюю calf_arcs в этой дате
    LATEST_TRAIN=$(find "$REPO_ROOT/run/map_runs/$LATEST_DATE" -maxdepth 1 -type d -name "calf_arcs_*_seed*" -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    
    if [ -z "$LATEST_TRAIN" ]; then
        echo "❌ Ошибка: Не найдено тренировок calf_arcs в $LATEST_DATE"
        exit 1
    fi
    
    # Преобразуем в относительный путь
    TRAIN_DIR=$(realpath --relative-to="$REPO_ROOT" "$LATEST_TRAIN")
    echo "✅ Найдена последняя тренировка: $TRAIN_DIR"
else
    TRAIN_DIR="$1"
fi

# Проверка существования папки
if [ ! -d "$REPO_ROOT/$TRAIN_DIR" ]; then
    echo "❌ Ошибка: Папка не найдена: $TRAIN_DIR"
    exit 1
fi

# Ищем latest_eval
LATEST_EVAL="$REPO_ROOT/$TRAIN_DIR/latest_eval"
if [ ! -L "$LATEST_EVAL" ]; then
    echo "❌ Ошибка: Не найден latest_eval в $TRAIN_DIR"
    exit 1
fi

# Получаем путь к модели
MODEL_PATH="$LATEST_EVAL/model.pt"
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Ошибка: Не найден model.pt в latest_eval"
    exit 1
fi

# Читаем конфигурацию из train_config.json
CONFIG_FILE="$REPO_ROOT/$TRAIN_DIR/train_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "⚠️  Предупреждение: train_config.json не найден, используем значения по умолчанию"
    WITH_CIRCLE=true
    CIRCLE_RADIUS=0.75
else
    # Извлекаем параметры из JSON
    WITH_CIRCLE=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['args']['with_circle_obstacle'])" 2>/dev/null || echo "true")
    CIRCLE_RADIUS=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['args']['circle_radius'])" 2>/dev/null || echo "0.75")
fi

# Параметры CALF evaluation
GRID_SIZE=9           # размер сетки (5x5 = 25 точек)
TIMEOUT=5            # таймаут в секундах
RELAX_PROB=0.0        # вероятность relax (дефолт)
THRESHOLD=0.01        # порог улучшения Q

# Переопределение relax_prob
# Может быть передан как второй аргумент (если был путь) или первый (при автопоиске)
if [ $# -eq 0 ]; then
    # Автопоиск без параметров - используем дефолт
    :
elif [ $# -eq 1 ]; then
    # Один аргумент - это либо путь, либо relax_prob
    # Если это число - значит relax_prob при автопоиске
    if [[ "$1" =~ ^[0-9]*\.?[0-9]+$ ]] && [[ ! -d "$REPO_ROOT/$TRAIN_DIR" ]]; then
        RELAX_PROB="$1"
    fi
elif [ $# -ge 2 ]; then
    # Два аргумента - путь + relax_prob
    RELAX_PROB="$2"
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔀 Запуск CALF Evaluation (Mixed Policy: NN + MPC)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📁 Папка тренировки: $TRAIN_DIR"
echo "🤖 Модель: $(basename $(dirname $MODEL_PATH))/model.pt"
echo "🎯 Сетка: ${GRID_SIZE}×${GRID_SIZE} (${GRID_SIZE}×${GRID_SIZE} точек)"
echo "🔀 Relax prob: $RELAX_PROB (fallback ~$(python3 -c "print(f'{(1-$RELAX_PROB)*100:.0f}')") %)"
echo "⏱️  Timeout: ${TIMEOUT}с"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Создаем временную ссылку на модель в корне папки тренировки
TEMP_MODEL="$REPO_ROOT/$TRAIN_DIR/temp_model_for_calf_eval.pt"
cp "$MODEL_PATH" "$TEMP_MODEL"

# Строим команду (указываем временную модель в корне)
CMD=(
    uv run -- python "$REPO_ROOT/run/eval_calf_batch.py"
    --model-path "$TEMP_MODEL"
    --grid-nx "$GRID_SIZE"
    --grid-ny "$GRID_SIZE"
    --timeout "$TIMEOUT"
    --circle-radius "$CIRCLE_RADIUS"
    --relax-prob "$RELAX_PROB"
    --critic-improvement-threshold "$THRESHOLD"
)

# Добавляем флаг препятствия
if [ "$WITH_CIRCLE" = "True" ] || [ "$WITH_CIRCLE" = "true" ]; then
    CMD+=(--with-circle-obstacle)
else
    CMD+=(--no-with-circle-obstacle)
fi

echo ""
echo "🚀 Запуск evaluation..."
echo ""

# Запускаем
"${CMD[@]}"

# Удаляем временный файл
rm -f "$TEMP_MODEL"

echo ""
echo "✅ CALF Evaluation завершен!"
echo "📂 Результаты сохранены в: $TRAIN_DIR"

