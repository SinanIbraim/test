#!/usr/bin/env bash
set -euo pipefail

# Скрипт для простого evaluation с миксом NN+MPC
# Использование: bash my_rep/eval_mix_simple.sh [путь_к_модели] [вероятность_MPC]
# Пример: bash my_rep/eval_mix_simple.sh run/map_runs/2025-11-12/calf_arcs_XXX 0.3
# GPU режим: USE_GPU=true bash my_rep/eval_mix_simple.sh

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

# Определяем путь к модели (поддерживаем несколько вариантов)
MODEL_PATH=""

# Вариант 1: model.pt в корне папки тренировки
if [ -f "$REPO_ROOT/$TRAIN_DIR/model.pt" ]; then
    MODEL_PATH="$REPO_ROOT/$TRAIN_DIR/model.pt"
    echo "✅ Найдена модель в корне: model.pt"
# Вариант 2: latest_eval/model.pt (через симлинк)
elif [ -L "$REPO_ROOT/$TRAIN_DIR/latest_eval" ] && [ -f "$REPO_ROOT/$TRAIN_DIR/latest_eval/model.pt" ]; then
    MODEL_PATH="$REPO_ROOT/$TRAIN_DIR/latest_eval/model.pt"
    echo "✅ Найдена модель в latest_eval: $(basename $(dirname $(readlink -f "$REPO_ROOT/$TRAIN_DIR/latest_eval")))/model.pt"
else
    echo "❌ Ошибка: Не найден model.pt ни в корне, ни в latest_eval"
    echo "   Искал:"
    echo "   - $REPO_ROOT/$TRAIN_DIR/model.pt"
    echo "   - $REPO_ROOT/$TRAIN_DIR/latest_eval/model.pt"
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

# Параметры evaluation
GRID_SIZE=9           # размер сетки (9x9 = 81 точка)
TIMEOUT=15            # таймаут в секундах
MPC_PROB=1          # вероятность использовать MPC (по умолчанию 50/50)
USE_GPU=true         # использовать GPU для MPC (по умолчанию CPU)
MPC_N_SAMPLES=1000    # количество траекторий для MPC (50=дефолт, рекомендуется 500+ для GPU)

# Переопределение MPC_PROB
# Может быть передан как второй аргумент (если был путь) или первый (при автопоиске)
if [ $# -eq 0 ]; then
    # Автопоиск без параметров - используем дефолт
    :
elif [ $# -eq 1 ]; then
    # Один аргумент - это либо путь, либо MPC_PROB
    # Если это число - значит MPC_PROB при автопоиске
    if [[ "$1" =~ ^[0-9]*\.?[0-9]+$ ]] && [[ ! -d "$REPO_ROOT/$TRAIN_DIR" ]]; then
        MPC_PROB="$1"
    fi
elif [ $# -ge 2 ]; then
    # Два аргумента - путь + MPC_PROB
    MPC_PROB="$2"
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔀 Запуск Simple Mix Evaluation (NN + MPC)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📁 Папка тренировки: $TRAIN_DIR"
echo "🤖 Модель: $(realpath --relative-to="$REPO_ROOT/$TRAIN_DIR" "$MODEL_PATH")"
echo "🎯 Сетка: ${GRID_SIZE}×${GRID_SIZE} точек"
echo "🎲 MPC prob: $MPC_PROB (TD3 ~$(python3 -c "print(f'{(1-$MPC_PROB)*100:.0f}')") %)"
echo "⚙️  MPC mode: $(if [ "$USE_GPU" = "true" ]; then echo "GPU"; else echo "CPU"; fi)"
echo "⏱️  Timeout: ${TIMEOUT}с"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Создаем временную ссылку на модель в корне папки тренировки
TEMP_MODEL="$REPO_ROOT/$TRAIN_DIR/temp_model_for_mix_eval.pt"
cp "$MODEL_PATH" "$TEMP_MODEL"

# Строим команду (указываем временную модель в корне)
CMD=(
    uv run -- python "$REPO_ROOT/run/eval_mix_simple.py"
    --model-path "$TEMP_MODEL"
    --grid-nx "$GRID_SIZE"
    --grid-ny "$GRID_SIZE"
    --timeout "$TIMEOUT"
    --circle-radius "$CIRCLE_RADIUS"
    --mpc-prob "$MPC_PROB"
)

# Добавляем флаг препятствия
if [ "$WITH_CIRCLE" = "True" ] || [ "$WITH_CIRCLE" = "true" ]; then
    CMD+=(--with-circle-obstacle)
else
    CMD+=(--no-with-circle-obstacle)
fi

# Добавляем флаг GPU
if [ "$USE_GPU" = "true" ]; then
    CMD+=(--use-gpu)
fi

# Добавляем количество сэмплов для MPC
if [ -n "$MPC_N_SAMPLES" ]; then
    CMD+=(--mpc-n-samples "$MPC_N_SAMPLES")
fi

echo ""
echo "🚀 Запуск evaluation..."
echo ""

# Запускаем
"${CMD[@]}"

# Удаляем временный файл
rm -f "$TEMP_MODEL"

echo ""
echo "✅ Simple Mix Evaluation завершен!"
echo "📂 Результаты сохранены в: $TRAIN_DIR"
