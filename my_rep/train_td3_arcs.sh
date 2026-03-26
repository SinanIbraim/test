#!/usr/bin/env bash
set -euo pipefail

# Универсальный запуск TD3 с дугами (train_td3_arcs.py)
# Настройте значения ниже или переопределяйте из CLI (передаются в конец команды)
# Пример:
#   bash my_rep/train_td3_arcs.sh --seed 2 --full-cycle-repeats 3 --arc-repeats 5 --eval-grid-size 15

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ========= ЗАПРОС СООБЩЕНИЯ О ЗАПУСКЕ =========
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📝 Введите описание/цель этого запуска тренировки:"
echo "   (например: 'Тестирую новые гиперпараметры для улучшения стабильности')"
echo "   💡 Подсказка: введите '-1' чтобы использовать сообщение из последней тренировки сегодня"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
read -p "➤ Сообщение: " RUN_MESSAGE

# Если введено -1, копируем сообщение из последней тренировки сегодня
if [[ "$RUN_MESSAGE" == "-1" ]]; then
    echo ""
    echo "🔍 Ищем последнюю тренировку сегодня..."
    
    # Получаем сегодняшнюю дату
    TODAY=$(date +%Y-%m-%d)
    TODAY_DIR="$REPO_ROOT/run/map_runs/$TODAY"
    
    if [[ ! -d "$TODAY_DIR" ]]; then
        echo "❌ Ошибка: Папка сегодняшних тренировок не найдена: $TODAY_DIR"
        echo "   Попробуйте ввести сообщение вручную."
        exit 1
    fi
    
    # Ищем последнюю папку calf_arcs_XXX или td3_arcs_XXX
    LAST_MODEL_DIR=$(find "$TODAY_DIR" -maxdepth 1 -type d \( -name "calf_arcs_*" -o -name "td3_arcs_*" \) -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    
    if [[ -z "$LAST_MODEL_DIR" ]]; then
        echo "❌ Ошибка: Не найдено тренировок сегодня в $TODAY_DIR"
        echo "   Попробуйте ввести сообщение вручную."
        exit 1
    fi
    
    # Ищем файл RUN_MESSAGE.md
    MESSAGE_FILE="$LAST_MODEL_DIR/RUN_MESSAGE.md"
    
    if [[ ! -f "$MESSAGE_FILE" ]]; then
        echo "❌ Ошибка: Файл сообщения не найден: $MESSAGE_FILE"
        echo "   Попробуйте ввести сообщение вручную."
        exit 1
    fi
    
    # Извлекаем текст сообщения (все строки после "## Описание")
    RUN_MESSAGE=$(sed -n '/^## Описание$/,$p' "$MESSAGE_FILE" | tail -n +2 | grep -v '^$' | head -1)
    
    if [[ -z "${RUN_MESSAGE// }" ]]; then
        echo "❌ Ошибка: Не удалось извлечь сообщение из $MESSAGE_FILE"
        echo "   Попробуйте ввести сообщение вручную."
        exit 1
    fi
    
    echo "✅ Скопировано сообщение из: $(basename "$LAST_MODEL_DIR")"
    echo "   📄 Сообщение: $RUN_MESSAGE"
fi

# Проверка, что сообщение не пустое
if [[ -z "${RUN_MESSAGE// }" ]]; then
    echo "❌ Ошибка: Сообщение не может быть пустым!"
    echo "   Тренировка не запущена."
    exit 1
fi

echo ""
echo "✅ Сообщение принято: $RUN_MESSAGE"
echo ""

# ========= БАЗОВЫЕ ПАРАМЕТРЫ =========
ENV_ID="UnderwaterDrone-v0"
SEED=23
TOTAL_TIMESTEPS=10000000   # 1e7
LEARNING_RATE=3e-4
BUFFER_SIZE=1000000
GAMMA=0.99
TAU=0.005
BATCH_SIZE=256
POLICY_NOISE=0.2
EXPLORATION_NOISE=0.1
LEARNING_STARTS=1
POLICY_FREQUENCY=2
NOISE_CLIP=0.5
ROLLING_AVG_WINDOW=20
MAX_EPISODE_STEPS=1500

# ========= ДУГИ =========
RO=3                 # плотность точек на единицу длины
ARC_REPEATS=2         # повторов каждой дуги
FULL_CYCLE_REPEATS=4   # сколько полных проходов по всем дугам
WITH_CIRCLE_OBSTACLE=true
CIRCLE_RADIUS=0.75   # радиус круглого препятствия

# ========= ВИДЕО/HEATMAP =========
CAPTURE_VIDEO=false
HEATMAP_ENABLE=false
HEATMAP_FREQUENCY=10
HEATMAP_RES_X=200
HEATMAP_RES_Y=150
HEATMAP_VIDEO_ONLY=true

# ========= МОДЕЛЬ/ОЦЕНКА =========
SAVE_MODEL=true
AUTO_EVAL=true
EVAL_EVERY=15000
EVAL_AT_END=true
EVAL_GRID_SIZE=8
EVAL_TIMEOUT=30

# ========= ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ =========
add_bool_flag() {
  # $1 = имя флага с дефисами (e.g. with-circle-obstacle), $2 = true/false
  if [[ "$2" == "true" ]]; then
    CMD+=(--"$1")
  else
    CMD+=(--no-"$1")
  fi
}

CMD=(
  uv run -- python "$REPO_ROOT/run/train_td3_arcs.py"
  --env-id "$ENV_ID"
  --seed "$SEED"
  --total-timesteps "$TOTAL_TIMESTEPS"
  --learning-rate "$LEARNING_RATE"
  --buffer-size "$BUFFER_SIZE"
  --gamma "$GAMMA"
  --tau "$TAU"
  --batch-size "$BATCH_SIZE"
  --policy-noise "$POLICY_NOISE"
  --exploration-noise "$EXPLORATION_NOISE"
  --learning-starts "$LEARNING_STARTS"
  --policy-frequency "$POLICY_FREQUENCY"
  --noise-clip "$NOISE_CLIP"
  --rolling-average-window "$ROLLING_AVG_WINDOW"
  --max-episode-steps "$MAX_EPISODE_STEPS"
  --ro "$RO"
  --arc-repeats "$ARC_REPEATS"
  --full-cycle-repeats "$FULL_CYCLE_REPEATS"
  --circle-radius "$CIRCLE_RADIUS"
  --eval-every "$EVAL_EVERY"
  --eval-grid-size "$EVAL_GRID_SIZE"
  --eval-timeout "$EVAL_TIMEOUT"
  --run-message "$RUN_MESSAGE"
)

# Булевы флаги Tyro в формате --flag / --no-flag
add_bool_flag capture-video "$CAPTURE_VIDEO"
add_bool_flag with-circle-obstacle "$WITH_CIRCLE_OBSTACLE"
add_bool_flag heatmap-enable "$HEATMAP_ENABLE"
add_bool_flag heatmap-video-only "$HEATMAP_VIDEO_ONLY"
add_bool_flag save-model "$SAVE_MODEL"
add_bool_flag auto-eval "$AUTO_EVAL"
add_bool_flag eval-at-end "$EVAL_AT_END"

# Дополнительные параметры heatmap
CMD+=( --heatmap-frequency "$HEATMAP_FREQUENCY" )
CMD+=( --heatmap-res-x "$HEATMAP_RES_X" )
CMD+=( --heatmap-res-y "$HEATMAP_RES_Y" )

# Переопределения/доп. флаги пользователя идут в конец и имеют приоритет
CMD+=( "$@" )

echo "🚀 Команда запуска: ${CMD[*]}"
"${CMD[@]}"



