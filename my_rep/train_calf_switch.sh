#!/usr/bin/env bash
set -euo pipefail

# Универсальный запуск CALF SWITCH (run/train_calf_switch.py)
# Настройте значения ниже или переопределяйте из CLI (передаются в конец команды)
# Пример:
#   bash my_rep/train_calf_switch.sh --seed 23 --full-cycle-repeats 3 --arc-repeats 5 --no-with-circle-obstacle

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ========= ЗАПРОС СООБЩЕНИЯ О ЗАПУСКЕ =========
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📝 Введите описание/цель этого запуска тренировки (CALF SWITCH):"
echo "   (например: 'Тест поэпизодного переключения MPC/Actor')"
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
    
    # Ищем последнюю папку calf_arcs_XXX, calf_switch_XXX или td3_arcs_XXX
    LAST_MODEL_DIR=$(find "$TODAY_DIR" -maxdepth 1 -type d \( -name "calf_arcs_*" -o -name "calf_switch_*" -o -name "td3_arcs_*" \) -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    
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
BUFFER_SIZE=3000000
GAMMA=0.99
TAU=0.01 #0.005
BATCH_SIZE=512
POLICY_NOISE=0.2
EXPLORATION_NOISE=0.15
LEARNING_STARTS=50000
POLICY_FREQUENCY=2
NOISE_CLIP=0.5
ROLLING_AVG_WINDOW=20
MAX_EPISODE_STEPS=750

# asdf

# ========= ДУГИ =========
RO=2                   # базовая плотность точек на единицу длины (для верхней дуги)
DENSITY_GROWTH_FACTOR=3  # рост плотности при удалении от цели (1.0=равномерная, >1.0=растет)
RANDOMIZE_ARC_POINTS=true  # рандомизировать выбор точек из дуги (без повторов за arc_repeat)
ARC_REPEATS=1          # повторов каждой дуги
SPAWN_REPEATS=4        # повторов каждой точки спавна (с шумом)
FULL_CYCLE_REPEATS=2   # сколько полных проходов по всем дугам
WITH_CIRCLE_OBSTACLE=true
CIRCLE_RADIUS=0.65     # радиус круглого препятствия
SPAWN_NOISE_P=0.95     # вероятность попадания в радиус при добавлении шума к точке спавна
BAD_ZONE_SPAWN_PROBABILITY=1  # вероятность использования спавна в плохой зоне (0.0 = никогда, 1.0 = всегда)

# ========= СПАВН (РАНДОМИЗАЦИЯ) =========
SPAWN_RANDOM_ANGLE=false    # полностью случайный начальный угол
SPAWN_VELOCITY_STD=0.05    # стд для нормального распределения скоростей (среднее=0)
UNIFORM_SPAWN_PROB=0.4    # вероятность спавна в случайной точке (0.0 = только арки)

# ========= CALF-специфические =========
CALFQ_CRITIC_IMPROVEMENT_THRESHOLD=1000.05 # НЕ ИСПОЛЬЗУЕТСЯ В SWITCH, но оставим для совместимости args
CALFQ_P_RELAX_INIT=0.0 #0.01          # Начальный relax_prob (низкий = высокий fallback ~90%)
# Профиль фейдинга настраивается в функции fadeout_profile_function() в train_calf_switch.py

# ========= ВИДЕО =========
CAPTURE_VIDEO=false

# ========= МОДЕЛЬ/ОЦЕНКА =========
SAVE_MODEL=true
AUTO_EVAL=true
EVAL_EVERY=20000  # Первая eval сразу после LEARNING_STARTS, затем каждые EVAL_EVERY шагов
EVAL_AT_END=true
EVAL_GRID_SIZE=9           # размер сетки для TD3 eval (только нейронка)
EVAL_GRID_SIZE_CALF=4      # размер сетки для CALF eval (микс NN+MPC, меньше = быстрее)
EVAL_TIMEOUT=40

# ========= ВИЗУАЛИЗАЦИЯ / ТРЕКИНГ =========
VISIT_TRACKING_FREQUENCY=10              # Частота для тепловой карты visit_heatmap.png (каждые N шагов)
VISITED_STATES_TRACKING_FREQUENCY=20     # Частота для карты со стрелками visited_states_latest.png (каждые N шагов, меньше = больше стрелок)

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
  uv run -- python "$REPO_ROOT/run/train_calf_switch.py"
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
  --density-growth-factor "$DENSITY_GROWTH_FACTOR"
  --arc-repeats "$ARC_REPEATS"
  --spawn-repeats "$SPAWN_REPEATS"
  --full-cycle-repeats "$FULL_CYCLE_REPEATS"
  --circle-radius "$CIRCLE_RADIUS"
  --spawn-noise-p "$SPAWN_NOISE_P"
  --spawn-velocity-std "$SPAWN_VELOCITY_STD"
  --uniform-spawn-prob "$UNIFORM_SPAWN_PROB"
  # Reward weights
  --reward-goal-bonus 500
  --reward-time-penalty 1
  --reward-coef-y 0.05
  --reward-coef-x 0.05
  --reward-coef-vx 1.9
  --reward-coef-vy 1.9
  --reward-coef-omega 0.002
  --reward-bad-zone-penalty 50
  --eval-every "$EVAL_EVERY"
  --eval-grid-size "$EVAL_GRID_SIZE"
  --eval-grid-size-calf "$EVAL_GRID_SIZE_CALF"
  --eval-timeout "$EVAL_TIMEOUT"
  --calfq-critic-improvement-threshold "$CALFQ_CRITIC_IMPROVEMENT_THRESHOLD"
  --calfq-p-relax-init "$CALFQ_P_RELAX_INIT"
  --visit-tracking-frequency "$VISIT_TRACKING_FREQUENCY"
  --visited-states-tracking-frequency "$VISITED_STATES_TRACKING_FREQUENCY"
  --bad-zone-spawn-probability "$BAD_ZONE_SPAWN_PROBABILITY"
  --run-message "$RUN_MESSAGE"
)

# Булевы флаги Tyro в формате --flag / --no-flag
add_bool_flag capture-video "$CAPTURE_VIDEO"
add_bool_flag with-circle-obstacle "$WITH_CIRCLE_OBSTACLE"
add_bool_flag randomize-arc-points "$RANDOMIZE_ARC_POINTS"
add_bool_flag save-model "$SAVE_MODEL"
add_bool_flag auto-eval "$AUTO_EVAL"
add_bool_flag eval-at-end "$EVAL_AT_END"
add_bool_flag spawn-random-angle "$SPAWN_RANDOM_ANGLE"



# Переопределения/доп. флаги пользователя идут в конец и имеют приоритет
CMD+=( "$@" )

echo "🚀 Команда запуска: ${CMD[*]}"
"${CMD[@]}"

