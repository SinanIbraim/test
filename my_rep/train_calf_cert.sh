#!/usr/bin/env bash
set -euo pipefail

# Универсальный запуск CALF CERT (run/train_calf_cert.py)
# Этот скрипт использует Barrier Certificate Loss для обучения критика
# Настройте значения ниже или переопределяйте из CLI

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ========= ЗАПРОС СООБЩЕНИЯ О ЗАПУСКЕ =========
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📝 Введите описание/цель этого запуска тренировки (CALF CERT):"
echo "   (например: 'Тест Barrier Loss с весом 1.0')"
echo "   💡 Подсказка: введите '-1' чтобы использовать сообщение из последней тренировки сегодня"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
read -p "➤ Сообщение: " RUN_MESSAGE

# Если введено -1, копируем сообщение из последней тренировки сегодня
if [[ "$RUN_MESSAGE" == "-1" ]]; then
    echo ""
    echo "🔍 Ищем последнюю тренировку сегодня..."
    TODAY=$(date +%Y-%m-%d)
    TODAY_DIR="$REPO_ROOT/run/map_runs/$TODAY"
    if [[ ! -d "$TODAY_DIR" ]]; then
        echo "❌ Ошибка: Папка сегодняшних тренировок не найдена: $TODAY_DIR"
        exit 1
    fi
    LAST_MODEL_DIR=$(find "$TODAY_DIR" -maxdepth 1 -type d \( -name "calf_*" -o -name "td3_*" \) -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    if [[ -z "$LAST_MODEL_DIR" ]]; then
        echo "❌ Ошибка: Не найдено тренировок сегодня"
        exit 1
    fi
    MESSAGE_FILE="$LAST_MODEL_DIR/RUN_MESSAGE.md"
    if [[ ! -f "$MESSAGE_FILE" ]]; then
        echo "❌ Ошибка: Файл сообщения не найден"
        exit 1
    fi
    RUN_MESSAGE=$(sed -n '/^## Описание$/,$p' "$MESSAGE_FILE" | tail -n +2 | grep -v '^$' | head -1)
    echo "✅ Скопировано сообщение из: $(basename "$LAST_MODEL_DIR")"
    echo "   📄 Сообщение: $RUN_MESSAGE"
fi

if [[ -z "${RUN_MESSAGE// }" ]]; then
    echo "❌ Ошибка: Сообщение не может быть пустым!"
    exit 1
fi

echo ""
echo "✅ Сообщение принято: $RUN_MESSAGE"
echo ""

# ========= БАЗОВЫЕ ПАРАМЕТРЫ =========
ENV_ID="UnderwaterDrone-v0"
SEED=23
TOTAL_TIMESTEPS=10000000
LEARNING_RATE=3e-4
BUFFER_SIZE=3000000
GAMMA=0.99
TAU=0.005
BATCH_SIZE=512
POLICY_NOISE=0.2
EXPLORATION_NOISE=0.15
LEARNING_STARTS=5000
POLICY_FREQUENCY=2
NOISE_CLIP=0.5
ROLLING_AVG_WINDOW=20
MAX_EPISODE_STEPS=750

# ========= ДУГИ =========
RO=2
DENSITY_GROWTH_FACTOR=3
RANDOMIZE_ARC_POINTS=true
ARC_REPEATS=1
SPAWN_REPEATS=4
FULL_CYCLE_REPEATS=2
WITH_CIRCLE_OBSTACLE=true
CIRCLE_RADIUS=0.65
SPAWN_NOISE_P=0.95
BAD_ZONE_SPAWN_PROBABILITY=1

# ========= СПАВН (РАНДОМИЗАЦИЯ) =========
SPAWN_RANDOM_ANGLE=false
SPAWN_VELOCITY_STD=0.05
UNIFORM_SPAWN_PROB=0.4

# ========= CALF-специфические =========
CALFQ_CRITIC_IMPROVEMENT_THRESHOLD=1000.05
CALFQ_P_RELAX_INIT=0.0

# ========= ВИДЕО =========
CAPTURE_VIDEO=false

# ========= МОДЕЛЬ/ОЦЕНКА =========
SAVE_MODEL=true
AUTO_EVAL=true
EVAL_EVERY=20000
EVAL_AT_END=true
EVAL_GRID_SIZE=9
EVAL_GRID_SIZE_CALF=4
EVAL_TIMEOUT=40

# ========= ВИЗУАЛИЗАЦИЯ / ТРЕКИНГ =========
VISIT_TRACKING_FREQUENCY=10
VISITED_STATES_TRACKING_FREQUENCY=20

add_bool_flag() {
  if [[ "$2" == "true" ]]; then
    CMD+=(--"$1")
  else
    CMD+=(--no-"$1")
  fi
}

CMD=(
  uv run -- python "$REPO_ROOT/run/train_calf_cert.py"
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
  
  # Barrier Certificate Params
  # barrier_margin должен быть пропорционален масштабу Q-функции
  # Для Q ~ 50000, награды ~ -5000: рекомендуемое значение 10000-20000
  # Увеличен вес до 5.0 чтобы барьерный лосс имел больше влияния на градиенты
  --barrier-loss-weight 100.0
  --barrier-margin 10000.0
  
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

add_bool_flag capture-video "$CAPTURE_VIDEO"
add_bool_flag with-circle-obstacle "$WITH_CIRCLE_OBSTACLE"
add_bool_flag randomize-arc-points "$RANDOMIZE_ARC_POINTS"
add_bool_flag save-model "$SAVE_MODEL"
add_bool_flag auto-eval "$AUTO_EVAL"
add_bool_flag eval-at-end "$EVAL_AT_END"
add_bool_flag spawn-random-angle "$SPAWN_RANDOM_ANGLE"

CMD+=( "$@" )

echo "🚀 Команда запуска: ${CMD[*]}"
"${CMD[@]}"

