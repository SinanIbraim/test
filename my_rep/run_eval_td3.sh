#!/usr/bin/env bash
set -euo pipefail

# Скрипт: запуск batch-оценки TD3 по большой сетке стартовых точек
# Использует run/eval_td3_batch.py
# Пример:
#   bash my_rep/run_eval_td3.sh run/map_runs/2025-09-17/td3_arcs_016_seed1 \
#     --grid 25x25 --timeout 60 --seed 123 --no-circle --no-fast

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ==== Значения по умолчанию ====
GRID_NX=25
GRID_NY=25
TIMEOUT=45.0
SEED=42
WITH_CIRCLE=1          # 1 = с круглым препятствием, 0 = без
FAST_MODE=0            # 1 = быстрый режим, 0 = полный
REDUCED_TIMEOUT=30.0   # таймаут для быстрого режима
EARLY_STOP=1           # 1 = ранняя остановка при успехе

usage() {
  cat <<'EOF'
Использование:
  bash my_rep/run_eval_td3.sh <путь_к_модели_или_папке> [опции]

Где <путь_к_модели_или_папке> — либо путь к файлу model.pt, либо к папке td3_arcs_XXX,
в которой находится model.pt.

Опции:
  --grid NxM              Размер сетки (например, 25x25)
  --grid-nx N             Число точек по X (по умолчанию 25)
  --grid-ny M             Число точек по Y (по умолчанию 25)
  --timeout SEC           Таймаут на точку в секундах (по умолчанию 45.0)
  --seed N                Random seed (по умолчанию 42)
  --circle                Включить круглое препятствие (по умолчанию включено)
  --no-circle             Выключить круглое препятствие
  --fast                  Включить быстрый режим (по умолчанию включен)
  --no-fast               Выключить быстрый режим
  --reduced-timeout SEC   Таймаут в быстром режиме (по умолчанию 30.0)
  --early-stop            Включить раннюю остановку при успехе (по умолчанию включено)
  --no-early-stop         Выключить раннюю остановку при успехе

Пример:
  bash my_rep/run_eval_td3.sh run/map_runs/2025-09-17/td3_arcs_016_seed1 \
    --grid 31x31 --timeout 60 --seed 123 --no-circle --no-fast
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

MODEL_ARG="$1"; shift || true

# Разбор опций
while [[ $# -gt 0 ]]; do
  case "$1" in
    --grid)
      IFS='x' read -r GRID_NX GRID_NY <<<"${2}"
      shift 2
      ;;
    --grid-nx)
      GRID_NX="${2}"; shift 2 ;;
    --grid-ny)
      GRID_NY="${2}"; shift 2 ;;
    --timeout)
      TIMEOUT="${2}"; shift 2 ;;
    --seed)
      SEED="${2}"; shift 2 ;;
    --circle)
      WITH_CIRCLE=1; shift ;;
    --no-circle)
      WITH_CIRCLE=0; shift ;;
    --fast)
      FAST_MODE=1; shift ;;
    --no-fast)
      FAST_MODE=0; shift ;;
    --reduced-timeout)
      REDUCED_TIMEOUT="${2}"; shift 2 ;;
    --early-stop)
      EARLY_STOP=1; shift ;;
    --no-early-stop)
      EARLY_STOP=0; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Неизвестный аргумент: $1" >&2
      usage
      exit 1
      ;;
  esac
done

# Определяем путь к model.pt
MODEL_PT=""
if [[ -d "$MODEL_ARG" ]]; then
  if [[ -f "$MODEL_ARG/model.pt" ]]; then
    MODEL_PT="$MODEL_ARG/model.pt"
  else
    echo "❌ В папке нет model.pt: $MODEL_ARG" >&2
    exit 1
  fi
elif [[ -f "$MODEL_ARG" ]]; then
  MODEL_PT="$MODEL_ARG"
else
  echo "❌ Не найден файл или папка: $MODEL_ARG" >&2
  exit 1
fi

echo "🧪 TD3 Batch Evaluation"
echo "   Модель: $MODEL_PT"
echo "   Сетка: ${GRID_NX}x${GRID_NY}"
echo "   Таймаут: $TIMEOUT с (быстрый режим: ${FAST_MODE}, reduced=$REDUCED_TIMEOUT)"
echo "   Seed: $SEED"
echo "   Круглое препятствие: $([[ $WITH_CIRCLE -eq 1 ]] && echo 'ДА' || echo 'НЕТ')"
echo "   Ранняя остановка: $([[ $EARLY_STOP -eq 1 ]] && echo 'ДА' || echo 'НЕТ')"

CMD=(
  uv run -- python "$REPO_ROOT/run/eval_td3_batch.py"
  --model-path "$MODEL_PT"
  --grid-nx "$GRID_NX"
  --grid-ny "$GRID_NY"
  --timeout "$TIMEOUT"
  --seed "$SEED"
  --reduced-timeout "$REDUCED_TIMEOUT"
)

if [[ $WITH_CIRCLE -eq 0 ]]; then
  CMD+=(--no-with-circle-obstacle)
fi
if [[ $FAST_MODE -eq 0 ]]; then
  CMD+=(--no-fast-mode)
fi
if [[ $EARLY_STOP -eq 0 ]]; then
  CMD+=(--no-early-stop-success)
fi

echo "🚀 Запуск: ${CMD[*]}"
"${CMD[@]}"

echo "🎉 Готово. Результаты и изображения сохранены в папке модели (evals/*, evals_img/*)."


