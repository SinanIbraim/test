#!/bin/bash

# Скрипт для запуска обучения подводного дрона с MLflow мониторингом
# Автор: AI Assistant
# Использование: ./run_training_with_mlflow.sh [ARGS]

set -e  # Остановка при любой ошибке

# Цвета для вывода
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}🤖 Запуск обучения подводного дрона с MLflow мониторингом${NC}"
echo "=================================================="

# Переход в директорию проекта
cd /home/gun_wsl/GitHub/calf-enhance

# Проверка наличия виртуального окружения
if [ ! -d ".venv" ]; then
    echo -e "${RED}❌ Виртуальное окружение не найдено!${NC}"
    echo -e "${YELLOW}Запустите: uv sync${NC}"
    exit 1
fi

# Проверка наличия uv
if ! command -v uv &> /dev/null; then
    echo -e "${RED}❌ uv не установлен!${NC}"
    echo -e "${YELLOW}Установите uv: curl -LsSf https://astral.sh/uv/install.sh | sh${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Проверки пройдены${NC}"

# Параметры по умолчанию
TOTAL_TIMESTEPS=100000
SEED=42
CAPTURE_VIDEO=false # По умолчанию видео выключено
LEARNING_RATE=0.0003
EXPLORATION_NOISE=0.2
MAX_EPISODE_STEPS=1500
RENDER_STYLE="default" # По умолчанию оригинальный стиль

# Парсинг именованных аргументов
while [[ $# -gt 0 ]]; do
  case "$1" in
    --total-timesteps)
      TOTAL_TIMESTEPS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --learning-rate)
      LEARNING_RATE="$2"
      shift 2
      ;;
    --exploration-noise)
      EXPLORATION_NOISE="$2"
      shift 2
      ;;
    --max-episode-steps)
      MAX_EPISODE_STEPS="$2"
      shift 2
      ;;
    --capture-video)
      CAPTURE_VIDEO="true"
      shift 1
      ;;
    --render-style)
      RENDER_STYLE="$2"
      shift 2
      ;;
    *)
      echo "Неизвестный параметр: $1"
      exit 1
      ;;
  esac
done


echo -e "${BLUE}📊 Параметры обучения:${NC}"
echo "  • Общие шаги: $TOTAL_TIMESTEPS"
echo "  • Seed: $SEED"
echo "  • Запись видео: $CAPTURE_VIDEO"
echo "  • Learning rate: $LEARNING_RATE"
echo "  • Шум исследования: $EXPLORATION_NOISE"
echo "  • Макс. шагов в эпизоде: $MAX_EPISODE_STEPS"
echo "  • Стиль рендеринга: $RENDER_STYLE"
echo ""

# Запуск MLflow UI в фоне (если еще не запущен)
echo -e "${BLUE}🌐 Проверка MLflow UI...${NC}"
if ! pgrep -f "mlflow ui" > /dev/null; then
    echo -e "${YELLOW}Запуск MLflow UI...${NC}"
    nohup uv run mlflow ui --backend-store-uri file:///home/gun_wsl/GitHub/calf-enhance/run/mlruns --host 0.0.0.0 --port 5000 > mlflow_ui.log 2>&1 &
    echo -e "${GREEN}✅ MLflow UI запущен на http://localhost:5000${NC}"
    sleep 3
else
    echo -e "${GREEN}✅ MLflow UI уже запущен${NC}"
fi

# Создание уникального имени эксперимента
EXPERIMENT_NAME="calf_enhance_$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${EXPERIMENT_NAME}__seed_${SEED}"

echo -e "${BLUE}🚀 Запуск обучения...${NC}"
echo "  • Имя эксперимента: $EXPERIMENT_NAME"
echo "  • Имя запуска: $RUN_NAME"
echo ""

# Применяем render_style если он отличается от default
if [ "$RENDER_STYLE" != "default" ]; then
    echo -e "${YELLOW}🎨 Применяем стиль рендеринга: $RENDER_STYLE${NC}"
    
    # Создаем резервную копию
    cp run/train_calf_enhance.py run/train_calf_enhance_backup.py
    
    # Модифицируем gym.make для добавления render_style
    if [ "$RENDER_STYLE" = "simple" ]; then
        # Проверяем, есть ли уже render_style
        if ! grep -q "render_style=" run/train_calf_enhance.py; then
            sed -i '/env = gym\.make(/,/max_episode_steps=max_episode_steps,/ s/\(render_mode="rgb_array",\)/\1\n                render_style="simple",/' run/train_calf_enhance.py
            echo -e "${GREEN}✅ Применен простой стиль рендеринга${NC}"
        else
            echo -e "${YELLOW}⚠️  render_style уже присутствует, пропускаем модификацию${NC}"
        fi
    elif [ "$RENDER_STYLE" = "heatmap" ]; then
        # Проверяем, есть ли уже render_style
        if ! grep -q "render_style=" run/train_calf_enhance.py; then
            sed -i '/env = gym\.make(/,/max_episode_steps=max_episode_steps,/ s/\(render_mode="rgb_array",\)/\1\n                render_style="heatmap",/' run/train_calf_enhance.py
            echo -e "${GREEN}✅ Применен heatmap стиль рендеринга${NC}"
        else
            echo -e "${YELLOW}⚠️  render_style уже присутствует, пропускаем модификацию${NC}"
        fi
    fi
fi

echo ""

# Команда запуска обучения
TRAINING_CMD="uv run python run/train_calf_enhance.py \
    --total-timesteps $TOTAL_TIMESTEPS \
    --seed $SEED \
    --learning-rate $LEARNING_RATE \
    --exploration-noise $EXPLORATION_NOISE \
    --max-episode-steps $MAX_EPISODE_STEPS \
    --mlflow.experiment-name $EXPERIMENT_NAME \
    --mlflow.run-name $RUN_NAME"

if [ "$CAPTURE_VIDEO" = "true" ]; then
    TRAINING_CMD="$TRAINING_CMD --capture-video"
fi

echo -e "${YELLOW}Выполняемая команда:${NC}"
echo "$TRAINING_CMD"
echo ""

# Запуск обучения
eval $TRAINING_CMD

echo ""

# Восстанавливаем оригинальный файл если применяли render_style
if [ "$RENDER_STYLE" != "default" ]; then
    echo -e "${YELLOW}🔄 Восстанавливаем оригинальный рендеринг...${NC}"
    cp run/train_calf_enhance_backup.py run/train_calf_enhance.py
    rm run/train_calf_enhance_backup.py
    echo -e "${GREEN}✅ Оригинальный рендеринг восстановлен${NC}"
fi

echo ""
echo -e "${GREEN}🎉 Обучение завершено!${NC}"
echo -e "${BLUE}📊 Результаты доступны в MLflow UI: http://localhost:5000${NC}"
echo -e "${BLUE}🎬 Видео (если включено): run/videos/$RUN_NAME/${NC}"

# Показываем информацию о стиле рендеринга
if [ "$RENDER_STYLE" != "default" ]; then
    echo -e "${BLUE}🎨 Видео записано в стиле: $RENDER_STYLE${NC}"
fi

echo ""
echo -e "${YELLOW}💡 Полезные команды:${NC}"
echo "  • Просмотр логов MLflow UI: tail -f mlflow_ui.log"
echo "  • Остановка MLflow UI: pkill -f 'mlflow ui'"
echo "  • Просмотр всех экспериментов: ls -la run/mlruns/"
echo ""
echo -e "${YELLOW}🎨 Доступные стили рендеринга:${NC}"
echo "  • --render-style default  : Оригинальный подводный стиль (по умолчанию)"
echo "  • --render-style simple  : Простой белый фон, контуры препятствий"
echo "  • --render-style heatmap : Простой стиль + Q-функция (в разработке)"
