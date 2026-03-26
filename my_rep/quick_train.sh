#!/bin/bash

# Быстрый запуск обучения с MLflow
echo "🚀 Быстрый запуск обучения подводного дрона"

cd /home/gun_wsl/GitHub/calf-enhance

# Остановка старых процессов MLflow
pkill -f "mlflow ui" || true
sleep 1

# Запуск MLflow UI в фоне
echo "📊 Запуск MLflow UI..."
nohup uv run mlflow ui --backend-store-uri file:///home/gun_wsl/GitHub/calf-enhance/run/mlruns --host 0.0.0.0 --port 5000 > mlflow_ui.log 2>&1 &

sleep 3
echo "📊 MLflow UI: http://localhost:5000"

# Создание уникального имени эксперимента
EXPERIMENT_NAME="quick_demo_$(date +%Y%m%d_%H%M%S)"

echo "🎯 Запуск обучения: $EXPERIMENT_NAME"

# Запуск обучения с базовыми параметрами
uv run python run/train_calf_enhance.py \
    --total-timesteps 50000 \
    --seed 42 \
    --capture-video \
    --mlflow.experiment-name "$EXPERIMENT_NAME" \
    --mlflow.run-name "${EXPERIMENT_NAME}_seed42"

echo "✅ Готово! Проверьте результаты в MLflow UI: http://localhost:5000"
echo "🎬 Видео: run/videos/${EXPERIMENT_NAME}_seed42/"