#!/bin/bash

# Быстрый запуск обучения с MLflow и простым рендерингом
echo "🚀 Быстрый запуск обучения подводного дрона (простой рендеринг)"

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
EXPERIMENT_NAME="simple_render_demo_$(date +%Y%m%d_%H%M%S)"

echo "🎯 Запуск обучения с простым рендерингом: $EXPERIMENT_NAME"

# Модифицируем файл train_calf_enhance.py для использования render_style="simple"
echo "🔧 Временно модифицируем рендеринг на simple стиль..."

# Создаем резервную копию
cp run/train_calf_enhance.py run/train_calf_enhance_backup.py

# Заменяем gym.make для добавления render_style="simple"
# Проверяем, есть ли уже render_style
if ! grep -q "render_style=" run/train_calf_enhance.py; then
    sed -i '/env = gym\.make(/,/max_episode_steps=max_episode_steps,/ s/\(render_mode="rgb_array",\)/\1\n                render_style="simple",/' run/train_calf_enhance.py
    echo "🔧 Применена модификация: добавлен render_style='simple'"
else
    echo "⚠️  render_style уже присутствует, пропускаем модификацию"
fi

# Запуск обучения с простым рендерингом
uv run python run/train_calf_enhance.py \
    --total-timesteps 10000 \
    --seed 42 \
    --capture-video \
    --mlflow.experiment-name "$EXPERIMENT_NAME" \
    --mlflow.run-name "${EXPERIMENT_NAME}_seed42"

# Восстанавливаем оригинальный файл
echo "🔄 Восстанавливаем оригинальный рендеринг..."
cp run/train_calf_enhance_backup.py run/train_calf_enhance.py
rm run/train_calf_enhance_backup.py

echo "✅ Готово! Проверьте результаты в MLflow UI: http://localhost:5000"
echo "🎬 Видео с простым рендерингом: run/videos/${EXPERIMENT_NAME}_seed42/"
echo "🎨 Теперь у вас есть видео с белым фоном и простой графикой!"
echo ""
echo "🔍 Что изменилось:"
echo "   - render_mode остается 'rgb_array' (для RecordVideo)"
echo "   - добавлен render_style='simple' (для нашего кастомного стиля)"
echo "   - RecordVideo теперь будет записывать видео с простым рендерингом!"
