#!/bin/bash

# Скрипт для запуска MLflow UI
echo "🌐 Запуск MLflow UI..."

cd /home/gun_wsl/GitHub/calf-enhance

# Проверка, не запущен ли уже MLflow UI
if pgrep -f "mlflow ui" > /dev/null; then
    echo "⚠️  MLflow UI уже запущен"
    echo "🌐 Доступен по адресу: http://localhost:5000"
    echo "❌ Для остановки: pkill -f 'mlflow ui'"
else
    echo "🚀 Запуск MLflow UI..."
    uv run mlflow ui --backend-store-uri file:///home/gun_wsl/GitHub/calf-enhance/run/mlruns --host 0.0.0.0 --port 5000
fi