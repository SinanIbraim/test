#!/bin/bash

# Скрипт для очистки поврежденных данных MLflow и перезапуска
echo "🧹 Очистка поврежденных данных MLflow и перезапуск"
echo "=================================================="

cd /home/gun_wsl/GitHub/calf-enhance

# Остановка всех процессов MLflow
echo "⏹️  Остановка MLflow процессов..."
pkill -f "mlflow ui" || true
sleep 2

# Резервное копирование текущих данных
echo "💾 Создание резервной копии..."
if [ -d "run/mlruns" ]; then
    mv run/mlruns run/mlruns_backup_$(date +%Y%m%d_%H%M%S)
    echo "✅ Резервная копия создана"
fi

# Создание чистой папки mlruns
echo "🆕 Создание чистой структуры MLflow..."
mkdir -p run/mlruns
mkdir -p run/mlruns/0
mkdir -p run/mlruns/.trash

# Создание базового meta.yaml для эксперимента по умолчанию
cat > run/mlruns/0/meta.yaml << EOF
artifact_location: file:///home/gun_wsl/GitHub/calf-enhance/run/mlruns/0
creation_time: $(date +%s)000
experiment_id: '0'
last_update_time: $(date +%s)000
lifecycle_stage: active
name: Default
EOF

echo "✅ Чистая структура MLflow создана"

# Запуск MLflow UI
echo "🌐 Запуск MLflow UI..."
nohup uv run mlflow ui --backend-store-uri file:///home/gun_wsl/GitHub/calf-enhance/run/mlruns --host 0.0.0.0 --port 5000 > mlflow_ui.log 2>&1 &

sleep 3

echo "✅ MLflow UI запущен на http://localhost:5000"
echo ""
echo "🚀 Теперь можно запускать обучение:"
echo "  cd /home/gun_wsl/GitHub/calf-enhance/my_rep"
echo "  ./quick_train.sh"
echo "  или"
echo "  ./run_training_with_mlflow.sh"
echo ""
echo "📋 Логи MLflow UI: tail -f ../mlflow_ui.log"
