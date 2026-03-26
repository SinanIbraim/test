#!/bin/bash

# Скрипт для мониторинга GPU во время обучения
echo "🖥️  Мониторинг GPU в реальном времени"
echo "====================================="

# Проверка наличия nvidia-smi
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ nvidia-smi не найден! Проверьте установку драйверов NVIDIA."
    exit 1
fi

# Проверка GPU
echo "🔍 Проверка доступных GPU:"
nvidia-smi --list-gpus

echo ""
echo "🚀 Запуск мониторинга GPU..."
echo "💡 Для выхода нажмите Ctrl+C"
echo ""

# Запуск мониторинга с обновлением каждую секунду
watch -n 1 -c 'nvidia-smi --query-gpu=timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv'
