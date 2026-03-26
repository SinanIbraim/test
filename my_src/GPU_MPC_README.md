# GPU-ускорение для MPC

## 📌 Обзор

Добавлена поддержка GPU-ускорения для MPC контроллера через параметр `use_gpu`.

## 🚀 Использование

### Базовое использование

```python
from src.controller import UnderwaterDroneNominalController

# CPU режим (по умолчанию)
controller_cpu = UnderwaterDroneNominalController(use_gpu=False)

# GPU режим
controller_gpu = UnderwaterDroneNominalController(use_gpu=True)

# GPU режим с конкретным устройством
controller_gpu_custom = UnderwaterDroneNominalController(
    use_gpu=True,
    device="cuda:0"  # или "cpu"
)
```

### В evaluation скриптах

#### Через bash скрипт (рекомендуется):
```bash
# Включить GPU для MPC (в my_rep/eval_mix_simple.sh)
# ВАЖНО: Установите USE_GPU=true И MPC_N_SAMPLES=500+ для эффективного использования GPU
USE_GPU=true MPC_N_SAMPLES=500 bash my_rep/eval_mix_simple.sh

# Или отредактировать скрипт (строки 80-81):
# USE_GPU=true
# MPC_N_SAMPLES=500
```

#### Напрямую в Python коде:
```python
# eval_mix_simple.py
controller = UnderwaterDroneNominalController(
    seed=args.seed,
    obstacle_params=obstacle_params,
    use_gpu=True  # ← включить GPU
)
```

### В тренировке

```python
# train_calf_arcs.py
controller = UnderwaterDroneNominalController(
    seed=args.seed,
    obstacle_params=obstacle_params,
    use_gpu=False  # CPU по умолчанию (для стабильности)
)
```

## ⚙️ Параметры

| Параметр | Тип | По умолчанию | Описание |
|----------|-----|--------------|----------|
| `use_gpu` | bool | False | Включить GPU-ускорение |
| `device` | str | "cuda" | Устройство PyTorch ("cuda", "cpu", "cuda:0", etc.) |
| `n_samples` | int | 50 | Количество траекторий для симуляции |
| `horizon` | int | 5 | Длина горизонта планирования |

## 📊 Реальная производительность (измерено на RTX GPU)

| n_samples | CPU время | GPU время | Ускорение | Рекомендация |
|-----------|-----------|-----------|-----------|--------------|
| 50 | 1.74 мс | 2.04 мс | **0.85x** ❌ | Не использовать GPU |
| 100 | 3.40 мс | 2.03 мс | **1.67x** ⚠️ | Минимум для GPU |
| 500 | 17.05 мс | 2.09 мс | **8.16x** ✅ | Оптимально для GPU |
| 1000 | 33.97 мс | 2.12 мс | **16.0x** ✅ | Максимальное ускорение |

**Вывод**:
- GPU медленнее при n_samples < 100 из-за overhead
- Рекомендуется n_samples ≥ 500 для GPU
- Дефолтный n_samples=50 оптимален для CPU

## 🔧 Статус реализации

- ✅ Добавлен параметр `use_gpu` в SimpleMPC
- ✅ Добавлен параметр `use_gpu` в UnderwaterDroneNominalController
- ✅ Автоматическая проверка доступности PyTorch и CUDA
- ✅ Fallback на CPU если GPU недоступен
- ✅ **ГОТОВО**: Реализована GPU-версия `_get_action_gpu()`
  - ✅ Батчевая симуляция траекторий на PyTorch
  - ✅ GPU-версия динамики дрона
  - ✅ GPU-версия cost функции
  - ✅ Параллельная симуляция всех N траекторий на GPU

## ✅ Текущее поведение

При `use_gpu=True` используется полная GPU-реализация:
```
🚀 MPC GPU-ускорение включено (device=cuda)
```

Вся батчевая симуляция траекторий выполняется на GPU с использованием PyTorch.

## 🎯 Детали реализации GPU-версии

Реализация полностью завершена в `my_src/simple_mpc.py`:

1. **✅ PyTorch-версия динамики дрона**
   - Батчевая симуляция [N, H] траекторий
   - Векторизованные вычисления всех состояний параллельно
   - Полная физическая модель: тяга, сопротивление, гравитация, моменты

2. **✅ GPU cost функция**
   - Батчевое вычисление стоимости для всех состояний
   - Проверка препятствий (эллипс + круг) на GPU
   - Интегральная стоимость с учетом dt_plan

3. **✅ Оптимизация**
   - Минимизация CPU↔GPU копирований (только в начале и конце)
   - Все вычисления выполняются на GPU

## 💡 Реализованный код

```python
def _get_action_gpu(self, obs7: np.ndarray) -> np.ndarray:
    """GPU версия (параллельная симуляция всех траекторий)"""
    # Генерируем действия
    batch_actions = self.sample_actions()  # [N, H, 2]

    # Конвертируем в torch тензоры
    obs_t = torch.from_numpy(obs7).float().unsqueeze(0).to(self.device)
    obs_t = obs_t.repeat(self.n_samples, 1)  # [N, 7]
    actions_t = torch.from_numpy(batch_actions).float().to(self.device)

    # Батчевая симуляция на GPU
    costs = self._simulate_and_cost_batch_gpu(obs_t, actions_t)  # [N]

    # Находим лучшую траекторию
    best_idx = torch.argmin(costs).item()
    best_actions = batch_actions[best_idx]

    return best_actions[0].astype(np.float32)
```

## 🔗 Связанные файлы

- `my_src/simple_mpc.py` - базовый класс SimpleMPC
- `src/controller.py` - UnderwaterDroneNominalController
- `my_src/my_drone.py` - динамика дрона (Numba JIT)
- `run/eval_mix_simple.py` - evaluation скрипт
- `run/train_calf_arcs.py` - тренировочный скрипт
