# Micrograd

`engine.py` строит граф вычислений и находит градиенты методом backpropagation. В `nn.py` на его основе реализованы нейроны, слои и многослойный перцептрон.

## Запуск

Из корня репозитория выполните пример на Python 3.

```bash
cd 01-micrograd
python -c "from engine import Value; x = Value(3.0); y = x**2 + x; y.backward(); print(y.data, x.grad)"
```

Для функции `y = x² + x` при `x = 3` получим значение `12.0` и производную `7.0`.

## Тесты

Для сравнения результатов с PyTorch на CPU:

```bash
python -m venv ../build/venv
source ../build/venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install pytest
python -m pytest -q
```
