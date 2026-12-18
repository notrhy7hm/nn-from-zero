# Makemore

Модель на PyTorch учится предсказывать следующий токен по именам из `names.txt` и генерирует новые. По умолчанию используется трансформер.

## Запуск

Из корня репозитория подготовьте окружение Python 3 для запуска на CPU.

```bash
python -m venv build/venv
source build/venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install tensorboard
cd 02-makemore
```

```bash
python makemore.py --work-dir ../build/makemore --num-workers 0 --max-steps 1001
python makemore.py --work-dir ../build/makemore --sample-only
```

Первый раз скрипт сохраняет веса в `build/makemore/model.pt` на шаге 500. Нумерация начинается с нуля, поэтому для сохранения нужно минимум 501 итерация. Без `--max-steps` обучение продолжается до нажатия Ctrl+C.
