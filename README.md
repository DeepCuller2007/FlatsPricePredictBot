# FlatsPriceRpedBot

Telegram-бот оценивает рыночную стоимость квартиры по CatBoost-модели. Бот собирает данные по шагам, геокодирует адрес квартиры и метро через Яндекс Геокодер, рассчитывает геопризнаки и производные признаки, затем возвращает прогноз цены и цену за квадратный метр.

## Структура

```text
bot.py
config.py
requirements.txt
model/
  second_test_catboost.cbm
  second_test_artifacts.pkl
ml/
  features.py
  geocoding.py
  geo_features.py
  predict.py
handlers/
  start.py
  estimate.py
```

## Быстрый запуск

Текущий `.venv`, созданный PyCharm, ссылается на Python 3.14 и на этой машине сейчас не запускается. Для CatBoost лучше создать окружение на Python 3.11 или 3.12.

```powershell
cd C:\Users\AlexOrlov\PycharmProjects\FlatsPriceRpedBot
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python bot.py
```

Если `py -3.12` не найден, установите Python 3.12 и пересоздайте `.venv` в PyCharm через Settings -> Project -> Python Interpreter.

## Переменные окружения

Файл `.env` уже создан локально. Он не должен попадать в git.

```env
TELEGRAM_BOT_TOKEN=...
YANDEX_GEOCODER_API_KEY=...
MODEL_PATH=model/second_test_catboost.cbm
ARTIFACTS_PATH=model/second_test_artifacts.pkl
```

## Как работает оценка

1. Пользователь нажимает `Оценить квартиру`.
2. Бот по шагам собирает понятные параметры квартиры.
3. Адрес квартиры и метро геокодируются через Яндекс API.
4. Рассчитываются расстояния до метро, центра Москвы, Садового кольца, ТТК и МКАД.
5. Добавляются производные признаки и target encoding из `second_test_artifacts.pkl`.
6. CatBoost предсказывает `log1p(price_rub)`, затем код делает `expm1` и возвращает цену.
