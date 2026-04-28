# FlatsPricePredictBot

Telegram bot for estimating apartment prices in Moscow with a pre-trained CatBoost model.

The bot asks the user for apartment details step by step, geocodes the apartment address and nearest metro station with Yandex Geocoder, builds model features, runs inference, and returns an estimated market price with a +/-10% range.

## Features

- Interactive Telegram flow with one question per step.
- Yandex Geocoder integration for apartment and metro coordinates.
- Automatic geo features:
  - distance to metro;
  - distance to Moscow center;
  - approximate distance to Garden Ring, Third Ring Road, and MKAD;
  - approximate inside-ring flags.
- Derived apartment features:
  - `log_area_m2`;
  - `floor_ratio`;
  - `rooms_per_m2`;
  - `area_per_room`;
  - `building_age`;
  - text length features.
- PCA features from bundled embedding artifacts:
  - source embedding columns are combined;
  - `final_pca` from artifacts is applied;
  - raw embedding columns are not sent to CatBoost.
- Target encoding from the bundled artifacts file.
- CatBoost model inference for `log1p(price_rub)`.

## Project Structure

```text
.
|-- bot.py
|-- config.py
|-- requirements.txt
|-- .env.example
|-- handlers/
|   |-- start.py
|   `-- estimate.py
|-- ml/
|   |-- features.py
|   |-- geocoding.py
|   |-- geo_features.py
|   `-- predict.py
`-- model/
    |-- final_model.cbm
    `-- final_artifacts.pkl
```

## Requirements

- Python 3.11 or 3.12 is recommended.
- Telegram bot token from BotFather.
- Yandex Geocoder API key.

Python 3.14 is not recommended for this project because some ML dependencies may not provide compatible wheels yet.

## Setup

Clone the repository:

```bash
git clone <repository-url>
cd FlatsPricePredictBot
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in `.env`:

```env
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
YANDEX_GEOCODER_API_KEY=your_yandex_geocoder_api_key
MODEL_PATH=model/final_model.cbm
ARTIFACTS_PATH=model/final_artifacts.pkl
```

Do not commit `.env`. It contains secrets and is ignored by git.

## Run

```bash
python bot.py
```

The process keeps running while the bot is polling Telegram.

## Running From Google Colab

Colab can be useful when `api.telegram.org` is not reachable from your local network.

Upload the project zip, then run:

```python
import zipfile

zip_path = "/content/flats_bot.zip"
extract_path = "/content/FlatsPricePredictBot"

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)
```

Find the folder that contains `bot.py`:

```python
!find /content/FlatsPricePredictBot -maxdepth 3 -name bot.py
```

Change into that folder:

```python
%cd /content/FlatsPricePredictBot
```

Install dependencies and set environment variables:

```python
!pip install -r requirements.txt

import os

os.environ["TELEGRAM_BOT_TOKEN"] = "your_telegram_bot_token"
os.environ["YANDEX_GEOCODER_API_KEY"] = "your_yandex_geocoder_api_key"
os.environ["MODEL_PATH"] = "model/final_model.cbm"
os.environ["ARTIFACTS_PATH"] = "model/final_artifacts.pkl"
```

Run the bot:

```python
!python bot.py
```

Keep the Colab cell running while you test the bot. Do not run the same bot token locally and in Colab at the same time.

## Network Notes

If the bot fails with a Telegram timeout such as:

```text
Cannot connect to host api.telegram.org:443
```

the local network cannot reach Telegram Bot API. Run the bot from a network where Telegram API is available, use a server/VPS, or run it temporarily from Colab.

If Yandex Geocoder returns:

```text
HTTP 403: Invalid api key
```

check that the key is created for Yandex Geocoder, copied without spaces, enabled, and not restricted to an IP/domain that does not match your runtime environment.

## Prediction Output

The bot returns:

```text
Approximate apartment price
Price per square meter
Possible range: +/-10%
```

The estimate is approximate and is not an official appraisal.

## Security

- Never publish real Telegram or Yandex API keys.
- Regenerate a Telegram token in BotFather if it was exposed.
- Keep `.env`, virtual environments, caches, and local zip archives out of git.
