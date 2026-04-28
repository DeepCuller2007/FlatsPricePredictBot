from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any, Callable

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup, ReplyKeyboardRemove

from ml.geocoding import GeocodingError
from ml.predict import PredictionResult, PricePredictor

router = Router()

SKIP_WORDS = {"", "-", "нет", "не", "пропустить", "skip"}


class EstimateStates(StatesGroup):
    answering = State()


@dataclass(frozen=True)
class Step:
    key: str
    prompt: str
    parser: Callable[[str, dict[str, Any]], Any]
    optional: bool = False
    keyboard: ReplyKeyboardMarkup | None = None


def _keyboard(rows: list[list[str]], placeholder: str | None = None) -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=item) for item in row] for row in rows],
        resize_keyboard=True,
        input_field_placeholder=placeholder,
    )


def _as_float(text: str) -> float:
    normalized = text.replace(",", ".").replace(" ", "")
    return float(normalized)


def parse_text(text: str, _: dict[str, Any]) -> str:
    value = text.strip()
    if not value:
        raise ValueError("Введите текстовое значение.")
    return value


def parse_optional_text(text: str, _: dict[str, Any]) -> str:
    value = text.strip()
    if value.lower() in SKIP_WORDS:
        return ""
    return value


def parse_area(text: str, _: dict[str, Any]) -> float:
    try:
        value = _as_float(text)
    except ValueError as exc:
        raise ValueError("Введите площадь числом, например 45.6") from exc
    if value <= 0 or value > 1000:
        raise ValueError("Площадь должна быть больше 0 и выглядеть реалистично.")
    return value


def parse_positive_int(text: str, field_name: str, max_value: int) -> int:
    try:
        value = int(_as_float(text))
    except ValueError as exc:
        raise ValueError(f"Введите {field_name} целым числом.") from exc
    if value <= 0 or value > max_value:
        raise ValueError(f"Проверьте {field_name}: значение выглядит нереалистично.")
    return value


def parse_rooms(text: str, _: dict[str, Any]) -> int:
    return parse_positive_int(text, "количество комнат", 30)


def parse_floor(text: str, _: dict[str, Any]) -> int:
    return parse_positive_int(text, "этаж", 200)


def parse_floors_total(text: str, data: dict[str, Any]) -> int:
    value = parse_positive_int(text, "этажность дома", 200)
    floor = data.get("floor")
    if floor and value < floor:
        raise ValueError("Этажность дома не может быть меньше этажа квартиры.")
    return value


def parse_build_year(text: str, _: dict[str, Any]) -> int | None:
    value = text.strip().lower()
    if value in SKIP_WORDS:
        return None
    try:
        year = int(_as_float(value))
    except ValueError as exc:
        raise ValueError("Введите год постройки числом или нажмите «Пропустить».") from exc
    if year < 1800 or year > 2035:
        raise ValueError("Год постройки должен быть похож на реальный год.")
    return year


def parse_housing_type(text: str, _: dict[str, Any]) -> str:
    value = text.strip().lower().replace("ё", "е")
    if "пентхаус" in value and "нов" in value:
        return "Новостройка / Пентхаус"
    if "пентхаус" in value:
        return "Вторичка / Пентхаус"
    if "апарт" in value and "нов" in value:
        return "Новостройка / Апартаменты"
    if "апарт" in value:
        return "Вторичка / Апартаменты"
    if "нов" in value:
        return "Новостройка"
    if "втор" in value:
        return "Вторичка"
    raise ValueError("Выберите тип жилья с клавиатуры или введите: вторичка, новостройка, апартаменты.")


def parse_house_type(text: str, _: dict[str, Any]) -> str:
    value = text.strip().lower().replace("ё", "е")
    if "монолит" in value and "кирп" in value:
        return "Монолитно-кирпичный"
    if "монолит" in value:
        return "Монолитный"
    if "кирп" in value:
        return "Кирпичный"
    if "панел" in value:
        return "Панельный"
    if "блоч" in value:
        return "Блочный"
    if "стал" in value:
        return "Сталинский"
    if "дерев" in value:
        return "Деревянный"
    return text.strip()


def parse_station(text: str, _: dict[str, Any]) -> str:
    value = text.strip()
    for prefix in ("метро ", "м. ", "м "):
        if value.lower().startswith(prefix):
            value = value[len(prefix):].strip()
    if not value:
        raise ValueError("Введите название ближайшей станции метро.")
    return value[:1].upper() + value[1:]


def parse_yes_no_unknown(text: str, _: dict[str, Any]) -> str:
    value = text.strip().lower().replace("ё", "е")
    if value in {"да", "есть", "имеется", "+", "yes", "y"}:
        return "да"
    if value in {"нет", "отсутствует", "-", "no", "n"}:
        return "нет"
    if value in {"не знаю", "неизвестно", "не уверен", "не уверена", "?"}:
        return "не знаю"
    raise ValueError("Ответьте: да, нет или не знаю.")


STEPS: list[Step] = [
    Step("address", "Введите адрес квартиры в Москве:", parse_text),
    Step("district", "Введите район или округ, например ЦАО, ЮЗАО, ЗАО:", parse_text),
    Step("area_m2", "Введите площадь квартиры, м²:", parse_area),
    Step("rooms", "Введите количество комнат:", parse_rooms),
    Step("floor", "Введите этаж квартиры:", parse_floor),
    Step("floors_total", "Введите этажность дома:", parse_floors_total),
    Step("build_year", "Введите год постройки или нажмите «Пропустить»:", parse_build_year, optional=True, keyboard=_keyboard([["Пропустить"]])),
    Step("housing_type", "Выберите тип жилья:", parse_housing_type, keyboard=_keyboard([["Вторичка", "Новостройка"], ["Апартаменты"]])),
    Step("house_type", "Выберите тип дома или введите свой вариант:", parse_house_type, keyboard=_keyboard([["Панельный", "Кирпичный"], ["Монолитный", "Монолитно-кирпичный"], ["Блочный", "Сталинский"]])),
    Step("metro_station", "Введите ближайшую станцию метро:", parse_station),
    Step("parking", "Есть парковка?", parse_yes_no_unknown, keyboard=_keyboard([["Да", "Нет", "Не знаю"]])),
    Step("lifts_info", "Есть лифт?", parse_yes_no_unknown, keyboard=_keyboard([["Да", "Нет", "Не знаю"]])),
    Step("description", "Добавьте описание квартиры или нажмите «Пропустить»:", parse_optional_text, optional=True, keyboard=_keyboard([["Пропустить"]])),
]

FINISH_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="Оценить квартиру")]],
    resize_keyboard=True,
)


def _current_step(index: int) -> Step:
    return STEPS[index]


def _format_money(value: float) -> str:
    return f"{round(value):,}".replace(",", " ")


def _format_prediction(result: PredictionResult) -> str:
    low = result.price_rub * 0.9
    high = result.price_rub * 1.1
    return (
        f"🏠 Примерная стоимость квартиры: <b>{_format_money(result.price_rub)} ₽</b>\n\n"
        f"📐 Цена за м²: <b>{_format_money(result.price_m2)} ₽/м²</b>\n"
        f"📊 Возможный диапазон: <b>{_format_money(low)} – {_format_money(high)} ₽</b>\n\n"
        "Что повлияло на оценку:\n"
        "— площадь и количество комнат\n"
        "— расположение квартиры\n"
        "— близость к метро\n"
        "— этаж и этажность\n"
        "— тип и возраст дома\n\n"
        "Оценка приблизительная и не является официальной."
    )


@router.message(F.text.casefold() == "оценить квартиру")
async def start_estimate(message: Message, state: FSMContext) -> None:
    await state.set_state(EstimateStates.answering)
    await state.update_data(step_index=0, answers={})
    step = _current_step(0)
    await message.answer(step.prompt, reply_markup=step.keyboard or ReplyKeyboardRemove())


@router.message(EstimateStates.answering)
async def process_answer(message: Message, state: FSMContext, predictor: PricePredictor) -> None:
    if not message.text:
        await message.answer("Пожалуйста, отправьте значение текстом.")
        return

    state_data = await state.get_data()
    step_index = int(state_data.get("step_index", 0))
    answers: dict[str, Any] = dict(state_data.get("answers", {}))
    step = _current_step(step_index)

    try:
        answers[step.key] = step.parser(message.text, answers)
    except ValueError as exc:
        await message.answer(escape(str(exc)), reply_markup=step.keyboard or ReplyKeyboardRemove())
        return

    step_index += 1
    if step_index < len(STEPS):
        next_step = _current_step(step_index)
        await state.update_data(step_index=step_index, answers=answers)
        await message.answer(next_step.prompt, reply_markup=next_step.keyboard or ReplyKeyboardRemove())
        return

    await state.clear()
    await message.answer("Данные собраны. Геокодирую адрес и считаю оценку...", reply_markup=ReplyKeyboardRemove())

    try:
        result = await predictor.predict(answers)
    except GeocodingError as exc:
        await message.answer(
            "Не получилось определить координаты. Проверьте адрес квартиры или название метро.\n\n"
            f"Детали: {escape(str(exc))}",
            reply_markup=FINISH_KEYBOARD,
        )
        return
    except Exception as exc:
        await message.answer(
            "Не получилось посчитать оценку из-за внутренней ошибки. "
            f"Проверьте настройки модели и зависимостей.\n\nДетали: {escape(str(exc))}",
            reply_markup=FINISH_KEYBOARD,
        )
        return

    await message.answer(_format_prediction(result), reply_markup=FINISH_KEYBOARD)
