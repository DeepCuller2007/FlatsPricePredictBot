from __future__ import annotations

from aiogram import Router
from aiogram.filters import CommandStart
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup

router = Router()

START_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="Оценить квартиру")]],
    resize_keyboard=True,
    input_field_placeholder="Нажмите кнопку, чтобы начать",
)


@router.message(CommandStart())
async def start(message: Message) -> None:
    await message.answer(
        "Здравствуйте! Я помогу оценить примерную рыночную стоимость квартиры.",
        reply_markup=START_KEYBOARD,
    )
