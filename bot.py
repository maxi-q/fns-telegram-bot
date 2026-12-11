import argparse
import asyncio
import hashlib
import html
import os
import re
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command, CommandStart
from aiogram.types import (InlineQuery, InlineQueryResultArticle, InputTextMessageContent,
                           KeyboardButton, Message, ReplyKeyboardMarkup)
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
from search_agent import ask, make_services

FNS = (
    (("вычет", "обучен", "ндфл", "деклараци"), "НДФЛ и налоговые вычеты",
     "https://www.nalog.gov.ru/rn77/taxation/taxes/ndfl/"),
    (("регистрац", "предпринимател", "бизнес", "ип"), "Регистрация индивидуальных предпринимателей",
     "https://service.nalog.ru/gosreg/"),
    (("резидент", "статус"), "Подтверждение статуса налогового резидента",
     "https://service.nalog.ru/nrez/"),
)
MENU = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text="Документы"), KeyboardButton(text="Веб-поиск")],
    [KeyboardButton(text="Сбросить память")],
], resize_keyboard=True)


def official_url(url):
    parsed = urlsplit(url)
    return parsed.scheme == "https" and bool(parsed.hostname) and (
        parsed.hostname == "nalog.gov.ru" or parsed.hostname.endswith(".nalog.gov.ru"))


def web_search(query):
    if key := os.getenv("TAVILY_API_KEY"):
        response = httpx.post("https://api.tavily.com/search", headers={"Authorization": f"Bearer {key}"},
                              json={"query": query, "include_domains": ["nalog.gov.ru"], "max_results": 3},
                              timeout=20)
        response.raise_for_status()
        return [(row["title"], row["url"]) for row in response.json()["results"]
                if official_url(row["url"]) and not re.search(r"\b(?:404|403|500|502|503)\b", row["title"])]
    # Select official entry points by topic, verify availability and extract the published title.
    words = re.findall(r"[а-яё]+", query.casefold())
    results = []
    for keywords, fallback, url in FNS:
        if not any((word == key if len(key) <= 3 else word.startswith(key))
                   for word in words for key in keywords):
            continue
        page = subprocess.run(["curl.exe" if os.name == "nt" else "curl", "-fsSL", "--max-time", "14",
                               url], capture_output=True, check=True).stdout.decode("utf-8", errors="replace")
        title = re.search(r"<title[^>]*>(.*?)</title>", page, re.I | re.S)
        label = " ".join(html.unescape(title[1]).split()) if title else fallback
        results.append((label or fallback, url))
    return results


def format_links(results):
    return "\n\n".join(f"{title}\n{url}" for title, url in results) or (
        "В каталоге ФНС подходящего раздела нет. Попробуй «вычет», «регистрация ИП» или «резидентство».")


INLINE_MARKUP = re.compile(
    r"\[(?P<label>[^\[\]\n]+)\]\((?P<url>https?://[^\s()<>]+)\)"
    r"|\*\*(?P<bold>[^*\n]+)\*\*"
    r"|`(?P<code>[^`\n]+)`",
    re.IGNORECASE,
)


def telegram_html(text):
    parts = []
    end = 0
    for token in INLINE_MARKUP.finditer(text):
        parts.append(html.escape(text[end:token.start()]))
        if token["label"]:
            url = html.escape(token["url"], quote=True)
            label = html.escape(token["label"])
            parts.append(f'<a href="{url}">{label}</a>')
        elif token["bold"]:
            parts.append(f'<b>{html.escape(token["bold"])}</b>')
        else:
            parts.append(f'<code>{html.escape(token["code"])}</code>')
        end = token.end()
    parts.append(html.escape(text[end:]))
    return "".join(parts)


def create_dispatcher(corpus=None, agent=None, journal=None):
    dp = Dispatcher()
    locks = defaultdict(asyncio.Lock)

    def event(action, thread=""):
        if journal:
            with closing(sqlite3.connect(journal)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS events (time TEXT DEFAULT CURRENT_TIMESTAMP, "
                           "action TEXT NOT NULL, channel_hash TEXT NOT NULL)")
                digest = hashlib.sha256(thread.encode()).hexdigest()[:16] if thread else ""
                db.execute("INSERT INTO events(action, channel_hash) VALUES (?, ?)", (action, digest))

    def thread_id(message):
        return f"tg:{message.chat.id}:{message.from_user.id}:{message.message_thread_id or 0}"

    async def send_text(message, reply, *, formatted=False):
        for start in range(0, len(reply), 3950):
            chunk = reply[start:start + 3950]
            if formatted:
                await message.answer(telegram_html(chunk), parse_mode="HTML")
            else:
                await message.answer(chunk)

    @dp.message(CommandStart())
    async def start(message: Message):
        event("start", thread_id(message))
        if agent is None:
            await message.answer("Учебный бот ФНС запущен. Базовый режим /start работает.")
        else:
            await message.answer("Налоговый помощник ФНС. Задай вопрос по PDF из ЛР4. "
                                 "Для онлайн-источников используй /web запрос.", reply_markup=MENU)

    @dp.message(Command("docs"))
    @dp.message(F.text == "Документы")
    async def docs(message: Message):
        if corpus is None:
            return await message.answer("Поиск доступен в полном режиме.")
        event("docs", thread_id(message))
        await message.answer("PDF в базе ЛР4:\n" + "\n".join(corpus.names.values()))

    @dp.message(Command("reset"))
    @dp.message(F.text == "Сбросить память")
    async def reset(message: Message):
        if agent is None:
            return await message.answer("В базовом режиме история отсутствует.")
        thread = thread_id(message)
        async with locks[thread]:
            await asyncio.to_thread(agent.checkpointer.delete_thread, thread)
        event("reset", thread)
        await message.answer("История этого диалога очищена.")

    @dp.message(Command("web"))
    @dp.message(F.text == "Веб-поиск")
    async def web(message: Message):
        _, _, query = message.text.partition(" ")
        if message.text == "Веб-поиск" or not query.strip():
            return await message.answer("Пример: /web вычет за обучение")
        try:
            results = await asyncio.to_thread(web_search, query.strip())
            event("web", thread_id(message))
            await send_text(message, format_links(results))
        except (httpx.HTTPError, subprocess.SubprocessError, OSError):
            await message.answer("Сайт ФНС или сервис поиска временно недоступен.")

    @dp.inline_query()
    async def inline(query: InlineQuery):
        try:
            results = await asyncio.to_thread(web_search, query.query) if query.query.strip() else []
        except (httpx.HTTPError, subprocess.SubprocessError, OSError):
            results = []
        await query.answer([
            InlineQueryResultArticle(id=str(index), title=name,
                                     input_message_content=InputTextMessageContent(message_text=f"{name}\n{url}"))
            for index, (name, url) in enumerate(results)
        ], cache_time=10, is_personal=True)
        event("inline")

    @dp.message(F.text)
    async def dialogue(message: Message):
        if agent is None:
            return await message.answer("Базовый бот готов. Для проверки отправь /start.")
        thread = thread_id(message)
        try:
            async with locks[thread]:
                result = await asyncio.to_thread(ask, agent, thread, message.text)
            reply = result["messages"][-1].text
            event("dialogue", thread)
            await send_text(message, reply, formatted=True)
        except (httpx.HTTPError, ValueError, RuntimeError):
            event("error", thread)
            await message.answer("Не удалось выполнить запрос к модели или базе. Попробуй ещё раз.")
    return dp


def create_bot(token):
    proxy = os.getenv("TELEGRAM_PROXY")
    if not proxy and not proxy_bypass("api.telegram.org"):
        proxies = getproxies()
        proxy = proxies.get("https") or proxies.get("http")
    if proxy and "://" not in proxy:
        proxy = "http://" + proxy
    return Bot(token, session=AiohttpSession(proxy=proxy, timeout=35))


async def poll(token, starter):
    bot = create_bot(token)
    async with bot:
        identity = await bot.get_me()
        if starter:
            dp = create_dispatcher()
        else:
            _, corpus, agent = await asyncio.to_thread(make_services)
            journal = Path(os.getenv("BOT_JOURNAL_PATH", str(ROOT / "events.sqlite")))
            journal.parent.mkdir(parents=True, exist_ok=True)
            dp = create_dispatcher(corpus, agent, journal)
        print(f"Бот @{identity.username} | режим: {'заготовка' if starter else 'помощник ФНС'}", flush=True)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


def main():
    parser = argparse.ArgumentParser(description="ЛР8. Telegram-бот ФНС")
    parser.add_argument("--starter", action="store_true", help="Запустить базовый бот")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    token = os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        parser.error("Укажи BOT_TOKEN в локальном .env.")
    try:
        asyncio.run(poll(token, args.starter))
    except Exception as error:
        # Some transport error messages contain the credential in the URL.
        raise SystemExit(f"Остановка: {type(error).__name__}. Проверь токен и соединение с Telegram.") from None


if __name__ == "__main__":
    main()
