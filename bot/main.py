from __future__ import annotations

import asyncio
import logging

import aiohttp
from aiogram import Bot, Dispatcher

from .assistant import AssistantService, FreeTextInterpreter
from .config import load_config
from .digest import DigestService
from .feedback import FeedbackService
from .gemini import GeminiClient
from .handlers import build_router
from .scheduler import DigestScheduler
from .semantic import SemanticRanker
from .source_fetchers import SourceCollector
from .storage import UserStorage
from .tools import SettingsToolbox
from .wizard import SetupWizardService


async def async_main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config()
    storage = UserStorage(
        data_dir=config.data_dir,
        default_timezone=config.default_timezone,
        default_digest_time=config.default_digest_time,
    )

    async with aiohttp.ClientSession() as http_session:
        gemini = GeminiClient(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
            session=http_session,
            embedding_model=config.gemini_embed_model,
        )
        collector = SourceCollector(http_session)
        semantic_ranker = SemanticRanker(gemini)
        feedback_service = FeedbackService(semantic_ranker)
        digest_service = DigestService(collector, gemini, semantic_ranker=semantic_ranker)
        toolbox = SettingsToolbox()
        wizard_service = SetupWizardService(toolbox)
        interpreter = FreeTextInterpreter(gemini, toolbox)
        assistant_service = AssistantService(interpreter, toolbox, storage, digest_service)

        bot = Bot(config.telegram_bot_token)
        dp = Dispatcher()
        dp.include_router(
            build_router(
                assistant_service,
                storage,
                toolbox,
                digest_service,
                wizard_service,
                feedback_service,
            )
        )

        scheduler = DigestScheduler(bot, storage, digest_service)
        scheduler.start()
        try:
            await dp.start_polling(bot)
        finally:
            await scheduler.stop()
            await bot.session.close()


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
