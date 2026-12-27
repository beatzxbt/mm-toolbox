"""Telegram bot handler for the advanced logger.

Pushes batches of ``PyLog`` entries to a Telegram chat via the Bot API,
with rate limiting and per-message chunking for size compliance.
"""

from mm_toolbox.logging._remote import (
    TELEGRAM_CHUNK_CHARS,
    chunk_messages,
    make_rate_limiter,
)
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.pylog import PyLog


class TelegramLogHandler(BaseLogHandler):
    """A log handler that sends messages to a Telegram chat via bot API."""

    def __init__(self, bot_token: str, chat_id: str) -> None:
        """Initialize the TelegramLogHandler with bot token and chat ID.

        Args:
            bot_token (str): The Telegram bot token for authorization.
            chat_id (str): The ID of the Telegram chat to receive messages.

        Raises:
            ValueError: If ``bot_token`` or ``chat_id`` is invalid.

        """
        super().__init__()
        if (
            not isinstance(bot_token, str)
            or not bot_token
            or any(ch.isspace() for ch in bot_token)
            or "/" in bot_token
        ):
            raise ValueError(
                "Invalid bot_token; expected a non-empty string without whitespace or '/'"
            )
        if not isinstance(chat_id, str) or not chat_id.strip():
            raise ValueError("Invalid chat_id; expected a non-empty string")
        self.chat_id = chat_id
        self.url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        self.headers = {"Content-Type": "application/json"}
        self.partial_payload = {
            "chat_id": self.chat_id,
            "text": "",
            "disable_web_page_preview": True,
        }
        self._limiter = make_rate_limiter(1, 1)

    async def _post(self, text: str) -> None:
        """Send a single log message to Telegram.

        Args:
            text (str): Message content to send.
        """
        payload = dict(self.partial_payload)
        payload["text"] = text
        await self._post_json_with_retries(
            self.url,
            payload,
            limiter=self._limiter,
            service="Telegram API",
        )

    @staticmethod
    def _chunk(text: str, limit: int) -> list[str]:
        return chunk_messages((text,), limit)

    def push(self, logs: list[PyLog]) -> None:
        """Send a batch of log messages to Telegram.

        Args:
            logs (list[PyLog]): Batch of log entries.
        """
        try:
            if not logs:
                return
            if self._closed:
                self._handle_exception(RuntimeError("handler is closed"), "push")
                return
            chunks = chunk_messages(
                (self.format_log(log) for log in logs), TELEGRAM_CHUNK_CHARS
            )
            for index, chunk in enumerate(chunks):
                if self._submit_coro(self._post(chunk)) is None:
                    if self._closed:
                        self._handle_exception(
                            RuntimeError("handler is closed"),
                            "push",
                        )
                    else:
                        self._handle_exception(
                            OverflowError(
                                f"delivery capacity reached; dropped {len(chunks) - index} Telegram chunks"
                            ),
                            "push",
                        )
                    break

        except Exception as e:
            self._handle_exception(e, "push")
