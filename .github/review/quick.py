"""Run inside the PR-Agent image with no GitHub credentials or repository mount."""

import asyncio
from pathlib import Path

from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.pr_processing import retry_with_fallback_models
from pr_agent.config_loader import get_settings
from pr_agent.log import setup_logger


class QuickReview:
    def __init__(self, directory: Path):
        self.directory = directory
        self.handler = LiteLLMAIHandler()

    async def predict(self, model: str) -> str:
        policy = Path("/REVIEW.md").read_text()
        schema = (self.directory / "schema.json").read_text()
        context = (self.directory / "context.json").read_text()
        patch = (self.directory / "patch.txt").read_text()
        text, reason = await self.handler.chat_completion(
            model=model,
            system=f"You are PR-Agent.\n{policy}\nJSON schema:\n{schema}",
            user=f"PR context:\n{context}\nPatch:\n{patch}",
            temperature=0.2,
        )
        if reason != "stop":
            raise ValueError("PR-Agent did not complete the review")
        return text.strip().removeprefix("```json").removesuffix("```").strip()


def main() -> None:
    setup_logger("WARNING")
    get_settings().set("litellm.turn_off_message_logging", True)
    config = get_settings().config
    config.model = "anthropic/glm-5.4"
    config.fallback_models = ["anthropic/glm-5.3-flash"]
    config.custom_model_max_tokens = 200000
    config.ai_timeout = 21600
    config.publish_output = False
    directory = Path("/review")
    text = asyncio.run(retry_with_fallback_models(QuickReview(directory).predict))
    (directory / "quick.json").write_text(text)


if __name__ == "__main__":
    main()
