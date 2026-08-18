"""Ollama model client, for self-hosted models (e.g. Qwen3-4B).

Ollama exposes an OpenAI-compatible Chat Completions API at /v1 on whatever
host it's running on. Unlike the hosted providers (DeepSeek, OpenRouter),
there's no per-call billing — cost is real (GPU/electricity) but not
metered per request, so `cost_usd` is always 0.0 here. See the
"qwen3:4b" entry in DEFAULT_MODEL_PRICING (base.py) for the reasoning.

Environment Variables:
    OLLAMA_BASE_URL: Base URL of the Ollama server's OpenAI-compatible
        endpoint. Defaults to "http://localhost:11434/v1" (Ollama's default
        when running `ollama serve` on the same machine).
"""
import logging
import time
from typing import Optional

from openai import OpenAI, RateLimitError, APIError, APIConnectionError

from models.base import ModelClient, GenerationInput, ModelOutput, PricingInfo

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


class OllamaClient(ModelClient):
    """Client for self-hosted models served via Ollama's OpenAI-compatible API."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        pricing: Optional[PricingInfo] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        """Initialize Ollama client.

        Args:
            model_name: Ollama model tag (e.g., "qwen3:4b").
            api_key: Unused — Ollama doesn't require auth by default. Accepted
                for interface parity with the other clients; pass a dummy
                value like "ollama" if the underlying OpenAI SDK complains
                about a missing key.
            pricing: Optional pricing information for cost calculation.
            base_url: Ollama server's OpenAI-compatible endpoint. If None,
                uses OLLAMA_BASE_URL env var, else DEFAULT_OLLAMA_BASE_URL.
            max_retries: Maximum number of retries for failed requests.
            retry_delay: Initial delay in seconds for exponential backoff.
        """
        super().__init__(model_name, api_key, pricing)
        self.provider = "ollama"
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        import os
        resolved_base_url = base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        self.client = OpenAI(api_key=api_key or "ollama", base_url=resolved_base_url)

    def generate(self, inp: GenerationInput) -> ModelOutput:
        """Generate text using Ollama's Chat Completions API.

        Args:
            inp: GenerationInput with prompt and configuration.

        Returns:
            ModelOutput with generated text and metadata.
        """
        messages = []
        if inp.system_prompt:
            messages.append({"role": "system", "content": inp.system_prompt})

        user_content = inp.user_prompt
        if inp.context:
            user_content = f"{inp.context}\n\n{inp.user_prompt}"
        messages.append({"role": "user", "content": user_content})

        params = {
            "model": self.model_name,
            "messages": messages,
            # Qwen3 models "think" by default and there's no way to skip that
            # pass entirely (confirmed live: think=false still runs it, just
            # separates it into a `reasoning` field instead of blocking
            # `content`) - so max_output_tokens must budget for reasoning
            # *plus* the real answer, same as Qwen3.8-Max on OpenRouter.
            "extra_body": {"think": False},
        }
        if inp.temperature is not None:
            params["temperature"] = inp.temperature
        if inp.max_output_tokens is not None:
            params["max_tokens"] = inp.max_output_tokens
        if inp.top_p is not None:
            params["top_p"] = inp.top_p
        if inp.stop is not None:
            params["stop"] = inp.stop
        if inp.response_schema is not None:
            params["response_format"] = {"type": "json_object"}

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()
                response = self.client.chat.completions.create(**params)
                latency_ms = (time.time() - start_time) * 1000

                if not response.choices:
                    raise RuntimeError(
                        f"Ollama returned no choices (response id={getattr(response, 'id', '?')})"
                    )
                text = response.choices[0].message.content or ""
                input_tokens = response.usage.prompt_tokens if response.usage else 0
                output_tokens = response.usage.completion_tokens if response.usage else 0
                cost_usd = self._calculate_cost(input_tokens, output_tokens)

                return ModelOutput(
                    text=text,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                    input_question=inp.user_prompt,
                    input_context=inp.context,
                    input_system_prompt=inp.system_prompt,
                )

            except RateLimitError as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    logger.info(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(delay)
                else:
                    logger.error(f"Rate limit exceeded after {self.max_retries} retries")

            except (APIError, APIConnectionError) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    logger.info(f"API error, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries}): {e}")
                    time.sleep(delay)
                else:
                    logger.error(f"API error after {self.max_retries} retries: {e}")
            except Exception as e:
                logger.error(f"Unexpected error in OllamaClient.generate: {e}", exc_info=True)
                raise
        if last_exception is not None:
            raise last_exception
        else:
            raise RuntimeError("OllamaClient.generate failed with an unexpected error and no exception was captured.")

    def count_tokens(self, text: str) -> int:
        """Approximate token count (chars / 4). Actual accounting always uses
        the `usage` block returned by the API in generate()."""
        return max(1, len(text) // 4)
