import os
import random

from prompt import prompt_example


RANDOM_WORDS = [
    "research",
    "system",
    "memory",
    "attention",
    "kernel",
    "cache",
    "token",
    "model",
    "runtime",
    "profile",
    "batch",
    "decode",
    "prefill",
    "latency",
    "throughput",
    "vector",
    "matrix",
    "pipeline",
    "scheduler",
    "worker",
]


def _random_text_by_words(num_words: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    words = [rng.choice(RANDOM_WORDS) for _ in range(num_words)]
    return " ".join(words)


def build_prompts() -> list[str]:
    case = os.getenv("SGLANG_DEMO_INPUT_CASE", "research")
    seed = int(os.getenv("SGLANG_DEMO_INPUT_SEED", "0"))

    if case == "research":
        prompt = prompt_example + "Hello, introduce yourself briefly."
    elif case.startswith("random_words_"):
        num_words = int(case.removeprefix("random_words_"))
        prompt = _random_text_by_words(num_words, seed)
    elif case.startswith("random_tokens_"):
        # Approximate token count for quick stress tests. For this word list,
        # one whitespace-separated word is usually close to one tokenizer token.
        num_words = int(case.removeprefix("random_tokens_"))
        prompt = _random_text_by_words(num_words, seed)
    else:
        raise ValueError(
            "Unsupported SGLANG_DEMO_INPUT_CASE. Use 'research', "
            "'random_words_N', or 'random_tokens_N'."
        )

    return [prompt]
