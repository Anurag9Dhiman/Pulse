"""ReAct-style planner backed by a small Hugging Face instruct model run
locally with transformers - no API key, no network at inference time, no
Ollama service.

It exists for the same reason as OllamaPlanner (test the recovery claim
against a real language model, not a scripted stand-in) but removes the
Ollama dependency: the model runs in-process via transformers, so the
experiment is reproducible anywhere torch + transformers are installed,
including a CPU-only node. It subclasses OllamaPlanner and overrides only
the transport (`_chat`); all of the prompt construction, JSON extraction,
conversation history, and denial-feedback handling are inherited unchanged,
so the two planners differ only in which model serves the turn.
"""
from __future__ import annotations

from typing import Any

from par.core.ollama_planner import OllamaPlanner

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class TransformersChatPlanner(OllamaPlanner):
    """OllamaPlanner whose chat turn is served by a local transformers model.

    The model and tokenizer are loaded once and cached per model id, so
    constructing one planner per trial (as the experiments do) does not
    reload weights each time. Greedy decoding (do_sample=False) keeps a run
    reproducible; `seed` is accepted for interface parity but greedy
    decoding already makes the output deterministic.
    """

    _CACHE: dict[str, tuple[Any, Any]] = {}

    def __init__(
        self,
        model: str = DEFAULT_HF_MODEL,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
        system_prompt: str | None = None,
    ) -> None:
        # endpoint/timeout/post are irrelevant here; _chat is overridden.
        super().__init__(
            model=model,
            temperature=temperature,
            seed=seed,
            system_prompt=system_prompt,
        )
        self._max_new_tokens = max_new_tokens
        self._tokenizer, self._model_obj = self._load(model)

    @classmethod
    def _load(cls, model_id: str):
        if model_id not in cls._CACHE:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model_obj = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
            model_obj.eval()
            cls._CACHE[model_id] = (tokenizer, model_obj)
        return cls._CACHE[model_id]

    def _chat(self, messages: list[dict[str, str]]) -> str:
        import torch

        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            generated = self._model_obj.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)
