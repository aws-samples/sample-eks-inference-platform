"""Models new-model does not deploy, by what they do.

The platform serves models that write text, on the chat and completions API
(LiteLLM in front of vLLM). Hugging Face's task for the model (pipeline_tag)
says when a model does something else. Until 2026-12-19 such a model was
refused for a reason that was not its own (the trending-models check):
ACE-Music (text-to-audio) "state-space models such as Mamba are not supported",
Ideogram-4.6-dev (image-to-image, gated) "not found, or gated", and an
embedding model on a CausalLM architecture would have been sized as a chat model.

A task not listed here (text-generation, image-text-to-text, any-to-any, ...,
or none) is not refused: the check only names what is known not to fit. The
task is the repo author's own label: for a model whose architecture writes
text (...ForCausalLM, ...ForConditionalGeneration) it is only a warning
(fine-tunes of chat models carry question-answering or text-classification
tags); the architecture decides.
"""
from __future__ import annotations

import re

_WRITES_TEXT = re.compile(r"For(CausalLM|ConditionalGeneration)\Z")

_IMAGE = "an image-generation model"
_AUDIO = "an audio-generation model"
_VIDEO = "a video-generation model"
_VISION = "a computer-vision model"
_EMBEDDING = "an embedding model"
_CLASSIFIER = "a classification model"

NOT_SERVED: dict[str, str] = {
    "text-to-image": _IMAGE, "image-to-image": _IMAGE, "unconditional-image-generation": _IMAGE,
    "text-to-audio": _AUDIO, "text-to-speech": _AUDIO, "audio-to-audio": _AUDIO,
    "automatic-speech-recognition": "a speech-recognition model", "audio-classification": _CLASSIFIER,
    "voice-activity-detection": _CLASSIFIER,
    "text-to-video": _VIDEO, "image-to-video": _VIDEO,
    "image-classification": _VISION, "object-detection": _VISION, "image-segmentation": _VISION,
    "depth-estimation": _VISION, "mask-generation": _VISION, "keypoint-detection": _VISION,
    "zero-shot-image-classification": _VISION, "zero-shot-object-detection": _VISION,
    "video-classification": _VISION, "image-to-3d": "a 3D-generation model", "text-to-3d": "a 3D-generation model",
    "feature-extraction": _EMBEDDING, "sentence-similarity": _EMBEDDING, "image-feature-extraction": _EMBEDDING,
    "text-ranking": "a reranking model",
    "text-classification": _CLASSIFIER, "token-classification": _CLASSIFIER, "zero-shot-classification": _CLASSIFIER,
    "fill-mask": "a masked-language model", "question-answering": "an extractive question-answering model",
    "table-question-answering": "a table question-answering model",
    "time-series-forecasting": "a forecasting model", "tabular-classification": _CLASSIFIER,
    "tabular-regression": "a regression model", "reinforcement-learning": "a reinforcement-learning policy",
    "robotics": "a robotics policy", "graph-ml": "a graph model",
}
# Architectures whose head answers on an API of its own, not chat/completions.
_OWN_API_SUFFIXES = {"ForDecision": "a decision model, which answers on an endpoint of its own"}


def what_it_is(task: str, architecture: str = "") -> str:
    """What the model is when the platform does not serve it ("" when it may)."""
    for suffix, what in _OWN_API_SUFFIXES.items():
        if (architecture or "").endswith(suffix):
            return what
    return NOT_SERVED.get(task or "", "")


def refusal(model_id: str, task: str, architecture: str = "") -> str:
    """The message new-model stops with for such a model ("" when it may serve it)."""
    what = what_it_is(task, architecture)
    if not what or warning(model_id, task, architecture):
        return ""
    known = [f"Hugging Face task: {task}" if task else "", architecture]
    why = ", ".join(k for k in known if k)
    return (f"error: {model_id} is {what} ({why}). new-model sizes and deploys models that write text, served "
            f"on the chat and completions API; this one is served on another API, or not by vLLM.")


def warning(model_id: str, task: str, architecture: str = "") -> str:
    """For a model whose architecture writes text but whose task says otherwise:
    what to check ("" when nothing). refusal() is then not used."""
    what = NOT_SERVED.get(task or "", "")
    if not what or not _WRITES_TEXT.search(architecture or ""):
        return ""
    return (f"Hugging Face lists {model_id} as {what} (task: {task}), though its architecture {architecture} writes "
            f"text: check its card that it is a chat or completion model before deploying it.")
