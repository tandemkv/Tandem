"""Prompt -> model alias, using a supplied classifier and routing policy."""

import logging
import math
from collections.abc import Mapping
from typing import cast

from src.defaults import DEFAULT_COMPLEXITY_THRESHOLD
from src.routing.interfaces import ClassificationResult, Classifier
from src.validation import is_nonempty_text, validate_prompt


def analyze(prompt: str, *, classifier_model: Classifier) -> ClassificationResult:
    """Return the supplied classifier's predictions without loading a model."""
    validate_prompt(prompt)
    return classifier_model(prompt)


def validate_classifier(classifier_model: Classifier) -> None:
    """Raise TypeError before routing if the supplied classifier is not callable."""
    if not callable(classifier_model):
        raise TypeError("classifier_model must be callable")


def validate_configuration(
    *,
    mode: str,
    threshold: float,
    task_models: Mapping[str, str] | None,
    model_a: str = "model_a",
    model_b: str = "model_b",
) -> None:
    """Validate routing settings before constructing a runner or invoking a classifier."""
    if mode not in ("task", "complexity"):
        raise ValueError("mode must be 'task' or 'complexity'")
    if mode == "task" and task_models is None:
        raise ValueError("task_models is required for task routing")
    if task_models is not None:
        if not isinstance(task_models, Mapping):
            raise TypeError("task_models must be a mapping of task labels to model aliases")
        for task, alias in task_models.items():
            if not is_nonempty_text(task):
                raise ValueError("task_models labels must be nonempty strings")
            if alias not in (model_a, model_b):
                raise ValueError(f"unknown model {alias!r}; choose from {model_a}, {model_b}")
    if mode == "complexity" and (
        not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold)
    ):
        raise ValueError("threshold must be a finite number on the classifier's score scale")


def route(
    prompt: str,
    mode: str = "task",
    *,
    classifier_model: Classifier,
    threshold: float = DEFAULT_COMPLEXITY_THRESHOLD,
    task_models: Mapping[str, str] | None = None,
    model_a: str = "model_a",
    model_b: str = "model_b",
) -> str:
    """Return an answer-model alias without loading or calling an answer model.

    Task mode requires an explicit task-label-to-alias mapping. Complexity mode
    selects model_a at or above threshold, otherwise model_b. The threshold uses
    the supplied classifier's score scale. Classifier failures fall back to
    model_a; invalid configuration or missing prediction fields raise errors.
    """
    validate_configuration(
        mode=mode, threshold=threshold, task_models=task_models, model_a=model_a, model_b=model_b
    )
    validate_classifier(classifier_model)

    validate_prompt(prompt)
    try:
        result = classifier_model(prompt)
    except Exception:
        # Adapters define their own exceptions. Only invocation failures trigger fallback.
        logging.warning("Classifier failed; falling back to %s", model_a, exc_info=True)
        return model_a
    if mode == "task":
        return cast(Mapping[str, str], task_models)[result["task"]]
    return model_a if result["complexity"] >= threshold else model_b
