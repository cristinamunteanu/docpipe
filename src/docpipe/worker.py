"""Celery application instance shared by tasks and the API."""

from __future__ import annotations

from celery import Celery

from docpipe.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "docpipe",
    broker=str(_settings.redis.url),
    backend=str(_settings.redis.url),
    include=["docpipe.tasks"],  # explicitly import tasks so worker registers them
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,          # re-queue on worker crash
    task_reject_on_worker_lost=True,
    result_expires=3600,          # keep results for 1 hour
    timezone="UTC",
)
