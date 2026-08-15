"""Structured logging and optional OpenTelemetry instrumentation."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "query", "duration_ms", "status_code", "shard_id"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("ATLAS_LOG_LEVEL", "INFO"))


def instrument_fastapi(app: Any, service_name: str) -> None:
    """Enable traces and Prometheus metrics when production extras are installed."""
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.exporter.prometheus import PrometheusMetricReader
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logging.getLogger(__name__).warning("OpenTelemetry extras are not installed")
        class NoOpInstrument:
            def add(self, *args: Any, **kwargs: Any) -> None:
                pass

            def record(self, *args: Any, **kwargs: Any) -> None:
                pass

        app.state.search_requests = NoOpInstrument()
        app.state.search_latency = NoOpInstrument()
        return
    resource = Resource.create({"service.name": service_name})
    tracer_provider = TracerProvider(resource=resource)
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(
        MeterProvider(resource=resource, metric_readers=[PrometheusMetricReader()])
    )
    meter = metrics.get_meter(service_name)
    app.state.search_requests = meter.create_counter(
        "atlas_search_requests", description="Search requests by mode and cache outcome"
    )
    app.state.search_latency = meter.create_histogram(
        "atlas_search_latency_ms", unit="ms", description="End-to-end search latency"
    )
    FastAPIInstrumentor.instrument_app(app, tracer_provider=tracer_provider)
