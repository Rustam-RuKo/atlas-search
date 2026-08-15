"""Concurrent API workload: locust -f locustfile.py --host http://localhost:8000."""

from __future__ import annotations

from itertools import cycle

from locust import HttpUser, between, task

QUERIES = (
    "computer science",
    "software engineering",
    "machine learning",
    "molecular biology",
    "business finance",
    "robotics electronics",
    "компьютерные науки",
    "dasturiy injiniring",
)


class SearchUser(HttpUser):
    """Each Locust user owns an independent deterministic query stream."""

    wait_time = between(0.05, 0.3)

    def on_start(self) -> None:
        self.queries = cycle(QUERIES)
        self.client.headers.update({"X-API-Key": "local-development-key"})

    @task(12)
    def search(self) -> None:
        query = next(self.queries)
        with self.client.get(
            "/search",
            params={"q": query, "limit": 10, "mode": "hybrid"},
            name="/search",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"unexpected status {response.status_code}")
            elif "results" not in response.json():
                response.failure("response omitted results")

    @task(2)
    def filtered_search(self) -> None:
        self.client.get(
            "/search",
            params={"q": "engineering", "scholarship_available": "true", "limit": 10},
            name="/search?filters",
        )

    @task(1)
    def autocomplete(self) -> None:
        self.client.get("/autocomplete", params={"prefix": "comp"}, name="/autocomplete")

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
