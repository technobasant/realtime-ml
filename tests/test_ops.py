"""The operational files are code too: alert rules that name metrics which exist, a compose file that
publishes nothing beyond loopback, a CI workflow that pins what it runs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(rel: str) -> Any:
    return yaml.safe_load((ROOT / rel).read_text())


def rules() -> dict[str, dict[str, Any]]:
    return {r["alert"]: r for g in load("ops/prometheus/alerts.yml")["groups"] for r in g["rules"]}


# --- alert rules ------------------------------------------------------------------------------


def test_the_original_four_rules_are_unchanged() -> None:
    r = rules()
    assert r["FeatureDrift"]["expr"] == 'max(rtml_feature_psi{kind="behavioural"}) > 0.2'
    assert r["FlagRateShift"]["expr"] == "abs(rtml_flag_rate_z) > 8"
    assert r["ScoringLatencyHigh"]["expr"] == (
        "histogram_quantile(0.99, sum(rate(rtml_request_seconds_bucket[1m])) by (le)) > 0.05"
    )
    assert r["StreamLagHigh"]["expr"] == (
        "histogram_quantile(0.99, sum(rate(rtml_stream_lag_seconds_bucket[1m])) by (le)) > 1"
    )
    assert [r[n]["for"] for n in ("FeatureDrift", "FlagRateShift", "ScoringLatencyHigh", "StreamLagHigh")] == [
        "15s",
        "15s",
        "30s",
        "30s",
    ]


@pytest.mark.parametrize(
    ("name", "expr", "for_", "severity"),
    [
        ("TargetDown", 'up{job=~"api|processor|monitor"} == 0', "30s", "page"),
        ("DriftMonitorStale", "time() - rtml_monitor_last_success_timestamp > 60", "30s", "page"),
        ("PredictionLogDropping", "increase(rtml_predlog_dropped_total[2m]) > 0", "0m", "page"),
        ("StreamBadRecords", "increase(rtml_stream_bad_records_total[5m]) > 0", "0m", "warn"),
    ],
)
def test_the_new_rules(name: str, expr: str, for_: str, severity: str) -> None:
    r = rules()[name]
    assert r["expr"] == expr
    assert r["for"] == for_
    assert r["labels"]["severity"] == severity
    assert r["annotations"]["summary"]


def test_every_rule_has_a_severity_and_a_summary() -> None:
    for name, r in rules().items():
        assert r["labels"]["severity"] in {"page", "warn"}, name
        assert r["annotations"]["summary"], name


def exported_metric_names() -> set[str]:
    """Series names the code exports, as Prometheus shows them (a Counter gains _total, a Histogram its suffixes)."""
    out: set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        for kind, name in re.findall(r'\b(Counter|Gauge|Histogram)\(\s*"(rtml_\w+)"', path.read_text()):
            if kind == "Counter":
                out.add(name if name.endswith("_total") else f"{name}_total")
            elif kind == "Histogram":
                out |= {f"{name}_bucket", f"{name}_sum", f"{name}_count"}
            else:
                out.add(name)
    return out


def test_every_metric_a_rule_uses_is_exported_by_the_code() -> None:
    exported = exported_metric_names()
    for name, r in rules().items():
        for metric in re.findall(r"\brtml_\w+", r["expr"]):
            assert metric in exported, f"{name} reads {metric}, which no process exports"


def test_every_job_target_down_watches_is_scraped() -> None:
    jobs = {j["job_name"] for j in load("ops/prometheus/prometheus.yml")["scrape_configs"]}
    watched = set(re.search(r'job=~"([^"]+)"', rules()["TargetDown"]["expr"]).group(1).split("|"))  # type: ignore[union-attr]
    assert watched == jobs


def test_the_rules_say_there_is_no_alertmanager() -> None:
    assert "no Alertmanager" in (ROOT / "ops/prometheus/alerts.yml").read_text()
    assert "Alertmanager" in (ROOT / "README.md").read_text()


# --- compose ----------------------------------------------------------------------------------


def services() -> dict[str, dict[str, Any]]:
    return load("docker-compose.yml")["services"]


def test_every_published_port_is_bound_to_loopback() -> None:
    published = {name: s["ports"] for name, s in services().items() if "ports" in s}
    assert set(published) == {"kafka", "redis", "postgres", "mlflow", "prometheus", "api"}
    for name, ports in published.items():
        for p in ports:
            assert str(p).startswith("127.0.0.1:"), f"{name} publishes {p} on every interface"


def test_the_kafka_external_listener_still_serves_host_tools() -> None:
    env = services()["kafka"]["environment"]
    assert env["KAFKA_ADVERTISED_LISTENERS"].endswith("EXTERNAL://localhost:19092")
    assert services()["kafka"]["ports"] == ["127.0.0.1:19092:19092"]


@pytest.mark.parametrize("name", ["api", "processor", "monitor"])
def test_long_running_services_restart(name: str) -> None:
    assert services()[name]["restart"] == "unless-stopped"


def test_one_shot_jobs_do_not_restart() -> None:
    assert "restart" not in services()["tools"]


def last_user(dockerfile: str) -> str:
    users = re.findall(r"^USER\s+(\S+)", (ROOT / dockerfile).read_text(), re.M)
    return users[-1] if users else "root"


@pytest.mark.parametrize("dockerfile", ["docker/app.Dockerfile", "docker/mlflow.Dockerfile"])
def test_the_images_do_not_run_as_root(dockerfile: str) -> None:
    assert last_user(dockerfile).split(":")[0] not in ("root", "0")


def test_the_app_containers_run_as_the_host_user() -> None:
    compose = load("docker-compose.yml")
    for name in ("api", "processor", "monitor", "tools"):
        assert compose["services"][name]["user"] == "${RTML_UID:-10001}:${RTML_GID:-10001}", name
    make = (ROOT / "Makefile").read_text()
    assert "export RTML_UID ?= $(shell id -u)" in make
    assert "export RTML_GID ?= $(shell id -g)" in make
    # The e2e job calls `docker compose run` directly as well as through make.
    assert 'RTML_UID=$(id -u)" >> "$GITHUB_ENV"' in (ROOT / ".github/workflows/ci.yml").read_text()


def test_make_up_creates_the_bind_mount_sources_before_any_container() -> None:
    # data/ is gitignored; on a Linux host Docker would create it as root, and the
    # containers, running as the host user, could not write to it (a fresh CI checkout).
    make = (ROOT / "Makefile").read_text()
    recipe = make.split("\nup:", 1)[1].split("\n\n", 1)[0]
    assert "mkdir -p data results" in recipe
    assert recipe.index("mkdir -p data results") < recipe.index("$(COMPOSE)")


def test_the_monitor_has_a_healthcheck_on_its_metrics_port() -> None:
    hc = services()["monitor"]["healthcheck"]
    assert "9102" in " ".join(hc["test"])
    assert services()["monitor"]["command"][-1] == "rtml.monitor.service"


def test_prometheus_scrapes_the_ports_the_services_serve() -> None:
    targets = {
        j["job_name"]: j["static_configs"][0]["targets"][0]
        for j in load("ops/prometheus/prometheus.yml")["scrape_configs"]
    }
    assert targets == {"api": "api:8000", "processor": "processor:9101", "monitor": "monitor:9102"}


# --- CI ---------------------------------------------------------------------------------------


def workflow_text() -> str:
    return (ROOT / ".github/workflows/ci.yml").read_text()


def test_every_action_is_pinned_to_a_commit() -> None:
    uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)(.*)$", workflow_text(), flags=re.M)
    assert uses
    for ref, rest in uses:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", ref), f"{ref} is not pinned by full commit SHA"
        assert rest.strip().startswith("# v"), f"{ref}: say which tag the SHA is"


def test_ci_checks_the_prometheus_files_with_promtool() -> None:
    text = workflow_text()
    assert "promtool" in text
    assert "check $check" in text
    assert "/etc/prometheus/alerts.yml" in text
    assert "/etc/prometheus/prometheus.yml" in text
    assert "prom/prometheus:v3.5.0" in text
    assert load("docker-compose.yml")["services"]["prometheus"]["image"] == "prom/prometheus:v3.5.0"


def test_e2e_asks_prometheus_about_the_monitor_and_the_rules() -> None:
    steps = load(".github/workflows/ci.yml")["jobs"]["e2e"]["steps"]
    names = [s.get("name") for s in steps]
    assert names.index("smoke") < names.index("prometheus sees the monitor and the rules")
    run = next(s["run"] for s in steps if s.get("name") == "prometheus sees the monitor and the rules")
    for needle in ("localhost:9095", "rtml_monitor_window", "FeatureDrift", "DriftMonitorStale", "api/v1/rules"):
        assert needle in run.replace("$prom", "http://localhost:9095/api/v1") or needle in run, needle


# --- README -----------------------------------------------------------------------------------


def test_the_readme_documents_ports_alerts_and_healthz() -> None:
    text = (ROOT / "README.md").read_text()
    assert "127.0.0.1" in text
    for alert in rules():
        assert alert in text, f"README does not mention {alert}"
    assert "/healthz" in text
    assert "503" in text
