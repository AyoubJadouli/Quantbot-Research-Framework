from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quantbot.research.low_anchor_momentum import (
    FROZEN_PROFILES,
    PROFILE_NAMES,
    LowAnchorTrade,
)
from scripts import backtest_low_anchor_momentum as runner

CONFIG_PATH = Path("config/low-anchor-momentum.research.yaml")


def _write_archive(
    path: Path,
    *,
    symbol: str,
    period: str,
    start_ns: int,
    rows: int,
    unit: str = "us",
    invalid_ohlc: bool = False,
    member_name: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    divisor = 1_000 if unit == "us" else 1_000_000
    for offset in range(rows):
        timestamp = (start_ns + offset * runner.ONE_MINUTE_NS) // divisor
        high = 99.0 if invalid_ohlc and offset == 0 else 101.0
        lines.append(f"{timestamp},100.0,{high},99.0,100.5,1,0,1,1,1,1,0\n")
    active_member = member_name or f"{symbol}-1m-{period}.csv"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(active_member, "".join(lines))


def test_config_freezes_final_release_semantics_and_five_profiles() -> None:
    config = runner._load_config(CONFIG_PATH)

    assert config["safety"]["operational_action"] == "NO_TRADE"
    assert config["safety"]["local_archives_only"] is True
    assert tuple(row["name"] for row in config["profiles"]) == PROFILE_NAMES
    assert config["strategy"]["cancel_close_can_resignal"] is True
    assert config["strategy"]["exit_close_can_resignal"] is True
    assert config["strategy"]["fixed_exit_gap_fill"] == "target_not_open"
    assert config["strategy"]["dynamic_fill_bar_close_can_arm"] is True
    assert config["strategy"]["dynamic_completed_close_affects_next_bar_only"] is True
    assert config["strategy"]["attribution_timestamp"] == "exit_bar_open_utc_time"
    assert config["gate"]["bootstrap_cluster"] == "exit_bar_open_utc_day"
    assert config["gate"]["bootstrap_confidence"] == 0.998
    assert config["gate"]["bootstrap_include_zero_trade_days"] is True
    assert [row for row in config["profiles"]] == [
        {
            "name": profile.name,
            "entry_offset_bps": profile.entry_offset_bps,
            "entry_trade_through_bps": profile.entry_trade_through_bps,
            "exit_mode": profile.exit_mode,
            "exit_trade_through_bps": profile.exit_trade_through_bps,
            "maximum_hold_minutes": profile.maximum_hold_minutes,
        }
        for profile in FROZEN_PROFILES
    ]


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    (
        ("strategy", "cancel_close_can_resignal", False, "strategy contract"),
        ("strategy", "fixed_exit_gap_fill", "open", "strategy contract"),
        ("strategy", "attribution_timestamp", "signal_utc_time", "strategy contract"),
        ("gate", "bootstrap_cluster", "signal_utc_day", "gate contract"),
        ("gate", "bootstrap_confidence", 0.99, "gate contract"),
        ("safety", "local_archives_only", False, "safety contract"),
    ),
)
def test_config_rejects_superseded_or_unsafe_semantics(
    tmp_path: Path,
    section: str,
    key: str,
    value: object,
    match: str,
) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw[section][key] = value
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        runner._load_config(changed)


def test_full_and_smoke_archive_sets_are_exact_and_local() -> None:
    config = runner._load_config(CONFIG_PATH)
    root = Path(config["archive"]["root"])
    full = runner._archive_specs(
        root,
        runner.SYMBOLS,
        load_stop_ns=runner.TRADE_STOP_NS,
    )
    smoke = runner._archive_specs(
        root,
        runner.SYMBOLS,
        load_stop_ns=runner._smoke_stop(1),
    )

    assert len(full) == 450
    assert len(smoke) == 20
    assert sum(spec.kind == "monthly" for spec in full) == 150
    assert sum(spec.kind == "daily" for spec in full) == 300
    assert all(spec.path.is_file() for spec in full)
    assert all(root.resolve() in spec.path.resolve().parents for spec in full)
    assert full[0].period == "2025-03"
    assert full[-1].period == "2026-06-30"


@pytest.mark.parametrize("unit", ("us", "ms"))
def test_local_zip_parser_accepts_exact_microsecond_or_millisecond_grid(
    tmp_path: Path,
    unit: str,
) -> None:
    symbol = "BTCUSDT"
    period = "2025-03-01"
    start = runner.HISTORY_START_NS
    stop = start + 2 * runner.ONE_MINUTE_NS
    path = tmp_path / symbol / f"{symbol}-1m-{period}.zip"
    _write_archive(
        path,
        symbol=symbol,
        period=period,
        start_ns=start,
        rows=2,
        unit=unit,
    )
    spec = runner.ArchiveSpec(symbol, "daily", period, path, start, stop)

    values, provenance = runner._read_archive(spec)

    assert values.shape == (2, 5)
    assert np.array_equal(values[:, 0].astype(np.int64), [start, start + 60_000_000_000])
    assert np.allclose(values[:, 1:], [[100.0, 101.0, 99.0, 100.5]] * 2)
    assert provenance.rows == 2
    assert len(provenance.sha256) == 64
    assert provenance.path == str(path.resolve())


def test_local_zip_parser_rejects_bad_member_gap_and_ohlc(tmp_path: Path) -> None:
    symbol = "BTCUSDT"
    period = "2025-03-01"
    start = runner.HISTORY_START_NS
    stop = start + 2 * runner.ONE_MINUTE_NS

    wrong_member = tmp_path / "wrong" / symbol / f"{symbol}-1m-{period}.zip"
    _write_archive(
        wrong_member,
        symbol=symbol,
        period=period,
        start_ns=start,
        rows=2,
        member_name="unexpected.csv",
    )
    with pytest.raises(ValueError, match="exactly"):
        runner._read_archive(runner.ArchiveSpec(symbol, "daily", period, wrong_member, start, stop))

    short = tmp_path / "short" / symbol / f"{symbol}-1m-{period}.zip"
    _write_archive(
        short,
        symbol=symbol,
        period=period,
        start_ns=start,
        rows=1,
    )
    with pytest.raises(ValueError, match="contiguous UTC period"):
        runner._read_archive(runner.ArchiveSpec(symbol, "daily", period, short, start, stop))

    invalid = tmp_path / "invalid" / symbol / f"{symbol}-1m-{period}.zip"
    _write_archive(
        invalid,
        symbol=symbol,
        period=period,
        start_ns=start,
        rows=2,
        invalid_ohlc=True,
    )
    with pytest.raises(ValueError, match="OHLC envelope"):
        runner._read_archive(runner.ArchiveSpec(symbol, "daily", period, invalid, start, stop))


def test_smoke_bounds_are_limited_and_never_full_evidence() -> None:
    assert runner._smoke_stop(None) == runner.TRADE_STOP_NS
    assert runner._smoke_stop(1) == (runner.TRADE_START_NS + 1_440 * runner.ONE_MINUTE_NS)
    assert runner._smoke_stop(30) < runner.TRADE_STOP_NS
    with pytest.raises(ValueError, match="one and thirty"):
        runner._smoke_stop(0)
    with pytest.raises(ValueError, match="one and thirty"):
        runner._smoke_stop(31)
    assert runner._terminal_status((), smoke=True) == "SMOKE_COMPLETED_NO_INTERPRETATION"


def test_validate_only_never_calls_backtest(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_market = SimpleNamespace(
        timestamps_ns=np.asarray([runner.HISTORY_START_NS], dtype=np.int64),
        symbols=runner.SYMBOLS,
        decision_start_ns=runner.TRADE_START_NS,
        decision_stop_ns=runner.TRADE_STOP_NS,
    )
    monkeypatch.setattr(
        runner,
        "_load_market",
        lambda config, decision_stop_ns: (fake_market, ()),
    )
    monkeypatch.setattr(runner, "_source_hashes", lambda: {})
    monkeypatch.setattr(runner, "_rehash_archives", lambda provenance: {})

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("validate-only must not run profiles")

    monkeypatch.setattr(runner, "run_all_profiles", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest_low_anchor_momentum.py",
            "--config",
            str(CONFIG_PATH),
            "--validate-only",
        ],
    )

    assert runner.main() == 0
    payload = capsys.readouterr().out
    assert "VALID_LOCAL_ARCHIVES_NO_BACKTEST" in payload
    assert "NO_TRADE" in payload


def test_trade_csv_schema_persists_frozen_and_effective_exit_timestamps() -> None:
    names = {field.name for field in fields(LowAnchorTrade)}

    assert "exit_index" in names
    assert "exit_bar_open_time_ns" in names
    assert "exit_effective_time_ns" in names
    assert "net_return_bps" in names
    assert "stressed_net_return_bps" in names


def test_runner_has_no_network_or_order_dependency() -> None:
    source = Path("scripts/backtest_low_anchor_momentum.py").read_text(encoding="utf-8")

    assert "requests" not in source
    assert "Broker" not in source
    assert "order endpoint" not in source.lower()
    assert "client_secret" not in source
