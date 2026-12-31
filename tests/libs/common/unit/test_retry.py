import asyncio
import logging
from collections.abc import Callable, Iterator
from unittest.mock import patch

import pytest
from common.utils import retry as retry_module
from common.utils.retry import retry_with_backoff


def _is_connection_error(error: Exception) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError))


def _build_operation(outcomes: list[object]):
    remaining_outcomes: Iterator[object] = iter(outcomes)
    calls: list[int] = []

    async def operation() -> object:
        calls.append(1)
        outcome = next(remaining_outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return operation, calls


@pytest.mark.asyncio
async def test_retry_with_backoff_negative_max_retries_raises_value_error() -> None:
    operation, _ = _build_operation(["ok"])
    with pytest.raises(ValueError, match="max_retries must be >= 0"):
        await retry_with_backoff(
            operation, max_retries=-1, is_transient_error=_is_connection_error
        )


@pytest.mark.asyncio
async def test_retry_with_backoff_negative_retry_delay_raises_value_error() -> None:
    operation, _ = _build_operation(["ok"])
    with pytest.raises(ValueError, match="retry_delay must be >= 0"):
        await retry_with_backoff(
            operation, retry_delay=-0.1, is_transient_error=_is_connection_error
        )


@pytest.mark.asyncio
async def test_retry_with_backoff_forwards_operation_args_and_kwargs() -> None:
    async def add_numbers(first: int, second: int, *, third: int) -> int:
        return first + second + third

    total = await retry_with_backoff(
        add_numbers,
        operation_args=(2, 3),
        operation_kwargs={"third": 5},
        is_transient_error=_is_connection_error,
    )
    assert total == 10


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pick_delay", "expected_delays"),
    [(min, [0.25, 0.5]), (max, [0.5, 1.0])],
)
async def test_retry_with_backoff_transient_errors_retried_with_doubling_delay(
    pick_delay: Callable[[float, float], float],
    expected_delays: list[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    operation, calls = _build_operation(
        [ConnectionError("network"), TimeoutError("timeout"), "ok"]
    )
    retry_reports: list[dict[str, object]] = []
    with (
        patch.object(
            retry_module.random, "uniform", autospec=True, side_effect=pick_delay
        ),
        patch.object(retry_module.asyncio, "sleep", autospec=True) as sleep,
        caplog.at_level(logging.WARNING, logger="common.utils.retry"),
    ):
        outcome = await retry_with_backoff(
            operation,
            max_retries=3,
            retry_delay=0.5,
            is_transient_error=_is_connection_error,
            on_retry=lambda **retry_report: retry_reports.append(retry_report),
        )
    assert (
        outcome,
        len(calls),
        [call.args[0] for call in sleep.await_args_list],
        [(report["attempt"], report["delay"]) for report in retry_reports],
    ) == ("ok", 3, expected_delays, list(enumerate(expected_delays, start=1)))
    assert [
        f"Retrying in {delay:.2f}s" in message
        for delay, message in zip(expected_delays, caplog.messages, strict=True)
    ] == [True, True]


@pytest.mark.asyncio
async def test_retry_with_backoff_callers_failing_together_wait_different_times() -> (
    None
):
    async def fail_every_call() -> None:
        raise ConnectionError("down")

    delays_by_attempt: dict[int, list[float]] = {1: [], 2: [], 3: []}

    def record_delay(*, attempt: int, delay: float, **_: object) -> None:
        delays_by_attempt[attempt].append(delay)

    with patch.object(retry_module.asyncio, "sleep", autospec=True):
        await asyncio.gather(
            *(
                retry_with_backoff(
                    fail_every_call,
                    is_transient_error=_is_connection_error,
                    on_retry=record_delay,
                )
                for _ in range(50)
            ),
            return_exceptions=True,
        )

    for attempt, longest_delay in ((1, 1.0), (2, 2.0), (3, 4.0)):
        delays = delays_by_attempt[attempt]
        assert len(set(delays)) == 50
        assert longest_delay / 2 <= min(delays) <= max(delays) <= longest_delay


@pytest.mark.asyncio
async def test_retry_with_backoff_zero_retry_delay_retries_at_once() -> None:
    operation, _ = _build_operation([ConnectionError("network"), "ok"])
    with patch.object(retry_module.asyncio, "sleep", autospec=True) as sleep:
        await retry_with_backoff(
            operation, retry_delay=0, is_transient_error=_is_connection_error
        )
    assert [call.args[0] for call in sleep.await_args_list] == [0]


@pytest.mark.asyncio
async def test_retry_with_backoff_error_check_refuses_raises_at_once() -> None:
    operation, calls = _build_operation([ValueError("bad input")])
    with patch.object(retry_module.asyncio, "sleep", autospec=True) as sleep:
        with pytest.raises(ValueError, match="bad input"):
            await retry_with_backoff(
                operation, max_retries=5, is_transient_error=_is_connection_error
            )
    assert (len(calls), sleep.await_count) == (1, 0)


@pytest.mark.asyncio
async def test_retry_with_backoff_retries_used_up_raises_last_error() -> None:
    operation, calls = _build_operation(
        [ConnectionError("still down"), ConnectionError("still down")]
    )
    with patch.object(retry_module.asyncio, "sleep", autospec=True) as sleep:
        with pytest.raises(ConnectionError, match="still down"):
            await retry_with_backoff(
                operation,
                max_retries=1,
                retry_delay=0.25,
                is_transient_error=_is_connection_error,
            )
    assert (len(calls), sleep.await_count) == (2, 1)
