"""Tests for the learning rate scheduler."""

import torch

from src.training.learn_schedule import LearnRateScheduler, LearnScheduleIterator


def test_schedule_iterator_basic():
    """Test basic schedule parsing."""
    it = LearnScheduleIterator("0.005:100, 0.001:1000, 0.0001", max_steps=5000)
    rates = list(it)

    assert len(rates) == 3
    assert rates[0] == (0.005, 100)
    assert rates[1] == (0.001, 1000)
    assert rates[2] == (0.0001, 5000)


def test_schedule_iterator_single_rate():
    """Test single rate (no steps specified)."""
    it = LearnScheduleIterator("0.001", max_steps=10000)
    rates = list(it)

    assert len(rates) == 1
    assert rates[0] == (0.001, 10000)


def test_schedule_iterator_resume():
    """Test that resuming skips completed segments."""
    it = LearnScheduleIterator("0.005:100, 0.001:1000, 0.0001", max_steps=5000, cur_step=500)
    rates = list(it)

    assert len(rates) == 2
    assert rates[0] == (0.001, 1000)
    assert rates[1] == (0.0001, 5000)


def test_scheduler_applies_to_optimizer():
    """Test that scheduler updates optimizer learning rate."""
    param = torch.nn.Parameter(torch.randn(5))
    optimizer = torch.optim.AdamW([param], lr=0.0)

    scheduler = LearnRateScheduler("0.01:10, 0.001", max_steps=100, verbose=False)
    scheduler.apply(optimizer, 0)

    assert optimizer.param_groups[0]["lr"] == 0.01

    # Advance past first segment
    scheduler.apply(optimizer, 10)
    assert optimizer.param_groups[0]["lr"] == 0.001


def test_scheduler_finished_flag():
    """Test that finished flag is set when schedule is exhausted."""
    scheduler = LearnRateScheduler("0.01:5", max_steps=5, verbose=False)

    assert not scheduler.finished
    scheduler.step(5)
    assert scheduler.finished


def test_schedule_invalid():
    """Test that invalid schedules raise ValueError."""
    try:
        LearnScheduleIterator("invalid", max_steps=100)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
