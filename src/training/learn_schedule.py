"""
Piecewise learning rate scheduler for textual inversion training.

Implements a step-based learning rate schedule defined as a comma-separated
string of "rate:step" pairs. The scheduler advances through each rate/step
pair sequentially and updates the optimizer's learning rate.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/learn_schedule.py
"""

import logging
from typing import Iterator, List, Optional, Tuple

import torch.optim

logger = logging.getLogger(__name__)


class LearnScheduleIterator:
    """Parses and iterates through a piecewise learning rate schedule.

    The schedule is a comma-separated string where each segment is either:
    - "rate:step" — apply this rate until the given step
    - "rate" — apply this rate until max_steps (must be the last segment)

    Examples:
        "0.005:100, 0.001:1000, 0.0001"
        "0.001"
        "5e-3:500, 1e-3:2000, 1e-4:8000, 1e-5"

    Args:
        learn_rate: Schedule string in "rate:step, rate:step, rate" format.
        max_steps: Total training steps (used as the upper bound for the
            final rate segment).
        cur_step: Current step to resume from. Segments ending before this
            step are skipped.

    Raises:
        ValueError: If the schedule string is malformed or results in no
            applicable rate segments.
    """

    def __init__(
        self,
        learn_rate: str,
        max_steps: int,
        cur_step: int = 0,
    ) -> None:
        self.rates: List[Tuple[float, int]] = []
        self._index = 0

        try:
            pairs = [s.strip() for s in learn_rate.split(",")]
            for pair in pairs:
                parts = pair.split(":")
                if len(parts) == 2:
                    rate = float(parts[0])
                    step = int(parts[1])
                elif len(parts) == 1:
                    rate = float(parts[0])
                    step = max_steps
                else:
                    raise ValueError(f"Invalid schedule segment: '{pair}'")

                if step == -1:
                    step = max_steps

                if step > cur_step:
                    self.rates.append((rate, min(step, max_steps)))

        except (ValueError, AssertionError) as e:
            raise ValueError(
                f"Invalid learn rate schedule: '{learn_rate}'. "
                f"Expected format: '0.005:100, 0.001:1000, 0.0001'. "
                f"Error: {e}"
            ) from e

        if not self.rates:
            raise ValueError(
                f"No applicable learning rate segments found in '{learn_rate}' "
                f"for cur_step={cur_step}, max_steps={max_steps}. "
                f"All schedule steps are <= cur_step."
            )

    def __iter__(self) -> Iterator[Tuple[float, int]]:
        return self

    def __next__(self) -> Tuple[float, int]:
        if self._index >= len(self.rates):
            raise StopIteration
        result = self.rates[self._index]
        self._index += 1
        return result


class LearnRateScheduler:
    """Stateful learning rate scheduler that applies piecewise rates to an optimizer.

    Wraps LearnScheduleIterator and provides a step-based interface for
    advancing through the schedule and updating optimizer learning rates.

    Args:
        learn_rate: Schedule string (see LearnScheduleIterator).
        max_steps: Total training steps.
        cur_step: Current step for resumption.
        verbose: If True, log learning rate changes.

    Example:
        >>> scheduler = LearnRateScheduler("0.005:100, 0.001:1000, 0.0001", 5000)
        >>> for step in range(5000):
        ...     scheduler.apply(optimizer, step)
        ...     if scheduler.finished:
        ...         break
    """

    def __init__(
        self,
        learn_rate: str,
        max_steps: int,
        cur_step: int = 0,
        verbose: bool = True,
    ) -> None:
        self.verbose = verbose
        self.schedules = LearnScheduleIterator(learn_rate, max_steps, cur_step)
        self.learn_rate, self.end_step = next(self.schedules)
        self.finished = False

        if self.verbose:
            logger.info(
                "Learning rate schedule initialized: lr=%.6f until step %d",
                self.learn_rate,
                self.end_step,
            )

    def step(self, step_number: int) -> bool:
        """Check if the learning rate should change at this step.

        Args:
            step_number: Current training step.

        Returns:
            True if the learning rate changed, False otherwise.
        """
        if step_number < self.end_step:
            return False

        try:
            self.learn_rate, self.end_step = next(self.schedules)
            return True
        except StopIteration:
            self.finished = True
            return True

    def apply(
        self,
        optimizer: torch.optim.Optimizer,
        step_number: int,
    ) -> None:
        """Update the optimizer's learning rate if the schedule advances.

        Args:
            optimizer: PyTorch optimizer whose param groups will be updated.
            step_number: Current training step.
        """
        changed = self.step(step_number)

        if changed and self.verbose:
            if self.finished:
                logger.info(
                    "Learning rate schedule completed at step %d (last lr=%.6f)",
                    step_number,
                    self.learn_rate,
                )
            else:
                logger.info(
                    "Learning rate changed to %.6f at step %d (until step %d)",
                    self.learn_rate,
                    step_number,
                    self.end_step,
                )

        for param_group in optimizer.param_groups:
            param_group["lr"] = self.learn_rate
