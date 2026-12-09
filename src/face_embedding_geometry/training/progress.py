"""Rich training dashboard with epoch progress and GPU memory usage."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import torch

from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from ..datasets.partitions import index_metadata, open_index
from ..utils.config import load_config


def gpu_memory_text(device: torch.device) -> str:
    """Report allocated tensor memory, not total device consumption."""
    if device.type != "cuda":
        return "CPU"

    allocated = torch.cuda.memory_allocated(device)
    return f"{allocated / 1024**3:.2f} GiB"


class TrainingProgress(Progress):
    """Compact Rich dashboard for PyTorch training."""

    STATUS_STYLES = {
        "TRAINING": "bold bright_cyan",
        "WATCHING LOG": "bold bright_cyan",
        "EPOCH COMPLETE": "bold bright_green",
        "PAUSED": "bold yellow",
        "INTERRUPTED": "bold red",
    }

    def __init__(self, *, get_time=None):
        super().__init__(
            SpinnerColumn(style="bright_cyan"),
            BarColumn(
                bar_width=None,
                complete_style="bright_cyan",
                finished_style="bright_green",
                pulse_style="cyan",
            ),
            console=Console(stderr=True),
            refresh_per_second=4,
            speed_estimate_period=180.0,
            get_time=get_time,
            expand=True,
        )

        self.time_remaining = TimeRemainingColumn(compact=True)

    def epoch_eta(self, task) -> Text:
        """Wait for enough new measurements, including after a mid-epoch resume."""
        eta = Text("Epoch ETA ", style="dim")
        new_batches = task.completed - task.fields.get("initial_completed", 0)
        if not task.finished and ((task.elapsed or 0) < 30 or new_batches < 10):
            eta.append("--:-- (warming up)")
        else:
            eta.append_text(self.time_remaining.render(task))
        return eta

    @staticmethod
    def _metric(label: str, value: str) -> Panel:
        """Render a compact metric card."""
        return Panel(
            Text(str(value), style="bold bright_white"),
            title=Text(label, style="dim"),
            title_align="left",
            border_style="bright_black",
            padding=(0, 1),
            expand=True,
        )

    def get_renderables(self):
        """Render a dashboard for each active training task."""
        for task in self.tasks:
            status = task.fields.get("status", "TRAINING")
            status_style = self.STATUS_STYLES.get(status, "white")

            # Header
            header = Table.grid(expand=True)
            header.add_column(ratio=1)
            header.add_column(justify="right")

            header.add_row(
                Text(task.description, style="bold bright_white"),
                Text(status, style=status_style),
            )

            # Progress bar
            progress_bar = self.make_tasks_table([task])

            # Step details and ETA
            details = Table.grid(expand=True)
            details.add_column(ratio=1)
            details.add_column(justify="right")

            total = int(task.total or 0)
            completed = int(task.completed)

            step_text = Text()
            step_text.append(
                f"{task.percentage:.1f}%",
                style="bold bright_cyan",
            )
            step_text.append(
                f"  ·  {completed:,}/{total:,} steps",
                style="dim",
            )

            details.add_row(step_text, self.epoch_eta(task))

            # Metric cards
            metrics = Table.grid(
                expand=True,
                padding=(0, 1),
            )

            metric_columns = 4 if self.console.size.width >= 100 else 2
            for _ in range(metric_columns):
                metrics.add_column(ratio=1)

            cards = (
                self._metric("Mean loss", task.fields.get("loss", "--")),
                self._metric("Sampled Top-1", task.fields.get("accuracy", "--")),
                self._metric("Learning rate", task.fields.get("learning_rate", "--")),
                self._metric("GPU allocated", task.fields.get("gpu_memory", "--")),
            )
            for start in range(0, len(cards), metric_columns):
                metrics.add_row(*cards[start : start + metric_columns])

            # Main dashboard
            dashboard = Group(
                header,
                Text(""),
                progress_bar,
                details,
                Text(""),
                metrics,
            )

            yield Panel(
                dashboard,
                border_style="bright_cyan",
                padding=(1, 2),
                expand=True,
            )


class EpochDashboard:
    """Track the displayed mean for batches observed since this dashboard started."""

    def __init__(self, epochs, steps_per_epoch):
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.progress = None
        self.epoch = None

    def begin(self, epoch, completed, learning_rate, gpu_memory="--", *, status="TRAINING"):
        self.progress = TrainingProgress()
        self.epoch = epoch
        self.task = self.progress.add_task(
            f"Epoch {epoch}/{self.epochs}",
            total=self.steps_per_epoch,
            completed=completed,
            initial_completed=completed,
            learning_rate=f"{learning_rate:.2e}",
            gpu_memory=gpu_memory,
            status=status,
        )
        self.observed = self.accuracy_count = 0
        self.loss_sum = self.accuracy_sum = 0.0
        self.progress.start()

    def update(self, row, gpu_memory="--", *, status="TRAINING"):
        finished = row["epoch_finished"]
        epoch = row["epoch"] if finished else row["epoch"] + 1
        completed = self.steps_per_epoch if finished else row["global_step"] % self.steps_per_epoch
        if self.progress is None or self.epoch != epoch:
            self.close("EPOCH COMPLETE")
            self.begin(epoch, max(0, completed - 1), row["learning_rate"], gpu_memory, status=status)
        self.observed += 1
        self.loss_sum += row["loss"]
        if row.get("accuracy") is not None:
            self.accuracy_count += 1
            self.accuracy_sum += row["accuracy"]
        self.progress.update(
            self.task,
            completed=completed,
            loss=f"{self.loss_sum / self.observed:.4f}",
            accuracy=f"{100 * self.accuracy_sum / self.accuracy_count:.2f}%" if self.accuracy_count else "--",
            learning_rate=f"{row['learning_rate']:.2e}",
            gpu_memory=gpu_memory,
        )
        if finished:
            self.close("EPOCH COMPLETE")

    def close(self, status=None):
        if self.progress is not None:
            if status is not None:
                self.progress.update(self.task, status=status)
            self.progress.stop()
            self.progress = None


def records(stream):
    """Yield complete appended rows, leaving a partly written record for the next poll."""
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(pos)
            return
        yield json.loads(line)


def watch(log, epochs, steps_per_epoch, *, once=False):
    """Render an existing log without starting a model or contacting CUDA."""
    dashboard = EpochDashboard(epochs, steps_per_epoch)
    with log.open("rb") as stream:
        if stream.seek(0, 2) > 65536:
            stream.seek(-65536, 2)
            stream.readline()
        else:
            stream.seek(0)
        latest = None
        for latest in records(stream):
            pass
        if latest is not None:
            dashboard.update(latest, status="WATCHING LOG")
        elif once:
            raise ValueError("The training log does not contain a complete step yet")
        try:
            while not once and (latest is None or latest["global_step"] < epochs * steps_per_epoch):
                for latest in records(stream):
                    dashboard.update(latest, status="WATCHING LOG")
                time.sleep(0.5)
        finally:
            dashboard.close()


def main():
    parser = argparse.ArgumentParser(description="Watch the latest training attempt from its JSONL log.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--once", action="store_true", help="Print only the latest complete step")
    args = parser.parse_args()
    config = load_config(args.config)
    training = config["training"]
    output = Path(training["output_dir"])
    latest = max(output.glob("steps_from_*_attempt_*.jsonl"), key=lambda path: path.stat().st_mtime_ns, default=None)
    if latest is None:
        parser.error(f"No training log found in {output}")
    with closing(open_index(config["dataset"]["index"])) as connection:
        samples = index_metadata(connection)["partitions"]["train"]["num_samples"]
    batches = samples // training["batch_size"]
    batches = min(batches, training.get("steps_per_epoch", batches))
    if batches < 1:
        parser.error("The training split has no complete batch")
    try:
        watch(latest, training["epochs"], batches, once=args.once)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
