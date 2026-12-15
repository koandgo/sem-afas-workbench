import argparse
import json
from pathlib import Path

from sem_afas.adapters.toy import ToyEpisode
from sem_afas.controllers.stop import StopAtStart
from sem_afas.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description="SEM autofocus workbench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    replay = commands.add_parser("replay")
    replay.add_argument("dataset", type=Path)
    replay.add_argument("--volume", default="vol_01")
    replay.add_argument("--start", type=int, nargs=3, default=(0, 0, 0))
    replay.add_argument("--max-moves", type=int, default=10)
    replay.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.command == "smoke":
        budget = 2
        episode = ToyEpisode(budget)
    else:
        from sem_afas.adapters.fastgym import FastGymEpisode

        budget = args.max_moves
        if budget < 0:
            parser.error("--max-moves must be nonnegative")
        episode = FastGymEpisode(
            args.dataset, args.volume, tuple(args.start), budget,
            margin=2 if args.synthetic else None,
        )
    print(json.dumps(evaluate(episode, StopAtStart(), budget), indent=2))
