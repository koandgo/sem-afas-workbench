import unittest

from sem_afas.adapters.toy import ToyEpisode
from sem_afas.contracts import Action
from sem_afas.controllers.stop import StopAtStart
from sem_afas.evaluation import evaluate


class MovePositiveZ:
    def choose(self, history):
        return Action.Z_PLUS_1


class ExitingEpisode(ToyEpisode):
    def move(self, action, remaining):
        return None


class EvaluationTests(unittest.TestCase):
    def test_stop_at_start(self):
        result = evaluate(ToyEpisode(2), StopAtStart(), 2)
        self.assertEqual(result["outcome"], "success")
        self.assertEqual((result["moves"], result["images"]), (0, 1))

    def test_last_move_is_scored(self):
        result = evaluate(ToyEpisode(1, (-1, 0, 0)), MovePositiveZ(), 1)
        self.assertEqual(result["outcome"], "success")
        self.assertEqual((result["moves"], result["images"]), (1, 2))
        self.assertEqual(result["stop_reason"], "budget")

    def test_exit_counts_move_without_extra_image(self):
        result = evaluate(ExitingEpisode(1), MovePositiveZ(), 1)
        self.assertEqual((result["moves"], result["images"]), (1, 1))
        self.assertEqual(result["stop_reason"], "environment")
