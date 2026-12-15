from sem_afas.contracts import Observation, Result


class FastGymEpisode:
    def __init__(self, dataset, volume, start, max_moves, margin=None):
        from sem_fastgym import SEMSimulator

        self._start = start
        self._max_moves = max_moves
        self._sim = SEMSimulator(
            dataset,
            volume_id=volume,
            max_steps=max_moves + 1,
            open_world_margin=margin,
        )

    def first(self):
        frame = self._sim.reset(start=self._start)
        return Observation(
            memoryview(frame).toreadonly(), (0, 0, 0), None, self._max_moves
        )

    def move(self, action, remaining):
        frame, done, _ = self._sim.step(*action.value)
        if done:
            return None
        return Observation(
            memoryview(frame).toreadonly(), self._sim.rel_pos, action, remaining
        )

    def finish(self):
        result = self._sim.stop()
        return Result(result.outcome, result.final_distance)
