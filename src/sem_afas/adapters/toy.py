from sem_afas.contracts import Observation, Result


class ToyEpisode:
    def __init__(self, max_moves, start=(0, 0, 0)):
        self.max_moves = max_moves
        self.start = start

    def _observe(self, action, remaining):
        position = tuple(a - b for a, b in zip(self.position, self.start))
        image = memoryview(bytes(4)).cast("B", (2, 2))
        return Observation(image, position, action, remaining)

    def first(self):
        self.position = self.start
        return self._observe(None, self.max_moves)

    def move(self, action, remaining):
        self.position = tuple(a + b for a, b in zip(self.position, action.value))
        return self._observe(action, remaining)

    def finish(self):
        distance = sum(map(abs, self.position))
        return Result("success" if distance == 0 else "wrong_stop", distance)
