from sem_afas.contracts import Action


class StopAtStart:
    def choose(self, history):
        return Action.STOP
