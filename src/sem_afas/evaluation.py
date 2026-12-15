from sem_afas.contracts import Action, Controller, Episode


def evaluate(episode: Episode, controller: Controller, max_moves: int) -> dict:
    if max_moves < 0:
        raise ValueError("max_moves must be nonnegative")

    history = [episode.first()]
    actions = []
    moves = 0
    reason = "budget"

    for remaining in range(max_moves, 0, -1):
        action = controller.choose(tuple(history))
        if not isinstance(action, Action):
            raise TypeError("choose() must return an Action")
        actions.append(action.name)
        if action is Action.STOP:
            reason = "controller"
            break
        moves += 1
        frame = episode.move(action, remaining - 1)
        if frame is None:
            reason = "environment"
            break
        history.append(frame)

    result = episode.finish()
    return {
        "outcome": result.outcome,
        "final_distance": result.final_distance,
        "moves": moves,
        "images": len(history),
        "stop_reason": reason,
        "actions": actions,
    }
