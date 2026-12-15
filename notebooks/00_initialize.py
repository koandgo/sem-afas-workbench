import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo
    from sem_afas.adapters.toy import ToyEpisode
    from sem_afas.controllers.stop import StopAtStart
    from sem_afas.evaluation import evaluate

    result = evaluate(ToyEpisode(2), StopAtStart(), 2)
    mo.md(
        f"## Initialization check\n"
        f"Outcome **{result['outcome']}**, "
        f"{result['moves']} moves and {result['images']} image."
    )
    return


if __name__ == "__main__":
    app.run()
