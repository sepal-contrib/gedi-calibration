import asyncio

import solara

from component.message import messages


def test_message_catalogue_is_consistent():
    assert messages.check() == ()


def test_app_renders_without_a_sepal_session():
    import app

    async def render():
        box, rc = solara.render(app.Page(), handle_error=False)
        await asyncio.sleep(0.2)
        rc.close()
        return box

    assert asyncio.run(render()) is not None


def test_example_plots_ship_with_the_app_and_load():
    from component.parameter import EXAMPLE_PLOTS
    from component.scripts import pipeline

    columns = pipeline.guess_columns(pipeline.read_columns(str(EXAMPLE_PLOTS)))
    plots = pipeline.read_plots(str(EXAMPLE_PLOTS), columns)

    assert len(plots) == 292
