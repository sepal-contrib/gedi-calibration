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
