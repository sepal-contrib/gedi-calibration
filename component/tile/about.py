import solara

from component.message import msg


@solara.component
def AboutView():
    solara.Markdown(msg('about.text'))
