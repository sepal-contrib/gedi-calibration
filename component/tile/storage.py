import asyncio

import solara

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import WORK_DIR
from component.scripts import storage


@solara.component
def StorageView():
    refreshed, set_refreshed = solara.use_state(0)
    confirming, set_confirming = solara.use_state(None)
    output_dir = app_state.output_dir.value

    async def measure():
        return await asyncio.to_thread(
            lambda: (storage.caches(WORK_DIR), storage.outputs(WORK_DIR, output_dir)))

    usage = solara.lab.use_task(measure, dependencies=[refreshed, output_dir, app_state.disk_changed.value],
                                prefer_threaded=False)

    def clear(entry):
        storage.clear(entry)
        if entry.kind == 'outputs':
            app_state.set_geostatistical_fit(None)
        app_state.disk_changed.value += 1
        set_confirming(None)
        set_refreshed(refreshed + 1)

    with solara.Column(gap='12px'):
        solara.Markdown(msg('storage.intro', folder=str(WORK_DIR)))
        if not usage.finished:
            solara.ProgressLinear(True)
            return
        cached, written = usage.value
        solara.Markdown(f"#### {msg('storage.caches')}")
        for entry in cached:
            StorageRow(entry, confirming, set_confirming, clear)
        solara.Markdown(f"#### {msg('storage.outputs')}")
        solara.Markdown(msg('storage.outputs_note', folder=output_dir))
        StorageRow(written, confirming, set_confirming, clear)


@solara.component
def StorageRow(entry, confirming, set_confirming, clear):
    with solara.Row(gap='8px', style='align-items: center; flex-wrap: wrap'):
        with solara.Column(gap='0px', style='flex: 1; min-width: 260px'):
            solara.Text(msg(f'storage.kinds.{entry.kind}.name'), style='font-weight: 500')
            solara.Text(msg(f'storage.kinds.{entry.kind}.description'), style='font-size: 0.8rem; opacity: 0.7')
        items = msg('storage.item' if len(entry.paths) == 1 else 'storage.items', count=len(entry.paths))
        solara.Text(msg('storage.usage', size=storage.readable_size(entry.size), items=items,
                        date=storage.readable_date(entry.newest)), style='min-width: 170px; font-size: 0.85rem')
        if confirming == entry.kind:
            solara.Button(msg('storage.confirm'), color='error', small=True, on_click=lambda: clear(entry))
            solara.Button(msg('storage.cancel'), text=True, small=True, on_click=lambda: set_confirming(None))
        else:
            label = msg('storage.clear_outputs') if entry.kind == 'outputs' else msg('storage.clear')
            solara.Button(label, icon_name='mdi-delete-outline', text=True, small=True, disabled=not entry.paths,
                          on_click=lambda: set_confirming(entry.kind))
