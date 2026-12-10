"""A button that uploads one file from the user's computer into a folder.

The browser pushes the file in chunks as widget events, which the server writes as they arrive. ipyvuetify's
FileInput instead pulls chunks by pumping a Jupyter kernel's message queue, which the Solara server does not have.
"""
from pathlib import Path

import ipyvue
import traitlets

CHUNK_BYTES = 1024 * 1024


class UploadButton(ipyvue.VueTemplate):
    """Writes the chosen file to `folder` under its base name, replacing an earlier upload of that name, then sets
    `uploaded` to its path."""
    template = traitlets.Unicode('''<template>
  <div>
    <input ref="picker" type="file" :accept="accept" style="display: none" @change="send_file" />
    <v-btn small depressed color="primary" :loading="progress > 0 && progress < 100" @click="$refs.picker.click()">
      <v-icon left small>mdi-upload</v-icon>{{ label }}
    </v-btn>
  </div>
</template>
<script>
modules.export = {
  methods: {
    async send_file(event) {
      const file = event.target.files[0];
      event.target.value = '';
      if (!file) return;
      this.begin({name: file.name, size: file.size});
      for (let offset = 0; offset < file.size; offset += ''' + str(CHUNK_BYTES) + ''') {
        const buffer = await file.slice(offset, offset + ''' + str(CHUNK_BYTES) + ''').arrayBuffer();
        this.chunk({offset}, [buffer]);
      }
      this.end({});
    },
  },
};
</script>''').tag(sync=True)
    label = traitlets.Unicode('Upload').tag(sync=True)
    accept = traitlets.Unicode('').tag(sync=True)
    progress = traitlets.Int(0).tag(sync=True)
    uploaded = traitlets.Unicode('')

    def __init__(self, folder, **kwargs):
        super().__init__(**kwargs)
        self._folder = Path(folder)
        self._target = self._partial = self._out = None
        self._size = 0

    def vue_begin(self, data, *_):
        if self._out:
            self._out.close()
        self._folder.mkdir(parents=True, exist_ok=True)
        self._target = self._folder / Path(str(data['name']).replace('\\', '/')).name
        self._partial = self._target.with_name(self._target.name + '.part')
        self._size = max(int(data['size']), 1)
        self._out = open(self._partial, 'wb')
        self.progress = 1

    def vue_chunk(self, data, buffers=()):
        for buffer in buffers:
            self._out.write(buffer)
        self.progress = max(1, min(99, round(100 * self._out.tell() / self._size)))

    def vue_end(self, *_):
        self._out.close()
        self._out = None
        self._partial.replace(self._target)
        self.progress = 100
        self.uploaded = ''
        self.uploaded = str(self._target)
