import numpy as np


def markdown_table(frame, digits=3):
    """A DataFrame as a Markdown table, its index as the first column."""
    def cell(value):
        if isinstance(value, (bool, np.bool_)):
            return '✓' if value else ''
        if isinstance(value, (float, np.floating)):
            return f'{value:.{digits}f}' if np.isfinite(value) else ''
        return escaped(value)

    def escaped(value):
        return str(value).replace('|', '\\|')
    header = ['', *map(escaped, frame.columns)]
    rows = [[escaped(index), *map(cell, row)] for index, row in zip(frame.index, frame.itertuples(index=False))]
    lines = [header, ['---'] * len(header), *rows]
    return '\n'.join('| ' + ' | '.join(line) + ' |' for line in lines)
