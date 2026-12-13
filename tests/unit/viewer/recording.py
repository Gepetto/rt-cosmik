"""A Rerun recording saved to a file and read back, for tests of what is drawn."""
import rerun as rr
from rerun.chunk import RrdReader


class Recorded:
    """A recording stream saving to ``path``; :meth:`read` closes it and reads it back."""

    def __init__(self, path):
        self.path = str(path)
        self.stream = rr.RecordingStream("rtcosmik_test")
        self.stream.save(self.path)

    def read(self, timeline="frame"):
        """``{entity path: [(time on ``timeline``, None if static, {component: value})]}``,
        rows in order."""
        self.stream.flush()
        self.stream.disconnect()
        rows = {}
        for chunk in RrdReader(self.path).store().stream():
            columns = chunk.to_record_batch().to_pydict()
            frames = columns.get(timeline, [None] * chunk.num_rows)
            components = {name: values for name, values in columns.items()
                          if ":" in name}
            for row in range(chunk.num_rows):
                values = {name: column[row] for name, column in components.items()
                          if column[row] is not None}
                rows.setdefault(chunk.entity_path, []).append(
                    (None if chunk.is_static else frames[row], values))
        for entries in rows.values():
            entries.sort(key=lambda entry: (entry[0] is not None,
                                            0 if entry[0] is None else entry[0]))
        return rows

    @staticmethod
    def under(rows, prefix):
        """The entity paths drawn under ``prefix``."""
        return sorted(path for path in rows if path.startswith(prefix))

    @staticmethod
    def at(rows, path, component, frame=None):
        """The value of ``component`` (e.g. "Points3D:positions") on ``path``, static or at ``frame``."""
        for when, values in rows.get(path, []):
            if when == frame and component in values:
                return values[component]
        raise KeyError(f"{path} has no {component} at frame {frame}")
