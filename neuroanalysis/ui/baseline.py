import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
import pyqtgraph.parametertree as pt

from ..baseline import mode_detrend, mode_filter


class BaselineRemover(QtCore.QObject):
    """Removes baseline from signal, estimated from the mode of the values within a window.

    Methods:

    * mode detrend: subtract a line through the modes of the first and last window
    * sliding mode: subtract a sliding-window mode filter (window steps by half its width)

    todo: turn this into a flowchart-based filter
    """
    def __init__(self):
        QtCore.QObject.__init__(self)
        self.params = pt.Parameter.create(name='baseline', type='bool', value=True, children=[
            {'name': 'method', 'type': 'list', 'limits': ['mode detrend', 'sliding mode'], 'value': 'mode detrend'},
            {'name': 'window', 'type': 'float', 'value': 10e-3, 'dec': True, 'minStep': 1e-6, 'limits': [1e-6, None], 'suffix': 's', 'siPrefix': True},
        ])

    def process(self, trace):
        if self.params.value() is False:
            return trace
        w = int(self.params['window'] / trace.dt)
        method = self.params['method']
        if method == 'mode detrend':
            data = mode_detrend(trace.data, window=w)
        elif method == 'sliding mode':
            data = trace.data - mode_filter(trace.data, window=w)
        else:
            raise ValueError(f"unknown baseline method {method!r}")
        return trace.copy(data=data)
