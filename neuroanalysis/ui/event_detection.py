import pyqtgraph as pg
from pyqtgraph.Qt import QtCore
import pyqtgraph.parametertree as pt
import numpy as np

from ..event_detection import threshold_events, exp_deconvolve
from ..stats import robust_std
from .baseline import BaselineRemover
from .filter import SignalFilter
from .signal import SignalBlock


class EventDetector(QtCore.QObject):
    """Analyzer to detect transient events from signals such as calcium or voltage indicator
    and current clamp recordings.

    The algorithm is:

    1. Baseline removal (BaselineRemover)
    2. Exponential deconvolution to isolate events (Richardson & Silberberg, J. Neurophysiol 2008);
       its output is one sample shorter than its input
    3. Filtering (SignalFilter)
    4. Threshold detection of events (threshold_events), keeping those that match the polarity
       and reach min peak, min duration and min area

    Amplitudes are measured from 0, so they rely on baseline removal. With 'noise units' checked,
    threshold, min peak and min area are multiples of the preprocessed signal's robust noise level
    (see threshold_scale), so one setting suits signals of different amplitude.

    Signals
    -------
    parameters_changed(self):
        Emitted whenever a parameter has changed that would affect the output
        of the analyzer.

    """
    parameters_changed = QtCore.Signal(object)  # self

    def __init__(self):
        QtCore.QObject.__init__(self)

        self.baseline = BaselineRemover()
        self.filter = SignalFilter()

        self.params = pt.Parameter.create(name='event detection', type='group', children=[
            self.baseline.params,
            {'name': 'deconvolution', 'type': 'bool', 'value': True, 'children': [
                {'name': 'tau', 'type': 'float', 'value': 10e-3, 'suffix': 's', 'siPrefix': True, 'dec': True, 'minStep': 1e-6, 'limits': [1e-6, None]},
            ]},
            self.filter.params,
            {'name': 'threshold', 'type': 'float', 'value': 0.05, 'dec': True, 'minStep': 1e-12},
            {'name': 'noise units', 'type': 'bool', 'value': False},
            {'name': 'polarity', 'type': 'list', 'limits': ['both', 'positive', 'negative'], 'value': 'both'},
            {'name': 'min peak', 'type': 'float', 'value': 0, 'dec': True, 'minStep': 1e-12, 'limits': [0, None]},
            {'name': 'min duration', 'type': 'float', 'value': 0, 'suffix': 's', 'siPrefix': True, 'dec': True, 'minStep': 1e-6, 'limits': [0, None]},
            {'name': 'min area', 'type': 'float', 'value': 0, 'dec': True, 'minStep': 1e-15, 'limits': [0, None]},
        ])
        self.params.sigTreeStateChanged.connect(self._parameters_changed)

    def preprocess(self, trace):
        """Return *trace* (a TSeries) after baseline removal, deconvolution and filtering."""
        trace = self.baseline.process(trace)
        if self.params['deconvolution']:
            trace = exp_deconvolve(trace, self.params['deconvolution', 'tau'])
        return self.filter.process(trace)

    def threshold_scale(self, trace):
        """The factor converting threshold, min peak and min area to the units of a preprocessed trace:
        its robust noise standard deviation (see stats.robust_std) if 'noise units' is checked,
        otherwise 1.
        """
        if not self.params['noise units']:
            return 1.0
        return robust_std(trace.data)

    def detect(self, trace, threshold=None):
        """Return a table (numpy record array, see threshold_events) of events in a preprocessed trace.

        *threshold*, if given, is used instead of the threshold parameter (in the same units).
        """
        assert trace.has_timing, "event duration and area (used by the min duration / min area criteria) need sample timing"
        if threshold is None:
            threshold = self.params['threshold']
        scale = self.threshold_scale(trace)
        events = threshold_events(trace, threshold * scale)
        polarity = self.params['polarity']
        if polarity == 'positive':
            events = events[events['sum'] > 0]
        elif polarity == 'negative':
            events = events[events['sum'] < 0]
        elif polarity != 'both':
            raise ValueError(f"unknown polarity {polarity!r}")
        events = events[np.abs(events['peak']) >= self.params['min peak'] * scale]
        events = events[events['duration'] >= self.params['min duration']]
        events = events[np.abs(events['area']) >= self.params['min area'] * scale]
        return events

    def process(self, trace):
        """Return a table (numpy record array, see threshold_events) of events detected in *trace*,
        a TSeries such as a single calcium signal trace or a single electrode recording.
        """
        return self.detect(self.preprocess(trace))

    def _parameters_changed(self):
        self.parameters_changed.emit(self)


class EventPlotter(QtCore.QObject):
    """Displays an EventDetector's results in two plots (PlotWidget or PlotItem).

    The first plot shows the input signal with tick marks at detected events; the second shows the
    preprocessed signal with a draggable threshold line that sets the detector's threshold parameter.
    """
    def __init__(self, detector, signal_plot, processed_plot):
        QtCore.QObject.__init__(self)
        self.detector = detector
        self.signal_curve = signal_plot.plot()
        self.vticks = pg.VTickGroup(yrange=[0.0, 0.05])
        signal_plot.addItem(self.vticks)
        self.processed_curve = processed_plot.plot()
        self.threshold_line = processed_plot.addLine(y=0, movable=True, pen='g')
        self.threshold_scale = None  # detector.threshold_scale of the displayed trace
        self.threshold_line.sigPositionChanged.connect(self._threshold_line_moved)

    def process(self, trace):
        """Detect events in *trace* (a TSeries), display them, and return them."""
        processed = self.detector.preprocess(trace)
        self.threshold_scale = self.detector.threshold_scale(processed)
        events = self.detector.detect(processed)
        self.signal_curve.setData(trace.time_values, trace.data)
        self.vticks.setXVals(trace.time_values[events['index']])
        self.processed_curve.setData(processed.time_values, processed.data)
        with SignalBlock(self.threshold_line.sigPositionChanged, self._threshold_line_moved):
            self.threshold_line.setValue(self.detector.params['threshold'] * self.threshold_scale)
        return events

    def _threshold_line_moved(self):
        self.detector.params['threshold'] = self.threshold_line.value() / self.threshold_scale
