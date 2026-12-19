import copy

import pytest

from neuroanalysis import stimuli
from neuroanalysis.data.loaders.acq4_stimulus import (
    LegacyStateError, legacy_attr, legacy_item_stimulus, legacy_sum_attr, prepend_holding,
)

# items in the format written by acq4's pre-neuroanalysis stimulus generator
LEGACY_PULSE = {
    'type': 'pulse',
    'start': {'sequence': 'off', 'value': 0.01},
    'length': {'sequence': 'off', 'value': 0.02},
    'amplitude': {'sequence': 'off', 'value': -5e-11},
    'sum': {'affect': 'length', 'sequence': 'off', 'value': 1e-12},
}

LEGACY_TRAIN = {
    'type': 'pulseTrain',
    'start': {'sequence': 'off', 'value': 0.05},
    'length': {'sequence': 'list', 'list': '1*ms, 2*ms', 'randomize': True, 'value': 0.001},
    'amplitude': {'sequence': 'off', 'value': 1e-9},
    'sum': {'affect': 'amplitude', 'sequence': 'off', 'value': 1e-12},
    'period': {'sequence': 'range (step)', 'start': 0.01, 'stop': 0.03, 'step size': 0.01, 'value': 0.02},
    'pulse_number': {'sequence': 'off', 'value': 4},
}


def test_legacy_items():
    assert legacy_item_stimulus('P', copy.deepcopy(LEGACY_PULSE)) == stimuli.SquarePulse(
        start_time=0.01, duration=0.02, amplitude=-5e-11, description='P')
    assert legacy_item_stimulus('T', copy.deepcopy(LEGACY_TRAIN)) == stimuli.SquarePulseTrain(
        start_time=0.05, n_pulses=4, pulse_duration=0.001, amplitude=1e-9, interval=0.02, description='T')
    interpulse = dict(copy.deepcopy(LEGACY_TRAIN), interpulse_length={'sequence': 'off', 'value': 0.01})
    del interpulse['period']
    assert legacy_item_stimulus('T', interpulse).interval == 0.01


def test_legacy_single_pulse_longer_than_period():
    # the legacy generator allowed this, and so does SquarePulseTrain: one pulse can't overlap another
    item = dict(copy.deepcopy(LEGACY_TRAIN), period={'sequence': 'off', 'value': 0.0005},
                pulse_number={'sequence': 'off', 'value': 1})
    assert legacy_item_stimulus('T', item) == stimuli.SquarePulseTrain(
        start_time=0.05, n_pulses=1, pulse_duration=0.001, amplitude=1e-9, interval=0.0005, description='T')
    train = legacy_item_stimulus('T', copy.deepcopy(LEGACY_TRAIN), {'pulse_number': 1, 'period': 0.0005})
    assert (train.n_pulses, train.interval) == (1, 0.0005)


def test_legacy_overlapping_train_rejected():
    with pytest.raises(ValueError, match='overlap'):
        legacy_item_stimulus('T', copy.deepcopy(LEGACY_TRAIN), {'period': 0.0005})


def test_legacy_missing_params_take_defaults():
    assert legacy_item_stimulus('P', {'type': 'pulse', 'amplitude': {'sequence': 'off', 'value': 1.0}}) == (
        stimuli.SquarePulse(start_time=0.01, duration=0.01, amplitude=1.0, description='P'))
    assert legacy_item_stimulus('T', {'type': 'pulseTrain'}) == stimuli.SquarePulseTrain(
        start_time=0.01, n_pulses=10, pulse_duration=0.005, amplitude=0, interval=0.01, description='T')


def test_legacy_float_pulse_count_rounds():
    item = dict(copy.deepcopy(LEGACY_TRAIN), pulse_number={'sequence': 'off', 'value': 2.9999999})
    assert legacy_item_stimulus('T', item).n_pulses == 3
    assert legacy_item_stimulus('T', copy.deepcopy(LEGACY_TRAIN), {'pulse_number': 4.9999999}).n_pulses == 5


@pytest.mark.parametrize('item, values, attr, expected', [
    (LEGACY_PULSE, {'sum': -2e-12}, 'duration', 0.04),  # affect=length: sum / amplitude
    (LEGACY_PULSE, {'sum': -2e-12, 'amplitude': -1e-10}, 'duration', 0.02),  # sequenced amplitude used
    (LEGACY_TRAIN, {'sum': 3e-12}, 'amplitude', 3e-9),  # affect=amplitude: sum / pulse_duration
    (LEGACY_TRAIN, {'sum': 3e-12, 'length': 0.002}, 'amplitude', 1.5e-9),
])
def test_legacy_sequenced_sum(item, values, attr, expected):
    assert getattr(legacy_item_stimulus('X', copy.deepcopy(item), values), attr) == pytest.approx(expected)


def test_legacy_values_replace_saved():
    stim = legacy_item_stimulus('P', copy.deepcopy(LEGACY_PULSE), {'amplitude': 2e-10, 'start': 0.03})
    assert stim == stimuli.SquarePulse(start_time=0.03, duration=0.02, amplitude=2e-10, description='P')


def test_legacy_attr_names():
    assert legacy_attr('T', LEGACY_TRAIN, 'period') == 'interval'
    assert legacy_attr('T', LEGACY_TRAIN, 'amplitude') == 'amplitude'
    assert legacy_sum_attr('P', LEGACY_PULSE) == 'duration'
    assert legacy_sum_attr('T', LEGACY_TRAIN) == 'amplitude'


def test_legacy_unknown_type_or_param():
    with pytest.raises(LegacyStateError):
        legacy_item_stimulus('S', {'type': 'sineWave'})
    with pytest.raises(LegacyStateError):
        legacy_attr('S', {'type': 'sineWave'}, 'start')
    with pytest.raises(LegacyStateError):
        legacy_item_stimulus('P', copy.deepcopy(LEGACY_PULSE), {'bogus': 1})


def test_prepend_holding():
    pulse = stimuli.SquarePulse(start_time=0.01, duration=0.02, amplitude=1e-10)
    stim = prepend_holding(stimuli.Stimulus('root', units='A', items=[pulse]), -5e-11)
    offset, item = stim.items
    assert offset == stimuli.Offset(-5e-11, description='holding')
    assert item is pulse
    assert stim.eval(n_pts=10, sample_rate=1000).data[0] == -5e-11
    assert prepend_holding(stimuli.Stimulus('root', items=[pulse]), 0).items == (pulse,)
