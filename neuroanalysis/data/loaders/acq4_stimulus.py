"""acq4's stimulus conventions: the holding level, and the items of acq4's legacy stimulus generator states.

Importable without acq4, so acq4 (which builds and converts these stimuli) and the acq4 dataset loader
(which reconstructs them from old recordings) share one definition.
"""
from neuroanalysis import stimuli


def prepend_holding(stimulus, holding):
    """Insert an ``Offset(holding)`` described as 'holding' as the first item of root *stimulus*, unless
    *holding* is zero.

    The Offset has no units of its own; *stimulus* carries them. acq4 adds its command holding level to the
    stimuli it records with this, and the acq4 dataset loader adds it to the stimuli it rebuilds from legacy
    generator states, so both give equal items for the same holding level.
    """
    if holding != 0:
        stimulus.insert_item(0, stimuli.Offset(float(holding), description='holding'))
    return stimulus


class LegacyStateError(ValueError):
    """A legacy 'stimuli' state holds an item type or parameter that has no neuroanalysis form."""


def _round_int(value):
    # pulse counts may have been stored (or sequenced) as floats
    return int(round(value))


# legacy type -> (stimulus class, {legacy param name: attr}, {attr: (cast, default for a missing param)});
# legacy 'length' names the item's duration attr. A legacy 'sum' param is duration * amplitude.
_LEGACY_TYPES = {
    'pulse': (stimuli.SquarePulse, {'start': 'start_time', 'length': 'duration'}, {
        'start_time': (float, 0.01),
        'duration': (float, 0.01),
        'amplitude': (float, 0),
    }),
    'pulseTrain': (stimuli.SquarePulseTrain, {
        'start': 'start_time', 'length': 'pulse_duration', 'period': 'interval',
        'interpulse_length': 'interval', 'pulse_number': 'n_pulses'}, {
        'start_time': (float, 0.01),
        'n_pulses': (_round_int, 10),
        'pulse_duration': (float, 0.005),
        'amplitude': (float, 0),
        'interval': (float, 0.01),
    }),
}


def _legacy_type(name, item_state):
    typ = item_state.get('type')
    if typ not in _LEGACY_TYPES:
        raise LegacyStateError(f"Legacy stimulus type {typ!r} of {name!r} has no neuroanalysis form")
    return _LEGACY_TYPES[typ]


def legacy_attr(name, item_state, key):
    """Return the attr of item *name*'s stimulus class that legacy param *key* of *item_state* names."""
    return _legacy_type(name, item_state)[1].get(key, key)


def legacy_sum_attr(name, item_state):
    """Return the attr that the 'sum' param of legacy item *name* sets: its duration attr or 'amplitude'."""
    if item_state['sum'].get('affect', 'length') == 'length':
        return legacy_attr(name, item_state, 'length')
    return 'amplitude'


def legacy_item_args(name, item_state, values=None):
    """Return ``(stimulus class, constructor args)`` of item *name* of a legacy 'stimuli' state.

    *item_state* is the item's saved state; *values* maps legacy param names ('length', 'pulse_number',
    'sum', ...) to values that replace the saved ones, such as one trial's sequence values; a 'sum' value
    sets the param its 'affect' names. Missing params take the legacy generator's defaults. Raises
    LegacyStateError for an item type or param with no neuroanalysis form. The args are not validated.
    """
    values = values or {}
    stim_class, renames, params = _legacy_type(name, item_state)
    given = {key: param_state['value'] for key, param_state in item_state.items() if key not in ('type', 'sum')}
    given.update((key, value) for key, value in values.items() if key != 'sum')
    args = {attr: default for attr, (cast, default) in params.items()}
    for key, value in given.items():
        attr = renames.get(key, key)
        if attr not in params:
            raise LegacyStateError(f"Unknown parameter {key!r} in legacy {item_state['type']} {name!r}")
        args[attr] = params[attr][0](value)
    if 'sum' in values:
        duration_attr = renames['length']
        if legacy_sum_attr(name, item_state) == duration_attr:
            args[duration_attr] = values['sum'] / args['amplitude']
        else:
            args['amplitude'] = values['sum'] / args[duration_attr]
    return stim_class, args


def legacy_item_stimulus(name, item_state, values=None):
    """Return the Stimulus, described as *name*, of item *name* of a legacy 'stimuli' state.

    Arguments are as for `legacy_item_args`. Also raises ValueError for invalid values.
    """
    stim_class, args = legacy_item_args(name, item_state, values)
    return stim_class(**args, description=name)
