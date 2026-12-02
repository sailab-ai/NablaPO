"""Typed config fields: every option is a dataclass field with a type, a default, a help text and its validation
rules. These helpers flatten config dataclasses to dotted keys, check values against their declared types and build
the dataclasses back from a flat mapping."""

import dataclasses
import typing
from dataclasses import dataclass


class _Required:
    """The default of an option without a code default (REQUIRED): a config must set it."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "REQUIRED"

    def __reduce__(self):
        return "REQUIRED"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


REQUIRED = _Required()


def opt(default, help, *, choices=None, min=None, max=None, bitwise=False):
    """A config field. help: what the option computes, its unit and range. bitwise: changing it changes results
    (documented in docs/configuration.md); choices / min / max: validated at load time. default = REQUIRED: the option
    has no code default and every config must set it (resolve and Task construction raise otherwise)."""
    if isinstance(default, list):
        default = tuple(default)
    return dataclasses.field(default=default, metadata=dict(help=help, choices=choices, min=min, max=max,
                                                            bitwise=bitwise))


def group(cls, help=""):
    """A nested config group (a dataclass-typed field)."""
    return dataclasses.field(default_factory=cls, metadata=dict(help=help, group=True))


@dataclass(frozen=True)
class FieldInfo:
    key: str
    type: object
    default: object
    help: str
    choices: tuple | None
    min: float | None
    max: float | None
    bitwise: bool


class ConfigError(ValueError):
    """A config that does not load or validate."""


def schema(cls, prefix=""):
    """{dotted key: FieldInfo} of the leaf fields of a config dataclass (recursively through groups)."""
    out = {}
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        key = f"{prefix}{f.name}"
        t = hints[f.name]
        if dataclasses.is_dataclass(t):
            out.update(schema(t, key + "."))
        else:
            m = f.metadata
            out[key] = FieldInfo(key, t, f.default, m.get("help", ""), m.get("choices"), m.get("min"), m.get("max"),
                                 m.get("bitwise", False))
    return out


def _elem_type(t):
    args = typing.get_args(t)
    return args[0] if args else object


def coerce(info: FieldInfo, value):
    """value checked against the field's type and rules (TOML arrays become tuples); ConfigError otherwise."""
    t = info.type
    origin = typing.get_origin(t)

    def bad(why):
        return ConfigError(f"{info.key} = {value!r}: {why}")

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise bad("expected an array")
        et = _elem_type(t)
        sub = FieldInfo(info.key, et, None, "", None, info.min, info.max, False)
        value = tuple(coerce(sub, v) for v in value)
    elif t is bool:
        if not isinstance(value, bool):
            raise bad("expected true or false")
    elif t is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise bad("expected an integer")
    elif t is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise bad("expected a number")
        value = float(value)
    elif t is str:
        if not isinstance(value, str):
            raise bad("expected a string")
    if info.choices is not None and value not in info.choices:
        raise bad(f"expected one of {list(info.choices)}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if info.min is not None and value < info.min:
            raise bad(f"below the minimum {info.min}")
        if info.max is not None and value > info.max:
            raise bad(f"above the maximum {info.max}")
    return value


def build(cls, flat, prefix=""):
    """An instance of cls from {dotted key: value}; missing keys keep their defaults."""
    hints = typing.get_type_hints(cls)
    kw = {}
    for f in dataclasses.fields(cls):
        key = f"{prefix}{f.name}"
        t = hints[f.name]
        if dataclasses.is_dataclass(t):
            kw[f.name] = build(t, flat, key + ".")
        elif key in flat:
            kw[f.name] = flat[key]
    return cls(**kw)


def missing(obj, prefix=""):
    """Dotted keys of a config dataclass instance whose value is still REQUIRED."""
    return [k for k, v in flatten(obj, prefix).items() if v is REQUIRED]


def check_required(obj, prefix=""):
    """Raise ConfigError naming the options of a config dataclass instance that are REQUIRED and not set."""
    keys = missing(obj, prefix)
    if keys:
        raise ConfigError(f"options without a code default are not set: {', '.join(keys)} (set them in the config)")


def flatten(obj, prefix=""):
    """{dotted key: value} of a config dataclass instance."""
    out = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v):
            out.update(flatten(v, f"{prefix}{f.name}."))
        else:
            out[f"{prefix}{f.name}"] = v
    return out
