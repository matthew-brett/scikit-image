"""Adapt ``_skimage2`` doctest examples for the public ``skimage`` namespace.

Implementation docstrings in ``_skimage2`` use internal imports such as ``from
_skimage2 import data``. `skimage` shims call :func:`adapt_doctests` so
``skimage`` users see and run ``skimage`` docstring examples instead.

:func:`adapt_doctests` never modifies implementation objects from
``_skimage2``.  It returns copies of functions when their doctests need
rewriting, and replaces ``_skimage2`` classes with shim classes (see "Shim
classes" below).

:func:`adapt_doctests` also copies ``__doctest_requires__`` and
``__doctest_skip__`` from ``_skimage2`` implementation modules onto the shim
module so ``pytest-doctestplus`` can skip examples with missing optional
dependencies, and adds ``np`` to the shim module namespace for doctest runners.
"""

from __future__ import annotations

import functools
import inspect
import re
import types
from collections.abc import Mapping

# For namespace injection
import numpy as np  # noqa: F401


__all__ = ['adapt_doctests']

_DOCTEST_PROMPT_RE = re.compile(
    r'''
    ^(?P<indent>\s*)
    (>>> )
    ''',
    flags=re.VERBOSE,
)

# Search / replace pairs.
_SEARCH_REP_PAIRS = (
    (re.compile(r'import _?skimage2 as ski2'), 'import skimage as ski'),
    (re.compile(r'ski2\.'), 'ski.'),
    (
        re.compile(
            r'''
                (?P<fi>from|import)\ +
                (_?skimage2)
                (?P<connect>[ .])''',
            flags=re.VERBOSE,
        ),
        r'\g<fi> skimage\g<connect>',
    ),
    (re.compile(r'_?skimage2\.'), 'skimage.'),
)


def _adapt_doctest_doc(doc: str | None) -> str | None:
    """Rewrite ``_skimage2`` / ``skimage2`` inside doctest blocks only.

    Parameters
    ----------
    doc : str
        Docstring with doctests changed to use `skimage` instead of
        ``_skimage2`` / ``_skimage2``.

    Returns
    -------
    new_doc : str
        Docstring modified to change ``_skimage2`` / ``skimage2`` examples in
        doctests to use ``skimage`` instead.  If `doc` is None or empty, ``doc
        is new_doc``, otherwise `new_doc` is a new string.
    """
    if not doc:
        return doc

    lines: list[str] = doc.split('\n')
    out: list[str] = []

    while lines:
        line = lines.pop(0)
        if not (match := _DOCTEST_PROMPT_RE.match(line)):
            out.append(line)
            continue
        n_block_indent: int = len(match.group('indent'))
        out.append(_proc_line(line))
        in_doctest_block: bool = True

        while in_doctest_block and lines:
            line = lines.pop(0)
            n_indent = len(line) - len(line.lstrip())
            in_doctest_block = line and (n_indent >= n_block_indent)
            out.append(_proc_line(line) if in_doctest_block else line)

    return '\n'.join(out)


def _proc_line(line):
    for regx, subs in _SEARCH_REP_PAIRS:
        line = regx.sub(subs, line)
    for impl_name, v1_name in _V1_CLASS_NAMES.items():
        line = re.sub(rf'\b{impl_name}\b', v1_name, line)
    return line


# Frozen v1 names of renamed `_skimage2` classes, as {`_skimage2` name: v1
# name}.  The v1 shim module imports a renamed class under its v1 name, as in
# ``from _skimage2.transform import Affine as AffineTransform``.  Its shim
# class gets the v1 name, so that the shim module claims it (see "Shim
# classes" below), and doctests use the v1 name.  Doctest lines are rewritten
# by whole word, so the `_skimage2` name should not also be a common word.
_V1_CLASS_NAMES: dict[str, str] = {}


# Shim classes
#
# Each `_skimage2` class has one shim class: a subclass, shared by all shim
# modules, with adapted doctests.  Shim modules can patch the shim class
# without changing the implementation.  The shim class also inherits from the
# shim classes of the `_skimage2` bases, so the shim classes have the same
# hierarchy as the implementation classes.
#
# Each shim class needs a ``__module__`` where it can be found under its own
# name, for pickle, ``repr`` and doctest collection.  That must be a v1
# (``skimage``) module.  We cannot derive it from the module of the `_skimage2`
# class, because the v1 API is frozen, but `_skimage2` modules may be renamed,
# split or merged.
#
# Instead, the shim module that exports the class under its own name claims
# the shim class (see `_claim`), and so sets its ``__module__``.  Until then,
# the shim class is unclaimed, with ``__module__`` None.  `_shim_class` makes
# a shim class whenever one is first needed, while shim modules are imported:
# for a class in a shim module namespace, or for a parent of another shim
# class.  `as_shim` only uses shim classes that exist.  The first shim module
# that exports the class claims it; later ones get the same shim class.  So a `_skimage2` rename needs only a new
# import path in the shim module.
#
# Once all shim modules are imported, every shim class is claimed; see
# `test_v1_shim_classes_findable`.  For that, a shim module must import even
# private base classes, such as ``_BaseModel``, that it does not use.
#
# Subpackages load lazily, so user code can import one shim module without
# the others.  So that a parent shim class is claimed before user code can see
# it, as in ``ORB.__mro__``, a shim module imports the shim modules that own
# the base classes of its classes, as ``feature/orb.py`` imports ``util``; see
# `test_v1_shim_modules_import_parent_owners`.

# Shim class for each implementation class.
_IMPL_TO_SHIM: dict[type, type] = {}
# Shim classes that no shim module has claimed yet, with ``__module__`` None.
_UNCLAIMED: set[type] = set()


def _shim_class(impl_class):
    """Return the shim class for `impl_class`, making it if necessary."""
    if impl_class in _IMPL_TO_SHIM:
        return _IMPL_TO_SHIM[impl_class]
    shim_parents = [
        _shim_class(base) for base in impl_class.__bases__ if _is_from_skimage2(base)
    ]
    v1_name = _V1_CLASS_NAMES.get(impl_class.__name__, impl_class.__name__)
    shim_class = types.new_class(v1_name, (impl_class, *shim_parents))
    shim_class.__qualname__ = v1_name
    shim_class.__doc__ = _adapt_doctest_doc(impl_class.__doc__)
    shim_class.__module__ = None  # Until a shim module claims the class.
    _add_adapted_methods(shim_class, impl_class)
    _IMPL_TO_SHIM[impl_class] = shim_class
    _UNCLAIMED.add(shim_class)
    return shim_class


def _add_adapted_methods(shim_class, impl_class):
    """Give `shim_class` copies of the methods of `impl_class` with adapted doctests.

    Only methods defined in `impl_class` itself need copies.  Of the dunder
    methods, we only check ``__init__``.
    """
    for name, member in vars(impl_class).items():
        if name.startswith('__') and name != '__init__':
            continue
        is_wrapped = isinstance(member, (staticmethod, classmethod))
        func = member.__func__ if is_wrapped else member
        if not inspect.isroutine(func):
            continue
        adapted_doc = _adapt_doctest_doc(func.__doc__)
        if adapted_doc == func.__doc__:
            continue
        func_copy = _copy_callable(func, adapted_doc, shim_class.__module__)
        func_copy.__qualname__ = f'{shim_class.__qualname__}.{func.__name__}'
        setattr(shim_class, name, type(member)(func_copy) if is_wrapped else func_copy)


def _claim(shim_class, mod_name):
    """Make module `mod_name` the owner of unclaimed `shim_class`.

    The method copies with adapted doctests are owned by `mod_name` too.
    """
    _UNCLAIMED.remove(shim_class)
    shim_class.__module__ = mod_name
    for member in vars(shim_class).values():
        func = getattr(member, '__func__', member)  # Unwrap class/static methods.
        if inspect.isfunction(func):  # A method copy with adapted doctests.
            func.__module__ = mod_name


def _is_from_shim(obj, shim_module: str):
    """True if `obj` is owned by `shim_module`."""
    return getattr(obj, '__module__', None) == shim_module


def _is_from_skimage2(obj):
    """True if `obj` is owned by a module in `_skimage2`."""
    # Unclaimed shim classes have ``__module__`` None.
    return (obj.__module__ or '').split('.')[0] == '_skimage2'


def as_shim(obj):
    """Return `obj`, or each item of list `obj`, as an instance of its shim class.

    Objects of classes without a shim class pass through unchanged, such as
    ``FailedEstimation``, which v1 and v2 share.  So the caller must import the
    shim module that owns each shim class it may return.  Changing
    ``__class__`` is safe because shim classes add no instance state; see
    ``test_shim_classes_add_no_instance_state``.  Only use this on objects
    that the caller has just made: it changes `obj` itself.
    """
    if isinstance(obj, list):
        return [as_shim(item) for item in obj]
    shim_class = _IMPL_TO_SHIM.get(type(obj))
    if shim_class is not None:
        obj.__class__ = shim_class
    return obj


def returns_shim(func, mod_name):
    """Wrap `func` so that it returns shim-class objects; see :func:`as_shim`.

    The wrapper has ``__module__`` `mod_name`, the name of the shim module.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return as_shim(func(*args, **kwargs))

    wrapper.__module__ = mod_name
    return wrapper


def _adapt_obj_doctest(obj, shim_module: str):
    """Return a shim-local view with adapted doctest examples, as necessary

    If a function needs a modified docstring, we return a copy of that
    function, with the modified docstring.

    If `obj` is a class from ``_skimage2``, we return its shim class.

    If no docstring modifications are necessary for a function, or `obj` is
    neither a function nor a class, we return the original object.  We do not
    change other classes, such as those defined in `skimage`, or in other
    packages.
    """
    # Do not adapt anything that is defined in this module.
    if _is_from_shim(obj, shim_module):
        return obj
    if inspect.isroutine(obj):
        original_doc = getattr(obj, '__doc__', None)
        adapted_doc = _adapt_doctest_doc(original_doc)
        if original_doc == adapted_doc:
            return obj
        return _copy_callable(obj, adapted_doc, shim_module)
    if not inspect.isclass(obj):
        return obj
    if not _is_from_skimage2(obj) or getattr(obj, '_is_protocol', False):
        # A shim class, a class defined in skimage, a class from another
        # package, such as a NumPy scalar type, or a protocol, which only
        # describes other classes.
        return obj
    return _shim_class(obj)


def adapt_doctests(
    ns: Mapping[str, object],
    *,
    skip_names: tuple[str, ...] = (),
) -> None:
    """Adapt docstrings for callables and classes exported from a shim module

    Classes from ``_skimage2`` imported into `ns` are replaced with their
    shim classes (see "Shim classes" above).  Other classes are not changed.

    ns : Mapping
        Namespace of shim module.  Usually generated by passing result of
        ``globals()`` from within shim module ``__init__``.  `ns` should define
        at least the ``__name__`` element.  We modify `ns` in-place.
    skip_names : tuple of str, optional, keyword-only
        Names of objects to pass through without modification.

    Returns
    -------
    None
    """
    if not isinstance(ns, dict):
        raise TypeError('adapt_doctests expects a mutable mapping such as globals()')
    shim_module = ns.get('__name__')
    skip = set(skip_names)
    # Collect implementing modules for functions / classes in namespace.
    # Adapt doctests for functions / classes.
    impl_modules: set[types.ModuleType] = set()
    for name, obj in list(ns.items()):
        if name.startswith('__') or name in skip or inspect.ismodule(obj):
            continue
        if not (inspect.isroutine(obj) or inspect.isclass(obj)):
            continue
        impl_module = inspect.getmodule(obj)
        if impl_module is not None:
            impl_modules.add(impl_module)
        adapted = _adapt_obj_doctest(obj, shim_module=shim_module)
        # The first shim module exporting a shim class under its own name
        # claims it; see "Shim classes" above.  An alias does not claim.
        if adapted in _UNCLAIMED and name == adapted.__name__:
            _claim(adapted, shim_module)
        ns[name] = adapted

    # Apply doctest-plus markers from original implementions.
    if impl_modules:
        _sync_doctest_markers(ns, impl_modules, shim_module)

    module_doc = ns.get('__doc__')
    adapted_module_doc = _adapt_doctest_doc(module_doc)
    if adapted_module_doc != module_doc:
        ns['__doc__'] = adapted_module_doc

    # Add NumPy `np` to module namespace for doctest compatibility.
    ns.setdefault('np', np)


def _sync_doctest_markers(
    ns: dict,
    impl_modules: set[types.ModuleType],
    shim_module: str,
) -> None:
    """Copy pytest-doctestplus skip metadata from implementation modules."""
    requires = dict(ns.get('__doctest_requires__', {}))
    skip = list(ns.get('__doctest_skip__', []))

    for impl_module in impl_modules:
        for key, mods in getattr(impl_module, '__doctest_requires__', {}).items():
            merged = requires.setdefault(key, [])
            merged.extend(m for m in mods if m not in merged)

        for pattern in getattr(impl_module, '__doctest_skip__', []):
            if pattern not in skip:
                skip.append(pattern)

    if requires:
        ns['__doctest_requires__'] = requires
    if skip:
        ns['__doctest_skip__'] = skip


def _copy_callable(obj, adapted_doc, module_name):
    """Make copy of function `obj` with given ``__doc__`` and ``__module__``."""
    new_func = types.FunctionType(
        obj.__code__,
        obj.__globals__,
        obj.__name__,
        obj.__defaults__,
        obj.__closure__,
    )
    functools.update_wrapper(new_func, obj)
    new_func.__kwdefaults__ = obj.__kwdefaults__
    new_func.__doc__ = adapted_doc
    new_func.__module__ = module_name
    return new_func
