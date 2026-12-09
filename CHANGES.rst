1.0.4 (2026-12-09)
==================

Breaking Changes
----------------

- Update the ``init`` for the ``WCS`` so that it requires either:

     - All of ``input_frame``, ``output_frame``, and ``forward_transform`` to
       be properly provided.

     - The ``forward_transform`` provided in the form of a "pipeline", i.e., a
       list of tuples of (frame name or CoordinateFrame, transform (or None
       for the final step)).

  This is a breaking change due to the fact that before one could make
  ``input_frame`` and/or ``forward_transform`` optional (``None``). Now they
  are required so that the WCS has a well-defined place to lookup the
  metadata for handing the input/output values to the WCS. (`#692
  <https://github.com/spacetelescope/gwcs/issues/692>`_)
- Drop support for Python 3.11. The minimum supported Python version is now
  3.12. (`#760 <https://github.com/spacetelescope/gwcs/issues/760>`_)


New Features
------------

- Add an enum to define the options for ``axis_type`` arguments in functions.
  (`#677 <https://github.com/spacetelescope/gwcs/issues/677>`_)
- Add more complete type hinting for the general GWCS API. (`#695
  <https://github.com/spacetelescope/gwcs/issues/695>`_)
- Clean up internal code flow so that the entire GWCS Native API follows common
  code
  paths. This enables the Native API to properly handle various forms of inputs
  in
  a consistent manner so that evaluation and inverse have the same input
  handling
  behavior. This means HLO and quantities should function properly as they are
  passed
  into these portions of the Native API.

  Also allows for quantities to be passed into the "low-level APE 14 API"
  without
  raising errors. (`#696 <https://github.com/spacetelescope/gwcs/issues/696>`_)
- Deprecate the ``BaseCoordinateFrame`` and replace it with the
  ``CoordinateFrameProtocol`` protocol. (`#722
  <https://github.com/spacetelescope/gwcs/issues/722>`_)
- Improve the implementation of the ``EmptyFrame`` so that it can be used
  within GWCS
  and other code without special handling. Note that now the code will raise an
  error whenever the user tries to use ``EmptyFrame`` with units as this
  violates the
  expectations of the normal GWCS API. (`#724
  <https://github.com/spacetelescope/gwcs/issues/724>`_)
- Added `gwcs.spectroscopy.RefractedAngleSineModel` and
  `gwcs.spectroscopy.WavelengthFromGrismEquation` for FITS ``-GRA``/``-GRI``
  grism coordinates, while keeping
  `gwcs.spectroscopy.WavelengthFromGratingEquation` focused on the classic
  two-input grating equation. (`#745
  <https://github.com/spacetelescope/gwcs/issues/745>`_)
- Add deprecations for parts of the ``gwcs.region`` module that are being
  removed
  in a future release. (`#756
  <https://github.com/spacetelescope/gwcs/issues/756>`_)
- Centralize the type hint aliases. (`#764
  <https://github.com/spacetelescope/gwcs/issues/764>`_)


Bug Fixes
---------

- Fix bug with ``axes_order`` permuting the properties of a ``CoordinateFrame``
  when
  it is serialized and deserialized from ASDF. (`#687
  <https://github.com/spacetelescope/gwcs/issues/687>`_)
- Bugfix for circumstances that occur when the number of parameters for a model
  is 0, which can lead to `~astropy.modeling.Model.uses_quantity` giving
  erroneous results by defaulting to `True`. (`#709
  <https://github.com/spacetelescope/gwcs/issues/709>`_)
- Resolve use of private API in GWCS. (`#744
  <https://github.com/spacetelescope/gwcs/issues/744>`_)


Other Changes
-------------

- Add deprecation warnings for the

  - Initializing ``WCS`` with a `None` ``input_frame``.
  - Initializing ``WCS`` with a `None` ``forward_transform``.
  - Passing a string in place of a ``CoordinateFrame`` to the ``WCS``
    initializer.

  These warnings will become errors in the next major release. (`#714
  <https://github.com/spacetelescope/gwcs/issues/714>`_)


1.0.3 (2026-02-12)
==================

Bug Fixes
---------

- Bugfix for supporting non-coordinate inputs to transforms supporting
  quantities. (`#706 <https://github.com/spacetelescope/gwcs/issues/706>`_)


1.0.2 (2026-02-11)
==================

Bug Fixes
---------

- Fix two bugs in the ``LabelMapperConverter``:

     1. When roundtripping a ``LabelMapperArray``, with a non-default number
        of ``inputs``, deserialization fails because the init of the
        ``LabelMapperArray`` will set the number of inputs in the model to the
        default value of 2, which is then attempted to be overridden by later
        deseriaization methods.

     2. The converter fails when ``lazy_load`` is set to false and the
        ``mapper`` is an array.

  Both of these issues have been resolved. (`#701
  <https://github.com/spacetelescope/gwcs/issues/701>`_)


1.0.1 (2026-01-22)
==================

Bug Fixes
---------

- Fix gwcs evaluation when the input or output frames are ``None`` or
  ``EmptyFrame``. (`#684 <https://github.com/spacetelescope/gwcs/issues/684>`_)
