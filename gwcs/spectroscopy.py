# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Spectroscopy related models.
"""

import astropy.units as u
import numpy as np
from astropy.modeling.core import Model
from astropy.modeling.parameters import Parameter

__all__ = [
    "AnglesFromGratingEquation3D",
    "PixelFromRefractedAngleSine",
    "RefractedAngleSineFromWavelength",
    "RefractedAngleSineModel",
    "SellmeierGlass",
    "SellmeierZemax",
    "Snell3D",
    "WavelengthFromGratingEquation",
    "WavelengthFromGrismEquation",
    "WavelengthFromRefractedAngleSine",
]


def _grating_term(groove_density, spectral_order):
    return groove_density * spectral_order


def _grism_constant(groove_density, spectral_order, out_of_plane_angle):
    return _grating_term(groove_density, spectral_order) / np.cos(out_of_plane_angle)


def _reference_refracted_angle(  # noqa: PLR0917
    groove_density,
    spectral_order,
    reference_wavelength,
    incident_angle,
    refractive_index,
    out_of_plane_angle,
):
    grism_constant = _grism_constant(groove_density, spectral_order, out_of_plane_angle)
    arcsin_argument = (
        grism_constant * reference_wavelength
    ) - refractive_index * np.sin(incident_angle)
    arcsin_argument_value = u.Quantity(arcsin_argument, copy=False).to_value(u.one)
    if np.any((arcsin_argument_value < -1) | (arcsin_argument_value > 1)):
        msg = (
            "The refracted-angle sine argument is outside the valid arcsin "
            "domain [-1, 1]. Check the supplied grating/grism parameters."
        )
        raise ValueError(msg)
    return np.arcsin(arcsin_argument)


def _adjusted_grating_terms(  # noqa: PLR0917
    alpha_in,
    groove_density,
    spectral_order,
    reference_wavelength,
    refractive_index,
    refractive_index_derivative,
    out_of_plane_angle,
):
    adjusted_incident_angle_sine = (
        refractive_index - refractive_index_derivative * reference_wavelength
    ) * alpha_in
    dispersion_denominator = (
        _grism_constant(groove_density, spectral_order, out_of_plane_angle)
        - refractive_index_derivative * alpha_in
    )
    return adjusted_incident_angle_sine, dispersion_denominator


def _grism_parameter_per_wavelength(  # noqa: PLR0917
    groove_density,
    spectral_order,
    reference_wavelength,
    incident_angle,
    refractive_index,
    refractive_index_derivative,
    out_of_plane_angle,
    camera_angle,
):
    r"""
    Return the reference refracted angle and the grism parameter per wavelength.

    These are :math:`\beta_r`, from `_reference_refracted_angle`, and

    .. math::

        \frac{d\Gamma}{d\lambda} = \frac{G m / \cos\epsilon - n'_r \sin\alpha}
                                        {\cos\beta_r \cos^2\theta},

    which relates a wavelength offset from the reference wavelength to the
    refracted angle (Greisen et al. 2006, Eqs. 82 and 83). Shared by
    `RefractedAngleSineModel` (pixel to refracted angle) and
    `PixelFromRefractedAngleSine` (refracted angle to pixel).
    """
    reference_refracted_angle = _reference_refracted_angle(
        groove_density,
        spectral_order,
        reference_wavelength,
        incident_angle,
        refractive_index,
        out_of_plane_angle,
    )
    grism_parameter_per_wavelength = (
        _grism_constant(groove_density, spectral_order, out_of_plane_angle)
        - refractive_index_derivative * np.sin(incident_angle)
    ) / (np.cos(reference_refracted_angle) * np.cos(camera_angle) ** 2)
    return reference_refracted_angle, grism_parameter_per_wavelength


def _validate_dispersion_denominator(dispersion_denominator, *, atol: float = 1e-15):
    if isinstance(dispersion_denominator, u.Quantity):
        denominator_value = dispersion_denominator.to_value(1 / u.m)
    else:
        denominator_value = np.asarray(dispersion_denominator)
    if np.any(np.isclose(denominator_value, 0.0, atol=atol, rtol=0.0)):
        msg = (
            "The grism dispersion denominator is too close to zero, which "
            "would destabilize the wavelength solution. Check the supplied "
            "grating/grism parameters."
        )
        raise ValueError(msg)


def _pixel_value(pixel: float | np.ndarray | u.Quantity) -> float | np.ndarray:
    """Return ``pixel`` as a plain number of pixels, converting it from ``u.pix``."""
    if isinstance(pixel, u.Quantity):
        return pixel.to_value(u.pix)
    return pixel


class _GratingEquationBase(Model):
    """
    Internal base class for shared grating-equation parameters.
    """

    groove_density = Parameter(default=1, description="Grating ruling density.")
    spectral_order = Parameter(default=1, description="Spectral order.")


class _GrismEquationBase(_GratingEquationBase):
    """
    Internal base class for FITS ``-GRA``/``-GRI`` grating-coordinate models.

    This centralizes the grating/grism parameters shared by every grism model
    so the parameter definitions stay consistent between them.
    """

    reference_wavelength = Parameter(default=0, description="Reference wavelength.")
    refractive_index = Parameter(default=1, description="Refractive index.")
    refractive_index_derivative = Parameter(
        default=0,
        description="Derivative of refractive index with respect to wavelength.",
    )
    out_of_plane_angle = Parameter(default=0, description="Out-of-plane grating angle.")

    def _parameter_values(self) -> dict:
        """Return this model's parameters as keyword arguments, keeping their units."""
        return {
            name: getattr(self, name).quantity
            if getattr(self, name).unit is not None
            else getattr(self, name).value
            for name in self.param_names
        }


class _GrismPixelModelBase(_GrismEquationBase):
    """
    Internal base class for the grism models with a pixel input or output.

    `RefractedAngleSineModel` and its inverse, `PixelFromRefractedAngleSine`,
    take the same parameters: the grating/grism parameters from
    `_GrismEquationBase`, plus the detector geometry defined here (reference
    pixel, dispersion and the incident and camera angles).
    """

    _separable = False
    linear = False

    n_inputs = 1
    n_outputs = 1

    reference_pixel = Parameter(default=0, description="Reference pixel (0-indexed).")
    reference_wavelength = Parameter(default=0, description="Reference wavelength.")
    dispersion = Parameter(default=0, description="Wavelength dispersion per pixel.")
    incident_angle = Parameter(default=0, description="Incident grating angle.")
    camera_angle = Parameter(default=0, description="Camera angle.")

    def __init__(  # noqa: PLR0917
        self,
        reference_pixel: float | u.Quantity = 0,
        reference_wavelength: float | u.Quantity = 0,
        dispersion: float | u.Quantity = 0,
        groove_density: float | u.Quantity = 1,
        spectral_order: float | u.Quantity = 1,
        incident_angle: float | u.Quantity = 0,
        refractive_index: float | u.Quantity = 1,
        refractive_index_derivative: float | u.Quantity = 0,
        out_of_plane_angle: float | u.Quantity = 0,
        camera_angle: float | u.Quantity = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            reference_pixel=reference_pixel,
            reference_wavelength=reference_wavelength,
            dispersion=dispersion,
            groove_density=groove_density,
            spectral_order=spectral_order,
            incident_angle=incident_angle,
            refractive_index=refractive_index,
            refractive_index_derivative=refractive_index_derivative,
            out_of_plane_angle=out_of_plane_angle,
            camera_angle=camera_angle,
            **kwargs,
        )


class RefractedAngleSineModel(_GrismPixelModelBase):
    r"""
    Compute the sine of the refracted angle for FITS ``-GRA``/``-GRI`` spectra.

    Given a pixel coordinate, converts it to a wavelength offset from the
    reference pixel, computes the corresponding refracted angle via the grating
    geometry, and returns its sine, suitable for feeding directly into
    `~gwcs.spectroscopy.WavelengthFromRefractedAngleSine`. Its ``inverse`` is a
    `~gwcs.spectroscopy.PixelFromRefractedAngleSine` with the same parameters.

    In terms of the FITS grism formalism of Greisen et al. (2006), this model
    computes

    .. math::

        \sin\beta, \quad \text{where} \quad
        \beta = \arctan\left(
            -\tan \theta + (\lambda - \lambda_r)\frac{d\Gamma}{d\lambda}
        \right) + \beta_r + \theta.

    Here :math:`\beta` is the refracted angle, :math:`\beta_r` its value at the
    reference wavelength, and :math:`\lambda - \lambda_r` the wavelength offset
    inferred from the pixel coordinate using the supplied dispersion. See Greisen et al.
    (2006), especially the FITS grism equations around Eqs. (77), (82), and
    (83).

    The grating/grism configuration parameters shared with
    `~gwcs.spectroscopy.WavelengthFromGrismEquation` are implemented on a
    common internal base class so that the parameter definitions stay
    consistent between the two models.

    Parameters may be given as plain numbers or as `~astropy.units.Quantity`
    objects. ``reference_wavelength``, ``dispersion``, ``groove_density``,
    ``refractive_index_derivative`` and ``camera_angle`` must either all be
    Quantities or all be plain numbers, with lengths in one consistent unit and
    ``camera_angle`` in radians. Mixing Quantities and plain numbers raises a
    `~astropy.units.UnitConversionError` when the model is evaluated, but plain
    numbers in different length units are not detected and give wrong results.
    The other angles may be plain numbers in radians either way.

    Parameters
    ----------
    reference_pixel : float or `~astropy.units.Quantity`, optional
        Pixel coordinate of the reference point (0-indexed), as a plain number
        or in ``u.pix``. Defaults to ``0``.
    reference_wavelength : float or `~astropy.units.Quantity`, optional
        Wavelength at the reference pixel, in units of length. Defaults to ``0``.
    dispersion : float or `~astropy.units.Quantity`, optional
        Wavelength dispersion per pixel, in units of length per pixel.
        Defaults to ``0``.
    groove_density : float or `~astropy.units.Quantity`, optional
        Grating ruling density, in units of 1/length. Defaults to ``1``.
    spectral_order : float or `~astropy.units.Quantity`, optional
        Spectral order. Dimensionless. Defaults to ``1``.
    incident_angle : float or `~astropy.units.Quantity`, optional
        Incident grating angle, in radians if a plain number. Defaults to ``0``.
    refractive_index : float or `~astropy.units.Quantity`, optional
        Refractive index at the reference wavelength. Dimensionless.
        Defaults to ``1``.
    refractive_index_derivative : float or `~astropy.units.Quantity`, optional
        Derivative of refractive index with respect to wavelength, in units of
        1/length. Defaults to ``0``.
    out_of_plane_angle : float or `~astropy.units.Quantity`, optional
        Out-of-plane grating angle, in radians if a plain number. Defaults to ``0``.
    camera_angle : float or `~astropy.units.Quantity`, optional
        Camera angle, in radians if a plain number. Defaults to ``0``.
    """

    inputs = ("pixel",)
    outputs = ("alpha_out",)

    @staticmethod
    def _wavelength_offset(pixel, reference_pixel, dispersion):
        r"""
        Return the wavelength offset from the reference pixel.

        This is :math:`(p - p_r) \, \delta`. ``pixel`` and ``reference_pixel``
        may each be a plain number or a Quantity in ``u.pix``; both are
        interpreted in pixels. If ``dispersion`` is a Quantity, the result is a
        Quantity in the units of ``dispersion * u.pix``; otherwise it is a plain
        number.
        """
        pixel_offset = _pixel_value(pixel) - _pixel_value(reference_pixel)
        if isinstance(dispersion, u.Quantity):
            pixel_offset = pixel_offset * u.pix
        return pixel_offset * dispersion

    @staticmethod
    def evaluate(  # noqa: PLR0917
        pixel,
        groove_density,
        spectral_order,
        reference_wavelength,
        refractive_index,
        refractive_index_derivative,
        out_of_plane_angle,
        reference_pixel,
        dispersion,
        incident_angle,
        camera_angle,
    ):
        (
            reference_refracted_angle,
            grism_parameter_per_wavelength,
        ) = _grism_parameter_per_wavelength(
            groove_density,
            spectral_order,
            reference_wavelength,
            incident_angle,
            refractive_index,
            refractive_index_derivative,
            out_of_plane_angle,
            camera_angle,
        )
        wavelength_offset = RefractedAngleSineModel._wavelength_offset(
            pixel, reference_pixel, dispersion
        )
        output_angle = (
            np.arctan(
                -np.tan(camera_angle)
                + wavelength_offset * grism_parameter_per_wavelength
            )
            + reference_refracted_angle
            + camera_angle
        )
        return np.sin(output_angle)

    @property
    def inverse(self):
        return PixelFromRefractedAngleSine(**self._parameter_values())


class PixelFromRefractedAngleSine(_GrismPixelModelBase):
    r"""
    Compute the pixel coordinate from the sine of the refracted angle.

    This is the analytic inverse of `~gwcs.spectroscopy.RefractedAngleSineModel`
    for FITS ``-GRA``/``-GRI`` spectra, and takes the same parameters. It
    inverts the refracted-angle relation to recover the pixel,

    .. math::

        p = p_r + \frac{\tan(\beta - \beta_r - \theta) + \tan\theta}
                       {\delta \, d\Gamma/d\lambda},

    where :math:`\sin\beta` is the model input ``alpha_out``, :math:`p_r` is
    ``reference_pixel``, :math:`\delta` is ``dispersion``, :math:`\theta` is
    ``camera_angle``, :math:`\beta_r` is the refracted angle at the reference
    wavelength and :math:`d\Gamma/d\lambda` is the grism parameter per unit
    wavelength, both computed exactly as in
    `~gwcs.spectroscopy.RefractedAngleSineModel`. Inputs with
    :math:`|\sin\beta| > 1` have no physical refracted ray and return NaN.

    Parameters may be given as plain numbers or as `~astropy.units.Quantity`
    objects, following the same rules as
    `~gwcs.spectroscopy.RefractedAngleSineModel`. When ``dispersion`` is a
    Quantity, the output is in ``u.pix``.

    Parameters
    ----------
    reference_pixel : float or `~astropy.units.Quantity`, optional
        Pixel coordinate of the reference point (0-indexed), as a plain number
        or in ``u.pix``. Defaults to ``0``.
    reference_wavelength : float or `~astropy.units.Quantity`, optional
        Wavelength at the reference pixel, in units of length. Defaults to ``0``.
    dispersion : float or `~astropy.units.Quantity`, optional
        Wavelength dispersion per pixel, in units of length per pixel.
        Defaults to ``0``.
    groove_density : float or `~astropy.units.Quantity`, optional
        Grating ruling density, in units of 1/length. Defaults to ``1``.
    spectral_order : float or `~astropy.units.Quantity`, optional
        Spectral order. Dimensionless. Defaults to ``1``.
    incident_angle : float or `~astropy.units.Quantity`, optional
        Incident grating angle, in radians if a plain number. Defaults to ``0``.
    refractive_index : float or `~astropy.units.Quantity`, optional
        Refractive index at the reference wavelength. Dimensionless.
        Defaults to ``1``.
    refractive_index_derivative : float or `~astropy.units.Quantity`, optional
        Derivative of refractive index with respect to wavelength, in units of
        1/length. Defaults to ``0``.
    out_of_plane_angle : float or `~astropy.units.Quantity`, optional
        Out-of-plane grating angle, in radians if a plain number. Defaults to ``0``.
    camera_angle : float or `~astropy.units.Quantity`, optional
        Camera angle, in radians if a plain number. Defaults to ``0``.
    """

    inputs = ("alpha_out",)
    outputs = ("pixel",)

    @staticmethod
    def evaluate(  # noqa: PLR0917
        alpha_out,
        groove_density,
        spectral_order,
        reference_wavelength,
        refractive_index,
        refractive_index_derivative,
        out_of_plane_angle,
        reference_pixel,
        dispersion,
        incident_angle,
        camera_angle,
    ):
        (
            reference_refracted_angle,
            grism_parameter_per_wavelength,
        ) = _grism_parameter_per_wavelength(
            groove_density,
            spectral_order,
            reference_wavelength,
            incident_angle,
            refractive_index,
            refractive_index_derivative,
            out_of_plane_angle,
            camera_angle,
        )
        # Sines with no physical refracted ray (|sin(beta)| > 1) map to NaN.
        physical = np.abs(alpha_out) <= 1
        refracted_angle = np.arcsin(np.where(physical, alpha_out, np.nan))
        wavelength_offset = (
            np.tan(refracted_angle - reference_refracted_angle - camera_angle)
            + np.tan(camera_angle)
        ) / grism_parameter_per_wavelength

        pixel_offset = wavelength_offset / dispersion
        if isinstance(dispersion, u.Quantity):
            return pixel_offset.to(u.pix) + _pixel_value(reference_pixel) * u.pix
        return pixel_offset + _pixel_value(reference_pixel)

    @property
    def return_units(self):
        if self.dispersion.unit is None:
            return None
        return {"pixel": u.pix}

    @property
    def inverse(self):
        return RefractedAngleSineModel(**self._parameter_values())


class WavelengthFromGratingEquation(_GratingEquationBase):
    r"""Solve the Grating Dispersion Law for the wavelength.

    .. Note:: This form of the equation can be used for paraxial
      (small angle approximation) as well as oblique incident angles.
      With paraxial systems the inputs are ``sin`` of the angles and it
      transforms to

      :math:`(\sin(\alpha_{in}) + \sin(\alpha_{out})) / (groove\_density * spectral\_order)`.

      With oblique angles the inputs are the direction cosines
      of the angles.

    This class implements the classic two-input grating equation. For the FITS
    ``-GRA``/``-GRI`` grism-coordinate formalism, use
    `~gwcs.spectroscopy.WavelengthFromGrismEquation`.

    In the paraxial form used here, the model evaluates

    .. math::

        \lambda = \frac{\sin(\alpha_{in}) + \sin(\alpha_{out})}{m \, \rho},

    where :math:`m` is the spectral order and :math:`\rho` is the groove
    density. This is the classic grating equation written in terms of the
    input and output angle sines.

    See also the discussion in Greisen et al. (2006) for the related FITS
    spectral-coordinate formalism used by
    `~gwcs.spectroscopy.WavelengthFromGrismEquation`:
    https://scixplorer.org/abs/2006A%26A...446..747G/abstract

    The grating/grism configuration parameters listed below are shared with
    `~gwcs.spectroscopy.RefractedAngleSineModel` via a common internal base
    class so that the parameter definitions remain aligned between the two
    models.

    Parameters
    ----------
    groove_density : float or `~astropy.units.Quantity`
        Grating ruling density, in units of 1/length.
    spectral_order : int or `~astropy.units.Quantity`
        Spectral order. Dimensionless.
    Examples
    --------
    >>> from astropy.modeling.models import math
    >>> model = WavelengthFromGratingEquation(groove_density=20000*1/u.m, spectral_order=-1)
    >>> alpha_in = (math.Deg2radUfunc() | math.SinUfunc())(.0001 * u.deg)
    >>> alpha_out = (math.Deg2radUfunc() | math.SinUfunc())(.0001 * u.deg)
    >>> lam = model(alpha_in, alpha_out)
    >>> print(lam)
    -1.7453292519934437e-10 m

    """  # noqa: E501

    _separable = False

    linear = False

    n_inputs = 2
    n_outputs = 1

    def __init__(
        self,
        groove_density: float | u.Quantity,
        spectral_order: float | u.Quantity,
        **kwargs,
    ) -> None:
        super().__init__(
            groove_density=groove_density, spectral_order=spectral_order, **kwargs
        )
        self.inputs = ("alpha_in", "alpha_out")
        """ Sine function of the angles or the direction cosines."""
        self.outputs = ("wavelength",)
        """ Wavelength."""

    @staticmethod
    def evaluate(
        alpha_in,
        alpha_out,
        groove_density,
        spectral_order,
    ):
        """
        Evaluate the classic grating equation.

        Parameters
        ----------
        alpha_in : float
            Sine of the incident angle.
        alpha_out : float
            Sine of the refracted angle.
        groove_density : float or `~astropy.units.Quantity`
            Grating ruling density, in units of 1/length.
        spectral_order : float or `~astropy.units.Quantity`
            Spectral order (dimensionless).
        """
        return (alpha_in + alpha_out) / _grating_term(groove_density, spectral_order)

    @property
    def return_units(self):
        if self.groove_density.unit is None:
            return None
        return {"wavelength": u.Unit(1 / self.groove_density.unit)}


class WavelengthFromGrismEquation(_GrismEquationBase):
    r"""Solve the FITS grism wavelength equation for the wavelength.

    This model extends the classic grating equation with the additional
    refractive-index and out-of-plane-angle corrections needed for the FITS
    ``-GRA``/``-GRI`` spectral-coordinate formalism.

    It takes the sine of the incident angle as an input. To build an invertible
    pixel-to-wavelength transform for a FITS ``-GRA``/``-GRI`` axis, where the
    incident angle is fixed, use `~gwcs.spectroscopy.WavelengthFromRefractedAngleSine`
    instead.

    The grating/grism configuration parameters listed below are shared with
    `~gwcs.spectroscopy.RefractedAngleSineModel` via a common internal base
    class so that the parameter definitions remain aligned between the two
    models.

    Parameters may be given as plain numbers or as `~astropy.units.Quantity`
    objects, but not a mixture of the two. Plain numbers must use one consistent
    length unit for every length-dependent parameter, and radians for angles.

    Parameters
    ----------
    groove_density : float or `~astropy.units.Quantity`
        Grating ruling density, in units of 1/length.
    spectral_order : int or `~astropy.units.Quantity`
        Spectral order. Dimensionless.
    reference_wavelength : float or `~astropy.units.Quantity`, optional
        Wavelength at the reference pixel, in units of length. Defaults to ``0``.
    refractive_index : float or `~astropy.units.Quantity`, optional
        Refractive index at the reference wavelength. Dimensionless.
        Defaults to ``1``.
    refractive_index_derivative : float or `~astropy.units.Quantity`, optional
        Derivative of refractive index with respect to wavelength, in units of
        1/length. Defaults to ``0``.
    out_of_plane_angle : float or `~astropy.units.Quantity`, optional
        Out-of-plane grating angle, in radians if a plain number. Defaults to ``0``.

    Examples
    --------
    >>> groove_density = 23000 * 1 / u.m
    >>> spectral_order = 90 * u.one
    >>> alpha_out_model = RefractedAngleSineModel(
    ...     reference_pixel=217,
    ...     reference_wavelength=854.1738582455826 * u.nm,
    ...     dispersion=0.0022975580183395555 * u.nm / u.pix,
    ...     groove_density=23000 * 1 / u.m,
    ...     spectral_order=90 * u.one,
    ...     incident_angle=65.696 * u.deg,
    ...     refractive_index=1.25 * u.one,
    ...     refractive_index_derivative=1000 * 1 / u.m,
    ...     out_of_plane_angle=1.5 * u.deg,
    ...     camera_angle=0.8 * u.deg,
    ... )
    >>> wavelength_model = WavelengthFromGrismEquation(
    ...     groove_density=groove_density,
    ...     spectral_order=spectral_order,
    ...     reference_wavelength=854.1738582455826 * u.nm,
    ...     refractive_index=1.25 * u.one,
    ...     refractive_index_derivative=1000 * 1 / u.m,
    ...     out_of_plane_angle=1.5 * u.deg,
    ... )
    >>> pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])
    >>> alpha_in = np.sin(65.696 * u.deg)
    >>> alpha_out = alpha_out_model(pixels)
    >>> lam = wavelength_model(alpha_in, alpha_out)
    >>> print(lam.to(u.nm))
    [853.6750296  853.90496873 854.17385825 854.36451764 854.84886375] nm
    """

    _separable = False
    linear = False

    n_inputs = 2
    n_outputs = 1

    def __init__(  # noqa: PLR0917
        self,
        groove_density: float | u.Quantity,
        spectral_order: float | u.Quantity,
        reference_wavelength: float | u.Quantity = 0,
        refractive_index: float | u.Quantity = 1,
        refractive_index_derivative: float | u.Quantity = 0,
        out_of_plane_angle: float | u.Quantity = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            groove_density=groove_density,
            spectral_order=spectral_order,
            reference_wavelength=reference_wavelength,
            refractive_index=refractive_index,
            refractive_index_derivative=refractive_index_derivative,
            out_of_plane_angle=out_of_plane_angle,
            **kwargs,
        )
        self.inputs = ("alpha_in", "alpha_out")
        self.outputs = ("wavelength",)

    @staticmethod
    def evaluate(  # noqa: PLR0917
        alpha_in,
        alpha_out,
        groove_density,
        spectral_order,
        reference_wavelength,
        refractive_index,
        refractive_index_derivative,
        out_of_plane_angle,
    ):
        adjusted_incident_angle_sine, dispersion_denominator = _adjusted_grating_terms(
            alpha_in,
            groove_density,
            spectral_order,
            reference_wavelength,
            refractive_index,
            refractive_index_derivative,
            out_of_plane_angle,
        )
        _validate_dispersion_denominator(dispersion_denominator)
        return (adjusted_incident_angle_sine + alpha_out) / dispersion_denominator

    @property
    def return_units(self):
        if self.groove_density.unit is None:
            return None
        return {"wavelength": u.Unit(1 / self.groove_density.unit)}


class _GrismWavelengthModelBase(_GrismEquationBase):
    """
    Internal base class for the one-input grism wavelength models.

    `WavelengthFromRefractedAngleSine` and its inverse,
    `RefractedAngleSineFromWavelength`, take the grating/grism parameters from
    `_GrismEquationBase` plus the incident angle, which the FITS ``-GRA``/``-GRI``
    formalism fixes for the whole spectral axis.
    """

    _separable = False
    linear = False

    n_inputs = 1
    n_outputs = 1

    incident_angle = Parameter(default=0, description="Incident grating angle.")

    def __init__(  # noqa: PLR0917
        self,
        groove_density: float | u.Quantity,
        spectral_order: float | u.Quantity,
        incident_angle: float | u.Quantity,
        reference_wavelength: float | u.Quantity = 0,
        refractive_index: float | u.Quantity = 1,
        refractive_index_derivative: float | u.Quantity = 0,
        out_of_plane_angle: float | u.Quantity = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            groove_density=groove_density,
            spectral_order=spectral_order,
            incident_angle=incident_angle,
            reference_wavelength=reference_wavelength,
            refractive_index=refractive_index,
            refractive_index_derivative=refractive_index_derivative,
            out_of_plane_angle=out_of_plane_angle,
            **kwargs,
        )


class WavelengthFromRefractedAngleSine(_GrismWavelengthModelBase):
    r"""Compute the wavelength from the sine of the refracted angle.

    This solves the same FITS grism wavelength equation as
    `~gwcs.spectroscopy.WavelengthFromGrismEquation` (Greisen et al. 2006,
    Eq. 70),

    .. math::

        \lambda = \frac{(n_r - n'_r \lambda_r)\sin\alpha + \sin\beta}
                       {G m / \cos\epsilon - n'_r \sin\alpha},

    but takes the incident angle :math:`\alpha` as the parameter
    ``incident_angle`` rather than as an input, as the FITS ``-GRA``/``-GRI``
    formalism fixes it for the whole spectral axis. Its only input,
    ``alpha_out``, is :math:`\sin\beta`, as returned by
    `~gwcs.spectroscopy.RefractedAngleSineModel`, so
    ``RefractedAngleSineModel(...) | WavelengthFromRefractedAngleSine(...)``
    maps pixel to wavelength. Both models have analytic inverses, so astropy
    composes the inverse of that transform automatically. This model's
    ``inverse`` is `~gwcs.spectroscopy.RefractedAngleSineFromWavelength`.

    :math:`G` is ``groove_density``, :math:`m` is ``spectral_order``,
    :math:`\lambda_r` is ``reference_wavelength``, :math:`n_r` is
    ``refractive_index``, :math:`n'_r` is ``refractive_index_derivative`` and
    :math:`\epsilon` is ``out_of_plane_angle``.

    Parameters may be given as plain numbers or as `~astropy.units.Quantity`
    objects, but not a mixture of the two. Plain numbers must use one consistent
    length unit for every length-dependent parameter, and radians for angles.

    Parameters
    ----------
    groove_density : float or `~astropy.units.Quantity`
        Grating ruling density, in units of 1/length.
    spectral_order : int or `~astropy.units.Quantity`
        Spectral order. Dimensionless.
    incident_angle : float or `~astropy.units.Quantity`
        Incident grating angle, in radians if a plain number.
    reference_wavelength : float or `~astropy.units.Quantity`, optional
        Wavelength at the reference pixel, in units of length. Defaults to ``0``.
    refractive_index : float or `~astropy.units.Quantity`, optional
        Refractive index at the reference wavelength. Dimensionless.
        Defaults to ``1``.
    refractive_index_derivative : float or `~astropy.units.Quantity`, optional
        Derivative of refractive index with respect to wavelength, in units of
        1/length. Defaults to ``0``.
    out_of_plane_angle : float or `~astropy.units.Quantity`, optional
        Out-of-plane grating angle, in radians if a plain number. Defaults to ``0``.

    Examples
    --------
    >>> grating = {
    ...     "groove_density": 23000 / u.m,
    ...     "spectral_order": 90 * u.one,
    ...     "incident_angle": 65.696 * u.deg,
    ...     "reference_wavelength": 854.1738582455826 * u.nm,
    ...     "refractive_index": 1.25 * u.one,
    ...     "refractive_index_derivative": 1000 / u.m,
    ...     "out_of_plane_angle": 1.5 * u.deg,
    ... }
    >>> transform = RefractedAngleSineModel(
    ...     reference_pixel=217,
    ...     dispersion=0.0022975580183395555 * u.nm / u.pix,
    ...     camera_angle=0.8 * u.deg,
    ...     **grating,
    ... ) | WavelengthFromRefractedAngleSine(**grating)
    >>> pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])
    >>> lam = transform(pixels)
    >>> print(lam.to(u.nm))
    [853.6750296  853.90496873 854.17385825 854.36451764 854.84886375] nm
    >>> print(transform.inverse(lam).round(6))
    [  0. 100. 217. 300. 511.] pix
    """

    inputs = ("alpha_out",)
    outputs = ("wavelength",)

    @staticmethod
    def evaluate(  # noqa: PLR0917
        alpha_out,
        groove_density,
        spectral_order,
        reference_wavelength,
        refractive_index,
        refractive_index_derivative,
        out_of_plane_angle,
        incident_angle,
    ):
        adjusted_incident_angle_sine, dispersion_denominator = _adjusted_grating_terms(
            np.sin(incident_angle),
            groove_density,
            spectral_order,
            reference_wavelength,
            refractive_index,
            refractive_index_derivative,
            out_of_plane_angle,
        )
        _validate_dispersion_denominator(dispersion_denominator)
        return (adjusted_incident_angle_sine + alpha_out) / dispersion_denominator

    @property
    def return_units(self):
        if self.groove_density.unit is None:
            return None
        return {"wavelength": u.Unit(1 / self.groove_density.unit)}

    @property
    def inverse(self):
        return RefractedAngleSineFromWavelength(**self._parameter_values())


class RefractedAngleSineFromWavelength(_GrismWavelengthModelBase):
    r"""Compute the sine of the refracted angle from the wavelength.

    This is the analytic inverse of
    `~gwcs.spectroscopy.WavelengthFromRefractedAngleSine` for FITS
    ``-GRA``/``-GRI`` spectra, and takes the same parameters. It solves the
    grism wavelength equation (Greisen et al. 2006, Eq. 70) for the sine of the
    refracted angle,

    .. math::

        \sin\beta = \lambda \left(\frac{G m}{\cos\epsilon} - n'_r \sin\alpha\right)
                    - (n_r - n'_r \lambda_r)\sin\alpha,

    where :math:`\lambda` is the model input ``wavelength``, :math:`\alpha` is
    ``incident_angle``, :math:`G` is ``groove_density``, :math:`m` is
    ``spectral_order``, :math:`\lambda_r` is ``reference_wavelength``,
    :math:`n_r` is ``refractive_index``, :math:`n'_r` is
    ``refractive_index_derivative`` and :math:`\epsilon` is
    ``out_of_plane_angle``. Wavelengths with no physical refracted ray give
    :math:`|\sin\beta| > 1`, which
    `~gwcs.spectroscopy.PixelFromRefractedAngleSine` maps to NaN.

    Parameters may be given as plain numbers or as `~astropy.units.Quantity`
    objects, but not a mixture of the two. Plain numbers must use one consistent
    length unit for every length-dependent parameter, and radians for angles.

    Parameters
    ----------
    groove_density : float or `~astropy.units.Quantity`
        Grating ruling density, in units of 1/length.
    spectral_order : int or `~astropy.units.Quantity`
        Spectral order. Dimensionless.
    incident_angle : float or `~astropy.units.Quantity`
        Incident grating angle, in radians if a plain number.
    reference_wavelength : float or `~astropy.units.Quantity`, optional
        Wavelength at the reference pixel, in units of length. Defaults to ``0``.
    refractive_index : float or `~astropy.units.Quantity`, optional
        Refractive index at the reference wavelength. Dimensionless.
        Defaults to ``1``.
    refractive_index_derivative : float or `~astropy.units.Quantity`, optional
        Derivative of refractive index with respect to wavelength, in units of
        1/length. Defaults to ``0``.
    out_of_plane_angle : float or `~astropy.units.Quantity`, optional
        Out-of-plane grating angle, in radians if a plain number. Defaults to ``0``.
    """

    inputs = ("wavelength",)
    outputs = ("alpha_out",)

    @staticmethod
    def evaluate(  # noqa: PLR0917
        wavelength,
        groove_density,
        spectral_order,
        reference_wavelength,
        refractive_index,
        refractive_index_derivative,
        out_of_plane_angle,
        incident_angle,
    ):
        adjusted_incident_angle_sine, dispersion_denominator = _adjusted_grating_terms(
            np.sin(incident_angle),
            groove_density,
            spectral_order,
            reference_wavelength,
            refractive_index,
            refractive_index_derivative,
            out_of_plane_angle,
        )
        return wavelength * dispersion_denominator - adjusted_incident_angle_sine

    @property
    def inverse(self):
        return WavelengthFromRefractedAngleSine(**self._parameter_values())


class AnglesFromGratingEquation3D(Model):
    """
    Solve the 3D Grating Dispersion Law in Direction Cosine
    space for the refracted angle.

    Parameters
    ----------
    groove_density : int
        Grating ruling density in units of 1/m.
    order : int
        Spectral order.

    Examples
    --------
    >>> from astropy.modeling.models import math
    >>> model = AnglesFromGratingEquation3D(groove_density=20000*1/u.m, spectral_order=-1)
    >>> alpha_in = (math.Deg2radUfunc() | math.SinUfunc())(.0001 * u.deg)
    >>> beta_in = (math.Deg2radUfunc() | math.SinUfunc())(.0001 * u.deg)
    >>> lam = 2e-6 * u.m
    >>> alpha_out, beta_out, gamma_out = model(lam, alpha_in, beta_in)
    >>> print(alpha_out, beta_out, gamma_out)
    0.04000174532925199 -1.7453292519934436e-06 0.9991996098716049

    """  # noqa: E501

    _separable = False
    linear = False

    n_inputs = 3
    n_outputs = 3

    groove_density = Parameter(default=1)
    """ Grating ruling density in units 1/ length."""

    spectral_order = Parameter(default=1)
    """ Spectral order."""

    def __init__(self, groove_density, spectral_order, **kwargs):
        super().__init__(
            groove_density=groove_density, spectral_order=spectral_order, **kwargs
        )
        self.inputs = ("wavelength", "alpha_in", "beta_in")
        """ Wavelength and 2 angle coordinates going into the grating."""

        self.outputs = ("alpha_out", "beta_out", "gamma_out")
        """ Two angles coming out of the grating. """

    def evaluate(self, wavelength, alpha_in, beta_in, groove_density, spectral_order):
        if alpha_in.shape != beta_in.shape:
            msg = "Expected input arrays to have the same shape."
            raise ValueError(msg)

        if isinstance(groove_density, u.Quantity):
            alpha_in = u.Quantity(alpha_in)
            beta_in = u.Quantity(beta_in)

        alpha_out = -groove_density * spectral_order * wavelength + alpha_in
        beta_out = -beta_in
        gamma_out = np.sqrt(1 - alpha_out**2 - beta_out**2)
        return alpha_out, beta_out, gamma_out

    @property
    def input_units(self):
        if self.groove_density.unit is None:
            return None
        return {
            "wavelength": 1 / self.groove_density.unit,
            "alpha_in": u.Unit(1),
            "beta_in": u.Unit(1),
        }


class Snell3D(Model):
    """
    Snell model in 3D form.

    Inputs are index of refraction and direction cosines.

    Returns
    -------
    alpha_out, beta_out, gamma_out : float
        Direction cosines.
    """

    _separable = False
    linear = False

    n_inputs = 4
    n_outputs = 3

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inputs = ("n", "alpha_in", "beta_in", "gamma_in")
        self.outputs = ("alpha_out", "beta_out", "gamma_out")

    @staticmethod
    def evaluate(n, alpha_in, beta_in, gamma_in):
        # Apply Snell's law through front surface,
        # eq 5.3.3 II in Nirspec docs
        alpha_out = alpha_in / n
        beta_out = beta_in / n
        gamma_out = np.sqrt(1.0 - alpha_out**2 - beta_out**2)
        return alpha_out, beta_out, gamma_out


class SellmeierGlass(Model):
    """
    Sellmeier equation for glass.

    Parameters
    ----------
    B_coef : ndarray
        Iterable of size 3 containing B coefficients.
    C_coef : ndarray
        Iterable of size 3 containing c coefficients in
        units of ``u.um**2``.

    Returns
    -------
    n : float
        Refractive index.

    Examples
    --------
    >>> import astropy.units as u
    >>> b_coef = [0.58339748, 0.46085267, 3.8915394]
    >>> c_coef = [0.00252643, 0.010078333, 1200.556] * u.um**2
    >>> model = SellmeierGlass(b_coef, c_coef)
    >>> model(2 * u.m)
        <Quantity 2.43634758>

    References
    ----------
    - https://en.wikipedia.org/wiki/Sellmeier_equation

    Notes
    -----

    Model formula:

        .. math::

            n(\\lambda)^2 = 1 + \\frac{(B1 * \\lambda^2 )}{(\\lambda^2 - C1)} +
            \\frac{(B2 * \\lambda^2 )}{(\\lambda^2 - C2)} +
            \\frac{(B3 * \\lambda^2 )}{(\\lambda^2 - C3)}

    """

    _separable = False
    standard_broadcasting = False
    linear = False

    n_inputs = 1
    n_outputs = 1

    B_coef = Parameter(default=np.array([1, 1, 1]))
    """ B1, B2, B3 coefficients. """
    C_coef = Parameter(default=np.array([0, 0, 0]))
    """ C1, C2, C3 coefficients in units of um ** 2. """

    def __init__(self, B_coef, C_coef, **kwargs):
        super().__init__(B_coef, C_coef)
        self.inputs = ("wavelength",)
        self.outputs = ("n",)

    @staticmethod
    def evaluate(wavelength, B_coef, C_coef):
        B1, B2, B3 = B_coef[0]
        C1, C2, C3 = C_coef[0]

        return np.sqrt(
            1.0
            + B1 * wavelength**2 / (wavelength**2 - C1)
            + B2 * wavelength**2 / (wavelength**2 - C2)
            + B3 * wavelength**2 / (wavelength**2 - C3)
        )

    @property
    def input_units(self):
        if self.C_coef.unit is None:
            return None
        return {"wavelength": u.um}


class SellmeierZemax(Model):
    """
    Sellmeier equation used by Zemax.

    Parameters
    ----------
    temperature : float
        Temperature of the material in ``u.Kelvin``.
    ref_temperature : float
        Reference emperature of the glass in ``u.Kelvin``.
    ref_pressure : float
        Reference pressure in ATM.
    pressure : float
        Measured pressure in ATM.
    B_coef : ndarray
        Iterable of size 3 containing B coefficients.
    C_coef : ndarray
        Iterable of size 3 containing C coefficients in
        units of ``u.um**2``.
    D_coef : ndarray
        Iterable of size 3 containing constants to describe the
        behavior of the material.
    E_coef : ndarray
        Iterable of size 3 containing constants to describe the
        behavior of the material.

    Returns
    -------
    n : float
        Refractive index.

    """

    _separable = False
    standard_broadcasting = False
    linear = False

    n_inputs = 1
    n_outputs = 1

    temperature = Parameter(default=0)
    ref_temperature = Parameter(default=0)
    ref_pressure = Parameter(default=0)
    pressure = Parameter(default=0)
    B_coef = Parameter(default=[1, 1, 1])
    C_coef = Parameter(default=[0, 0, 0])
    D_coef = Parameter(default=[0, 0, 0])
    E_coef = Parameter(default=[1, 1, 1])

    def __init__(  # noqa: PLR0917
        self,
        temperature=temperature,
        ref_temperature=ref_temperature,
        ref_pressure=ref_pressure,
        pressure=pressure,
        B_coef=B_coef,
        C_coef=C_coef,
        D_coef=D_coef,
        E_coef=E_coef,
        **kwargs,
    ):
        super().__init__(
            temperature=temperature,
            ref_temperature=ref_temperature,
            ref_pressure=ref_pressure,
            pressure=pressure,
            B_coef=B_coef,
            C_coef=C_coef,
            D_coef=D_coef,
            E_coef=E_coef,
            **kwargs,
        )
        self.inputs = ("wavelength",)
        self.outputs = ("n",)

    def evaluate(  # noqa: PLR0917
        self,
        wavelength,
        temp,
        ref_temp,
        ref_pressure,
        pressure,
        B_coef,
        C_coef,
        D_coef,
        E_coef,
    ):
        """
        Input ``wavelength`` is in units of microns.
        """
        if isinstance(temp, u.Quantity):
            temp = temp.to(u.Celsius)
            ref_temp = ref_temp.to(u.Celsius)
        else:
            KtoC = 273.15  # kelvin to celsius conversion
            temp -= KtoC
            ref_temp -= KtoC
        delta = temp - ref_temp
        D0, D1, D2 = D_coef[0]
        E0, E1, lam_tk = E_coef[0]

        nref = (
            1.0
            + (
                6432.8
                + 2949810.0 * wavelength**2 / (146.0 * wavelength**2 - 1.0)
                + (5540.0 * wavelength**2) / (41.0 * wavelength**2 - 1.0)
            )
            * 1e-8
        )
        # T should be in C, P should be in ATM
        nair_obs = 1.0 + ((nref - 1.0) * pressure) / (1.0 + (temp - 15.0) * 3.4785e-3)
        nair_ref = 1.0 + ((nref - 1.0) * ref_pressure) / (
            1.0 + (ref_temp - 15) * 3.4785e-3
        )

        # Compute the relative index of the glass at Tref and Pref using
        # Sellmeier equation I.
        lamrel = wavelength * nair_obs / nair_ref
        nrel = SellmeierGlass.evaluate(lamrel, B_coef, C_coef)
        # Convert the relative index of refraction at the reference temperature
        # and pressure to absolute.
        nabs_ref = nrel * nair_ref

        # Compute the absolute index of the glass
        delnabs = (0.5 * (nrel**2 - 1.0) / nrel) * (
            D0 * delta
            + D1 * delta**2
            + D2 * delta**3
            + (E0 * delta + E1 * delta**2) / (lamrel**2 - lam_tk**2)
        )
        nabs_obs = nabs_ref + delnabs

        # Define the relative index at the system's operating T and P.
        return nabs_obs / nair_obs
