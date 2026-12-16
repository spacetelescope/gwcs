import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Const1D, Identity, Mapping
from astropy.wcs import WCS
from numpy.testing import assert_allclose

from gwcs import coordinate_frames as cf
from gwcs import geometry
from gwcs import spectroscopy as sp
from gwcs.wcs import WCS as GWCS


def test_angles_grating_equation():
    """Test agaibst the Nispec implementation."""
    lam = np.array([2e-6] * 4)
    alpha_in = np.linspace(0.01, 0.05, 4)

    model = sp.AnglesFromGratingEquation3D(20000, -1)

    # Eq. from Nirspec model.
    xout = -alpha_in - (model.groove_density * model.spectral_order * lam)

    alpha_out, beta_out, gamma_out = model(lam, -alpha_in, alpha_in)
    assert_allclose(alpha_out, xout)
    assert_allclose(beta_out, -alpha_in)
    assert_allclose(gamma_out, np.sqrt(1 - alpha_out**2 - beta_out**2))

    # Now with units
    model = sp.AnglesFromGratingEquation3D(20000 * 1 / u.m, -1)

    # Eq. from Nirspec model.
    xout = -alpha_in - (model.groove_density * model.spectral_order * lam * u.m)

    alpha_out, beta_out, gamma_out = model(
        lam * u.m, -u.Quantity(alpha_in), u.Quantity(alpha_in)
    )
    assert_allclose(alpha_out, xout)
    assert_allclose(beta_out, -alpha_in)
    assert_allclose(gamma_out, np.sqrt(1 - alpha_out**2 - beta_out**2))


def test_wavelength_grating_equation_units() -> None:
    alpha_in = np.linspace(0.01, 0.05, 4)

    # Bare numbers.
    model = sp.WavelengthFromGratingEquation(20000, -1)
    wave = -(alpha_in + alpha_in) / (20000 * -1)
    result = model(-alpha_in, -alpha_in)
    assert_allclose(result, wave)

    # Explicit Quantity inputs.
    model = sp.WavelengthFromGratingEquation(20000 * 1 / u.m, -1)
    wave = -(u.Quantity(alpha_in) + u.Quantity(alpha_in)) / (20000 * 1 / u.m * -1)
    result = model(-u.Quantity(alpha_in), -u.Quantity(alpha_in))
    assert u.allclose(result, wave)


def test_wavelength_grating_equation_incompatible_units_raises() -> None:
    """Passing units that are incompatible with 1/length for groove_density should
    raise UnitConversionError rather than silently producing a wrong result."""
    model = sp.WavelengthFromGrismEquation(
        groove_density=20000 / u.m,
        spectral_order=-1,
        reference_wavelength=854.1738582455826 * u.nm,
        refractive_index_derivative=1000 * u.m,  # wrong: should be 1/length
    )
    alpha_in = np.sin(65.0 * u.deg)
    with pytest.raises(u.UnitConversionError):
        model(alpha_in, alpha_in)


def test_refracted_angle_sine_model_basic() -> None:
    """Output should be the sine of the refracted angle at the reference pixel."""
    groove_density = 23000 / u.m
    spectral_order = 90 * u.one
    incident_angle = 65.696 * u.deg
    refractive_index = 1.25 * u.one
    refractive_index_derivative = 1000 / u.m
    out_of_plane_angle = 1.5 * u.deg
    model = sp.RefractedAngleSineModel(
        reference_pixel=217,
        reference_wavelength=854.1738582455826 * u.nm,
        dispersion=0.0022975580183395555 * u.nm / u.pix,
        groove_density=groove_density,
        spectral_order=spectral_order,
        incident_angle=incident_angle,
        refractive_index=refractive_index,
        refractive_index_derivative=refractive_index_derivative,
        out_of_plane_angle=out_of_plane_angle,
        camera_angle=0 * u.deg,
    )

    grism_constant = (groove_density * spectral_order) / np.cos(out_of_plane_angle)
    reference_refracted_angle = np.arcsin(
        (grism_constant * (854.1738582455826 * u.nm))
        - refractive_index * np.sin(incident_angle)
    )
    result = model(217)
    assert u.allclose(result, np.sin(reference_refracted_angle), atol=1e-12)


def test_refracted_angle_sine_model_bare_numbers() -> None:
    """Plain-number parameters work, with angles in radians.

    With ``groove_density * spectral_order * reference_wavelength = 1`` and
    ``sin(incident_angle) = 0.5``, the reference refracted angle is
    ``arcsin(0.5) = pi/6``. The dispersion is chosen so that one pixel away the
    arctan term is ``pi/12``, giving ``sin(pi/6 + pi/12) = sin(pi/4)``.
    """
    groove_density = 2e6
    dispersion = np.tan(np.pi / 12) * np.cos(np.pi / 6) / groove_density
    model = sp.RefractedAngleSineModel(
        reference_pixel=10,
        reference_wavelength=5e-7,
        dispersion=dispersion,
        groove_density=groove_density,
        spectral_order=1,
        incident_angle=np.pi / 6,
    )
    result = model(np.array([10.0, 11.0]))
    assert not isinstance(result, u.Quantity)
    assert_allclose(result, [0.5, np.sqrt(2) / 2])


def test_wavelength_grism_equation_bare_numbers() -> None:
    """Plain-number parameters reduce to the classic grating equation by default."""
    model = sp.WavelengthFromGrismEquation(groove_density=1e6, spectral_order=1)
    result = model(0.2, 0.3)
    assert not isinstance(result, u.Quantity)
    assert_allclose(result, 5e-7)


def test_refracted_angle_sine_model_defaults_return_zero() -> None:
    """The default model should produce a zero refracted-angle sine."""
    model = sp.RefractedAngleSineModel()

    pixels = np.array([0.0, 1.0, 10.0, 100.0])
    result = model(pixels)

    assert u.allclose(result, np.zeros_like(pixels))


def test_refracted_angle_sine_model_invalid_arcsin_domain_raises() -> None:
    """Invalid parameter combinations should raise rather than return nan."""
    model = sp.RefractedAngleSineModel(
        reference_wavelength=2000 * u.nm,
        groove_density=60000 / u.m,
        spectral_order=90 * u.one,
        incident_angle=10 * u.deg,
        refractive_index=1.0 * u.one,
    )

    with pytest.raises(ValueError, match="outside the valid arcsin domain"):
        model(0)


def test_refracted_angle_sine_model_matches_manual() -> None:
    """Result should match a manually computed refracted-angle sine."""
    reference_pixel = 217.0
    reference_wavelength = 854.1738582455826 * u.nm
    dispersion = 0.0022975580183395555 * u.nm / u.pix
    groove_density = 23000.0 / u.m
    spectral_order = 90 * u.one
    incident_angle = 65.696 * u.deg
    refractive_index = 1.25 * u.one
    refractive_index_derivative = 1000.0 / u.m
    out_of_plane_angle = 1.5 * u.deg
    camera_angle = 0.8 * u.deg

    model = sp.RefractedAngleSineModel(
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
    )

    grism_constant = (groove_density * spectral_order) / np.cos(out_of_plane_angle)
    reference_refracted_angle = np.arcsin(
        (grism_constant * reference_wavelength)
        - refractive_index * np.sin(incident_angle)
    )
    grism_parameter_per_wavelength = (
        grism_constant - refractive_index_derivative * np.sin(incident_angle)
    ) / (np.cos(reference_refracted_angle) * np.cos(camera_angle) ** 2)

    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])
    wavelength_offset = ((pixels - reference_pixel) * u.pix) * dispersion
    expected_angle = (
        np.arctan(
            -np.tan(camera_angle) + wavelength_offset * grism_parameter_per_wavelength
        )
        + reference_refracted_angle
        + camera_angle
    )
    expected = np.sin(expected_angle)
    result = model(pixels)
    assert u.allclose(result, expected, atol=1e-12)


def test_wavelength_grating_equation_defaults():
    model = sp.WavelengthFromGratingEquation(
        groove_density=20000 / u.m, spectral_order=-1
    )
    assert model.groove_density.unit == 1 / u.m
    # spectral_order carries no unit of its own -- a bare number passed for it
    # is no longer coerced to u.one, it stays a plain unitless value.
    assert model.spectral_order.unit is None
    assert model.spectral_order.value == -1


def test_wavelength_grism_equation_defaults():
    model = sp.WavelengthFromGrismEquation(
        groove_density=20000 / u.m, spectral_order=-1
    )
    assert model.reference_wavelength.value == 0
    assert model.refractive_index.value == 1
    assert model.refractive_index_derivative.value == 0
    assert model.out_of_plane_angle.value == 0


def test_wavelength_grism_equation_reference_pixel():
    params = {
        "reference_pixel": 217.0,
        "reference_wavelength": 854.1738582455826 * u.nm,
        "dispersion": 0.0022975580183395555 * u.nm / u.pix,
        "grating_density": 23000.0 / u.m,
        "spectral_order": 90,
        "incident_angle": 65.696 * u.deg,
        "refractive_index": 1.25,
        "refractive_index_derivative": 1000.0 / u.m,
        "out_of_plane_angle": 1.5 * u.deg,
        "camera_angle": 0.8 * u.deg,
    }
    model = sp.WavelengthFromGrismEquation(
        groove_density=params["grating_density"],
        spectral_order=params["spectral_order"],
        reference_wavelength=params["reference_wavelength"],
        refractive_index=params["refractive_index"],
        refractive_index_derivative=params["refractive_index_derivative"],
        out_of_plane_angle=params["out_of_plane_angle"],
    )

    grism_constant = (params["grating_density"] * params["spectral_order"]) / np.cos(
        params["out_of_plane_angle"]
    )
    reference_refracted_angle = np.arcsin(
        (grism_constant * params["reference_wavelength"])
        - params["refractive_index"] * np.sin(params["incident_angle"])
    )
    incident_angle_sine = np.sin(params["incident_angle"])
    dispersion_denominator = (
        (params["grating_density"] * params["spectral_order"])
        / np.cos(params["out_of_plane_angle"])
        - params["refractive_index_derivative"] * incident_angle_sine
    ) / params["spectral_order"]

    alpha_in = incident_angle_sine
    alpha_out = np.sin(reference_refracted_angle)
    result = model(alpha_in, alpha_out)
    expected = (
        (
            params["refractive_index"]
            - params["refractive_index_derivative"] * params["reference_wavelength"]
        )
        * incident_angle_sine
        + np.sin(reference_refracted_angle)
    ) / (dispersion_denominator * params["spectral_order"])

    assert u.allclose(result, expected)


def test_grism_models_recover_reference_wavelength_at_reference_pixel() -> None:
    """The reference pixel should map back to the reference wavelength."""
    reference_pixel = 217.0
    reference_wavelength = 854.1738582455826 * u.nm
    groove_density = 23000.0 / u.m
    spectral_order = 90
    incident_angle = 65.696 * u.deg
    refractive_index = 1.25 * u.one
    refractive_index_derivative = 1000.0 / u.m
    out_of_plane_angle = 1.5 * u.deg
    camera_angle = 0.8 * u.deg

    alpha_out_model = sp.RefractedAngleSineModel(
        reference_pixel=reference_pixel,
        reference_wavelength=reference_wavelength,
        dispersion=0.0022975580183395555 * u.nm / u.pix,
        groove_density=groove_density,
        spectral_order=spectral_order,
        incident_angle=incident_angle,
        refractive_index=refractive_index,
        refractive_index_derivative=refractive_index_derivative,
        out_of_plane_angle=out_of_plane_angle,
        camera_angle=camera_angle,
    )
    wavelength_model = sp.WavelengthFromGrismEquation(
        groove_density=groove_density,
        spectral_order=spectral_order,
        reference_wavelength=reference_wavelength,
        refractive_index=refractive_index,
        refractive_index_derivative=refractive_index_derivative,
        out_of_plane_angle=out_of_plane_angle,
    )

    alpha_in = np.sin(incident_angle)
    alpha_out = alpha_out_model(reference_pixel)
    result = wavelength_model(alpha_in, alpha_out)

    assert u.allclose(result, reference_wavelength)


def test_wavelength_grism_equation_matches_closed_form_for_pixel_array():
    params = {
        "reference_pixel": 217.0,
        "reference_wavelength": 854.1738582455826 * u.nm,
        "dispersion": 0.0022975580183395555 * u.nm / u.pix,
        "grating_density": 23000.0 / u.m,
        "spectral_order": 90,
        "incident_angle": 65.696 * u.deg,
        "refractive_index": 1.25,
        "refractive_index_derivative": 1000.0 / u.m,
        "out_of_plane_angle": 1.5 * u.deg,
        "camera_angle": 0.8 * u.deg,
    }
    model = sp.WavelengthFromGrismEquation(
        groove_density=params["grating_density"],
        spectral_order=params["spectral_order"],
        reference_wavelength=params["reference_wavelength"],
        refractive_index=params["refractive_index"],
        refractive_index_derivative=params["refractive_index_derivative"],
        out_of_plane_angle=params["out_of_plane_angle"],
    )

    grism_constant = (params["grating_density"] * params["spectral_order"]) / np.cos(
        params["out_of_plane_angle"]
    )
    reference_refracted_angle = np.arcsin(
        (grism_constant * params["reference_wavelength"])
        - params["refractive_index"] * np.sin(params["incident_angle"])
    )
    grism_parameter_per_wavelength = (
        grism_constant
        - params["refractive_index_derivative"] * np.sin(params["incident_angle"])
    ) / (np.cos(reference_refracted_angle) * np.cos(params["camera_angle"]) ** 2)
    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])
    wavelength_offset = ((pixels - params["reference_pixel"]) * u.pix) * params[
        "dispersion"
    ]
    refracted_angle_sine = np.sin(
        np.arctan(
            -np.tan(params["camera_angle"])
            + wavelength_offset * grism_parameter_per_wavelength
        )
        + reference_refracted_angle
        + params["camera_angle"]
    )
    incident_angle_sine = np.sin(params["incident_angle"])
    dispersion_denominator = (
        (params["grating_density"] * params["spectral_order"])
        / np.cos(params["out_of_plane_angle"])
        - params["refractive_index_derivative"] * incident_angle_sine
    ) / params["spectral_order"]
    expected = (
        (
            params["refractive_index"]
            - params["refractive_index_derivative"] * params["reference_wavelength"]
        )
        * incident_angle_sine
        + refracted_angle_sine
    ) / (dispersion_denominator * params["spectral_order"])

    alpha_in = incident_angle_sine
    alpha_out = refracted_angle_sine
    result = model(alpha_in, alpha_out)

    assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_wavelength_grism_equation_near_zero_dispersion_denominator_raises() -> None:
    model = sp.WavelengthFromGrismEquation(
        groove_density=1 / u.m,
        spectral_order=1,
        reference_wavelength=0 * u.m,
        refractive_index=1 * u.one,
        refractive_index_derivative=1 / u.m,
        out_of_plane_angle=0 * u.deg,
    )

    with pytest.raises(ValueError, match="dispersion denominator is too close to zero"):
        model(1 * u.one, 0 * u.one)


def test_wavelength_grism_equation_matches_astropy():
    header = {
        "CTYPE1": "AWAV-GRA",
        "CUNIT1": "nm",
        "CRPIX1": 218,
        "CRVAL1": 854.1738582455826,
        "CDELT1": 0.0022975580183395555,
        "PV1_0": 23000.0,
        "PV1_1": 90,
        "PV1_2": 65.696,
        "PV1_3": 1.25,
        "PV1_4": 1000.0,
        "PV1_5": 1.5,
        "PV1_6": 0.8,
    }
    model = sp.WavelengthFromGrismEquation(
        groove_density=header["PV1_0"] / u.m,
        spectral_order=header["PV1_1"],
        reference_wavelength=header["CRVAL1"] * u.nm,
        refractive_index=header["PV1_3"] * u.one,
        refractive_index_derivative=header["PV1_4"] / u.m,
        out_of_plane_angle=header["PV1_5"] * u.deg,
    )

    pixels = np.array([0, 100, 217, 300, 511], dtype=float)
    reference_pixel = header["CRPIX1"] - 1
    reference_wavelength = header["CRVAL1"] * u.nm
    dispersion = header["CDELT1"] * u.nm / u.pix
    refractive_index = header["PV1_3"]
    camera_angle = header["PV1_6"] * u.deg

    incident_angle_sine = np.sin(header["PV1_2"] * u.deg)
    grism_constant = ((header["PV1_0"] / u.m) * (header["PV1_1"])) / np.cos(
        header["PV1_5"] * u.deg
    )
    reference_refracted_angle = np.arcsin(
        (grism_constant * reference_wavelength) - refractive_index * incident_angle_sine
    )
    grism_parameter_per_wavelength = (
        grism_constant - (header["PV1_4"] / u.m) * incident_angle_sine
    ) / (np.cos(reference_refracted_angle) * np.cos(camera_angle) ** 2)
    wavelength_offset = ((pixels - reference_pixel) * u.pix) * dispersion
    alpha_out = np.sin(
        np.arctan(
            -np.tan(camera_angle) + wavelength_offset * grism_parameter_per_wavelength
        )
        + reference_refracted_angle
        + camera_angle
    )
    alpha_in = incident_angle_sine

    expected = WCS(header).spectral.pixel_to_world(pixels)
    result = model(alpha_in, alpha_out)

    assert_allclose(
        result.to_value(u.nm), expected.to_value(u.nm), rtol=1e-10, atol=1e-10
    )


# The same grating and detector geometry given as plain numbers (lengths in m,
# angles in radians) and as Quantities.
GRISM_PLAIN_PARAMETERS = {
    "reference_wavelength": 854.1738582455826e-9,
    "dispersion": 0.0022975580183395555e-9,
    "groove_density": 23000.0,
    "spectral_order": 90,
    "incident_angle": np.deg2rad(65.696),
}
GRISM_QUANTITY_PARAMETERS = {
    "reference_wavelength": 854.1738582455826 * u.nm,
    "dispersion": 0.0022975580183395555 * u.nm / u.pix,
    "groove_density": 23000.0 / u.m,
    "spectral_order": 90,
    "incident_angle": 65.696 * u.deg,
    "refractive_index_derivative": 0 / u.m,
}


@pytest.mark.parametrize(
    "pixel_unit",
    [pytest.param(1, id="pixel_plain"), pytest.param(u.pix, id="pixel_pix")],
)
@pytest.mark.parametrize(
    "reference_pixel_unit",
    [
        pytest.param(1, id="reference_pixel_plain"),
        pytest.param(u.pix, id="reference_pixel_pix"),
    ],
)
@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(GRISM_PLAIN_PARAMETERS, id="parameters_plain"),
        pytest.param(GRISM_QUANTITY_PARAMETERS, id="parameters_quantity"),
    ],
)
def test_refracted_angle_sine_model_unit_combinations(
    pixel_unit, reference_pixel_unit, parameters
):
    """
    Given: a RefractedAngleSineModel whose reference pixel, and the pixels it is
           evaluated at, are each plain numbers or in u.pix, with plain-number or
           Quantity parameters
    When: the model is evaluated
    Then: every combination gives the same result as plain numbers throughout
    """
    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])
    expected = sp.RefractedAngleSineModel(
        reference_pixel=217.0, **GRISM_PLAIN_PARAMETERS
    )(pixels)
    model = sp.RefractedAngleSineModel(
        reference_pixel=217.0 * reference_pixel_unit, **parameters
    )

    result = model(pixels * pixel_unit)

    assert_allclose(u.Quantity(result).to_value(u.one), expected, rtol=1e-12)


def test_grism_spectral_transform_in_gwcs():
    """
    Given: a gWCS whose spectral transform is built from RefractedAngleSineModel
           and WavelengthFromGrismEquation with Quantity parameters
    When: pixels are mapped to world coordinates with the high-level gWCS API,
          which passes pixel coordinates in u.pix
    Then: the result matches evaluating the transform on plain-number pixels
    """
    incident_angle = GRISM_QUANTITY_PARAMETERS["incident_angle"]
    refracted_angle_sine = sp.RefractedAngleSineModel(
        reference_pixel=217, **GRISM_QUANTITY_PARAMETERS
    )
    wavelength = sp.WavelengthFromGrismEquation(
        groove_density=GRISM_QUANTITY_PARAMETERS["groove_density"],
        spectral_order=GRISM_QUANTITY_PARAMETERS["spectral_order"],
        reference_wavelength=GRISM_QUANTITY_PARAMETERS["reference_wavelength"],
        refractive_index_derivative=0 / u.m,
    )
    transform = (
        Mapping((0, 0))
        | (Const1D(np.sin(incident_angle)) & refracted_angle_sine)
        | wavelength
    )
    pixel_frame = cf.CoordinateFrame(
        naxes=1, axes_type=("SPECTRAL",), axes_order=(0,), unit=(u.pix,), name="pixel"
    )
    spectral_frame = cf.SpectralFrame(
        unit=(u.nm,), axes_names=("wavelength",), name="spectral"
    )
    wcs = GWCS([(pixel_frame, transform), (spectral_frame, None)])
    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])

    world = wcs.pixel_to_world(pixels)

    assert u.allclose(world, transform(pixels))


# Parameter sets used to check the pixel <-> wavelength relation in both
# directions: every PV term set, and only PV0-PV2 (identity grism terms).
ALL_GRISM_TERMS = {
    "reference_pixel": 217.0 * u.pix,
    "reference_wavelength": 854.1738582455826 * u.nm,
    "dispersion": 0.0022975580183395555 * u.nm / u.pix,
    "groove_density": 23000.0 / u.m,
    "spectral_order": 90,
    "incident_angle": 65.696 * u.deg,
    "refractive_index": 1.25,
    "refractive_index_derivative": 1000.0 / u.m,
    "out_of_plane_angle": 1.5 * u.deg,
    "camera_angle": 0.8 * u.deg,
}
GRATING_ONLY = {
    "reference_pixel": 500.0 * u.pix,
    "reference_wavelength": 589.6 * u.nm,
    "dispersion": 0.0013 * u.nm / u.pix,
    "groove_density": 316000.0 / u.m,
    "spectral_order": 10,
    "incident_angle": 73.1 * u.deg,
    "refractive_index": 1,
    "refractive_index_derivative": 0 / u.m,
    "out_of_plane_angle": 0 * u.deg,
    "camera_angle": 0 * u.deg,
}
GRISM_PARAMETER_SETS = [
    pytest.param(ALL_GRISM_TERMS, id="all_grism_terms"),
    pytest.param(GRATING_ONLY, id="grating_only"),
]


GRATING_PARAMETER_NAMES = sp.WavelengthFromRefractedAngleSine.param_names


def _grism_spectral_transform(params):
    """Build the pixel-to-wavelength transform for a FITS -GRA/-GRI axis."""
    grating = {name: params[name] for name in GRATING_PARAMETER_NAMES}
    return sp.RefractedAngleSineModel(**params) | sp.WavelengthFromRefractedAngleSine(
        **grating
    )


@pytest.mark.parametrize("params", GRISM_PARAMETER_SETS)
def test_grism_spectral_transform_inverse_recovers_pixels(params):
    """
    Given: a grism pixel-to-wavelength transform built from Quantity parameters
    When: pixels are mapped to wavelength and back through the transform's inverse
    Then: the original pixels are recovered, in u.pix
    """
    transform = _grism_spectral_transform(params)
    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0, 999.0]) * u.pix

    recovered = transform.inverse(transform(pixels))

    assert recovered.unit == u.pix
    assert u.allclose(recovered, pixels, atol=1e-8 * u.pix)


def test_grism_spectral_transform_matches_two_input_grism_equation():
    """
    Given: the one-input grism transform and the two-input WavelengthFromGrismEquation
           fed the sine of the same incident angle
    When: both are evaluated at the same pixels
    Then: they give the same wavelengths
    """
    params = ALL_GRISM_TERMS
    two_input = (
        Mapping((0, 0))
        | (
            Const1D(np.sin(params["incident_angle"]))
            & sp.RefractedAngleSineModel(**params)
        )
        | sp.WavelengthFromGrismEquation(
            **{
                name: params[name]
                for name in GRATING_PARAMETER_NAMES
                if name != "incident_angle"
            }
        )
    )
    pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0])

    assert u.allclose(_grism_spectral_transform(params)(pixels), two_input(pixels))


def test_grism_transform_inverse_maps_reference_wavelength_to_reference_pixel():
    """
    Given: a grism pixel-to-wavelength transform
    When: its inverse is evaluated at the reference wavelength
    Then: it returns the reference pixel
    """
    transform = _grism_spectral_transform(ALL_GRISM_TERMS)

    result = transform.inverse(ALL_GRISM_TERMS["reference_wavelength"])

    assert u.allclose(result, ALL_GRISM_TERMS["reference_pixel"])


def test_grism_spectral_transform_inverse_unphysical_wavelength_is_nan():
    """
    Given: a grism pixel-to-wavelength transform
    When: its inverse is evaluated at a wavelength with no physical refracted ray
    Then: it returns NaN rather than raising or warning
    """
    transform = _grism_spectral_transform(ALL_GRISM_TERMS)

    result = transform.inverse([854.17, 5000.0] * u.nm)

    assert np.isfinite(result[0])
    assert np.isnan(result[1])


# A 2e6 /m first-order grating at 30 deg incidence refracts the 500 nm
# reference wavelength at 30 deg, and refracts at 45 deg the wavelength with
# G * lambda = sin(30 deg) + sin(45 deg). This dispersion puts that 15 deg
# change in refracted angle exactly one pixel from the reference pixel, 10.
# Plain numbers: lengths in m, angles in radians.
BARE_GROOVE_DENSITY = 2e6
BARE_GRATING = {
    "reference_wavelength": 5e-7,
    "groove_density": BARE_GROOVE_DENSITY,
    "spectral_order": 1,
    "incident_angle": np.pi / 6,
}
BARE_DETECTOR = {
    "reference_pixel": 10,
    "dispersion": np.tan(np.pi / 12) * np.cos(np.pi / 6) / BARE_GROOVE_DENSITY,
}
BARE_WAVELENGTHS = np.array([5e-7, (0.5 + np.sqrt(2) / 2) / BARE_GROOVE_DENSITY])
BARE_SINES = np.array([0.5, np.sqrt(2) / 2])


def test_pixel_from_refracted_angle_sine_bare_numbers():
    """
    Given: a PixelFromRefractedAngleSine model built from plain numbers
    When: it is evaluated at the sines of 30 and 45 deg
    Then: it returns plain-number pixels at the hand-derived positions
    """
    model = sp.PixelFromRefractedAngleSine(**BARE_GRATING, **BARE_DETECTOR)

    pixels = model(BARE_SINES)

    assert not isinstance(pixels, u.Quantity)
    assert_allclose(pixels, [10.0, 11.0])


def test_refracted_angle_sine_from_wavelength_bare_numbers():
    """
    Given: a RefractedAngleSineFromWavelength model built from plain numbers
    When: it is evaluated at the reference wavelength and the 45 deg wavelength
    Then: it returns the hand-derived sines of 30 and 45 deg
    """
    sines = sp.RefractedAngleSineFromWavelength(**BARE_GRATING)(BARE_WAVELENGTHS)

    assert_allclose(sines, BARE_SINES)


def test_pixel_from_refracted_angle_sine_unphysical_sine_is_nan():
    """
    Given: a PixelFromRefractedAngleSine model
    When: it is evaluated at a sine outside [-1, 1]
    Then: it returns NaN rather than raising or warning
    """
    model = sp.PixelFromRefractedAngleSine(**BARE_GRATING, **BARE_DETECTOR)

    pixels = model([0.5, 1.5])

    assert_allclose(pixels[0], 10.0)
    assert np.isnan(pixels[1])


@pytest.mark.parametrize(
    "model_class",
    [
        sp.RefractedAngleSineModel,
        sp.PixelFromRefractedAngleSine,
        sp.WavelengthFromRefractedAngleSine,
        sp.RefractedAngleSineFromWavelength,
    ],
)
def test_grism_model_inverse_of_inverse_is_original(model_class):
    """
    Given: a one-input grism model
    When: its inverse is inverted again
    Then: the result is the same class with the same parameters and units
    """
    model = model_class(
        **{name: ALL_GRISM_TERMS[name] for name in model_class.param_names}
    )

    double_inverse = model.inverse.inverse

    assert type(double_inverse) is model_class
    for name in model.param_names:
        assert getattr(double_inverse, name).unit == getattr(model, name).unit
        assert_allclose(getattr(double_inverse, name).value, getattr(model, name).value)


def test_grism_spectral_transform_input_and_output_names():
    """
    Given: the grism pixel-to-wavelength transform and its inverse
    When: their input and output names are read
    Then: they are pixel -> wavelength and wavelength -> pixel
    """
    transform = _grism_spectral_transform(ALL_GRISM_TERMS)

    assert (transform.inputs, transform.outputs) == (("pixel",), ("wavelength",))
    assert (transform.inverse.inputs, transform.inverse.outputs) == (
        ("wavelength",),
        ("pixel",),
    )


def test_grism_spectral_transform_in_gwcs_roundtrip():
    """
    Given: a gWCS whose spectral transform is the one-input grism transform
    When: pixels are mapped to world coordinates and back with the high-level API
    Then: the original pixels are recovered, using the composed analytic inverse
    """
    transform = _grism_spectral_transform(GRATING_ONLY)
    pixel_frame = cf.CoordinateFrame(
        naxes=1, axes_type=("SPECTRAL",), axes_order=(0,), unit=(u.pix,), name="pixel"
    )
    spectral_frame = cf.SpectralFrame(
        unit=(u.nm,), axes_names=("wavelength",), name="spectral"
    )
    wcs = GWCS([(pixel_frame, transform), (spectral_frame, None)])
    pixels = np.array([0.0, 100.0, 500.0, 700.0, 999.0])

    recovered = wcs.world_to_pixel(wcs.pixel_to_world(pixels))

    assert_allclose(recovered, pixels, atol=1e-8)


@pytest.mark.parametrize(
    ("wavelength", "n"), [(1, 1.43079543), (2, 1.42575377), (5, 1.40061966)]
)
def test_SellmeierGlass(wavelength, n, sellmeier_glass):
    """Test from Nirspec team.

    Wavelength is in microns.
    """
    n_result = sellmeier_glass(wavelength)
    assert_allclose(n_result, n)


def test_SellmeierZemax(sellmeier_zemax):
    """The data for this test come from Nirspec."""
    n = 1.4254647475849418
    assert_allclose(sellmeier_zemax(2), n)


def test_SellmeierZemax_array(sellmeier_zemax):
    """Covers a bug where multiple inputs would result in identical outputs"""
    wl = np.linspace(0.5, 8.0, 50)
    n = sellmeier_zemax(wl)
    expected_n0 = 1.43802003
    expected_nf = 1.35076012
    assert np.isclose(n[0], expected_n0)
    assert np.isclose(n[-1], expected_nf)
    assert np.unique(n).size == wl.size


def test_Snell3D(sellmeier_glass):
    """Test from Nirspec."""
    expected = (0.07015255913513296, 0.07015255913513296, 0.9950664484814988)
    model = sp.Snell3D()
    n = 1.4254647475849418
    assert_allclose(model(n, 0.1, 0.1, 0.9), expected)


def test_snell_sellmeier_combined(sellmeier_glass):
    fromdircos = geometry.FromDirectionCosines()
    todircos = geometry.ToDirectionCosines()
    model = sellmeier_glass & todircos | sp.Snell3D() & Identity(1) | fromdircos

    expected = (0.07013833805527926, 0.07013833805527926, 1.0050677723764139)
    assert_allclose(model(2, 0.1, 0.1, 0.9), expected)
