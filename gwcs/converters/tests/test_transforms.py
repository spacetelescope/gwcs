# Licensed under a 3-clause BSD style license - see LICENSE.rst
import asdf
import numpy as np
import pytest
from astropy import units as u
from astropy.modeling.models import Const1D, Identity, Mapping, Pix2Sky_Gnomonic

try:
    from asdf_astropy.testing.helpers import assert_model_roundtrip
except ImportError:
    from asdf_astropy.converters.transform.tests.test_transform import (
        assert_model_roundtrip,
    )

from gwcs import fitswcs, geometry
from gwcs import spectroscopy as sp
from gwcs.converters.spectroscopy import (
    GratingEquationConverter,
    RefractedAngleSineConverter,
)

sell_glass = sp.SellmeierGlass(
    B_coef=[0.58339748, 0.46085267, 3.8915394],
    C_coef=[0.00252643, 0.010078333, 1200.556],
)
sell_zemax = sp.SellmeierZemax(
    65,
    35,
    0,
    0,
    [0.58339748, 0.46085267, 3.8915394],
    [0.00252643, 0.010078333, 1200.556],
    [-2.66e-05, 0.0, 0.0],
)
snell = sp.Snell3D()
todircos = geometry.ToDirectionCosines()
fromdircos = geometry.FromDirectionCosines()

# Grism pixel-model parameters as Quantities, and the same geometry as plain
# numbers (lengths in m, angles in radians).
GRISM_QUANTITY_PARAMETERS = {
    "reference_pixel": 217.0 * u.pix,
    "reference_wavelength": 854.1738582455826 * u.nm,
    "dispersion": 0.0022975580183395555 * u.nm / u.pix,
    "groove_density": 23000 / u.m,
    "spectral_order": 90,
    "incident_angle": 65.696 * u.deg,
    "refractive_index": 1.25,
    "refractive_index_derivative": 1000 / u.m,
    "out_of_plane_angle": 1.5 * u.deg,
    "camera_angle": 0.8 * u.deg,
}
GRISM_PLAIN_PARAMETERS = {
    "reference_pixel": 217.0,
    "reference_wavelength": 854.1738582455826e-9,
    "dispersion": 0.0022975580183395555e-9,
    "groove_density": 23000.0,
    "spectral_order": 90,
    "incident_angle": 1.1466,
    "refractive_index": 1.25,
    "refractive_index_derivative": 1000.0,
    "out_of_plane_angle": 0.02618,
    "camera_angle": 0.01396,
}
tocart = geometry.SphericalToCartesian()
tospher = geometry.CartesianToSpherical()
tan = Pix2Sky_Gnomonic()
fwcs = fitswcs.FITSImagingWCSTransform(tan)


transforms = [
    todircos,
    fromdircos,
    tospher,
    tocart,
    snell,
    sell_glass,
    sell_zemax,
    sell_zemax & todircos | snell & Identity(1) | fromdircos,
    sell_glass & todircos | snell & Identity(1) | fromdircos,
    sp.WavelengthFromGratingEquation(50000 / u.m, -1),
    sp.AnglesFromGratingEquation3D(20000, 1),
    sp.WavelengthFromGratingEquation(15000 * 1 / u.m, -1),
    sp.WavelengthFromGrismEquation(
        groove_density=23000 * 1 / u.m,
        spectral_order=90,
        reference_wavelength=854.1738582455826 * u.nm,
        refractive_index=1.25 * u.one,
        refractive_index_derivative=1000 * 1 / u.m,
        out_of_plane_angle=1.5 * u.deg,
    ),
    sp.RefractedAngleSineModel(**GRISM_QUANTITY_PARAMETERS),
    sp.RefractedAngleSineModel(**GRISM_PLAIN_PARAMETERS),
    sp.PixelFromGrismWavelength(**GRISM_QUANTITY_PARAMETERS),
    sp.PixelFromGrismWavelength(**GRISM_PLAIN_PARAMETERS),
    fwcs,
]


@pytest.mark.parametrize(("model"), transforms)
def test_transforms(tmp_path, model):
    assert_model_roundtrip(model, tmp_path, version="1.6.0")


def test_wavelength_grating_equation_converter_omits_default_parameters():
    converter = GratingEquationConverter()
    model = sp.WavelengthFromGratingEquation(50000 * 1 / u.m, -1)

    node = converter.to_yaml_tree_transform(model, tag=None, ctx=None)

    assert node == {
        "output": "wavelength",
        "order": -1.0,
        "groove_density": 50000.0 / u.m,
    }


def test_wavelength_grating_equation_converter_serializes_non_default_parameters():
    converter = GratingEquationConverter()
    model = sp.WavelengthFromGrismEquation(
        groove_density=23000 * 1 / u.m,
        spectral_order=90,
        reference_wavelength=854.1738582455826 * u.nm,
        refractive_index=1.25 * u.one,
        refractive_index_derivative=1000 * 1 / u.m,
        out_of_plane_angle=1.5 * u.deg,
    )

    node = converter.to_yaml_tree_transform(model, tag=None, ctx=None)

    assert node == {
        "output": "wavelength",
        "order": 90.0,
        "groove_density": 23000.0 / u.m,
        "reference_wavelength": 854.1738582455826 * u.nm,
        "refractive_index": 1.25 * u.one,
        "refractive_index_derivative": 1000.0 / u.m,
        "out_of_plane_angle": 1.5 * u.deg,
    }


def test_wavelength_grating_equation_converter_deserializes_grism_node():
    converter = GratingEquationConverter()
    node = {
        "output": "wavelength",
        "order": 90,
        "groove_density": 23000.0 / u.m,
        "reference_wavelength": 854.1738582455826 * u.nm,
        "refractive_index": 1.25 * u.one,
        "refractive_index_derivative": 1000.0 / u.m,
        "out_of_plane_angle": 1.5 * u.deg,
    }

    model = converter.from_yaml_tree_transform(node, tag=None, ctx=None)

    assert isinstance(model, sp.WavelengthFromGrismEquation)


def test_wavelength_grism_equation_converter_bare_number_roundtrip():
    converter = GratingEquationConverter()
    model = sp.WavelengthFromGrismEquation(
        groove_density=1e6,
        spectral_order=1,
        reference_wavelength=5e-7,
        refractive_index=1.25,
    )

    node = converter.to_yaml_tree_transform(model, tag=None, ctx=None)
    roundtripped = converter.from_yaml_tree_transform(node, tag=None, ctx=None)

    assert node["groove_density"] == 1e6
    assert node["reference_wavelength"] == 5e-7
    assert node["refractive_index"] == 1.25
    assert roundtripped.reference_wavelength.unit is None
    assert roundtripped.refractive_index.unit is None
    assert not isinstance(roundtripped(0.2, 0.3), u.Quantity)


def test_refracted_angle_sine_converter_writes_identity_parameters_with_units():
    """
    Given: a RefractedAngleSineModel whose grism terms are identity-valued Quantities
    When: it is converted to a YAML node and back
    Then: every parameter is written and keeps its unit
    """
    converter = RefractedAngleSineConverter()
    model = sp.RefractedAngleSineModel(
        **{
            **GRISM_QUANTITY_PARAMETERS,
            "refractive_index": 1 * u.one,
            "refractive_index_derivative": 0 / u.m,
            "out_of_plane_angle": 0 * u.deg,
            "camera_angle": 0 * u.deg,
        }
    )

    node = converter.to_yaml_tree_transform(model, tag=None, ctx=None)
    roundtripped = converter.from_yaml_tree_transform(node, tag=None, ctx=None)

    assert set(node) == set(model.param_names)
    for name in model.param_names:
        assert getattr(roundtripped, name).unit == getattr(model, name).unit


def test_grism_spectral_transform_with_inverse_roundtrip(tmp_path):
    """
    Given: a grism pixel-to-wavelength transform with PixelFromGrismWavelength set
           as its inverse
    When: it is written to an ASDF file and read back
    Then: the forward transform and its inverse both give the same results
    """
    params = GRISM_QUANTITY_PARAMETERS
    wavelength = sp.WavelengthFromGrismEquation(
        groove_density=params["groove_density"],
        spectral_order=params["spectral_order"],
        reference_wavelength=params["reference_wavelength"],
        refractive_index=params["refractive_index"],
        refractive_index_derivative=params["refractive_index_derivative"],
        out_of_plane_angle=params["out_of_plane_angle"],
    )
    transform = (
        Mapping((0, 0))
        | (
            Const1D(np.sin(params["incident_angle"]))
            & sp.RefractedAngleSineModel(**params)
        )
        | wavelength
    )
    transform.inverse = sp.PixelFromGrismWavelength(**params)
    path = tmp_path / "grism.asdf"
    asdf.AsdfFile({"transform": transform}).write_to(path)

    with asdf.open(path) as af:
        roundtripped = af["transform"]
        pixels = np.array([0.0, 100.0, 217.0, 300.0, 511.0]) * u.pix

        assert isinstance(roundtripped.inverse, sp.PixelFromGrismWavelength)
        assert u.allclose(roundtripped(pixels), transform(pixels))
        assert u.allclose(
            roundtripped.inverse(transform(pixels)), pixels, atol=1e-8 * u.pix
        )
