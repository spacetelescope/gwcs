"""
ASDF tags for spectroscopy related models.

"""

from asdf_astropy.converters.transform.core import (
    TransformConverterBase,
    parameter_to_value,
)
from astropy import units as u

__all__ = [
    "GratingEquationConverter",
    "PixelFromGrismWavelengthConverter",
    "RefractedAngleSineConverter",
    "SellmeierGlassConverter",
    "SellmeierZemaxConverter",
    "Snell3DConverter",
]


class SellmeierGlassConverter(TransformConverterBase):
    tags = ("tag:stsci.edu:gwcs/sellmeier_glass-*",)
    types = ("gwcs.spectroscopy.SellmeierGlass",)

    def from_yaml_tree_transform(self, node, tag, ctx):
        from gwcs.spectroscopy import SellmeierGlass

        return SellmeierGlass(node["B_coef"], node["C_coef"])

    def to_yaml_tree_transform(self, model, tag, ctx):
        return {
            "B_coef": parameter_to_value(model.B_coef),
            "C_coef": parameter_to_value(model.C_coef),
        }


class SellmeierZemaxConverter(TransformConverterBase):
    tags = ("tag:stsci.edu:gwcs/sellmeier_zemax-*",)
    types = ("gwcs.spectroscopy.SellmeierZemax",)

    def from_yaml_tree_transform(self, node, tag, ctx):
        from gwcs.spectroscopy import SellmeierZemax

        return SellmeierZemax(
            node["temperature"],
            node["ref_temperature"],
            node["ref_pressure"],
            node["pressure"],
            node["B_coef"],
            node["C_coef"],
            node["D_coef"],
            node["E_coef"],
        )

    def to_yaml_tree_transform(self, model, tag, ctx):
        return {
            "B_coef": parameter_to_value(model.B_coef),
            "C_coef": parameter_to_value(model.C_coef),
            "D_coef": parameter_to_value(model.D_coef),
            "E_coef": parameter_to_value(model.E_coef),
            "temperature": parameter_to_value(model.temperature),
            "ref_temperature": parameter_to_value(model.ref_temperature),
            "pressure": parameter_to_value(model.pressure),
            "ref_pressure": parameter_to_value(model.ref_pressure),
        }


class Snell3DConverter(TransformConverterBase):
    tags = ("tag:stsci.edu:gwcs/snell3d-*",)
    types = ("gwcs.spectroscopy.Snell3D",)

    def from_yaml_tree_transform(self, node, tag, ctx):
        from gwcs.spectroscopy import Snell3D

        return Snell3D()

    def to_yaml_tree_transform(self, model, tag, ctx):
        return {}


class GratingEquationConverter(TransformConverterBase):
    tags = ("tag:stsci.edu:gwcs/grating_equation-*",)
    types = (
        "gwcs.spectroscopy.AnglesFromGratingEquation3D",
        "gwcs.spectroscopy.WavelengthFromGratingEquation",
        "gwcs.spectroscopy.WavelengthFromGrismEquation",
    )

    def from_yaml_tree_transform(self, node, tag, ctx):
        from gwcs.spectroscopy import (
            AnglesFromGratingEquation3D,
            WavelengthFromGratingEquation,
            WavelengthFromGrismEquation,
        )

        groove_density = node["groove_density"]
        order = node["order"]
        output = node["output"]
        if output == "wavelength":
            if any(
                name in node
                for name in (
                    "reference_wavelength",
                    "refractive_index",
                    "refractive_index_derivative",
                    "out_of_plane_angle",
                )
            ):
                if isinstance(groove_density, u.Quantity):
                    defaults = {
                        "reference_wavelength": 0 * u.m,
                        "refractive_index": 1,
                        "refractive_index_derivative": 0 / u.m,
                        "out_of_plane_angle": 0 * u.deg,
                    }
                else:
                    defaults = {
                        "reference_wavelength": 0,
                        "refractive_index": 1,
                        "refractive_index_derivative": 0,
                        "out_of_plane_angle": 0,
                    }
                model = WavelengthFromGrismEquation(
                    groove_density=groove_density,
                    spectral_order=order,
                    reference_wavelength=node.get(
                        "reference_wavelength", defaults["reference_wavelength"]
                    ),
                    refractive_index=node.get(
                        "refractive_index", defaults["refractive_index"]
                    ),
                    refractive_index_derivative=node.get(
                        "refractive_index_derivative",
                        defaults["refractive_index_derivative"],
                    ),
                    out_of_plane_angle=node.get(
                        "out_of_plane_angle", defaults["out_of_plane_angle"]
                    ),
                )
            else:
                model = WavelengthFromGratingEquation(
                    groove_density=groove_density, spectral_order=order
                )
        elif output == "angle":
            model = AnglesFromGratingEquation3D(
                groove_density=groove_density, spectral_order=order
            )
        else:
            msg = f"Can't create a GratingEquation model with output {output}"
            raise ValueError(msg)
        return model

    def to_yaml_tree_transform(self, model, tag, ctx):
        from gwcs.spectroscopy import (
            AnglesFromGratingEquation3D,
            WavelengthFromGratingEquation,
            WavelengthFromGrismEquation,
        )

        if model.groove_density.unit is not None:
            groove_density = u.Quantity(
                model.groove_density.value, unit=model.groove_density.unit
            )
        else:
            groove_density = model.groove_density.value
        node = {"order": model.spectral_order.value, "groove_density": groove_density}
        if isinstance(model, AnglesFromGratingEquation3D):
            node["output"] = "angle"
        elif isinstance(model, WavelengthFromGratingEquation):
            node["output"] = "wavelength"
        elif isinstance(model, WavelengthFromGrismEquation):
            node["output"] = "wavelength"
            for name, default in (
                ("reference_wavelength", 0),
                ("refractive_index", 1),
                ("refractive_index_derivative", 0),
                ("out_of_plane_angle", 0),
            ):
                param = getattr(model, name)
                if param.value != default:
                    if param.unit is None:
                        node[name] = param.value
                    else:
                        node[name] = u.Quantity(param.value, unit=param.unit)
        else:
            msg = f"Can't serialize an instance of {model.__class__.__name__}"
            raise TypeError(msg)
        return node


class _GrismPixelModelConverter(TransformConverterBase):
    """
    Shared converter logic for the grism models with a pixel input or output.

    `~gwcs.spectroscopy.RefractedAngleSineModel` and
    `~gwcs.spectroscopy.PixelFromGrismWavelength` take the same parameters.
    Every parameter is written, including those at their default values, so
    that identity-valued Quantity parameters keep their units on read.
    """

    def _model_class(self):
        raise NotImplementedError

    def from_yaml_tree_transform(self, node, tag, ctx):
        model_class = self._model_class()
        return model_class(**{name: node[name] for name in model_class.param_names})

    def to_yaml_tree_transform(self, model, tag, ctx):
        return {
            name: parameter_to_value(getattr(model, name)) for name in model.param_names
        }


class RefractedAngleSineConverter(_GrismPixelModelConverter):
    tags = ("tag:stsci.edu:gwcs/refracted_angle_sine-*",)
    types = ("gwcs.spectroscopy.RefractedAngleSineModel",)

    def _model_class(self):
        from gwcs.spectroscopy import RefractedAngleSineModel

        return RefractedAngleSineModel


class PixelFromGrismWavelengthConverter(_GrismPixelModelConverter):
    tags = ("tag:stsci.edu:gwcs/pixel_from_grism_wavelength-*",)
    types = ("gwcs.spectroscopy.PixelFromGrismWavelength",)

    def _model_class(self):
        from gwcs.spectroscopy import PixelFromGrismWavelength

        return PixelFromGrismWavelength
