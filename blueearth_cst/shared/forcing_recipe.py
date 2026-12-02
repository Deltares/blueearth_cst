"""Pure normalization and scientific identity of selected forcing recipes.

Catalog references describe intent, not source availability or qualification.
Consumers must validate data and call the workflow guard before side effects.
"""

import hashlib
import json
import warnings
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Literal, cast

from blueearth_cst.shared.forcing_sources import (
    SUPPORTED_CLIMATE_SOURCES as SUPPORTED_CLIMATE_SOURCES,
)


def resolve_climate_forcing(
    climate: Mapping[str, object],
    *,
    required: bool,
    notices: bool = True,
    catalog_sources: Collection[str] | None = None,
) -> "tuple[dict[str, object], ForcingRecipe | None]":
    """Translate public configuration into the existing scientific representation.

    Selection depends on requested work, never candidate order or saved state.
    Archived scientific recipes must use ``read_forcing_recipe`` instead.
    ``catalog_sources`` are the project-catalog entries composition admitted
    as precipitation sources; given, every other candidate must be a built-in
    dataset. None (readers of an already composed configuration) accepts any
    entry name, since composition admitted it.
    """
    if not isinstance(climate, Mapping):
        raise ValueError("climate must be a mapping")
    result = dict(climate)
    raw = climate.get("forcing", {})
    if not isinstance(raw, Mapping):
        raise ValueError("climate.forcing must be a mapping")
    fields = dict(
        _mapping(
            raw,
            {
                "precip_source",
                "temp_source",
                "temp_pet_source",
                "orography_source",
                "temp_correction",
                "press_correction",
                "pet",
                "prepared_store_dir",
            },
            "climate.forcing",
        )
    )
    # Where the forcing set's data come from, not how they are made: kept out
    # of the recipe, so it never enters an extraction or collection identity.
    result.pop("prepared_store_dir", None)
    if "prepared_store_dir" in fields:
        prepared = fields.pop("prepared_store_dir")
        if not isinstance(prepared, str) or not prepared.strip():
            raise ValueError(
                "climate.forcing.prepared_store_dir must be a nonempty directory path"
            )
        result["prepared_store_dir"] = prepared
    for old, new, owner in (
        ("selected", "precip_source", climate),
        ("temp_pet_source", "temp_source", fields),
    ):
        if old in owner and new in fields:
            raise ValueError(f"Both legacy {old} and climate.forcing.{new} supplied")
        if old in owner:
            if notices:
                warnings.warn(
                    f"{old} is deprecated; use climate.forcing.{new}",
                    FutureWarning,
                    stacklevel=2,
                )
            if old != "selected" or owner[old] is not None:
                fields[new] = owner[old]
            if old == "temp_pet_source":
                fields.pop(old)
    candidates = climate.get("sources", [])
    # Legacy inputs allowed explicit selection without comparison candidates.
    if "sources" not in climate and isinstance(climate.get("selected"), str):
        candidates = [climate["selected"]]
    if not isinstance(candidates, list):
        raise ValueError("climate.sources must be a list of unique source names")
    for candidate in candidates:
        if not isinstance(candidate, str) or (
            candidate not in SUPPORTED_CLIMATE_SOURCES
            and (catalog_sources is not None and candidate not in catalog_sources)
        ):
            raise ValueError(
                f"climate.forcings uses unsupported climate dataset {candidate!r}; "
                f"supported: {', '.join(SUPPORTED_CLIMATE_SOURCES)}, or a "
                "project.catalog entry declaring metadata.time_label: interval_end"
            )
    if len(set(candidates)) != len(candidates):
        raise ValueError("climate.sources contains duplicate candidates")
    wants_recipe = required or bool(fields)
    if wants_recipe and not candidates:
        raise ValueError("climate.forcings must declare at least one forcing set")
    if "precip_source" not in fields and wants_recipe:
        if len(candidates) != 1:
            raise ValueError(
                "climate.forcing.precip_source is required; "
                f"candidates: {candidates!r}. Choose explicitly; list order is not selection. "
                "Use analyze_climate for comparison before choosing."
            )
        fields["precip_source"] = candidates[0]
    if not wants_recipe:
        result["selected"] = None
        result.pop("forcing", None)
        return result, None
    selected = _source(fields.pop("precip_source"), "climate.forcing.precip_source")
    if selected not in candidates:
        raise ValueError(
            f"climate.forcing.precip_source {selected!r} must be a member of "
            f"climate.sources {candidates!r}"
        )
    public_temperature = "temp_source" in fields
    if public_temperature:
        fields["temp_pet_source"] = _source(
            fields.pop("temp_source"), "climate.forcing.temp_source"
        )
    try:
        recipe = normalize_forcing_recipe(selected, fields)
    except ValueError as error:
        if public_temperature:
            raise ValueError(
                str(error).replace("temp_pet_source", "temp_source")
            ) from error
        raise
    result["selected"] = selected
    if recipe == normalize_forcing_recipe(selected):
        result.pop("forcing", None)
    else:
        result["forcing"] = recipe.settings()
    return result, recipe


_DATASET_LABELS = {
    "era5": "ERA5",
    "chirps": "CHIRPS",
    "chirps_global": "CHIRPS Global",
    "eobs": "E-OBS",
    "era5_orography": "ERA5 orography",
    "eobs_orography": "E-OBS orography",
}


def forcing_datasets_row(climate: Mapping[str, object], *, required: bool) -> str:
    """One set's datasets on one row: rainfall; temperature (and PET); elevation.

    The compact form of the first three :func:`climate_forcing_summary` rows,
    for a console listing several forcing sets side by side.
    """
    _, recipe = resolve_climate_forcing(climate, required=required, notices=False)
    if recipe is None:
        return "no rainfall dataset selected"
    companion = (
        "temperature and PET" if recipe.pet_mode == "computed" else "temperature"
    )

    def label(name: str) -> str:
        return _DATASET_LABELS.get(name, name)

    return (
        f"rainfall {label(recipe.precip_source)}; "
        f"{companion} {label(recipe.temp_pet_source)}; "
        f"elevation {label(recipe.orography_source)}"
    )


def climate_forcing_summary(
    climate: Mapping[str, object], *, required: bool
) -> tuple[str, ...]:
    """Describe planned climate inputs and adjustments for practitioners.

    These are configuration choices, not a verdict on downloaded data coverage.
    """
    _, recipe = resolve_climate_forcing(climate, required=required, notices=False)
    if recipe is None:
        return ("Compare climate datasets; no rainfall dataset selected for forcing.",)
    raw = climate.get("forcing", {})
    selection = (
        "configured"
        if climate.get("selected") is not None or "precip_source" in raw
        else "sole candidate"
    )

    def origin(*keys: str, pet: bool = False) -> str:
        authored = raw.get("pet", {}) if pet else raw
        return "configured" if any(key in authored for key in keys) else "default"

    def source(name: str) -> str:
        return _DATASET_LABELS.get(name, name)

    companion = (
        "Temperature and PET dataset"
        if recipe.pet_mode == "computed"
        else "Temperature dataset"
    )
    temperature = (
        "elevation correction" if recipe.temp_correction else "no elevation adjustment"
    )
    rows = [
        f"Rainfall dataset: {source(recipe.precip_source)} ({selection})",
        f"{companion}: {source(recipe.temp_pet_source)} ({origin('temp_source', 'temp_pet_source')})",
        f"Elevation dataset: {source(recipe.orography_source)} ({origin('orography_source')})",
        f"Temperature adjustment: {temperature} ({origin('temp_correction')})",
    ]
    if recipe.pet_mode == "computed":
        pressure = (
            "elevation correction"
            if recipe.press_correction
            else "no elevation adjustment"
        )
        method = {"debruin": "de Bruin", "makkink": "Makkink"}[recipe.pet_method]
        rows.extend(
            [
                f"Air pressure for PET: {pressure} ({origin('press_correction')})",
                f"PET: calculate from weather data ({origin('mode', pet=True)})",
                f"PET method: {method} ({origin('method', pet=True)})",
            ]
        )
        radiation = (
            "surface and top-of-atmosphere solar radiation"
            if recipe.pet_method == "debruin"
            else "surface solar radiation"
        )
        rows.extend(
            [
                "Required inputs: rainfall; mean/min/max temperature; sea-level pressure",
                f"Radiation inputs: {radiation}",
            ]
        )
    else:
        rows.extend(
            [
                f"PET: use supplied reference PET ({origin('mode', pet=True)})",
                f"Reference PET dataset: {recipe.pet_source} ({origin('source', pet=True)})",
                "Air-pressure adjustment: not needed for supplied PET",
                "Required inputs: rainfall; mean temperature; reference PET",
            ]
        )
    return tuple(rows)


def _canonical_json(document: dict[str, object]) -> bytes:
    """Use sorted compact UTF-8 JSON with a final LF, like collection identities."""
    return (
        json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class ForcingRecipe:
    """Effective choices returned by :func:`normalize_forcing_recipe`.

    ``press_correction`` and ``pet_method`` are None for supplied PET. The full
    identity describes preparation intent; only the extraction identity belongs
    in climate-store attributes used to derive automatic generator seeds.
    """

    precip_source: str
    temp_pet_source: str
    orography_source: str
    temp_correction: bool
    press_correction: bool | None
    pet_mode: Literal["computed", "direct"]
    pet_method: Literal["debruin", "makkink"] | None
    pet_source: str | None

    @property
    def is_mixed(self) -> bool:
        """Whether precipitation and companion fields come from different datasets."""
        return self.precip_source != self.temp_pet_source

    @property
    def uses_eobs(self) -> bool:
        """Whether E-OBS supplies a meteorological role."""
        return "eobs" in (self.precip_source, self.temp_pet_source)

    @property
    def companion_variables(self) -> tuple[str, ...]:
        """Variables required from the companion, including generator extrema."""
        if self.pet_mode == "direct":
            return ("temp",)
        variables = ("temp", "temp_min", "temp_max", "press_msl", "kin")
        return variables + (("kout",) if self.pet_method == "debruin" else ())

    @property
    def required_variables(self) -> tuple[str, ...]:
        """Complete extracted-store variables, independent of the first workflow."""
        return (
            ("precip",)
            + self.companion_variables
            + (("pet",) if self.pet_mode == "direct" else ())
        )

    def to_dict(self) -> dict[str, object]:
        """Return fresh JSON-compatible full effective recipe provenance."""
        pet: dict[str, object] = {"mode": self.pet_mode}
        if self.pet_mode == "computed":
            pet["method"] = self.pet_method
        else:
            pet["source"] = self.pet_source
        return {
            "schema_version": "forcing-recipe/1",
            "precip_source": self.precip_source,
            "temp_pet_source": self.temp_pet_source,
            "orography_source": self.orography_source,
            "temp_correction": self.temp_correction,
            "press_correction": self.press_correction,
            "pet": pet,
        }

    def extraction_dict(self) -> dict[str, object]:
        """Project only extraction inputs; exclude preparation-only corrections.

        Same-source extraction reads native fields without lapse correction.
        Cross-source extraction regrids the companion; source elevation enters
        only when lapse correction consumes it. PET algorithms enter through their variable
        requirements, while direct PET adds its independent source.
        """
        result: dict[str, object] = {
            "schema_version": "forcing-extraction/1",
            "precip_source": self.precip_source,
            "temp_pet_source": self.temp_pet_source,
            "required_variables": list(self.required_variables),
        }
        if self.is_mixed:
            result["temp_correction"] = self.temp_correction
            if self.temp_correction:
                result["orography_source"] = self.orography_source
        if self.pet_mode == "direct":
            result["pet_source"] = self.pet_source
        return result

    def settings(self) -> dict[str, object]:
        """Return the equivalent closed ``climate.forcing`` configuration."""
        result = self.to_dict()
        result.pop("schema_version")
        result.pop("precip_source")
        if self.pet_mode == "direct":
            result.pop("press_correction")
        return result

    def canonical_bytes(self) -> bytes:
        """Serialize the full effective recipe deterministically."""
        return _canonical_json(self.to_dict())

    def extraction_bytes(self) -> bytes:
        """Serialize only the extraction projection deterministically."""
        return _canonical_json(self.extraction_dict())

    @property
    def fingerprint(self) -> str:
        """Full SHA-256 of effective preparation intent, not dataset contents."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @property
    def extraction_fingerprint(self) -> str:
        """Full SHA-256 of extraction intent, excluding preparation-only choices."""
        return hashlib.sha256(self.extraction_bytes()).hexdigest()


def _mapping(value: object, allowed: set[str], field: str) -> Mapping[str, object]:
    """Reject non-mappings and misspelled or non-string configuration keys."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    for key in value:
        if not isinstance(key, str) or key not in allowed:
            raise ValueError(f"{field}: unknown key {key!r}")
    return value


def _source(value: object, field: str) -> str:
    """Require a nonempty catalog name, without silently normalizing identity."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or any(char in value for char in ("/", "\\", "\n", "\r", "\t"))
        or value in {".", ".."}
    ):
        raise ValueError(f"{field} must be a nonempty catalog entry name, not a path")
    return value


def _boolean(value: object, field: str) -> bool:
    """Reject truthy strings and integers rather than changing scientific intent."""
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def normalize_forcing_recipe(
    precip_source: str, forcing: Mapping[str, object] | None = None
) -> ForcingRecipe:
    """Resolve selected precipitation and optional ``climate.forcing`` settings.

    Raises ValueError for malformed source names, unknown keys, wrong types,
    mode conflicts or an alternate companion without explicit orography. This
    function performs no I/O and does not admit the mapping into composition;
    composition admits a source that is not a built-in dataset
    (``resolve_climate_forcing(catalog_sources=...)``).
    """
    precip_source = _source(precip_source, "climate.forcings precip_source")
    fields = _mapping(
        {} if forcing is None else forcing,
        {
            "temp_pet_source",
            "orography_source",
            "temp_correction",
            "press_correction",
            "pet",
        },
        "climate.forcing",
    )
    companion = _source(
        fields.get("temp_pet_source", "era5"), "climate.forcing.temp_pet_source"
    )
    if companion != "era5" and "orography_source" not in fields:
        raise ValueError(
            "climate.forcing.orography_source is required for an alternate temp_pet_source"
        )
    orography = _source(
        fields.get("orography_source", "era5_orography"),
        "climate.forcing.orography_source",
    )
    temp_correction = _boolean(
        fields.get("temp_correction", True), "climate.forcing.temp_correction"
    )
    pet = _mapping(
        fields.get("pet", {}), {"mode", "method", "source"}, "climate.forcing.pet"
    )
    mode = pet.get("mode", "computed")
    if not isinstance(mode, str) or mode not in {"computed", "direct"}:
        raise ValueError("climate.forcing.pet.mode must be computed or direct")
    if mode == "direct":
        if "method" in pet or "press_correction" in fields:
            raise ValueError(
                "direct PET forbids pet.method and explicit press_correction; remove these settings"
            )
        pet_source = _source(pet.get("source"), "climate.forcing.pet.source")
        method = None
        pressure = None
    else:
        if "source" in pet:
            raise ValueError(
                "computed PET forbids pet.source; use pet.mode: direct for supplied PET"
            )
        method = pet.get("method", "makkink" if companion == "eobs" else "debruin")
        if not isinstance(method, str) or method not in {"debruin", "makkink"}:
            raise ValueError("climate.forcing.pet.method must be debruin or makkink")
        if companion == "eobs" and method == "debruin":
            raise ValueError(
                "E-OBS temperature requires Makkink PET because E-OBS lacks kout"
            )
        pressure = _boolean(
            fields.get("press_correction", True), "climate.forcing.press_correction"
        )
        pet_source = None
    return ForcingRecipe(
        precip_source,
        companion,
        orography,
        temp_correction,
        pressure,
        cast(Literal["computed", "direct"], mode),
        cast(Literal["debruin", "makkink"] | None, method),
        pet_source,
    )


def is_default_extraction(recipe: ForcingRecipe) -> bool:
    """Whether a built-in source's own extraction route produces ``recipe``'s store.

    False for a non-default recipe and for a project-catalog precipitation
    source, which always takes the recipe route: its units are admitted by
    the canonical daily contract, never by a built-in reviewed binding.
    """
    from blueearth_cst.shared.forcing_sources import is_catalog_source

    return (
        not is_catalog_source(recipe.precip_source)
        and recipe.extraction_fingerprint
        == normalize_forcing_recipe(recipe.precip_source).extraction_fingerprint
    )


def require_workflow_compatibility(recipe: ForcingRecipe, workflow: str) -> None:
    """Reject unsupported direct-PET use before a caller performs side effects.

    Workflow names are the repository entry-point stems, not aliases or numbers.
    Unknown names fail closed so a misspelling cannot bypass the restriction.
    """
    if workflow not in (
        "analyze_climate",
        "build_model",
        "analyze_projections",
        "generate_scenarios",
        "simulate_system",
    ):
        raise ValueError(f"unknown workflow {workflow!r}")
    if recipe.pet_mode == "direct" and workflow in (
        "generate_scenarios",
        "simulate_system",
    ):
        raise ValueError(
            f"{workflow} does not support direct PET; use computed PET or restrict the recipe to historical forcing"
        )


def read_forcing_recipe(document: Mapping[str, object]) -> ForcingRecipe:
    """Validate archived full provenance without silently filling missing fields."""
    if not isinstance(document, Mapping):
        raise ValueError("effective forcing recipe must be a mapping")
    settings = {
        key: value
        for key, value in document.items()
        if key not in {"schema_version", "precip_source"}
    }
    if (
        isinstance(settings.get("pet"), Mapping)
        and settings["pet"].get("mode") == "direct"
    ):
        if settings.get("press_correction") is None:
            settings.pop("press_correction", None)
    recipe = normalize_forcing_recipe(document.get("precip_source"), settings)
    if recipe.to_dict() != document:
        raise ValueError(
            "effective forcing recipe is incomplete or has an unsupported version"
        )
    return recipe
