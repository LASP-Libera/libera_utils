"""Tests for data product definition YAML parsing and validation."""

import re
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from pydantic import ValidationError

from libera_utils.config import config
from libera_utils.io.filenaming import LiberaDataProductFilename, LiberaVersionPartitionedDataProductFilename
from libera_utils.io.product_definition import (
    DATE_CREATED_ATTRIBUTE,
    LiberaDataProductDefinition,
    LiberaDimensionDefinition,
    LiberaVariableDefinition,
    time_variable_range,
)
from tests.marks import strict_warnings


def _libera_dimensions_yaml_path() -> Path:
    return Path(str(config.get("LIBERA_DIMENSIONS_DEFINITION_PATH")))


def _libera_dimensions_yaml_contents() -> dict:
    with _libera_dimensions_yaml_path().open(encoding="utf-8") as f:
        return yaml.safe_load(f)


_STANDARD_DIMENSION_NAMES = tuple(_libera_dimensions_yaml_contents())

# date_created for datasets not built by create_product_dataset or write_libera_data_product, which set it
_DATE_CREATED = "2027-01-03T08:09:10.123456+00:00"


@pytest.fixture(scope="module")
def standard_dimensions() -> dict[str, LiberaDimensionDefinition]:
    """Standard dimensions from libera_dimensions.yml."""
    return LiberaVariableDefinition._get_standard_dimensions()


class TestLiberaStandardDimensions:
    """Tests for global standard dimension definitions in libera_dimensions.yml."""

    def test_standard_dimensions_match_yaml_file(self, standard_dimensions):
        """Every dimension in libera_dimensions.yml loads as a LiberaDimensionDefinition."""
        yaml_contents = _libera_dimensions_yaml_contents()
        assert set(standard_dimensions) == set(yaml_contents)

        for dimension_name, raw_definition in yaml_contents.items():
            dimension = standard_dimensions[dimension_name]
            assert isinstance(dimension, LiberaDimensionDefinition)
            assert dimension.long_name == raw_definition["long_name"]
            expected_size = raw_definition.get("size")
            assert dimension.size == expected_size

    @pytest.mark.parametrize("dimension_name", _STANDARD_DIMENSION_NAMES)
    def test_variable_definition_accepts_standard_dimension(self, dimension_name: str):
        """Each standard dimension name is accepted by LiberaVariableDefinition validation."""
        variable_definition = LiberaVariableDefinition(
            dtype="int32",
            attributes={"long_name": "Test variable"},
            dimensions=[dimension_name],
        )
        assert variable_definition.dimensions == [dimension_name]


@strict_warnings
class TestLiberaDataProductDefinition:
    """Basic tests for the LiberaDataProductDefinition class."""

    def test_valid_definition(self, test_product_definition):
        """Test loading a valid product definition."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        assert definition is not None
        assert "radiometer_time" in definition.coordinates
        assert "fil_rad" in definition.variables
        assert isinstance(definition.variables["fil_rad"], LiberaVariableDefinition)

        # Verify that the class attributes are frozen
        with pytest.raises(ValidationError, match="Instance is frozen"):
            definition.attributes = {"should": "fail"}

    def test_date_created_in_product_definition_raises(self, test_product_definition):
        """Test that a product definition giving date_created a value is rejected"""
        with test_product_definition.open("r") as f:
            definition_contents = yaml.safe_load(f)
        definition_contents["attributes"][DATE_CREATED_ATTRIBUTE] = _DATE_CREATED

        with pytest.raises(ValueError, match="Remove date_created from the product definition YAML"):
            _definition = LiberaDataProductDefinition(**definition_contents)

    @pytest.mark.parametrize(
        ("product_id", "problem"),
        [
            (None, "ProductID must be statically defined"),
            ("NOT-A-PRODUCT", "ProductID 'NOT-A-PRODUCT' is not a valid DataProductIdentifier"),
        ],
    )
    def test_invalid_product_id_in_definition_raises(self, test_product_definition, product_id, problem):
        """Test that a product definition with a missing or unknown ProductID is rejected naming the valid values"""
        with test_product_definition.open("r") as f:
            definition_contents = yaml.safe_load(f)
        definition_contents["attributes"]["ProductID"] = product_id

        with pytest.raises(ValidationError, match=re.escape(problem)) as e:
            _definition = LiberaDataProductDefinition(**definition_contents)
        assert "RAD-4CH" in str(e.value)

    def test_undefined_dimension_exception(self, test_product_definition):
        """Test that an exception is raised for undefined dimension in the product definition."""
        # Modify the test product definition to include an undefined dimension
        with test_product_definition.open("r") as f:
            definition_contents = yaml.safe_load(f)
        definition_contents["coordinates"]["radiometer_time"]["dimensions"] = ["dne_dimension"]

        with pytest.raises(ValueError, match="Undefined dimension name 'dne_dimension' used in product definition"):
            _definition = LiberaDataProductDefinition(**definition_contents)

    def test_generate_filename(self, test_product_definition, test_dataset):
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        fn = definition.generate_data_product_filename(test_dataset, time_variable="radiometer_time")
        assert type(fn) is LiberaDataProductFilename
        print(fn.path.name)
        assert fn.filename_parts.product_name == "RAD-4CH"
        assert fn.filename_parts.version == "V0-0-1"
        assert fn.filename_parts.utc_start == datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        assert fn.filename_parts.utc_end == datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)
        # The revision is the dataset's date_created
        assert fn.filename_parts.revision == datetime.fromisoformat(test_dataset.attrs[DATE_CREATED_ATTRIBUTE])
        assert fn.path.name.endswith("_R20270103T080910123456.nc")

    def test_check_dataset_conformance_missing_date_created(self, test_product_definition, test_dataset):
        """Test that a dataset without date_created fails a strict conformance check"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        del test_dataset.attrs[DATE_CREATED_ATTRIBUTE]

        with pytest.warns(UserWarning, match="Expected attribute 'date_created' not found"):
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(test_dataset, strict=True)

    def test_generate_filename_uses_time_variable_extremes_not_first_and_last_in_array(
        self, test_product_definition, test_dataset
    ):
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        n = test_dataset.sizes["RADIOMETER_TIME"]
        unordered = test_dataset.isel(RADIOMETER_TIME=[n - 2, 0, n - 1, 1])
        fn = definition.generate_data_product_filename(unordered, time_variable="radiometer_time")
        assert fn.filename_parts.utc_start == datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        assert fn.filename_parts.utc_end == datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)

    def test_generate_filename_version_partitioned(self, version_partitioned_product_definition, test_dataset):
        """A version-partitioned product is named without a time range and needs no time variable"""
        dataset = test_dataset.assign_attrs(ProductID="ADM-CAM")
        fn = version_partitioned_product_definition.generate_data_product_filename(dataset)
        assert type(fn) is LiberaVersionPartitionedDataProductFilename
        assert fn.path.name.startswith("LIBERA_AUX_ADM-CAM_V0-0-1_R")
        assert fn.filename_parts.revision == datetime.fromisoformat(dataset.attrs[DATE_CREATED_ATTRIBUTE])

    def test_generate_filename_version_partitioned_warns_on_unused_time_variable(
        self, version_partitioned_product_definition, test_dataset
    ):
        """A time variable given for a version-partitioned product is unused and warned about"""
        dataset = test_dataset.assign_attrs(ProductID="ADM-CAM")
        with pytest.warns(UserWarning, match="time_variable 'radiometer_time' is not used"):
            fn = version_partitioned_product_definition.generate_data_product_filename(
                dataset, time_variable="radiometer_time"
            )
        assert type(fn) is LiberaVersionPartitionedDataProductFilename

    def test_generate_filename_daily_requires_time_variable(self, test_product_definition, test_dataset):
        """A daily product without a time variable raises, naming the missing argument"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        with pytest.raises(ValueError, match="RAD-4CH has partition scheme DAILY.*no time_variable was given"):
            definition.generate_data_product_filename(test_dataset)

    @pytest.mark.parametrize(
        ("product_id", "problem"),
        [
            (None, "ProductID is missing"),
            ("NOT-A-PRODUCT", "ProductID 'NOT-A-PRODUCT' is not a valid DataProductIdentifier"),
        ],
    )
    def test_generate_filename_invalid_product_id(self, test_product_definition, test_dataset, product_id, problem):
        """A missing or unknown ProductID raises a ValueError naming it and the valid values"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        dataset = test_dataset.copy()
        dataset.attrs.pop("ProductID", None)
        if product_id is not None:
            dataset.attrs["ProductID"] = product_id
        with pytest.raises(
            ValueError, match=re.escape(f"{problem}. Set the Dataset's ProductID attribute to one of:")
        ) as e:
            definition.generate_data_product_filename(dataset, time_variable="radiometer_time")
        assert "RAD-4CH" in str(e.value)

    def test_generate_filename_event_product(self, test_product_definition, test_dataset):
        """An EVENT product is named with the time range of its data, and keyed by its start"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        dataset = test_dataset.assign_attrs(ProductID="NOM-HK-SWC-365NM-TRIMMED")
        fn = definition.generate_data_product_filename(dataset, time_variable="radiometer_time")
        assert type(fn) is LiberaDataProductFilename
        assert fn.partition_key == "20240101T000000"

    @pytest.mark.parametrize(("product_id", "scheme"), [("SC-POS-PDS", "TWO_HOUR"), ("CERES-NOAA20-CLDPIX", "HOURLY")])
    def test_generate_filename_rejects_a_scheme_the_sdc_does_not_write(
        self, test_product_definition, test_dataset, product_id, scheme
    ):
        """An L0 or CERES product has no SDC-written filename, so naming one raises rather than guessing"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        dataset = test_dataset.assign_attrs(ProductID=product_id)
        with pytest.raises(ValueError, match=f"has partition scheme {scheme}, which no SDC-written filename class"):
            definition.generate_data_product_filename(dataset, time_variable="radiometer_time")

    def test_generate_filename_daily_rejects_non_datetime_time_variable(self, test_product_definition, test_dataset):
        """A daily product's time variable must be datetime64"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        with pytest.raises(ValueError, match=r"time_variable 'lat' has dtype \w+, not datetime64"):
            definition.generate_data_product_filename(test_dataset, time_variable="lat")


@strict_warnings
class TestTimeVariableRange:
    """Tests for time_variable_range, the start and end times a product's filename is built from"""

    def test_returns_the_extremes_as_naive_microsecond_datetimes_without_warning(self):
        """An unsorted nanosecond axis gives its minimum and maximum, cut to microseconds, with no warning"""
        times = np.array(
            ["2028-02-15T12:00:00.000000999", "2028-02-14T23:55:00.123456789", "2028-02-16T00:05:00.999999999"],
            dtype="datetime64[ns]",
        )
        dataset = xr.Dataset(coords={"packet_time": times})

        first, last = time_variable_range(dataset, "packet_time")

        assert (first, last) == (datetime(2028, 2, 14, 23, 55, 0, 123456), datetime(2028, 2, 16, 0, 5, 0, 999999))
        assert first.tzinfo is None
        assert last.tzinfo is None


@strict_warnings
class TestLiberaDataProductDefinitionConformanceChecking:
    """Tests for the check_dataset_conformance method of LiberaDataProductDefinition"""

    def test_check_dataset_conformance_valid(self, tmp_path, test_product_definition, test_dataset):
        """Test validating a dataset against a product definition object"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        errors = definition.check_dataset_conformance(test_dataset)
        assert not errors
        assert len(errors) == 0
        outpath = tmp_path / "test_dataset.nc"
        test_dataset.to_netcdf(outpath, engine="h5netcdf")
        read_dataset = xr.open_dataset(outpath, engine="h5netcdf")
        print(read_dataset)
        errors = definition.check_dataset_conformance(read_dataset, strict=True)
        assert not errors
        assert len(errors) == 0

    def test_check_dataset_conformance_undefined_dimension(self, test_product_definition, test_dataset):
        """Test validating a dataset with an undefined dimension against a product definition object"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Reference an unknown dimension
        test_dataset["radiometer_time"] = test_dataset["radiometer_time"].swap_dims(
            {"RADIOMETER_TIME": "dne_dimension"}
        )

        # strict=false: Warning is issued in realtime
        with pytest.warns(
            UserWarning,
            match=r"radiometer_time: dimension mismatch - Expected dimensions \['RADIOMETER_TIME'\] but got \['dne_dimension'\].",
        ):
            errors = definition.check_dataset_conformance(test_dataset, strict=False)

        # Errors are returned in the list of errors
        assert errors
        print(errors)
        assert any(
            "radiometer_time: dimension mismatch - Expected dimensions ['RADIOMETER_TIME'] but got ['dne_dimension']"
            in e
            for e in errors
        )

        # strict=True: Exception raised for undefined dimension
        with pytest.warns(
            UserWarning,
            match=r"radiometer_time: dimension mismatch - Expected dimensions \['RADIOMETER_TIME'\] but got \['dne_dimension'\].",
        ):
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(test_dataset, strict=True)

    def test_check_dataset_conformance_incorrect_size_dimension(self, test_product_definition, test_dataset):
        """Test validating a dataset with an incorrect dimension size against a product definition object"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        # Remove one of the columns of the cartesian_position variable to create a dimension size mismatch
        test_dataset = test_dataset.drop_vars("cartesian_position")
        n_times = test_dataset.sizes["RADIOMETER_TIME"]
        test_dataset["cartesian_position"] = xr.DataArray(
            np.zeros((n_times, 2), dtype=np.float32),
            dims=["RADIOMETER_TIME", "EUCLIDEAN_DIM"],
            attrs={"long_name": "Cartesian SC position", "units": "km", "valid_range": [-100000, 100000]},
        )
        test_dataset["cartesian_position"].encoding = {"zlib": True, "complevel": 4}

        with pytest.warns(
            UserWarning,
            match="cartesian_position: dimension size mismatch for dimension 'EUCLIDEAN_DIM' - Expected size 3 but got 2",
        ):
            errors = definition.check_dataset_conformance(test_dataset, strict=False)
        assert errors
        assert any(
            "cartesian_position: dimension size mismatch for dimension 'EUCLIDEAN_DIM' - Expected size 3 but got 2" in e
            for e in errors
        )

        with pytest.warns(
            UserWarning,
            match="cartesian_position: dimension size mismatch for dimension 'EUCLIDEAN_DIM' - Expected size 3 but got 2",
        ):
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(test_dataset, strict=True)

    def test_check_dataset_conformance_invalid_version(self, test_product_definition, test_dataset):
        """Test that check_dataset_conformance catches invalid algorithm_version format"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Set an invalid algorithm_version
        test_dataset.attrs["algorithm_version"] = "version_one"

        with pytest.warns(UserWarning, match="algorithm_version"):
            errors = definition.check_dataset_conformance(test_dataset, strict=False)

        assert errors
        assert any("algorithm_version: invalid format - Expected semantic versioning" in e for e in errors)
        assert any(
            "attribute value mismatch - Expected algorithm_version=0.0.1 but got version_one" in e for e in errors
        )

        with pytest.warns(UserWarning, match="algorithm_version"):
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(test_dataset)

    def test_check_dataset_conformance_error_reporting(self, test_product_definition):
        """Test that check_dataset_conformance returns detailed error messages"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create a dataset with various problems
        n_times = 10
        times = np.arange(n_times).astype("datetime64[ns]")

        ds = xr.Dataset(
            data_vars={
                "fil_rad": xr.DataArray(
                    np.random.rand(n_times).astype("float32"),  # Wrong dtype
                    dims=["radiometer_time"],
                    attrs={
                        "long_name": "Wrong Name",  # Wrong value
                        # Missing "units" attribute
                        "valid_range": [0, 1000],
                        "extra_attr": "should not be here",  # Extra attribute
                    },
                ),
                # Missing "q_flag" variable
            },
            coords={
                "radiometer_time": xr.DataArray(
                    times, dims=["radiometer_time"], attrs={"long_name": "Time of sample collection"}
                ),
                # Missing "lat" and "lon" coordinates
            },
            attrs={
                "ProductID": "WRONG-ID",  # Wrong value
                "algorithm_version": "9.9.9",  # Wrong value
                # Missing required attributes
                "ExtraGlobalAttr": "unexpected",  # Extra attribute
            },
        )
        ds["radiometer_time"].encoding = {
            "units": "nanoseconds since 1958-01-01",
            "calendar": "standard",
            "dtype": "int64",
            "zlib": True,
            "complevel": 4,
        }
        standard_encoding = {"zlib": True, "complevel": 4}
        ds["fil_rad"].encoding = standard_encoding

        with pytest.warns(UserWarning, match=r"(missing|extra|mismatch|invalid)"):
            with pytest.raises(
                ValueError,
                match=r"(?s)Errors detected during dataset conformance check.*'WRONG-ID' is not a valid DataProductIdentifier",
            ):
                definition.check_dataset_conformance(ds)  # strict=True default

        with pytest.warns(UserWarning, match=r"(missing|extra|mismatch|invalid)"):
            errors = definition.check_dataset_conformance(ds, strict=False)

        # Should have errors
        assert errors
        assert len(errors) > 0

        # Check for specific error messages
        # Global attribute errors
        assert any(
            "PRODUCT: attribute value mismatch - Expected ProductID=RAD-4CH but got WRONG-ID" in e for e in errors
        )
        assert any(
            "PRODUCT: ProductID: invalid value - 'WRONG-ID' is not a valid DataProductIdentifier" in e for e in errors
        )
        assert any(
            "PRODUCT: attribute value mismatch - Expected algorithm_version=0.0.1 but got 9.9.9" in e for e in errors
        )
        assert any("PRODUCT: extra attribute - Unexpected attribute 'ExtraGlobalAttr' found" in e for e in errors)
        assert any("PRODUCT: missing attribute" in e for e in errors)

        # Variable errors
        assert any(
            "fil_rad: attribute value mismatch - Expected long_name=Filtered Radiance but got Wrong Name" in e
            for e in errors
        )
        assert any("fil_rad: missing attribute - Expected attribute 'units' not found" in e for e in errors)
        assert any("fil_rad: extra attribute - Unexpected attribute 'extra_attr' found" in e for e in errors)
        assert any("fil_rad: dtype mismatch - Expected float64 but got float32" in e for e in errors)

        # Missing variables/coordinates
        assert any("q_flag: missing variable" in e for e in errors)
        assert any("lat: missing coordinate" in e for e in errors)
        assert any("lon: missing coordinate" in e for e in errors)

    def test_check_dataset_conformance_dimension_shape_mismatch(self, test_product_definition, test_dataset):
        """Test that check_dataset_conformance catches the wrong number of dimensions."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create dataset with wrong dimensions
        n_times = len(test_dataset["radiometer_time"])
        n_lat = len(test_dataset["lat"])
        test_dataset["fil_rad"] = xr.DataArray(
            np.random.rand(n_times, n_lat),  # Wrong: should be 1D
            dims=["RADIOMETER_TIME", "lat"],  # These are both defined dimensions but this is the wrong shape
            attrs={"long_name": "Filtered Radiance", "units": "W/(m^2*sr*nm)", "valid_range": [0, 1000]},
        )
        test_dataset["fil_rad"].encoding = {"zlib": True, "complevel": 4}

        # Fix the dataset to the extent possible
        with pytest.warns(
            UserWarning,
            match=r"fil_rad: dimension mismatch",
        ):
            errors = definition.check_dataset_conformance(test_dataset, strict=False)

        assert errors
        assert any(["fil_rad: dimension mismatch" in e for e in errors])

        with pytest.warns(
            UserWarning,
            match=r"fil_rad: dimension mismatch",
        ):
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(test_dataset, strict=True)


@strict_warnings
class TestLiberaDataProductDefinitionConformanceEnforcement:
    """Tests for the enforce_dataset_conformance method of LiberaDataProductDefinition"""

    def test_enforce_dataset_conformance_missing_attributes(self, test_product_definition, test_dataset):
        """Test that enforce_dataset_conformance adds missing attributes."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Remove some global attributes
        del test_dataset.attrs["Format"]
        del test_dataset.attrs["Conventions"]

        # Remove some variable attributes
        del test_dataset["fil_rad"].attrs["units"]
        del test_dataset["radiometer_time"].attrs["long_name"]

        # Fix the dataset
        fixed_ds = definition.enforce_dataset_conformance(test_dataset)

        # Check global attributes were added back
        assert fixed_ds.attrs["Format"] == "NetCDF-4"
        assert fixed_ds.attrs["Conventions"] == "CF-1.8"

        # Check variable attributes were added back
        assert fixed_ds["fil_rad"].attrs["units"] == "W/(m^2*sr*nm)"
        assert fixed_ds["radiometer_time"].attrs["long_name"] == "Time of sample collection"

        # Should be valid after fixing (no errors)
        errors = definition.check_dataset_conformance(fixed_ds, strict=True)
        assert not errors

    def test_enforce_dataset_conformance_extra_attributes(self, test_product_definition, test_dataset):
        """Test that enforce_dataset_conformance removes extra attributes."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Add extra global attributes
        test_dataset.attrs["extra_global"] = "should be removed"
        test_dataset.attrs["another_extra"] = 123

        # Add extra variable attributes
        test_dataset["fil_rad"].attrs["extra_var_attr"] = "remove me"
        test_dataset["radiometer_time"].attrs["unexpected"] = 42

        # Fix the dataset
        with pytest.warns(UserWarning, match="not defined in the product definition") as warning_list:
            fixed_ds = definition.enforce_dataset_conformance(test_dataset)

        warning_messages = [str(w.message) for w in warning_list]
        assert any(
            [
                "Dataset has unexpected attribute 'extra_global' with value 'should be removed'" in m
                for m in warning_messages
            ]
        )
        assert any(["Dataset has unexpected attribute 'another_extra' with value '123'" in m for m in warning_messages])
        assert any(
            [
                "Variable radiometer_time has unexpected extra attribute 'unexpected' with value '42'" in m
                for m in warning_messages
            ]
        )
        assert any(
            [
                "Variable fil_rad has unexpected extra attribute 'extra_var_attr' with value 'remove me'" in m
                for m in warning_messages
            ]
        )

        # Check extra global attributes were removed
        assert "extra_global" not in fixed_ds.attrs
        assert "another_extra" not in fixed_ds.attrs

        # Check extra variable attributes were removed
        assert "extra_var_attr" not in fixed_ds["fil_rad"].attrs
        assert "unexpected" not in fixed_ds["radiometer_time"].attrs

        # Should be valid after fixing (no errors)
        errors = definition.check_dataset_conformance(fixed_ds, strict=True)
        assert not errors

    def test_enforce_dataset_conformance_wrong_attribute_values(self, test_product_definition, test_dataset):
        """Test that enforce_dataset_conformance corrects wrong attribute values."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Set wrong values for some attributes
        test_dataset.attrs["ProductID"] = "WRONG-ID"
        test_dataset.attrs["algorithm_version"] = "999.0.0"
        test_dataset["fil_rad"].attrs["units"] = "wrong_units"

        # Fix the dataset
        with pytest.warns(UserWarning, match="attribute value mismatch") as warning_list:
            fixed_ds = definition.enforce_dataset_conformance(test_dataset)

        # Check that expected warnings were issued
        warning_messages = [str(w.message) for w in warning_list]
        print(warning_messages)
        assert any(["'ProductID': Expected 'RAD-4CH' but got 'WRONG-ID'" in m for m in warning_messages])
        assert any(["'algorithm_version': Expected '0.0.1' but got '999.0.0'" in m for m in warning_messages])
        assert any(["'units': Expected 'W/(m^2*sr*nm)' but got 'wrong_units'" in m for m in warning_messages])

        # Check values were corrected
        assert fixed_ds.attrs["ProductID"] == "RAD-4CH"
        assert fixed_ds.attrs["algorithm_version"] == "0.0.1"
        assert fixed_ds["fil_rad"].attrs["units"] == "W/(m^2*sr*nm)"

        # Should be valid after fixing (no errors)
        errors = definition.check_dataset_conformance(fixed_ds, strict=True)
        assert not errors

    def test_enforce_dataset_conformance_handles_numpy_array_attr_no_change(
        self, test_product_definition, test_dataset, tmp_path
    ):
        """Test enforcement does not flag equal numpy-array static attributes."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        outpath = tmp_path / "roundtrip_no_change.nc"
        test_dataset.to_netcdf(outpath, engine="h5netcdf")

        with xr.open_dataset(outpath, engine="h5netcdf") as read_ds:
            read_ds["fil_rad"].attrs["valid_range"] = np.array([0, 1000], dtype=np.int64)

            with warnings.catch_warnings(record=True) as captured_warnings:
                warnings.simplefilter("always")
                fixed_ds = definition.enforce_dataset_conformance(read_ds)

        mismatch_warnings = [str(w.message) for w in captured_warnings if "attribute value mismatch" in str(w.message)]
        assert not mismatch_warnings
        assert np.array_equal(fixed_ds["fil_rad"].attrs["valid_range"], np.array([0, 1000]))

    def test_enforce_dataset_conformance_corrects_wrong_numpy_array_attr(
        self, test_product_definition, test_dataset, tmp_path
    ):
        """Test enforcement corrects non-equal numpy-array static attributes."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        outpath = tmp_path / "roundtrip_wrong_value.nc"
        test_dataset.to_netcdf(outpath, engine="h5netcdf")

        with xr.open_dataset(outpath, engine="h5netcdf") as read_ds:
            read_ds["fil_rad"].attrs["valid_range"] = np.array([0, 5], dtype=np.int64)
            with warnings.catch_warnings(record=True) as captured_warnings:
                warnings.simplefilter("always")
                fixed_ds = definition.enforce_dataset_conformance(read_ds)

        mismatch_warnings = [str(w.message) for w in captured_warnings if "attribute value mismatch" in str(w.message)]
        assert any("attribute value mismatch" in warning for warning in mismatch_warnings)
        assert np.array_equal(fixed_ds["fil_rad"].attrs["valid_range"], np.array([0, 1000]))

    def test_enforce_dataset_conformance_dtype_conversion_exception(self, test_product_definition):
        """Test that enforce_dataset_conformance refuses to convert unsafe dtypes and raises an exception."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create a dataset with wrong dtypes
        n_times = 10

        ds = xr.Dataset(
            data_vars={
                "q_flag": xr.DataArray(
                    np.random.randint(100, size=n_times, dtype=np.int64),  # Should be int32 raises exception
                ),
            },
        )

        # Enforcement fails because cannot safely convert int64 to int32 without potential data loss.
        with pytest.raises(
            ValueError, match="q_flag has dtype 'int64' that cannot be safely converted to expected dtype 'int32'"
        ):
            definition.enforce_dataset_conformance(ds)

    def test_enforce_dataset_conformance_missing_variable_exception(self, test_product_definition):
        """Test that enforce_dataset_conformance handles missing variables correctly."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create dataset missing some variables
        n_times = 10
        times = np.arange(n_times).astype("datetime64[ns]")

        ds = xr.Dataset(
            data_vars={
                # Missing "q_flag" variable
                "fil_rad": xr.DataArray(
                    np.random.rand(n_times),
                    dims=["RADIOMETER_TIME"],
                    attrs={"long_name": "Filtered Radiance", "units": "W/(m^2*sr*nm)", "valid_range": [0, 1000]},
                ),
            },
            coords={
                "radiometer_time": xr.DataArray(
                    times, dims=["RADIOMETER_TIME"], attrs={"long_name": "Time of sample collection"}
                ),
                # Missing "lat" coordinate and cartesian_position
                "lon": xr.DataArray(
                    np.linspace(-180, 180, n_times),
                    dims=["RADIOMETER_TIME"],
                    attrs={"long_name": "Geolocation longitude", "units": "degrees", "valid_range": [-180, 180]},
                ),
            },
            attrs={DATE_CREATED_ATTRIBUTE: _DATE_CREATED},
        )

        # Fix the dataset
        fixed_ds = definition.enforce_dataset_conformance(ds)

        # Dataset should be modified but have errors due to missing variables
        with pytest.warns(UserWarning, match=r"missing (variable|coordinate)") as warning_list:
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(fixed_ds, strict=True)

        # Check that warnings were issued for missing variables
        warning_messages = [str(w.message) for w in warning_list]
        assert any(["Expected coordinate 'lat' not found" in m for m in warning_messages])
        assert any(["Expected variable 'q_flag' not found" in m for m in warning_messages])
        assert any(["Expected variable 'cartesian_position' not found" in m for m in warning_messages])

        # Existing variables should still be fixed
        assert fixed_ds["fil_rad"].attrs["units"] == "W/(m^2*sr*nm)"

    def test_enforce_dataset_conformance_encoding_updates_success(self, test_product_definition, test_dataset):
        """Test that enforce_dataset_conformance updates encoding correctly."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Clear and modify some encoding settings
        test_dataset["radiometer_time"].encoding = {}  # Clear all encoding, should be silently updated
        test_dataset["fil_rad"].encoding = {"zlib": False}  # Wrong value

        # Fix the dataset
        with pytest.warns(UserWarning, match=r"fil_rad has encoding setting 'zlib' with value 'False' that conflicts"):
            fixed_ds = definition.enforce_dataset_conformance(test_dataset)

        # Check encoding was updated for time coordinate
        assert fixed_ds["radiometer_time"].encoding["units"] == "nanoseconds since 1958-01-01"
        assert fixed_ds["radiometer_time"].encoding["calendar"] == "standard"
        assert fixed_ds["radiometer_time"].encoding["dtype"] == "int64"
        assert fixed_ds["radiometer_time"].encoding["zlib"] is True
        assert fixed_ds["radiometer_time"].encoding["complevel"] == 4

        # Check encoding was updated for fil_rad variable
        # Note: Variables in the product definition get default encoding (zlib=True, complevel=4)
        assert fixed_ds["fil_rad"].encoding["zlib"] is True
        assert fixed_ds["fil_rad"].encoding["complevel"] == 4

        # Check other variables also get default encoding
        assert fixed_ds["q_flag"].encoding["zlib"] is True
        assert fixed_ds["q_flag"].encoding["complevel"] == 4
        assert fixed_ds["lat"].encoding["zlib"] is True
        assert fixed_ds["lat"].encoding["complevel"] == 4
        assert fixed_ds["lon"].encoding["zlib"] is True
        assert fixed_ds["lon"].encoding["complevel"] == 4

        # Should be valid after fixing (no errors)
        errors = definition.check_dataset_conformance(fixed_ds, strict=True)
        assert not errors

    def test_enforce_dataset_conformance_drops_xarray_runtime_encoding_quietly(
        self, test_product_definition, test_dataset
    ):
        """Extra xarray/NetCDF encoding keys are stripped silently (no warnings)."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Typical metadata attached when opening an existing NetCDF with xarray
        test_dataset["fil_rad"].encoding = {
            "zlib": True,
            "complevel": 4,
            "source": "/tmp/example_l1a.nc",
            "original_shape": (10,),
            "preferred_chunks": {"RADIOMETER_TIME": 10},
            "coordinates": "radiometer_time",
            "fletcher32": False,
            "contiguous": False,
            "chunksizes": (10,),
            "szip": None,
            "zstd": None,
            "bzip2": None,
            "blosc": None,
            "shuffle": False,
            "dtype": np.dtype("float64"),
            "_FillValue": np.nan,
            "char_dim_name": "string10",
        }

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", UserWarning)
            fixed_ds = definition.enforce_dataset_conformance(test_dataset)

        assert recorded == []

        encoding = fixed_ds["fil_rad"].encoding
        for runtime_key in (
            "source",
            "original_shape",
            "preferred_chunks",
            "coordinates",
            "fletcher32",
            "contiguous",
            "chunksizes",
            "szip",
            "zstd",
            "bzip2",
            "blosc",
            "shuffle",
            "dtype",
            "_FillValue",
            "char_dim_name",
        ):
            assert runtime_key not in encoding

        assert encoding["zlib"] is True
        assert encoding["complevel"] == 4

    def test_enforce_dataset_conformance_undefined_dimension_exception(self, test_product_definition):
        """Test that enforce_dataset_conformance raises an exception for undefined dimension."""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create dataset with wrong dimensions
        n_times = 10
        n_extra = 5

        ds = xr.Dataset(
            data_vars={
                "fil_rad": xr.DataArray(
                    np.random.rand(n_times, n_extra),  # Wrong: should be 1D
                    dims=["RADIOMETER_TIME", "extra_dim"],
                    attrs={"long_name": "Filtered Radiance", "units": "W/(m^2*sr*nm)", "valid_range": [0, 1000]},
                )
            }
        )

        # Fix the dataset to the extent possible
        with pytest.raises(ValueError, match=r"Variable fil_rad has undefined dimensions \['extra_dim'\]"):
            definition.enforce_dataset_conformance(ds)


@strict_warnings
class TestVariableCreateMethods:
    """Tests for Variable class methods"""

    def test_create_conforming_data_array(self, test_product_definition):
        """Test creating a valid DataArray from numpy array"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        var_def = definition.variables["fil_rad"]

        # Create test data
        n_times = 20
        data = np.random.rand(n_times)

        # Create the DataArray with no additional attributes
        da = var_def.create_variable_data_array(data, "fil_rad", {})

        # Check it's valid
        errors = var_def.check_data_array_conformance(da, "fil_rad")
        assert not errors
        assert len(errors) == 0

        # Check dimensions and attributes
        assert list(da.dims) == ["RADIOMETER_TIME"]
        assert da.shape == (n_times,)
        assert da.attrs["long_name"] == "Filtered Radiance"
        assert da.attrs["units"] == "W/(m^2*sr*nm)"
        assert da.attrs["valid_range"] == [0, 1000]

    def test_create_variable_data_array_with_user_attributes(self, test_product_definition):
        """Test creating a DataArray with dynamic user attributes"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        var_def = definition.variables["fil_rad"]

        # Create test data
        n_times = 10
        data = np.random.rand(n_times)

        # Override an existing attribute (this is allowed)
        user_attrs = {"long_name": "Custom Filtered Radiance"}

        # Create the DataArray
        da = var_def.create_variable_data_array(data, "fil_rad", user_attrs)

        # Check the user attribute overrode the default
        assert da.attrs["long_name"] == "Custom Filtered Radiance"
        # Other attributes should still be present
        assert da.attrs["units"] == "W/(m^2*sr*nm)"

    def test_create_variable_data_array_wrong_shape(self, test_product_definition):
        """Test that create_variable_data_array fails with wrong shaped data"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)
        var_def = definition.variables["fil_rad"]

        # Create test data with wrong shape (2D instead of 1D)
        data = np.random.rand(10, 5)

        # This should raise a ValueError because xarray validates dimensions vs shape
        with pytest.raises(ValueError, match="different number of dimensions"):
            var_def.create_variable_data_array(data, "fil_rad", {})


@strict_warnings
class TestLiberaDataProductDefinitionCreateMethods:
    """Tests for LiberaDataProductDefinition.create_conforming_dataset method"""

    def test_create_product_dataset_overwrites_date_created(self, test_product_definition, test_data_dict):
        """A date_created passed in dynamic_product_attributes is replaced by the creation time, with a warning"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        with pytest.warns(UserWarning, match="'date_created' was set to '2000-01-01T00:00:00\\+00:00'"):
            ds = definition.create_product_dataset(
                test_data_dict, dynamic_product_attributes={DATE_CREATED_ATTRIBUTE: "2000-01-01T00:00:00+00:00"}
            )

        assert datetime.fromisoformat(ds.attrs[DATE_CREATED_ATTRIBUTE]).year != 2000

    def test_create_conforming_dataset(self, test_product_definition, test_data_dict):
        """Test creating a valid Dataset from numpy arrays"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # No additional global or variable attributes needed (all are static in the definition)
        user_global_attrs = {}
        user_var_attrs = {
            "radiometer_time": {},
            "lat": {},
            "lon": {},
            "fil_rad": {},
            "q_flag": {},
            "cartesian_position": {},
        }

        # Create the dataset
        ds = definition.create_product_dataset(test_data_dict, user_global_attrs, user_var_attrs)

        # Check it's valid
        errors = definition.check_dataset_conformance(ds)
        assert not errors
        assert len(errors) == 0

        # date_created is set to the creation time, without changing the definition, and is the filename revision
        date_created = datetime.fromisoformat(ds.attrs[DATE_CREATED_ATTRIBUTE])
        assert date_created.utcoffset() == timedelta(0)
        assert definition.attributes[DATE_CREATED_ATTRIBUTE] is None
        fn = definition.generate_data_product_filename(ds, time_variable="radiometer_time")
        assert fn.filename_parts.revision == date_created

        # Check structure
        assert "radiometer_time" in ds.coords
        assert "lat" in ds.coords
        assert "lon" in ds.coords
        assert "fil_rad" in ds.data_vars
        assert "q_flag" in ds.data_vars

        # Check global attributes
        assert ds.attrs["ProductID"] == "RAD-4CH"
        assert ds.attrs["algorithm_version"] == "0.0.1"
        assert ds.attrs["Format"] == "NetCDF-4"
        assert ds.attrs["Conventions"] == "CF-1.8"

        # Check variable attributes
        assert ds["fil_rad"].attrs["long_name"] == "Filtered Radiance"
        assert ds["fil_rad"].attrs["units"] == "W/(m^2*sr*nm)"
        assert ds["q_flag"].attrs["long_name"] == "Quality Flags"

        # Check data types
        assert str(ds["radiometer_time"].dtype) == "datetime64[ns]"
        assert str(ds["lat"].dtype) == "float64"
        assert str(ds["lon"].dtype) == "float64"
        assert str(ds["fil_rad"].dtype) == "float64"
        assert str(ds["q_flag"].dtype) == "int32"

    def test_create_conforming_dataset_missing_data(self, test_product_definition):
        """Test that create_conforming_dataset fails gracefully with missing data"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create test data missing some required variables
        n_times = 10
        time_data = np.arange(n_times).astype("datetime64[ns]")
        lat_data = np.linspace(-90, 90, n_times)
        # Missing lon, fil_rad, and q_flag

        data = {
            "radiometer_time": time_data,
            "lat": lat_data,
        }

        user_global_attrs = {}
        # Provide attributes for only the variables we have data for
        incomplete_var_attrs = {
            "radiometer_time": {},
            "lat": {},
        }

        ds = definition.create_product_dataset(data, user_global_attrs, incomplete_var_attrs)

        assert "radiometer_time" in ds
        assert "lat" in ds

        with pytest.warns(UserWarning, match=r"missing (variable|coordinate)") as warning_list:
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(ds, strict=True)

        warning_messages = [str(w.message) for w in warning_list]
        assert any(["Expected coordinate 'lon' not found" in m for m in warning_messages])
        assert any(["Expected variable 'fil_rad' not found" in m for m in warning_messages])
        assert any(["Expected variable 'q_flag' not found" in m for m in warning_messages])
        assert any(["Expected variable 'cartesian_position' not found" in m for m in warning_messages])

    def test_create_conforming_dataset_unknown_variable(self, test_product_definition):
        """Test that create_conforming_dataset fails for unknown variables"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create test data with an unknown variable
        n_times = 10
        data = {
            "radiometer_time": np.arange(n_times).astype("datetime64[ns]"),
            "unknown_var": np.random.rand(n_times),  # Not in definition
        }

        user_global_attrs = {}
        user_var_attrs = {
            "radiometer_time": {},
            "unknown_var": {},
        }

        # This should raise an error for unknown variable
        with pytest.raises(ValueError, match="Unknown variable/coordinate"):
            definition.create_product_dataset(data, user_global_attrs, user_var_attrs)

    def test_create_conforming_dataset_with_user_attributes(self, test_product_definition):
        """Test creating a Dataset with user-provided dynamic attributes"""
        definition = LiberaDataProductDefinition.from_yaml(test_product_definition)

        # Create test data
        n_times = 8
        time_data = np.arange(n_times).astype("datetime64[ns]")
        lat_data = np.linspace(-90, 90, n_times)
        lon_data = np.linspace(-180, 180, n_times)
        fil_rad_data = np.random.rand(n_times)
        q_flag_data = np.random.randint(0, 50, n_times, dtype=np.int32)

        data = {
            "radiometer_time": time_data,
            "lat": lat_data,
            "lon": lon_data,
            "fil_rad": fil_rad_data,
            "q_flag": q_flag_data,
        }

        # Override some attributes (setting dynamic attributes is allowed, adding new ones or overriding static
        # attributes will fail validation)
        user_global_attrs = {}  # Can't add new global attrs that aren't in definition
        user_var_attrs = {
            "radiometer_time": {"long_name": "Custom Time"},  # Override existing
            "lat": {},
            "lon": {},
            "fil_rad": {"long_name": "Custom Radiance"},  # Override existing
            "q_flag": {},
        }

        # Create the dataset. This dataset is invalid because attributes don't match the product definition!
        ds = definition.create_product_dataset(data, user_global_attrs, user_var_attrs)

        with pytest.warns(UserWarning, match=r"(attribute value mismatch|missing variable)") as warning_list:
            with pytest.raises(ValueError, match="Errors detected during dataset conformance check"):
                definition.check_dataset_conformance(ds, strict=True)

        warning_messages = [str(w.message) for w in warning_list]
        assert any(["radiometer_time: attribute value mismatch" in m for m in warning_messages])
        assert any(["fil_rad: attribute value mismatch" in m for m in warning_messages])
        assert any(["cartesian_position: missing variable" in m for m in warning_messages])

        # Check user attributes overrode the defaults
        assert ds["radiometer_time"].attrs["long_name"] == "Custom Time"
        assert ds["fil_rad"].attrs["long_name"] == "Custom Radiance"
        # Other attributes should still be present
        assert ds["fil_rad"].attrs["units"] == "W/(m^2*sr*nm)"


class TestVariableChunksizesEncoding:
    """chunksizes must survive YAML as something both NetCDF engines accept."""

    _DIMS = ["CAMERA_TIME", "CAMERA_PIXEL_COUNT_X", "CAMERA_PIXEL_COUNT_Y"]

    def _definition(self, chunksizes) -> LiberaVariableDefinition:
        spec = yaml.safe_load(f"dtype: float32\ndimensions: {self._DIMS}\nencoding: {{chunksizes: {chunksizes}}}\n")
        return LiberaVariableDefinition(**spec)

    def test_chunksizes_from_yaml_is_coerced_to_a_tuple(self):
        """YAML yields a list; h5netcdf requires a tuple and netcdf4 accepts either."""
        variable = self._definition([2, 128, 128])
        assert variable.encoding["chunksizes"] == (2, 128, 128)
        assert isinstance(variable.encoding["chunksizes"], tuple)

    @pytest.mark.parametrize("engine", ["h5netcdf", "netcdf4"])
    def test_declared_chunksizes_are_written_by_either_engine(self, engine, tmp_path):
        """A chunk shape declared in YAML survives to the file, through either engine.

        The DataArray comes from the definition itself, so the assertion covers the encoding
        this package applies rather than an encoding dict copied on by the test.
        """
        h5py = pytest.importorskip("h5py")
        variable = self._definition([2, 128, 128])
        data_array = variable.create_variable_data_array(np.zeros((4, 256, 256), dtype="float32"), "X")

        output_path = tmp_path / f"{engine}.nc"
        xr.Dataset({"X": data_array}).to_netcdf(output_path, engine=engine)

        with h5py.File(output_path) as f:
            assert f["X"].chunks == (2, 128, 128)

    def test_chunksizes_rank_mismatch_is_rejected(self):
        """A rank mismatch otherwise fails at write time, long after the definition loads."""
        with pytest.raises(ValidationError, match="chunksizes"):
            self._definition([2, 128])

    @pytest.mark.parametrize(
        "chunksizes",
        ["512", "abc", "{a: 1, b: 2, c: 3}", "[2.5, 128, 128]", "[0, 128, 128]", "[-1, 128, 128]", "[true, 128, 128]"],
        ids=["scalar", "string", "mapping", "float", "zero", "negative", "bool"],
    )
    def test_malformed_chunksizes_is_rejected_at_load(self, chunksizes):
        """Anything but a list of positive integers fails at load as a ValidationError, not at write."""
        with pytest.raises(ValidationError, match="positive integers"):
            self._definition(chunksizes)

    def test_encoding_without_chunksizes_is_untouched(self):
        variable = LiberaVariableDefinition(**yaml.safe_load(f"dtype: float32\ndimensions: {self._DIMS}\n"))
        assert "chunksizes" not in variable.encoding


_SHIPPED_PRODUCT_DEFINITIONS = Path(str(config.get("LIBERA_PRODUCT_DEFINITIONS_PATH")))


def _section_keys(path: Path) -> dict[str, list[str]]:
    """Return every key under ``variables`` and ``coordinates`` as written, duplicates included."""
    document = yaml.compose(path.read_text())
    keys: dict[str, list[str]] = {}
    for section_key, section in document.value:
        if section_key.value in ("variables", "coordinates"):
            keys[section_key.value] = [key.value for key, _ in section.value]
    return keys


@pytest.mark.parametrize(
    "definition_path", sorted(_SHIPPED_PRODUCT_DEFINITIONS.glob("*.yml")), ids=lambda path: path.name
)
def test_shipped_definition_names_are_unique(definition_path):
    """No shipped product definition writes a variable or coordinate name twice.

    YAML loading keeps the last of two equal keys and drops the first without a warning, so a repeated name would
    silently lose one definition. Composes the YAML node tree, which keeps every key as written, and asserts each
    ``variables`` and ``coordinates`` section lists each name once.
    """
    for section, keys in _section_keys(definition_path).items():
        assert len(keys) == len(set(keys)), f"duplicate {section} key in {definition_path.name}"
