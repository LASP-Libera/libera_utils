"""Read the version and revision of an external ancillary file from the metadata inside it.

A filename class parses a name and never opens its file, so a value that only the file holds is read here. A CERES
SSF or CLDPIX file's name carries no production time, a NISE file's name carries neither a version nor a
production time, and a VIIRS SDR file's name carries no version; each file's own metadata holds them.
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime

import h5py
import netCDF4
from cloudpathlib import CloudPath
from pyhdf import SD

from libera_utils.constants import DataProductIdentifier
from libera_utils.io.filenaming import CeresFilename, NsidcNiseFilename, ViirsSdrFilename

# CERES global attributes holding the time the granule was produced. A CLDPIX granule gives it as a ctime-style
# string with no zone, e.g. "Thu Jul 10 19:02:50 2025", which is read as UTC.
_CERES_SSF_REVISION_ATTR = "date_created"
_CERES_CLDPIX_REVISION_ATTR = "processTime"
_CERES_CLDPIX_REVISION_FORMAT = "%a %b %d %H:%M:%S %Y"

# NISE's HDF-EOS ECS core metadata, an ODL text attribute, and the objects in it read here.
_NISE_CORE_METADATA_ATTR = "coremetadata.0"
_NISE_REVISION_OBJECT = "PRODUCTIONDATETIME"
_NISE_VERSION_OBJECT = "VERSIONID"

# JPSS IDPS HDF5 layout (JPSS Common Data Format Control Book - External, Vol. I): each granule of a product is a
# dataset ``<collection>_Gran_<n>`` in the group ``Data_Products/<collection>``, and carries the granule's metadata
# as attributes, the version of the algorithm that produced it among them.
_VIIRS_SDR_PRODUCTS_GROUP = "Data_Products"
_VIIRS_SDR_GRANULE_DATASET = re.compile(r"_Gran_[0-9]+$")
_VIIRS_SDR_VERSION_ATTR = "N_Algorithm_Version"


@dataclass(frozen=True)
class AncillaryFileMetadata:
    """The version and revision of an external ancillary file, as the file records them.

    Attributes
    ----------
    version : str
        The product version: the production strategy the name carries for CERES (``Edition1C``), the core
        metadata ``VERSIONID`` for NISE (``1``), and the granule attribute ``N_Algorithm_Version`` for a VIIRS SDR
        file (``1.O.000.014``).
    revision : datetime.datetime
        The UTC time the provider produced the file, timezone-aware.
    """

    version: str
    revision: datetime


def read_ancillary_file_metadata(
    filename: CeresFilename | NsidcNiseFilename | ViirsSdrFilename,
) -> AncillaryFileMetadata:
    """Read a CERES, NISE or VIIRS SDR file's version and revision from the metadata inside the file.

    - CERES SSF: the revision is the ``date_created`` global attribute, an ISO 8601 instant.
    - CERES CLDPIX: the revision is the ``processTime`` global attribute, e.g. ``Thu Jul 10 19:02:50 2025``, which
      gives no zone and is read as UTC. CLDPIX granules carry no ``date_created``.
    - CERES version: the production strategy the name carries, as ``filename.version`` gives it.
    - NISE: the revision is ``PRODUCTIONDATETIME`` and the version ``VERSIONID``, both in the file's HDF-EOS core
      metadata (``coremetadata.0``).
    - VIIRS SDR (radiance or geolocation): the version is the ``N_Algorithm_Version`` attribute of the file's
      granule datasets (``Data_Products/<collection>/<collection>_Gran_<n>``), which every granule of an aggregate
      must share. The revision is the creation time the name carries, as ``filename.revision`` gives it.

    The file is opened at ``filename.path``. A cloud path is downloaded to cloudpathlib's local cache first, since
    none of netCDF4, pyhdf and h5py reads from a cloud path.

    Parameters
    ----------
    filename : CeresFilename | NsidcNiseFilename | ViirsSdrFilename
        The parsed name of the file to read.

    Returns
    -------
    AncillaryFileMetadata
        The file's version and its revision as a timezone-aware UTC datetime.

    Raises
    ------
    ValueError
        If the attribute holding the revision or version is missing, or does not parse, or the granules of a VIIRS
        SDR aggregate give different versions.
    OSError
        If netCDF4 cannot open a CERES file, or h5py a VIIRS SDR file.
    pyhdf.error.HDF4Error
        If pyhdf cannot open a NISE file.
    """
    local_path = str(filename.path.fspath) if isinstance(filename.path, CloudPath) else str(filename.path)
    if isinstance(filename, CeresFilename):
        return AncillaryFileMetadata(version=filename.version, revision=_read_ceres_revision(filename, local_path))
    if isinstance(filename, ViirsSdrFilename):
        return AncillaryFileMetadata(version=_read_viirs_sdr_version(filename, local_path), revision=filename.revision)
    return _read_nise_metadata(filename, local_path)


def _read_viirs_sdr_version(filename: ViirsSdrFilename, local_path: str) -> str:
    """Read a VIIRS SDR file's algorithm version from its granule datasets.

    Parameters
    ----------
    filename : ViirsSdrFilename
        The parsed name of the file, for messages.
    local_path : str
        A local path to the file.

    Returns
    -------
    str
        The ``N_Algorithm_Version`` every granule dataset in the file carries.

    Raises
    ------
    ValueError
        If the file has no granule dataset, a granule dataset lacks the attribute, or the granules give different
        versions.
    OSError
        If h5py cannot open the file.
    """
    versions: set[str] = set()
    every_granule_has_one = False
    with h5py.File(local_path, "r") as hdf:
        granules = [
            granule
            for collection in hdf.get(_VIIRS_SDR_PRODUCTS_GROUP, {}).values()
            if isinstance(collection, h5py.Group)
            for name, granule in collection.items()
            if _VIIRS_SDR_GRANULE_DATASET.search(name)
        ]
        every_granule_has_one = bool(granules) and all(_VIIRS_SDR_VERSION_ATTR in g.attrs for g in granules)
        if every_granule_has_one:
            versions = {_hdf5_text(g.attrs[_VIIRS_SDR_VERSION_ATTR]) for g in granules}
    if not every_granule_has_one:
        raise ValueError(
            f"{filename.path.name}: no {_VIIRS_SDR_VERSION_ATTR} attribute on a granule dataset under "
            f"{_VIIRS_SDR_PRODUCTS_GROUP}/<collection>/; the SDC takes a VIIRS SDR file's version from it. Check "
            "that the file is the granule as NOAA CLASS distributes it, decompressed and otherwise unchanged."
        )
    if len(versions) > 1:
        raise ValueError(
            f"{filename.path.name}: its granules give different {_VIIRS_SDR_VERSION_ATTR} values "
            f"{sorted(versions)}, so the file has no one version. Order the granules unaggregated from NOAA CLASS, "
            "so that each file holds one granule."
        )
    return versions.pop()


def _hdf5_text(value: object) -> str:
    """Return an HDF5 string attribute as text.

    JPSS IDPS files store a string attribute as a 1 x 1 array of fixed-length bytes.

    Parameters
    ----------
    value : object
        The attribute as h5py returns it: bytes, str, or a numpy array holding one of either.

    Returns
    -------
    str
        The text, without padding.
    """
    item = value.item() if hasattr(value, "item") else value
    text = item.decode("ascii") if isinstance(item, bytes) else str(item)
    return text.strip("\x00 ")


def _read_ceres_revision(filename: CeresFilename, local_path: str) -> datetime:
    """Read a CERES file's production time from its global attributes.

    Parameters
    ----------
    filename : CeresFilename
        The parsed name of the file, for its product and for messages.
    local_path : str
        A local path to the file.

    Returns
    -------
    datetime.datetime
        The production time, timezone-aware UTC.

    Raises
    ------
    ValueError
        If the attribute is missing or does not parse.
    """
    is_cldpix = filename.data_product_id is DataProductIdentifier.anc_ceres_noaa20_cldpix
    attr = _CERES_CLDPIX_REVISION_ATTR if is_cldpix else _CERES_SSF_REVISION_ATTR
    with netCDF4.Dataset(local_path, "r") as dataset:
        value = getattr(dataset, attr, None)
    if value is None:
        raise ValueError(
            f"{filename.path.name}: global attribute {attr!r} is missing; the SDC takes a "
            f"{filename.data_product_id} file's revision from it. Check that the file is the granule as the ASDC "
            "distributes it."
        )
    try:
        if is_cldpix:
            return datetime.strptime(str(value).strip(), _CERES_CLDPIX_REVISION_FORMAT).replace(tzinfo=UTC)
        return _utc_instant(str(value))
    except ValueError as err:
        expected = "a time such as 'Thu Jul 10 19:02:50 2025'" if is_cldpix else "an ISO 8601 instant with a zone"
        raise ValueError(
            f"{filename.path.name}: global attribute {attr}={value!r} is not {expected}, so the file's revision "
            "cannot be read. Check that the file is the granule as the ASDC distributes it."
        ) from err


def _read_nise_metadata(filename: NsidcNiseFilename, local_path: str) -> AncillaryFileMetadata:
    """Read a NISE file's version and production time from its HDF-EOS core metadata.

    Parameters
    ----------
    filename : NsidcNiseFilename
        The parsed name of the file, for messages.
    local_path : str
        A local path to the file.

    Returns
    -------
    AncillaryFileMetadata
        ``VERSIONID`` as the version and ``PRODUCTIONDATETIME`` as the revision.

    Raises
    ------
    ValueError
        If the core metadata or either object is missing, or ``PRODUCTIONDATETIME`` does not parse.
    pyhdf.error.HDF4Error
        If the file cannot be opened.
    """
    hdf = SD.SD(local_path, SD.SDC.READ)
    try:
        core_metadata = hdf.attributes().get(_NISE_CORE_METADATA_ATTR)
    finally:
        hdf.end()
    if core_metadata is None:
        raise ValueError(
            f"{filename.path.name}: attribute {_NISE_CORE_METADATA_ATTR!r} is missing; the SDC reads a NISE file's "
            f"{_NISE_VERSION_OBJECT} and {_NISE_REVISION_OBJECT} from it. Check that the file is the granule as "
            "NSIDC distributes it."
        )
    version = _odl_value(filename.path.name, core_metadata, _NISE_VERSION_OBJECT, "version")
    production_time = _odl_value(filename.path.name, core_metadata, _NISE_REVISION_OBJECT, "revision")
    try:
        revision = _utc_instant(production_time)
    except ValueError as err:
        raise ValueError(
            f"{filename.path.name}: {_NISE_REVISION_OBJECT}={production_time!r} in {_NISE_CORE_METADATA_ATTR} is "
            "not an ISO 8601 instant with a zone, so the file's revision cannot be read. Check that the file is the "
            "granule as NSIDC distributes it."
        ) from err
    return AncillaryFileMetadata(version=version, revision=revision)


def _odl_value(file_name: str, odl_text: str, name: str, field: str) -> str:
    """Return the ``VALUE`` of one ``OBJECT`` in ECS core metadata, an ODL text, with its quotes removed.

    Parameters
    ----------
    file_name : str
        The file's name, for messages.
    odl_text : str
        The core metadata text.
    name : str
        The object's name, e.g. ``PRODUCTIONDATETIME``.
    field : str
        What the SDC takes from the object, ``version`` or ``revision``, for messages.

    Returns
    -------
    str
        The object's value.

    Raises
    ------
    ValueError
        If the text has no such object, or the object has no value.
    """
    obj = re.search(rf"OBJECT\s*=\s*{name}\s*$(.*?)END_OBJECT\s*=\s*{name}\s*$", odl_text, re.DOTALL | re.MULTILINE)
    value = re.search(r"^\s*VALUE\s*=\s*(.+?)\s*$", obj.group(1), re.MULTILINE) if obj else None
    if value is None:
        raise ValueError(
            f"{file_name}: {_NISE_CORE_METADATA_ATTR} has no {name} value; the SDC takes a NISE file's {field} from "
            "it. Check that the file is the granule as NSIDC distributes it."
        )
    return value.group(1).strip('"')


def _utc_instant(text: str) -> datetime:
    """Parse an ISO 8601 instant that carries its zone, as a UTC datetime.

    Parameters
    ----------
    text : str
        The instant, e.g. ``2024-08-27T19:46:15Z``.

    Returns
    -------
    datetime.datetime
        The instant, timezone-aware UTC.

    Raises
    ------
    ValueError
        If the text is not an ISO 8601 instant, or gives no zone.
    """
    instant = datetime.fromisoformat(text.strip())
    if instant.tzinfo is None:
        raise ValueError(f"{text!r} gives no time zone")
    return instant.astimezone(UTC)
