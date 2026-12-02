//! The owner rules of composite formats (crate micro-reader-formats: `dv::owner`,
//! `ics::owner`, `metamorph::owner`, `micromanager::owner`, `bdv::owner`,
//! `tiff::owners::owner`) for Python (Workplan RP6, MR56 stage 5, decision MR-17): which
//! main file a part belongs to; the TIFF backend's grouping tests.

use micro_reader_formats::parts::{Owned, Part};
use micro_reader_formats::{bdv, dv, ics, metamorph, micromanager};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The owner rule of format `kind` ("dv", "ics", "metamorph", "micromanager", "bdv", "tiff",
/// "lif", "ims", "luxendo") for
/// `path` (`head`: its first bytes; None for a folder): {"part": None or (main or None,
/// expected, standalone, member, hint), "warnings": [(kind, text)], "error": None or the
/// message of the error the rule raises}.
#[pyfunction]
#[pyo3(signature = (kind, path, head=None))]
fn owner_part<'py>(py: Python<'py>, kind: &str, path: &str, head: Option<Vec<u8>>) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let h = head.as_deref();
    let result: Result<Owned, String> = py.detach(|| match kind {
        "dv" => Ok(dv::owner(&p, h)),
        "ics" => Ok(ics::owner(&p)),
        "metamorph" => Ok(metamorph::owner(&p, h)),
        "micromanager" => micromanager::owner(&p, h),
        "bdv" => Ok(bdv::owner(&p, h)),
        "tiff" => Ok(micro_reader_formats::tiff::owners::owner(&p, h)),
        "lif" => Ok(micro_reader_formats::lif::owners::owner(&p, h)),
        "ims" => Ok(micro_reader_formats::hdf5::rules::ims_owner(&p, h)),
        "luxendo" => Ok(micro_reader_formats::hdf5::rules::luxendo_owner(&p)),
        "columbus" => Ok(micro_reader_formats::plates::columbus::owner(&p)),
        other => micro_reader_formats::rules::owner(other, &p, h).ok_or_else(|| format!("owner_part: no owner rule for {other:?}")),
    });
    let d = PyDict::new(py);
    match result {
        Ok((part, warnings)) => {
            let tuple = part.map(|Part { main, expected, standalone, member, hint }| {
                (main.map(|m| m.to_string_lossy().into_owned()), expected.to_string_lossy().into_owned(), standalone, member, hint)
            });
            d.set_item("part", tuple)?;
            d.set_item("warnings", warnings)?;
            d.set_item("error", py.None())?;
        }
        Err(e) if e.starts_with("owner_part:") => return Err(PyValueError::new_err(e)),
        Err(e) => {
            d.set_item("part", py.None())?;
            d.set_item("warnings", Vec::<(String, String)>::new())?;
            d.set_item("error", e)?;
        }
    }
    Ok(d)
}

/// `bdv._listing`: whether the BigDataViewer XML `xml` names the HDF5 file `path`.
#[pyfunction]
fn bdv_listing(py: Python<'_>, xml: &str, path: &str) -> bool {
    let (x, p) = (std::path::PathBuf::from(xml), std::path::PathBuf::from(path));
    py.detach(|| bdv::listing(&x, &p))
}

/// `tiff.may_own`: a Micro-Manager stack or side file, an NDTiff.index, or a file next to
/// one (`index_here`: the folder holds an NDTiff.index).
#[pyfunction]
fn tiff_may_own(name: &str, index_here: bool) -> bool {
    micro_reader_formats::tiff::owners::may_own(name, index_here)
}

/// `tiff.may_index`: an OME-TIFF name (one file of a set, maybe).
#[pyfunction]
fn tiff_may_index(name: &str) -> bool {
    micro_reader_formats::tiff::owners::may_index(name)
}

/// `tiff.worth_opening`: the first page's OME-XML names another file of the set.
#[pyfunction]
fn tiff_worth_opening(py: Python<'_>, path: &str) -> bool {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::tiff::owners::worth_opening(&p))
}

/// `lif.may_index`: XLEF, XLCF and XLIF files name the files their images come from.
#[pyfunction]
fn lif_may_index(name: &str) -> bool {
    micro_reader_formats::lif::owners::may_index(name)
}

/// `lif.may_own` without the folder listing: (a file of settings, the `.lif` (lower case)
/// whose being in the folder makes the file a part).
#[pyfunction]
fn lif_may_own(name: &str) -> (bool, Option<String>) {
    micro_reader_formats::lif::owners::may_own(name)
}

/// `lif.sniff`: a LIF / LOF / LIFEXT container, or Leica's XML.
#[pyfunction]
fn lif_sniff(head: &[u8]) -> bool {
    micro_reader_formats::lif::owners::sniff(head)
}

/// `nd2.may_index`: a file of a NIS-Elements well-plate run (`Well<well>..._Seq<n>.nd2`).
#[pyfunction]
fn nd2_may_index(name: &str) -> bool {
    micro_reader_formats::nd2::model::run_file(name).is_some()
}

/// `nd2.sniff`: the ND2 chunk magic, or a JPEG 2000 box file named `.nd2` (legacy ND2).
#[pyfunction]
fn nd2_sniff(head: &[u8], path: &str) -> bool {
    head.starts_with(&micro_reader_formats::nd2::model::CHUNK_MAGIC)
        || (micro_reader_formats::nd2::legacy::is_legacy(head) && path.to_lowercase().ends_with(".nd2"))
}

/// The sniff of HDF5 backend `backend` ("bdv", "ilastik", "hdf5", "ims"): the signature
/// and the layout (`_hdf5.kind`, cached per file).
#[pyfunction]
fn hdf5_sniff(py: Python<'_>, backend: &str, head: &[u8], path: &str) -> bool {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::hdf5::rules::sniff(backend, head, &p))
}

/// `_hdf5.kind`: an HDF5 file's layout ("ims", "bdv", "ilastik-project", "ilastik",
/// "luxendo", "fiji-hdf5") or None.
#[pyfunction]
fn hdf5_kind(py: Python<'_>, path: &str) -> Option<&'static str> {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::hdf5::rules::kind(&p))
}

/// `ims.may_own` without the folder listing: the names (lower case) of which one in the
/// folder makes `name` a part.
#[pyfunction]
fn ims_may_own(name: &str) -> Vec<String> {
    micro_reader_formats::hdf5::rules::ims_may_own(name)
}

/// `luxendo.may_own` without the folder listing: (a part already, the name (lower case)
/// whose being in the folder makes the file a part).
#[pyfunction]
fn luxendo_may_own(folder: &str, name: &str) -> (bool, Option<String>) {
    micro_reader_formats::hdf5::rules::luxendo_may_own(std::path::Path::new(folder), name)
}

/// `luxendo.sniff_folder`: the folder is a Luxendo experiment.
#[pyfunction]
fn luxendo_sniff_folder(py: Python<'_>, path: &str) -> bool {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::hdf5::rules::luxendo_sniff_folder(&p))
}

/// Backend `backend`'s sniff (`rules::sniff`): None when the rule is not in Rust.
#[pyfunction]
fn rules_sniff(py: Python<'_>, backend: &str, head: &[u8], path: &str) -> Option<bool> {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::rules::sniff(backend, head, &p))
}

/// Backend `backend`'s `may_index` name test; None when the rule is not in Rust.
#[pyfunction]
fn rules_may_index(backend: &str, name: &str) -> Option<bool> {
    micro_reader_formats::rules::may_index(backend, name)
}

/// Backend `backend`'s `may_own` name test without the folder's listing: (a part already,
/// the names (lower case) of which one in the folder makes the file a part); None when
/// the rule is not in Rust.
#[pyfunction]
fn rules_may_own(backend: &str, folder: &str, name: &str) -> Option<(bool, Vec<String>)> {
    micro_reader_formats::rules::may_own(backend, std::path::Path::new(folder), name)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rules_sniff, m)?)?;
    m.add_function(wrap_pyfunction!(rules_may_index, m)?)?;
    m.add_function(wrap_pyfunction!(rules_may_own, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_sniff, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_kind, m)?)?;
    m.add_function(wrap_pyfunction!(ims_may_own, m)?)?;
    m.add_function(wrap_pyfunction!(luxendo_may_own, m)?)?;
    m.add_function(wrap_pyfunction!(luxendo_sniff_folder, m)?)?;
    m.add_function(wrap_pyfunction!(nd2_may_index, m)?)?;
    m.add_function(wrap_pyfunction!(lif_may_index, m)?)?;
    m.add_function(wrap_pyfunction!(lif_may_own, m)?)?;
    m.add_function(wrap_pyfunction!(lif_sniff, m)?)?;
    m.add_function(wrap_pyfunction!(nd2_sniff, m)?)?;
    m.add_function(wrap_pyfunction!(owner_part, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_may_own, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_may_index, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_worth_opening, m)?)?;
    m.add_function(wrap_pyfunction!(bdv_listing, m)?)?;
    Ok(())
}
