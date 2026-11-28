//! Zero-copy NumPy interop helpers shared across Rust kernels (abi3-py310 compatible).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

pub struct PyRuntimeCache {
    pub np_ascontiguous: Py<PyAny>,
    pub np_empty: Py<PyAny>,
    pub np_f32: Py<PyAny>,
    pub np_f64: Py<PyAny>,
    pub detection_cls: Py<PyAny>,
    pub track_cls: Py<PyAny>,
}

static CACHE: PyOnceLock<PyRuntimeCache> = PyOnceLock::new();

pub fn get_cache(py: Python<'_>) -> PyResult<&'static PyRuntimeCache> {
    CACHE.get_or_try_init(py, || {
        let np = py.import("numpy")?;
        let types_mod = py.import("trackflow.types")?;
        Ok(PyRuntimeCache {
            np_ascontiguous: np.getattr("ascontiguousarray")?.unbind(),
            np_empty: np.getattr("empty")?.unbind(),
            np_f32: np.getattr("float32")?.unbind(),
            np_f64: np.getattr("float64")?.unbind(),
            detection_cls: types_mod.getattr("Detection")?.unbind(),
            track_cls: types_mod.getattr("Track")?.unbind(),
        })
    })
}

pub enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

pub struct BorrowedFloatArray<'py> {
    _keepalive: Option<Bound<'py, PyAny>>,
    pub ptr: usize,
    pub shape: Vec<usize>,
    pub is_f32: bool,
}

impl<'py> BorrowedFloatArray<'py> {
    pub fn as_slice(&self) -> FloatSlice<'_> {
        let len: usize = self.shape.iter().product();
        if self.is_f32 {
            let s = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr as *const f32, len) }
            };
            FloatSlice::F32(s)
        } else {
            let s = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr as *const f64, len) }
            };
            FloatSlice::F64(s)
        }
    }
}

pub fn borrow_float_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    cache: &PyRuntimeCache,
) -> PyResult<BorrowedFloatArray<'py>> {
    if let Ok(iface) = obj.getattr("__array_interface__") {
        let typestr: String = iface.get_item("typestr")?.extract()?;
        let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
        let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
        let is_f32 = typestr == "<f4" || typestr == "=f4";
        let is_f64 = typestr == "<f8" || typestr == "=f8";
        if strides.is_none() && (is_f32 || is_f64) {
            let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
            return Ok(BorrowedFloatArray {
                _keepalive: None,
                ptr,
                shape,
                is_f32,
            });
        }
        let dtype_obj = if is_f32 {
            cache.np_f32.bind(py)
        } else {
            cache.np_f64.bind(py)
        };
        let contig = cache.np_ascontiguous.bind(py).call1((obj, dtype_obj))?;
        let iface2 = contig.getattr("__array_interface__")?;
        let (ptr, _): (usize, bool) = iface2.get_item("data")?.extract()?;
        let shape2: Vec<usize> = iface2.get_item("shape")?.extract()?;
        return Ok(BorrowedFloatArray {
            _keepalive: Some(contig),
            ptr,
            shape: shape2,
            is_f32,
        });
    }
    let contig = cache
        .np_ascontiguous
        .bind(py)
        .call1((obj, cache.np_f64.bind(py)))?;
    let iface = contig.getattr("__array_interface__")?;
    let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
    let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
    Ok(BorrowedFloatArray {
        _keepalive: Some(contig),
        ptr,
        shape,
        is_f32: false,
    })
}

pub fn borrow_boxes_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    cache: &PyRuntimeCache,
) -> PyResult<(Option<Bound<'py, PyAny>>, usize, usize)> {
    if let Ok(iface) = obj.getattr("__array_interface__") {
        let typestr: String = iface.get_item("typestr")?.extract()?;
        let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
        if strides.is_none() && (typestr == "<f8" || typestr == "=f8") {
            let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
            let total: usize = shape.iter().product();
            if total % 4 != 0 {
                return Err(PyValueError::new_err(format!(
                    "cannot reshape array of size {total} into shape (4)"
                )));
            }
            let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
            return Ok((None, ptr, total / 4));
        }
    }
    let contig = cache
        .np_ascontiguous
        .bind(py)
        .call1((obj, cache.np_f64.bind(py)))?;
    let iface = contig.getattr("__array_interface__")?;
    let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
    let total: usize = shape.iter().product();
    if total % 4 != 0 {
        return Err(PyValueError::new_err(format!(
            "cannot reshape array of size {total} into shape (4)"
        )));
    }
    let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
    Ok((Some(contig), ptr, total / 4))
}

pub fn borrow_2d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    cache: &PyRuntimeCache,
) -> PyResult<(Option<Bound<'py, PyAny>>, usize, usize, usize)> {
    if let Ok(iface) = obj.getattr("__array_interface__") {
        let typestr: String = iface.get_item("typestr")?.extract()?;
        let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
        let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
        if strides.is_none() && (typestr == "<f8" || typestr == "=f8") && shape.len() == 2 {
            let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
            return Ok((None, ptr, shape[0], shape[1]));
        }
    }
    let contig = cache
        .np_ascontiguous
        .bind(py)
        .call1((obj, cache.np_f64.bind(py)))?;
    let iface = contig.getattr("__array_interface__")?;
    let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err("array must be 2D"));
    }
    let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
    Ok((Some(contig), ptr, shape[0], shape[1]))
}

pub fn empty_2d_f64<'py>(
    py: Python<'py>,
    n: usize,
    m: usize,
    cache: &PyRuntimeCache,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let arr = cache
        .np_empty
        .bind(py)
        .call1(((n, m), cache.np_f64.bind(py)))?;
    let (ptr, _): (usize, bool) = arr
        .getattr("__array_interface__")?
        .get_item("data")?
        .extract()?;
    Ok((arr, ptr))
}

#[inline(always)]
pub fn np_max(a: f64, b: f64) -> f64 {
    if a >= b {
        a
    } else if b > a {
        b
    } else {
        a + b
    }
}

#[inline(always)]
pub fn np_min(a: f64, b: f64) -> f64 {
    if a <= b {
        a
    } else if b < a {
        b
    } else {
        a + b
    }
}
