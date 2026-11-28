//! Fused uint8 BGR HWC -> float32 RGB NCHW (+ scale/bias) tensor conversion for detector & Re-ID.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::interop::get_cache;

#[inline]
fn convert_bgr_slice(
    src: &[u8],
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
    scale: [f32; 3],
    bias: [f32; 3],
) {
    let hw = dst_r.len();
    let (sr, sg, sb) = (scale[0], scale[1], scale[2]);
    let (br, bg, bb) = (bias[0], bias[1], bias[2]);
    for p in 0..hw {
        let idx = p * 3;
        let b = unsafe { *src.get_unchecked(idx) } as f32;
        let g = unsafe { *src.get_unchecked(idx + 1) } as f32;
        let r = unsafe { *src.get_unchecked(idx + 2) } as f32;
        unsafe {
            *dst_r.get_unchecked_mut(p) = r * sr + br;
            *dst_g.get_unchecked_mut(p) = g * sg + bg;
            *dst_b.get_unchecked_mut(p) = b * sb + bb;
        }
    }
}

/// Convert a single contiguous uint8 BGR (H, W, 3) array into a contiguous float32 (1, 3, H, W)
/// NCHW tensor in RGB channel order with per-channel affine normalization `rgb * scale + bias`.
#[pyfunction]
#[pyo3(signature = (img_bgr, scale = (1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0), bias = (0.0, 0.0, 0.0)))]
pub fn bgr_to_nchw_f32<'py>(
    py: Python<'py>,
    img_bgr: &Bound<'py, PyAny>,
    scale: (f32, f32, f32),
    bias: (f32, f32, f32),
) -> PyResult<Py<PyAny>> {
    let cache = get_cache(py)?;
    let iface = img_bgr.getattr("__array_interface__")?;
    let typestr: String = iface.get_item("typestr")?.extract()?;
    let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
    let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
    if shape.len() != 3 || shape[2] != 3 || (typestr != "|u1" && typestr != "<u1") {
        return Err(PyValueError::new_err(
            "img_bgr must be a uint8 (H, W, 3) array",
        ));
    }
    let _keep: Option<Bound<'py, PyAny>>;
    let ptr: usize;
    if strides.is_none() {
        _keep = None;
        let (p, _): (usize, bool) = iface.get_item("data")?.extract()?;
        ptr = p;
    } else {
        let contig = cache.np_ascontiguous.bind(py).call1((img_bgr,))?;
        let (p, _): (usize, bool) = contig
            .getattr("__array_interface__")?
            .get_item("data")?
            .extract()?;
        ptr = p;
        _keep = Some(contig);
    }
    let (h, w) = (shape[0], shape[1]);
    let hw = h * w;
    let out_arr = cache
        .np_empty
        .bind(py)
        .call1(((1usize, 3usize, h, w), cache.np_f32.bind(py)))?;
    let (dst_ptr, _): (usize, bool) = out_arr
        .getattr("__array_interface__")?
        .get_item("data")?
        .extract()?;

    let src = unsafe { std::slice::from_raw_parts(ptr as *const u8, hw * 3) };
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, hw * 3) };
    let (dst_r, rest) = dst.split_at_mut(hw);
    let (dst_g, dst_b) = rest.split_at_mut(hw);
    convert_bgr_slice(
        src,
        dst_r,
        dst_g,
        dst_b,
        [scale.0, scale.1, scale.2],
        [bias.0, bias.1, bias.2],
    );
    Ok(out_arr.unbind())
}

/// Convert a Python list of same-size contiguous uint8 BGR (H, W, 3) images directly into a
/// contiguous float32 (B, 3, H, W) tensor (or into a pre-allocated buffer `out_buf` of shape
/// `(>=B, 3, H, W)`), fusing BGR->RGB, u8->f32, affine normalize, and HWC->CHW in one pass.
#[pyfunction]
#[pyo3(signature = (images, scale = (1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0), bias = (0.0, 0.0, 0.0), out_buf = None))]
pub fn bgr_batch_to_nchw_f32<'py>(
    py: Python<'py>,
    images: Vec<Bound<'py, PyAny>>,
    scale: (f32, f32, f32),
    bias: (f32, f32, f32),
    out_buf: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let cache = get_cache(py)?;
    let b = images.len();
    if b == 0 {
        let empty = cache
            .np_empty
            .bind(py)
            .call1(((0usize, 3usize, 0usize, 0usize), cache.np_f32.bind(py)))?;
        return Ok(empty.unbind());
    }

    let first_iface = images[0].getattr("__array_interface__")?;
    let first_shape: Vec<usize> = first_iface.get_item("shape")?.extract()?;
    if first_shape.len() != 3 || first_shape[2] != 3 {
        return Err(PyValueError::new_err(
            "images must be uint8 (H, W, 3) arrays",
        ));
    }
    let (h, w) = (first_shape[0], first_shape[1]);
    let hw = h * w;

    let (out_arr, dst_ptr): (Bound<'py, PyAny>, usize) = if let Some(buf) = out_buf {
        let bi = buf.getattr("__array_interface__")?;
        let bshape: Vec<usize> = bi.get_item("shape")?.extract()?;
        let btype: String = bi.get_item("typestr")?.extract()?;
        let bstrides: Option<Vec<isize>> = bi.get_item("strides")?.extract()?;
        if bstrides.is_some()
            || (btype != "<f4" && btype != "=f4")
            || bshape.len() != 4
            || bshape[0] < b
            || bshape[1] != 3
            || bshape[2] != h
            || bshape[3] != w
        {
            return Err(PyValueError::new_err("invalid out_buf shape or dtype"));
        }
        let (p, _): (usize, bool) = bi.get_item("data")?.extract()?;
        (buf.clone(), p)
    } else {
        let arr = cache
            .np_empty
            .bind(py)
            .call1(((b, 3usize, h, w), cache.np_f32.bind(py)))?;
        let (p, _): (usize, bool) = arr
            .getattr("__array_interface__")?
            .get_item("data")?
            .extract()?;
        (arr, p)
    };

    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, b * 3 * hw) };
    let sc = [scale.0, scale.1, scale.2];
    let bs = [bias.0, bias.1, bias.2];

    for (slot, img) in images.iter().enumerate() {
        let iface = img.getattr("__array_interface__")?;
        let typestr: String = iface.get_item("typestr")?.extract()?;
        let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
        let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
        if shape != first_shape || (typestr != "|u1" && typestr != "<u1") {
            return Err(PyValueError::new_err(
                "all batch images must have identical uint8 (H, W, 3) shape",
            ));
        }
        let _keep: Option<Bound<'py, PyAny>>;
        let src_ptr: usize;
        if strides.is_none() {
            _keep = None;
            let (p, _): (usize, bool) = iface.get_item("data")?.extract()?;
            src_ptr = p;
        } else {
            let contig = cache.np_ascontiguous.bind(py).call1((img,))?;
            let (p, _): (usize, bool) = contig
                .getattr("__array_interface__")?
                .get_item("data")?
                .extract()?;
            src_ptr = p;
            _keep = Some(contig);
        }
        let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, hw * 3) };
        let dst_slot = &mut dst[slot * 3 * hw..(slot + 1) * 3 * hw];
        let (dst_r, rest) = dst_slot.split_at_mut(hw);
        let (dst_g, dst_b) = rest.split_at_mut(hw);
        convert_bgr_slice(src, dst_r, dst_g, dst_b, sc, bs);
    }

    Ok(out_arr.unbind())
}
