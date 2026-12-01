//! Exact Crouse (2016) / SciPy rectangular Jonker-Volgenant cost-limited LAP solver.

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use std::cell::RefCell;

#[cfg(feature = "python")]
use crate::interop::{borrow_2d_f64, get_cache};

struct Scratch {
    cost_t: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    path: Vec<usize>,
    col4row: Vec<usize>,
    row4col: Vec<usize>,
    spc: Vec<f64>,
    sr: Vec<bool>,
    sc: Vec<bool>,
    remaining: Vec<usize>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            cost_t: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            path: Vec::new(),
            col4row: Vec::new(),
            row4col: Vec::new(),
            spc: Vec::new(),
            sr: Vec::new(),
            sc: Vec::new(),
            remaining: Vec::new(),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

pub fn solve_lap(
    cost_in: &[f64],
    n_rows: usize,
    n_cols: usize,
    max_cost: f64,
) -> Result<(Vec<(usize, usize)>, Vec<usize>, Vec<usize>), &'static str> {
    if n_rows == 0 || n_cols == 0 {
        return Ok((Vec::new(), (0..n_rows).collect(), (0..n_cols).collect()));
    }

    let transpose = n_rows > n_cols;
    let nr = if transpose { n_cols } else { n_rows };
    let nc_real = if transpose { n_rows } else { n_cols };
    let nc = nc_real + nr;
    let dummy_cost = max_cost.next_up();

    for &v in cost_in {
        if v.is_nan() || v == f64::NEG_INFINITY {
            return Err("matrix contains invalid numeric entries");
        }
    }
    if dummy_cost.is_nan() || dummy_cost == f64::NEG_INFINITY {
        return Err("matrix contains invalid numeric entries");
    }

    SCRATCH.with(|cell| {
        let s = &mut *cell.borrow_mut();

        let cost: &[f64] = if !transpose {
            cost_in
        } else {
            s.cost_t.resize(nr * nc_real, 0.0);
            for r in 0..n_rows {
                let row_off = r * n_cols;
                for c in 0..n_cols {
                    unsafe {
                        *s.cost_t.get_unchecked_mut(c * nc_real + r) =
                            *cost_in.get_unchecked(row_off + c);
                    }
                }
            }
            &s.cost_t
        };

        s.u.clear();
        s.u.resize(nr, 0.0);
        s.v.clear();
        s.v.resize(nc, 0.0);
        s.path.resize(nc, 0);
        s.col4row.clear();
        s.col4row.resize(nr, usize::MAX);
        s.row4col.clear();
        s.row4col.resize(nc, usize::MAX);
        s.spc.resize(nc, 0.0);
        s.sr.resize(nr, false);
        s.sc.resize(nc, false);
        s.remaining.resize(nc, 0);

        let u = &mut s.u;
        let v = &mut s.v;
        let path = &mut s.path;
        let col4row = &mut s.col4row;
        let row4col = &mut s.row4col;
        let spc = &mut s.spc;
        let sr = &mut s.sr;
        let sc = &mut s.sc;
        let remaining = &mut s.remaining;

        for cur_row in 0..nr {
            let mut min_val = 0.0_f64;
            let mut num_remaining = nc;
            for it in 0..nc {
                unsafe {
                    *remaining.get_unchecked_mut(it) = nc - it - 1;
                }
            }
            sr.fill(false);
            sc.fill(false);
            spc.fill(f64::INFINITY);

            let mut sink = usize::MAX;
            let mut i = cur_row;
            while sink == usize::MAX {
                sr[i] = true;
                let row_base = i * nc_real;
                let ui = u[i];

                let mut index = usize::MAX;
                let mut lowest = f64::INFINITY;
                for it in 0..num_remaining {
                    let j = unsafe { *remaining.get_unchecked(it) };
                    let c_ij = if j < nc_real {
                        unsafe { *cost.get_unchecked(row_base + j) }
                    } else {
                        dummy_cost
                    };
                    let r = min_val + c_ij - ui - unsafe { *v.get_unchecked(j) };
                    let spc_j = unsafe { spc.get_unchecked_mut(j) };
                    if r < *spc_j {
                        unsafe {
                            *path.get_unchecked_mut(j) = i;
                        }
                        *spc_j = r;
                    }
                    let spc_val = *spc_j;
                    if spc_val < lowest
                        || (spc_val == lowest
                            && unsafe { *row4col.get_unchecked(j) } == usize::MAX)
                    {
                        lowest = spc_val;
                        index = it;
                    }
                }

                min_val = lowest;
                if min_val == f64::INFINITY {
                    return Err("cost matrix is infeasible");
                }

                let j = unsafe { *remaining.get_unchecked(index) };
                if unsafe { *row4col.get_unchecked(j) } == usize::MAX {
                    sink = j;
                } else {
                    i = unsafe { *row4col.get_unchecked(j) };
                }
                sc[j] = true;
                num_remaining -= 1;
                remaining[index] = remaining[num_remaining];
            }

            u[cur_row] += min_val;
            for r in 0..nr {
                if sr[r] && r != cur_row {
                    u[r] += min_val - spc[col4row[r]];
                }
            }
            for c in 0..nc {
                if sc[c] {
                    v[c] -= min_val - spc[c];
                }
            }

            let mut j = sink;
            loop {
                let r = path[j];
                row4col[j] = r;
                let prev_j = col4row[r];
                col4row[r] = j;
                if r == cur_row {
                    break;
                }
                j = prev_j;
            }
        }

        sr.clear();
        sr.resize(n_rows, false);
        sc.clear();
        sc.resize(n_cols, false);

        let mut matches = Vec::with_capacity(nr);
        for (row, &col) in col4row.iter().enumerate() {
            if col >= nc_real {
                continue;
            }
            let (r, c) = if transpose { (col, row) } else { (row, col) };
            if cost_in[r * n_cols + c] <= max_cost {
                matches.push((r, c));
                sr[r] = true;
                sc[c] = true;
            }
        }
        let ur = (0..n_rows).filter(|&r| !sr[r]).collect();
        let uc = (0..n_cols).filter(|&c| !sc[c]).collect();
        Ok((matches, ur, uc))
    })
}

/// Maximize similarity over `valid` pairs (equivalent to `trackflow.tracker._assign`).
pub fn assign_similarity(
    sim: &[f64],
    valid: &[bool],
    n_rows: usize,
    n_cols: usize,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    if n_rows == 0 || n_cols == 0 {
        return (Vec::new(), (0..n_rows).collect(), (0..n_cols).collect());
    }
    let mut cost = vec![f64::INFINITY; n_rows * n_cols];
    for idx in 0..(n_rows * n_cols) {
        if valid[idx] {
            let s = sim[idx];
            cost[idx] = -(if s > 0.0 { s } else { 0.0 });
        }
    }
    solve_lap(&cost, n_rows, n_cols, 0.0).unwrap_or_else(|_| {
        (Vec::new(), (0..n_rows).collect(), (0..n_cols).collect())
    })
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn linear_assignment(
    py: Python<'_>,
    cost_matrix: &Bound<'_, PyAny>,
    max_cost: f64,
) -> PyResult<(Vec<(i64, i64)>, Vec<i64>, Vec<i64>)> {
    let cache = get_cache(py)?;
    let (_keep, ptr, n_rows, n_cols) = borrow_2d_f64(py, cost_matrix, cache)?;
    if n_rows == 0 || n_cols == 0 {
        return Ok((
            Vec::new(),
            (0..n_rows as i64).collect(),
            (0..n_cols as i64).collect(),
        ));
    }
    let cost_slice = unsafe { std::slice::from_raw_parts(ptr as *const f64, n_rows * n_cols) };
    let (m, ur, uc) = solve_lap(cost_slice, n_rows, n_cols, max_cost).map_err(PyValueError::new_err)?;
    Ok((
        m.into_iter().map(|(r, c)| (r as i64, c as i64)).collect(),
        ur.into_iter().map(|r| r as i64).collect(),
        uc.into_iter().map(|c| c as i64).collect(),
    ))
}
