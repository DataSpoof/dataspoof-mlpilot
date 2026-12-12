//! Memory-bounded, mergeable sketches for data larger than RAM.
//!
//! * `HyperLogLog` - approximate distinct counts in 2^p bytes (p = 14 -> 16 KB, ~0.8 % error).
//! * `KllSketch` - approximate quantiles in O(k log(n / k)) values (k = 200 -> ~1 % rank error).
//! * `BloomFilter` - "have I seen this row before?" in a fixed number of bits (duplicate detection).
//!
//! Every sketch takes 64-bit hashes or float64 values through the buffer protocol (NumPy arrays,
//! no per-value Python objects), works with the GIL released, merges with another sketch of the same
//! shape (partitions profiled on different workers combine exactly as if one worker had seen it all),
//! and serialises to bytes. The pure-NumPy fallback in `mlpilot/zerogpu/sketches.py` implements the same
//! algorithms with the same byte layout.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// splitmix64 finaliser: spreads the input hash so every bit is usable.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------- HyperLogLog

#[pyclass(module = "mlpilot._rustcore")]
#[derive(Clone)]
pub struct HyperLogLog {
    p: u32,
    registers: Vec<u8>,
}

impl HyperLogLog {
    fn add(&mut self, h: u64) {
        let h = mix64(h);
        let idx = (h >> (64 - self.p)) as usize;
        let w = (h << self.p) | (1u64 << (self.p - 1));
        let rank = (w.leading_zeros() + 1) as u8;
        if rank > self.registers[idx] {
            self.registers[idx] = rank;
        }
    }
}

#[pymethods]
impl HyperLogLog {
    #[new]
    #[pyo3(signature = (p=14))]
    fn new(p: u32) -> PyResult<Self> {
        if !(4..=18).contains(&p) {
            return Err(PyValueError::new_err("p must be between 4 and 18"));
        }
        Ok(HyperLogLog { p, registers: vec![0u8; 1usize << p] })
    }

    /// Add a batch of 64-bit hashes (a C-contiguous uint64 array).
    fn update(&mut self, py: Python<'_>, hashes: PyBuffer<u64>) -> PyResult<()> {
        let v = hashes.to_vec(py)?;
        py.allow_threads(|| {
            for h in v {
                self.add(h);
            }
        });
        Ok(())
    }

    fn merge(&mut self, other: &HyperLogLog) -> PyResult<()> {
        if other.p != self.p {
            return Err(PyValueError::new_err("can't merge sketches with different precision"));
        }
        for (a, b) in self.registers.iter_mut().zip(other.registers.iter()) {
            if *b > *a {
                *a = *b;
            }
        }
        Ok(())
    }

    /// Estimated number of distinct values.
    fn estimate(&self) -> f64 {
        let m = self.registers.len() as f64;
        let alpha = match self.registers.len() {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / m),
        };
        let mut sum = 0.0f64;
        let mut zeros = 0usize;
        for &r in &self.registers {
            sum += 2f64.powi(-(r as i32));
            if r == 0 {
                zeros += 1;
            }
        }
        let raw = alpha * m * m / sum;
        if raw <= 2.5 * m && zeros > 0 {
            m * (m / zeros as f64).ln()
        } else {
            raw
        }
    }

    #[getter]
    fn p(&self) -> u32 {
        self.p
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.registers.len()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut out = b"HLL1".to_vec();
        out.extend_from_slice(&self.p.to_le_bytes());
        out.extend_from_slice(&self.registers);
        PyBytes::new_bound(py, &out)
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        if data.len() < 8 || &data[..4] != b"HLL1" {
            return Err(PyValueError::new_err("not a HyperLogLog sketch"));
        }
        let p = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let regs = data[8..].to_vec();
        if !(4..=18).contains(&p) || regs.len() != (1usize << p) {
            return Err(PyValueError::new_err("corrupt HyperLogLog sketch"));
        }
        Ok(HyperLogLog { p, registers: regs })
    }
}

// ---------------------------------------------------------------- KLL quantiles

#[pyclass(module = "mlpilot._rustcore")]
#[derive(Clone)]
pub struct KllSketch {
    k: u32,
    rng: u64,
    n: u64,
    min: f64,
    max: f64,
    levels: Vec<Vec<f64>>,
}

impl KllSketch {
    fn next_bit(&mut self) -> usize {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        (x.wrapping_mul(0x2545F4914F6CDD1D) >> 63) as usize
    }

    fn capacity(&self, level: usize) -> usize {
        let depth = self.levels.len() - 1 - level;
        let mut c = self.k as f64;
        for _ in 0..depth {
            c *= 2.0 / 3.0;
        }
        (c.floor() as usize).max(2)
    }

    fn total_capacity(&self) -> usize {
        (0..self.levels.len()).map(|l| self.capacity(l)).sum()
    }

    fn size(&self) -> usize {
        self.levels.iter().map(|l| l.len()).sum()
    }

    fn compress(&mut self) {
        while self.size() > self.total_capacity() {
            let mut h = 0usize;
            while h < self.levels.len() && self.levels[h].len() < self.capacity(h) {
                h += 1;
            }
            if h >= self.levels.len() {
                break;
            }
            if h + 1 == self.levels.len() {
                self.levels.push(Vec::new());
            }
            let mut items = std::mem::take(&mut self.levels[h]);
            items.sort_by(|a, b| a.total_cmp(b));
            let mut keep = Vec::new();
            let start = if items.len() % 2 == 1 {
                keep.push(items[0]);
                1
            } else {
                0
            };
            let offset = self.next_bit();
            let promoted: Vec<f64> = items[start..].iter().skip(offset).step_by(2).copied().collect();
            self.levels[h] = keep;
            self.levels[h + 1].extend(promoted);
        }
    }
}

#[pymethods]
impl KllSketch {
    #[new]
    #[pyo3(signature = (k=200, seed=0))]
    fn new(k: u32, seed: u64) -> PyResult<Self> {
        if k < 8 {
            return Err(PyValueError::new_err("k must be at least 8"));
        }
        let rng = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
        Ok(KllSketch { k, rng, n: 0, min: f64::INFINITY, max: f64::NEG_INFINITY, levels: vec![Vec::new()] })
    }

    /// Add a batch of float64 values (NaN is skipped).
    fn update(&mut self, py: Python<'_>, values: PyBuffer<f64>) -> PyResult<()> {
        let v = values.to_vec(py)?;
        py.allow_threads(|| {
            for x in v {
                if x.is_nan() {
                    continue;
                }
                self.n += 1;
                if x < self.min {
                    self.min = x;
                }
                if x > self.max {
                    self.max = x;
                }
                self.levels[0].push(x);
            }
            self.compress();
        });
        Ok(())
    }

    fn merge(&mut self, other: &KllSketch) -> PyResult<()> {
        if other.k != self.k {
            return Err(PyValueError::new_err("can't merge sketches with different k"));
        }
        while self.levels.len() < other.levels.len() {
            self.levels.push(Vec::new());
        }
        for (i, l) in other.levels.iter().enumerate() {
            self.levels[i].extend_from_slice(l);
        }
        self.n += other.n;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.compress();
        Ok(())
    }

    /// Approximate quantiles for each q in [0, 1] (NaN when the sketch is empty).
    fn quantiles(&self, qs: Vec<f64>) -> Vec<f64> {
        if self.n == 0 {
            return vec![f64::NAN; qs.len()];
        }
        let mut items: Vec<(f64, u64)> = Vec::with_capacity(self.size());
        for (lvl, l) in self.levels.iter().enumerate() {
            for &x in l {
                items.push((x, 1u64 << lvl));
            }
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: u64 = items.iter().map(|t| t.1).sum();
        qs.iter()
            .map(|&q| {
                if q <= 0.0 {
                    return self.min;
                }
                if q >= 1.0 {
                    return self.max;
                }
                let target = q * total as f64;
                let mut cum = 0u64;
                for &(x, w) in &items {
                    cum += w;
                    if cum as f64 >= target {
                        return x;
                    }
                }
                self.max
            })
            .collect()
    }

    #[getter]
    fn count(&self) -> u64 {
        self.n
    }

    #[getter]
    fn retained(&self) -> usize {
        self.size()
    }

    #[getter]
    fn k(&self) -> u32 {
        self.k
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut out = b"KLL1".to_vec();
        out.extend_from_slice(&self.k.to_le_bytes());
        out.extend_from_slice(&self.rng.to_le_bytes());
        out.extend_from_slice(&self.n.to_le_bytes());
        out.extend_from_slice(&self.min.to_le_bytes());
        out.extend_from_slice(&self.max.to_le_bytes());
        out.extend_from_slice(&(self.levels.len() as u32).to_le_bytes());
        for l in &self.levels {
            out.extend_from_slice(&(l.len() as u32).to_le_bytes());
            for x in l {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        PyBytes::new_bound(py, &out)
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let err = || PyValueError::new_err("corrupt KLL sketch");
        if data.len() < 44 || &data[..4] != b"KLL1" {
            return Err(PyValueError::new_err("not a KLL sketch"));
        }
        let rd8 = |o: usize| -> [u8; 8] { data[o..o + 8].try_into().unwrap() };
        let k = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let rng = u64::from_le_bytes(rd8(8));
        let n = u64::from_le_bytes(rd8(16));
        let min = f64::from_le_bytes(rd8(24));
        let max = f64::from_le_bytes(rd8(32));
        let nl = u32::from_le_bytes(data[40..44].try_into().unwrap()) as usize;
        let mut o = 44usize;
        let mut levels = Vec::with_capacity(nl);
        for _ in 0..nl {
            if o + 4 > data.len() {
                return Err(err());
            }
            let len = u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            if o + len * 8 > data.len() {
                return Err(err());
            }
            levels.push((0..len).map(|i| f64::from_le_bytes(rd8(o + i * 8))).collect());
            o += len * 8;
        }
        if levels.is_empty() || k < 8 {
            return Err(err());
        }
        Ok(KllSketch { k, rng, n, min, max, levels })
    }
}

// ---------------------------------------------------------------- Bloom filter

#[pyclass(module = "mlpilot._rustcore")]
#[derive(Clone)]
pub struct BloomFilter {
    bits: Vec<u64>,
    m: u64,
    k: u32,
    inserted: u64,
}

#[pymethods]
impl BloomFilter {
    /// A filter sized for `capacity` items at false-positive rate `fp_rate`.
    #[new]
    #[pyo3(signature = (capacity, fp_rate=0.001))]
    fn new(capacity: u64, fp_rate: f64) -> PyResult<Self> {
        if capacity == 0 || !(fp_rate > 0.0 && fp_rate < 0.5) {
            return Err(PyValueError::new_err("capacity must be > 0 and 0 < fp_rate < 0.5"));
        }
        let ln2 = std::f64::consts::LN_2;
        let m_bits = (-(capacity as f64) * fp_rate.ln() / (ln2 * ln2)).ceil() as u64;
        let words = m_bits.div_ceil(64).max(1);
        let m = words * 64;
        let k = (((m as f64) / (capacity as f64)) * ln2).round().clamp(1.0, 16.0) as u32;
        Ok(BloomFilter { bits: vec![0u64; words as usize], m, k, inserted: 0 })
    }

    /// Insert a batch of 64-bit hashes; returns one byte per hash: 1 if it was (probably) seen before.
    fn insert<'py>(&mut self, py: Python<'py>, hashes: PyBuffer<u64>) -> PyResult<Bound<'py, PyBytes>> {
        let v = hashes.to_vec(py)?;
        let flags = py.allow_threads(|| {
            let mut flags = vec![0u8; v.len()];
            for (i, h) in v.into_iter().enumerate() {
                let z = mix64(h);
                let h1 = z & 0xffff_ffff;
                let h2 = (z >> 32) | 1;
                let mut present = true;
                for j in 0..self.k as u64 {
                    let pos = h1.wrapping_add(j.wrapping_mul(h2)) % self.m;
                    let (w, b) = ((pos / 64) as usize, pos % 64);
                    if self.bits[w] & (1u64 << b) == 0 {
                        present = false;
                        self.bits[w] |= 1u64 << b;
                    }
                }
                if present {
                    flags[i] = 1;
                } else {
                    self.inserted += 1;
                }
            }
            flags
        });
        Ok(PyBytes::new_bound(py, &flags))
    }

    fn merge(&mut self, other: &BloomFilter) -> PyResult<()> {
        if other.m != self.m || other.k != self.k {
            return Err(PyValueError::new_err("can't merge filters of different shapes"));
        }
        for (a, b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a |= *b;
        }
        self.inserted += other.inserted;
        Ok(())
    }

    #[getter]
    fn bits(&self) -> u64 {
        self.m
    }

    #[getter]
    fn hashes(&self) -> u32 {
        self.k
    }

    #[getter]
    fn inserted(&self) -> u64 {
        self.inserted
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.bits.len() * 8
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut out = b"BLM1".to_vec();
        out.extend_from_slice(&self.m.to_le_bytes());
        out.extend_from_slice(&self.k.to_le_bytes());
        out.extend_from_slice(&self.inserted.to_le_bytes());
        for w in &self.bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        PyBytes::new_bound(py, &out)
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        if data.len() < 24 || &data[..4] != b"BLM1" {
            return Err(PyValueError::new_err("not a Bloom filter"));
        }
        let m = u64::from_le_bytes(data[4..12].try_into().unwrap());
        let k = u32::from_le_bytes(data[12..16].try_into().unwrap());
        let inserted = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let body = &data[24..];
        if m == 0 || m % 64 != 0 || body.len() as u64 != m / 8 || k == 0 {
            return Err(PyValueError::new_err("corrupt Bloom filter"));
        }
        let bits = body.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(BloomFilter { bits, m, k, inserted })
    }
}

/// Signed feature hashing: bucket index and sign for each 64-bit hash (the hashing trick).
#[pyfunction]
pub fn hash_buckets<'py>(py: Python<'py>, hashes: PyBuffer<u64>, buckets: u64) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if buckets == 0 {
        return Err(PyValueError::new_err("buckets must be > 0"));
    }
    let v = hashes.to_vec(py)?;
    let (idx, sign) = py.allow_threads(|| {
        let mut idx = Vec::with_capacity(v.len() * 8);
        let mut sign = Vec::with_capacity(v.len());
        for h in v {
            let z = mix64(h);
            idx.extend_from_slice(&(z % buckets).to_le_bytes());
            sign.push(if z >> 63 == 1 { 1u8 } else { 0u8 });
        }
        (idx, sign)
    });
    Ok((PyBytes::new_bound(py, &idx), PyBytes::new_bound(py, &sign)))
}

/// FNV-1a 64 of one byte string, then `mix64`: a hash that never changes across versions or platforms
/// (used for hashed features that are saved inside models).
#[inline]
pub fn stable_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

/// Stable 64-bit hashes of `n` strings stored Arrow-style (`offsets[start..start + n + 1]` into `data`).
#[pyfunction]
pub fn hash_strings<'py>(py: Python<'py>, offsets: PyBuffer<i64>, data: PyBuffer<u8>, start: usize, n: usize) -> PyResult<Bound<'py, PyBytes>> {
    let off = offsets.to_vec(py)?;
    let dat = data.to_vec(py)?;
    if start + n + 1 > off.len() {
        return Err(PyValueError::new_err("offsets buffer is too short"));
    }
    let out = py.allow_threads(|| {
        let mut out = Vec::with_capacity(n * 8);
        for i in start..start + n {
            let (a, b) = (off[i] as usize, off[i + 1] as usize);
            let h = if b <= dat.len() && a <= b { stable_hash(&dat[a..b]) } else { 0 };
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    });
    Ok(PyBytes::new_bound(py, &out))
}
