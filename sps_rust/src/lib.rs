//! Inti pemrosesan sinyal e-nose (setara app.py):
//! Hampel (k, t) -> Butterworth orde-2 lolos-rendah fasa nol (filtfilt) -> ekstraksi fitur.

const K_MAD: f64 = 1.4826;

/// Median dari salinan slice.
pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

/// Filter Hampel: jendela [i-k, i+k] dipotong di tepi. Sampel dengan
/// |x - median| > t * 1.4826 * MAD diganti median. Mengembalikan (y, indeks spike).
pub fn hampel(x: &[f64], k: usize, t: f64) -> (Vec<f64>, Vec<usize>) {
    let n = x.len();
    let mut y = x.to_vec();
    let mut idx = Vec::new();
    for i in 0..n {
        let w = &x[i.saturating_sub(k)..(i + k + 1).min(n)];
        let med = median(w);
        let dev: Vec<f64> = w.iter().map(|v| (v - med).abs()).collect();
        let mad = K_MAD * median(&dev);
        if mad > 0.0 && (x[i] - med).abs() > t * mad {
            y[i] = med;
            idx.push(i);
        }
    }
    (y, idx)
}

/// Koefisien Butterworth orde-2 lolos-rendah (transformasi bilinear dengan prewarping),
/// identik dengan scipy.signal.butter(2, fc, fs=fs). Mengembalikan (b[3], a[3]).
pub fn butter2_lowpass(fc: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    let k = (std::f64::consts::PI * fc / fs).tan();
    let s2 = std::f64::consts::SQRT_2;
    let norm = 1.0 / (1.0 + s2 * k + k * k);
    let b0 = k * k * norm;
    ([b0, 2.0 * b0, b0], [1.0, 2.0 * (k * k - 1.0) * norm, (1.0 - s2 * k + k * k) * norm])
}

/// Filter IIR bentuk direct-form II transposed dengan keadaan awal z.
fn lfilter2(b: &[f64; 3], a: &[f64; 3], x: &[f64], mut z: [f64; 2]) -> Vec<f64> {
    x.iter()
        .map(|&xi| {
            let yi = b[0] * xi + z[0];
            z[0] = b[1] * xi + z[1] - a[1] * yi;
            z[1] = b[2] * xi - a[2] * yi;
            yi
        })
        .collect()
}

/// Keadaan awal steady-state untuk masukan satuan (setara scipy.signal.lfilter_zi).
fn lfilter_zi2(b: &[f64; 3], a: &[f64; 3]) -> [f64; 2] {
    let b0 = b[1] - a[1] * b[0];
    let b1 = b[2] - a[2] * b[0];
    let z0 = (b0 + b1) / (1.0 + a[1] + a[2]);
    [z0, b1 - a[2] * z0]
}

/// Filter fasa nol maju-mundur dengan perpanjangan ganjil padlen = 9
/// (setara scipy.signal.filtfilt(b, a, x) untuk filter orde-2).
pub fn filtfilt2(b: &[f64; 3], a: &[f64; 3], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let pad = 9usize;
    assert!(n > pad, "sinyal harus lebih panjang dari padlen = 9");
    let mut ext = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=pad {
        ext.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let zi = lfilter_zi2(b, a);
    let f = lfilter2(b, a, &ext, [zi[0] * ext[0], zi[1] * ext[0]]);
    let mut r: Vec<f64> = f.into_iter().rev().collect();
    let r0 = r[0];
    r = lfilter2(b, a, &r, [zi[0] * r0, zi[1] * r0]);
    r.reverse();
    r[pad..pad + n].to_vec()
}

/// Rantai lengkap satu kanal: Hampel(k=3, t=3) lalu Butterworth orde-2 fc = fs/10 bila N > 15.
pub fn process_channel(x: &[f64], fs: f64) -> (Vec<f64>, Vec<usize>) {
    let (h, spikes) = hampel(x, 3, 3.0);
    if h.len() > 15 {
        let (b, a) = butter2_lowpass(fs / 10.0, fs);
        (filtfilt2(&b, &a, &h), spikes)
    } else {
        (h, spikes)
    }
}

/// Enam fitur per kanal: [max, dR, rel, area, slope, mean]; baseline = rata-rata 10% awal.
pub fn features(x: &[f64], fs: f64) -> [f64; 6] {
    let n = x.len();
    let nb = (n / 10).max(3).min(n);
    let b = x[..nb].iter().sum::<f64>() / nb as f64;
    let mx = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let area = x.windows(2).map(|w| 0.5 * ((w[0] - b) + (w[1] - b))).sum::<f64>() / fs;
    let slope = x.windows(2).map(|w| w[1] - w[0]).fold(f64::NEG_INFINITY, f64::max) * fs;
    let mean = x.iter().sum::<f64>() / n as f64;
    [mx, mx - b, (mx - b) / (b.abs() + 1e-9), area, if n > 1 { slope } else { 0.0 }, mean]
}

/// Rasio roughness: std(diff(y)) / std(diff(x)).
pub fn roughness(x: &[f64]) -> f64 {
    let d: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let m = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hampel_hapus_spike() {
        let mut x = vec![1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0];
        x[3] = 50.0;
        let (y, idx) = hampel(&x, 3, 3.0);
        assert_eq!(idx, vec![3]);
        assert!((y[3] - 1.0).abs() < 0.11);
    }
    #[test]
    fn butter_dc_gain_satu() {
        let (b, a) = butter2_lowpass(0.1, 1.0);
        let g = (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
        assert!((g - 1.0).abs() < 1e-12);
    }
    #[test]
    fn filtfilt_sinyal_konstan_tetap() {
        let (b, a) = butter2_lowpass(0.1, 1.0);
        let y = filtfilt2(&b, &a, &vec![3.5; 40]);
        assert!(y.iter().all(|v| (v - 3.5).abs() < 1e-9));
    }
}
