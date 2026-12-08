//! CLI: sps_enose <masukan.csv> <fs> <keluaran.csv>
//! Masukan: CSV dengan satu baris header, semua kolom numerik (satu kolom = satu sensor).
//! Keluaran: CSV terfilter; fitur dan jumlah spike dicetak ke stdout.
use sps_enose::*;
use std::{env, fs};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("pemakaian: sps_enose <masukan.csv> <fs> <keluaran.csv>");
        std::process::exit(1);
    }
    let fs_hz: f64 = args[2].parse().expect("fs harus angka");
    let text = fs::read_to_string(&args[1]).expect("gagal membaca masukan");
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().unwrap().split(',').map(|s| s.trim().to_string()).collect();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); header.len()];
    for ln in lines.filter(|l| !l.trim().is_empty()) {
        for (j, v) in ln.split(',').enumerate() {
            cols[j].push(v.trim().parse().unwrap_or(f64::NAN));
        }
    }
    let mut out = Vec::new();
    println!("kanal,spike,rho,max,dR,rel,area,slope,mean");
    for (name, x) in header.iter().zip(&cols) {
        let (y, sp) = process_channel(x, fs_hz);
        let f = features(x, fs_hz);
        let rho = roughness(&y) / roughness(x);
        println!("{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                 name, sp.len(), rho, f[0], f[1], f[2], f[3], f[4], f[5]);
        out.push(y);
    }
    let mut s = header.join(",") + "\n";
    for i in 0..cols[0].len() {
        let row: Vec<String> = out.iter().map(|c| format!("{:.12e}", c[i])).collect();
        s += &(row.join(",") + "\n");
    }
    fs::write(&args[3], s).expect("gagal menulis keluaran");
}
