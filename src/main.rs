//! coyote-vla — Bare-Metal Apple Neural Engine Vision-Language-Action &
//! Reversible Swarm Control Engine.

#![deny(warnings)]
#![recursion_limit = "256"]
#![allow(clippy::needless_range_loop)]

#[path = "../third_party/coyote-apple/src/alloc_count.rs"]
pub mod alloc_count;

// Direct compile-time links to the vendored coyote-apple GPU strata.
#[allow(warnings)]
#[path = "../third_party/coyote-apple/src/gpu_emit.rs"]
pub mod gpu_emit;
#[allow(warnings)]
#[path = "../third_party/coyote-apple/src/gpu_rt.rs"]
pub mod gpu_rt;

mod ane_hwx_runner;
mod config;
mod formation;
mod geofence;
mod hardware;
mod mesh;
mod safety;
mod swarm_loop;
mod vr_operator;
mod witness;

use std::path::{Path, PathBuf};

#[global_allocator]
static GLOBAL_ALLOC: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

fn root_arg(args: &[String]) -> Result<PathBuf, String> {
    match args.get(2) {
        Some(p) => Ok(PathBuf::from(p)),
        None => std::env::current_dir().map_err(|e| format!("current dir: {e}")),
    }
}

fn print_usage(out: &mut dyn std::io::Write) -> std::io::Result<()> {
    writeln!(
        out,
        "usage: coyote-vla [prove [root] [--drones N] [--key-seed-file PATH] [--demo-keys] [--hardware udp:HOST:PORT|serial:/dev/PATH|mavlink:udp:HOST:PORT|mavlink:serial:/dev/PATH] | verify [root] | doctor [root] | version | help]"
    )
}

fn ffmpeg_available() -> bool {
    if let Ok(p) = std::env::var("FFMPEG") {
        if !p.is_empty() && Path::new(&p).is_file() {
            return true;
        }
    }
    if [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ]
    .iter()
    .any(|p| Path::new(p).is_file())
    {
        return true;
    }
    if let Ok(home) = std::env::var("HOME") {
        if let Ok(rd) = std::fs::read_dir(format!("{home}/Library/Python")) {
            for v in rd.flatten() {
                let base = v
                    .path()
                    .join("lib/python/site-packages/imageio_ffmpeg/binaries");
                if let Ok(rd3) = std::fs::read_dir(base) {
                    for f in rd3.flatten() {
                        let p = f.path();
                        if p.is_file()
                            && p.file_name()
                                .map(|n| n.to_string_lossy().starts_with("ffmpeg"))
                                .unwrap_or(false)
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn fonts_available(root: &Path) -> bool {
    if let Ok(dir) = std::env::var("VLA_FONTS") {
        if ["display", "accent", "medium", "mono"]
            .iter()
            .all(|n| Path::new(&dir).join(format!("{n}.bin")).is_file())
        {
            return true;
        }
    }
    ["display", "accent", "medium", "mono"]
        .iter()
        .all(|n| root.join(format!("film/fonts/{n}.bin.gz")).is_file())
}

fn doctor(root: &Path) -> Result<(), String> {
    let mut failed: Vec<String> = Vec::new();
    let line = |ok: bool, label: &str, failed: &mut Vec<String>| {
        if ok {
            println!("ok   {label}");
        } else {
            println!("FAIL {label}");
            failed.push(label.to_string());
        }
    };
    line(
        cfg!(target_os = "macos") && cfg!(target_arch = "aarch64"),
        "macOS arm64 (Apple Silicon) host",
        &mut failed,
    );
    line(
        root.join("cy/vla_policy.cy").is_file()
            && root.join("cy/vla_policy_weights.safetensors").is_file(),
        "policy source and weights present",
        &mut failed,
    );
    line(
        root.join("build/hwx/policy_ane.macho").is_file(),
        "precompiled HWX policy artifact present",
        &mut failed,
    );
    match witness::verify(root) {
        Ok(summary) => {
            println!("ok   witness certificate, ledger, and trace: {}", summary);
        }
        Err(e) => {
            println!("FAIL witness verification: {e}");
            failed.push("witness verification".to_string());
        }
    }
    line(
        fonts_available(root),
        "film font atlases present",
        &mut failed,
    );
    if ffmpeg_available() {
        println!("ok   ffmpeg available");
    } else {
        println!("warn ffmpeg not found (needed for make film; set FFMPEG)");
    }
    if failed.is_empty() {
        println!("COYOTE_VLA_DOCTOR verdict=pass");
        Ok(())
    } else {
        Err(format!("doctor failed: {}", failed.join(", ")))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("prove");
    let result = match cmd {
        "prove" => config::parse_prove_args(&args[2..]).and_then(|cfg| swarm_loop::run_proof(&cfg)),
        "verify" => {
            root_arg(&args).and_then(|root| witness::verify(&root).map(|s| println!("{s}")))
        }
        "doctor" => root_arg(&args).and_then(|root| doctor(&root)),
        "version" => {
            println!("coyote-vla {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "help" | "-h" | "--help" => print_usage(&mut std::io::stdout()).map_err(|e| e.to_string()),
        other => {
            let _ = print_usage(&mut std::io::stderr());
            eprintln!("unknown command: {other}");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("COYOTE_VLA_FAIL {e}");
        std::process::exit(1);
    }
}
