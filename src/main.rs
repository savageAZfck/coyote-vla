//! coyote-vla — Bare-Metal Apple Neural Engine Vision-Language-Action &
//! Reversible Swarm Control Engine.

#![deny(warnings)]

#[path = "/Users/adamclark/coyote-apple/src/alloc_count.rs"]
pub mod alloc_count;

// Direct compile-time links to the untouched coyote-apple GPU strata.
#[allow(warnings)]
#[path = "/Users/adamclark/coyote-apple/src/gpu_emit.rs"]
pub mod gpu_emit;
#[allow(warnings)]
#[path = "/Users/adamclark/coyote-apple/src/gpu_rt.rs"]
pub mod gpu_rt;

// Direct compile-time link to the untouched csp reversible swarm engine.
#[allow(warnings)]
#[path = "/Users/adamclark/csp/src/csp.rs"]
mod csp_upstream;

mod ane_hwx_runner;
mod swarm_loop;
mod vr_operator;

#[global_allocator]
static GLOBAL_ALLOC: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

fn main() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("prove");
    match cmd {
        "prove" => match swarm_loop::run_proof(&root) {
            Ok(()) => {}
            Err(e) => {
                eprintln!("PROVE FAIL: {e}");
                std::process::exit(1);
            }
        },
        "version" => {
            println!("coyote-vla 0.1.0");
        }
        other => {
            eprintln!("usage: coyote-vla [prove|version] (unknown: {other})");
            std::process::exit(2);
        }
    }
}
