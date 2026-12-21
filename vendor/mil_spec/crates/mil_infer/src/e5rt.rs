//! `e5rt` — execute models on the ANE through Espresso's `e5rt_*` C API.
//!
//! `dlopen` + `dlsym` only — no CoreML, no entitlement. The compile call
//! sends MIL to `aned` which runs the full MIL→MLIR→LLIR→ANECIR→HWX
//! pipeline and signs the program; after that every eval is
//! bind→encode→`execute_sync` on the hardware lane.
//!
//! ```text
//! let p = e5rt::Program::compile(mil_path, DeviceMask::ANE)?;
//! p.set_input_f16("x", &[f16s]);
//! p.execute()?;
//! let out = p.output_f16("z")?;
//! ```
//!
//! Call sequence recovered empirically (ane artifacts + probing); all
//! create entry points take the out-param FIRST except
//! `e5rt_e5_compiler_compile`, where the library out-param is last.

use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};

#[link(name = "dl")]
extern "C" {}
extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_NOW: i32 = 2;
const ESPRESSO: &str = "/System/Library/PrivateFrameworks/Espresso.framework/Espresso";

/// e5rt error code; 0 = success.
type Rc = i64;

#[derive(Debug)]
pub enum E5Error {
    LoadFailed,
    Missing(&'static str),
    Call(&'static str, i64),
    Io(std::io::Error),
    Parse(String),
}

impl std::fmt::Display for E5Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            E5Error::LoadFailed => write!(f, "Espresso.framework failed to load"),
            E5Error::Missing(s) => write!(f, "missing e5rt symbol {s}"),
            E5Error::Call(s, rc) => write!(f, "{s} → {rc}"),
            E5Error::Io(e) => write!(f, "{e}"),
            E5Error::Parse(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for E5Error {}
impl From<std::io::Error> for E5Error {
    fn from(e: std::io::Error) -> Self {
        E5Error::Io(e)
    }
}

/// Compute-device bitmask for `set_compute_device_types_mask`.
#[derive(Clone, Copy)]
pub enum DeviceMask {
    /// BNNS (CPU).
    Cpu = 0x1,
    /// MPSGraph (GPU).
    Gpu = 0x2,
    /// Neural Engine only.
    Ane = 0x4,
    /// Planner picks (prefers ANE).
    Auto = 0x7,
}

/// Compiler configuration: where `aned` stages its cache bundle and
/// whether a compile forces a fresh build or may reuse what is on disk.
pub struct CompileCfg {
    /// `e5rt_e5_compiler_config_options_set_cache_bundle_location` target.
    pub cache_dir: std::path::PathBuf,
    /// `e5rt_e5_compiler_options_set_force_recompilation`.
    pub force_recompile: bool,
    /// `e5rt_e5_compiler_options_set_enable_profiling` — bakes
    /// perf-stats descriptors into the compiled program.
    pub profiling: bool,
}

/// Replace every `constexpr_blockwise_shift_scale` /
/// `constexpr_lut_to_dense` definition in a MIL file with a func
/// input parameter of the dense fp16 type, host-dequantized via
/// `hwx::load_mil_weight_u16` into a `dense_<hash>.bin` sidecar plus
/// a `dense_<hash>.json` manifest ({name, offset, elems}). aned's
/// frontend rejects const operands in any spelling (BLOBFILE, inline
/// lists) but accepts weight inputs; callers fill those buffers from
/// `folded_weights`. Returns `Some((folded_mil, manifest))` when
/// anything folded. Dead operand BLOBFILE decls are dropped to a
/// fixpoint — aned rejects BLOBFILEs that don't resolve against the
/// folded MIL's directory even when unreferenced.
fn fold_constexpr_weights(
    mil: &Path,
    cache_dir: &Path,
) -> Result<Option<(PathBuf, PathBuf)>, E5Error> {
    let text = std::fs::read_to_string(mil)?;
    if !text.contains("constexpr_blockwise_shift_scale")
        && !text.contains("constexpr_lut_to_dense")
        && !text.contains("BLOBFILE")
    {
        return Ok(None);
    }
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in text.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    for &b in b"constexpr-fold-v11-revcancel6" {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let folded_path = cache_dir.join(format!("folded_{hash:016x}.mil"));
    let manifest_path = cache_dir.join(format!("dense_{hash:016x}.json"));
    if folded_path.exists() && manifest_path.exists() {
        return Ok(Some((folded_path, manifest_path)));
    }
    let mil_dir = mil.parent().unwrap_or(Path::new("."));
    fn word_count(hay: &str, needle: &str) -> usize {
        let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        hay.match_indices(needle)
            .filter(|&(i, _)| {
                let before_ok = i == 0 || !word(hay.as_bytes()[i - 1]);
                let after_ok = hay
                    .as_bytes()
                    .get(i + needle.len())
                    .map(|&c| !word(c))
                    .unwrap_or(true);
                before_ok && after_ok
            })
            .count()
    }
    let mut blob_cache: std::collections::HashMap<PathBuf, Vec<u8>> =
        std::collections::HashMap::new();
    let mut dense: Vec<u8> = Vec::new();
    let mut entries: Vec<serde_json::Value> = Vec::new();
    let mut params: Vec<String> = Vec::new();
    let mut out: Vec<String> = Vec::with_capacity(text.lines().count());
    let mut folded_any = false;
    for line in text.lines() {
        let is_cx = line.contains("= constexpr_blockwise_shift_scale(")
            || line.contains("= constexpr_lut_to_dense(");
        if !is_cx {
            // Plain fp16 BLOBFILE const decl: consumed const operands
            // are rejected by aned's frontend just like constexprs —
            // promote to an input param with copied dense bytes.
            // Unreferenced decls are dropped outright.
            if line.contains("BLOBFILE") && line.contains(" = const()") {
                let lhs = line.trim().split(" = ").next().unwrap_or("").trim();
                if let Some(sp) = lhs.rfind(' ') {
                    let (ty, name) = (&lhs[..sp], &lhs[sp + 1..]);
                    if ty.starts_with("tensor<fp16,") {
                        if word_count(&text, name) <= 1 {
                            folded_any = true;
                            continue;
                        }
                        let path_s = line
                            .split("string(\"")
                            .nth(1)
                            .and_then(|r| r.split('"').next())
                            .unwrap_or("");
                        let off: u64 = line
                            .split("offset = uint64(")
                            .nth(1)
                            .and_then(|r| r.split(')').next())
                            .and_then(|n| n.trim().parse().ok())
                            .unwrap_or(0);
                        let rel = path_s
                            .strip_prefix("@model_path/")
                            .unwrap_or(path_s);
                        let fpath = if rel.starts_with('/') {
                            PathBuf::from(rel)
                        } else {
                            mil_dir.join(rel)
                        };
                        let bytes = blob_cache
                            .entry(fpath.clone())
                            .or_insert_with(|| {
                                std::fs::read(&fpath).unwrap_or_default()
                            });
                        let dims: Vec<usize> = ty
                            .split('[')
                            .nth(1)
                            .and_then(|d| d.split(']').next())
                            .map(|d| {
                                d.split(',')
                                    .filter_map(|n| n.trim().parse().ok())
                                    .collect()
                            })
                            .unwrap_or_default();
                        let elems: usize = dims.iter().product::<usize>().max(1);
                        let lo = (off as usize).min(bytes.len());
                        let hi = (lo + elems * 2).min(bytes.len());
                        while dense.len() % 64 != 0 {
                            dense.push(0);
                        }
                        let doff = dense.len() as u64;
                        dense.extend_from_slice(&bytes[lo..hi]);
                        entries.push(serde_json::json!({
                            "name": name, "offset": doff, "elems": elems
                        }));
                        params.push(format!("{ty} {name}"));
                        folded_any = true;
                        continue;
                    }
                }
            }
            out.push(line.to_string());
            continue;
        }
        let lhs = line.trim().split(" = ").next().unwrap_or("").trim();
        let Some(sp) = lhs.rfind(' ') else {
            out.push(line.to_string());
            continue;
        };
        let (ty, name) = (&lhs[..sp], &lhs[sp + 1..]);
        let vals = crate::hwx::load_mil_weight_u16(&text, mil_dir, name)
            .map_err(|e| E5Error::Parse(format!("constexpr fold {name}: {e}")))?;
        while dense.len() % 64 != 0 {
            dense.push(0);
        }
        let off = dense.len() as u64;
        for v in &vals {
            dense.extend_from_slice(&v.to_le_bytes());
        }
        entries.push(serde_json::json!({
            "name": name, "offset": off, "elems": vals.len()
        }));
        params.push(format!("{ty} {name}"));
        folded_any = true;
    }
    if !folded_any {
        return Ok(None);
    }
    // Split oversized convs: aned's frontend rejects a single conv
    // whose output channels exceed ~16-32k (measured: 17408 ok,
    // 32768 rc11). Chunk cout at 16384 into twin convs + concat,
    // splitting the folded weight entry's byte range to match.
    {
        const CAP: usize = 16384;
        let mut split_out: Vec<String> = Vec::with_capacity(out.len());
        for line in out {
            let t = line.trim();
            let mut handled = false;
            if t.contains(" = conv(") {
                let lhs = t.split(" = ").next().unwrap_or("").trim();
                if let Some(sp) = lhs.rfind(' ') {
                    let (ty, rname) = (&lhs[..sp], &lhs[sp + 1..]);
                    let cout: usize = ty
                        .split('[')
                        .nth(1)
                        .and_then(|d| d.split(',').nth(1))
                        .and_then(|n| n.trim().parse().ok())
                        .unwrap_or(0);
                    let wname = t
                        .split("weight = ")
                        .nth(1)
                        .and_then(|r| r.split(',').next())
                        .map(|s| s.trim().to_string());
                    if cout > CAP {
                        let ei = wname.as_ref().and_then(|wn| {
                            entries.iter().position(|e| e["name"] == wn.as_str())
                        });
                        if let (Some(wn), Some(ei)) = (wname.clone(), ei) {
                            let wty = params.iter().find_map(|p| {
                                p.strip_suffix(&format!(" {wn}"))
                                    .map(|s| s.to_string())
                            });
                            let (wcout, cin): (usize, usize) = wty
                                .as_deref()
                                .and_then(|s| {
                                    let d = s.split('[').nth(1)?.split(']').next()?;
                                    let mut it = d.split(',').filter_map(|n| {
                                        n.trim().parse::<usize>().ok()
                                    });
                                    Some((it.next()?, it.next()?))
                                })
                                .unwrap_or((0, 0));
                            if wcout == cout && cin > 0 {
                                let indent: String =
                                    line.chars().take_while(|c| *c == ' ').collect();
                                let astart = t.find("conv(").unwrap() + 5;
                                let aend = t
                                    .find(")[name")
                                    .unwrap_or_else(|| t.rfind(')').unwrap_or(t.len()));
                                let args_s = t[astart..aend].to_string();
                                let base_off = entries[ei]["offset"]
                                    .as_u64()
                                    .unwrap_or(0) as usize;
                                let mut chunks: Vec<usize> = Vec::new();
                                let mut rem = cout;
                                while rem > 0 {
                                    chunks.push(rem.min(CAP));
                                    rem -= rem.min(CAP);
                                }
                                let mut parts: Vec<(usize, usize)> = Vec::new();
                                let mut pnames: Vec<String> = Vec::new();
                                for (i, c) in chunks.iter().enumerate() {
                                    let c = *c;
                                    let pn = format!("{wn}_p{i}");
                                    let pelems = c * cin;
                                    let poff = base_off + parts.iter().map(|p| p.1).sum::<usize>() * 2;
                                    entries.push(serde_json::json!({
                                        "name": pn, "offset": poff, "elems": pelems
                                    }));
                                    params.push(format!(
                                        "tensor<fp16, [{c}, {cin}, 1, 1]> {pn}"
                                    ));
                                    parts.push((pelems, pelems));
                                    pnames.push(format!("{rname}_p{i}"));
                                    let a = args_s.replace(
                                        &format!("weight = {wn}"),
                                        &format!("weight = {pn}"),
                                    );
                                    split_out.push(format!(
                                        "{indent}tensor<fp16, [1, {c}, 1, 1]> {rname}_p{i} = conv({a}[name = string(\"{rname}_p{i}\")];"
                                    ));
                                }
                                // retire the whole-weight entry (parts replace it)
                                entries.drain(ei..=ei);
                                params.retain(|p| {
                                    p.strip_suffix(&format!(" {wn}")).is_none()
                                });
                                split_out.push(format!(
                                    "{indent}int32 {rname}_cax = const()[val = int32(1)];"
                                ));
                                split_out.push(format!(
                                    "{indent}bool {rname}_cil = const()[val = bool(false)];"
                                ));
                                split_out.push(format!(
                                    "{indent}{ty} {rname} = concat(axis = {rname}_cax, interleave = {rname}_cil, values = ({}));",
                                    pnames.join(", ")
                                ));
                                handled = true;
                            }
                        }
                    }
                }
            }
            if !handled {
                split_out.push(line);
            }
        }
        out = split_out;
    }
    // Cancel reverse_sequence pairs: aned's frontend rejects the op,
    // and aneconvert emits it back-to-back (a layout flip around the
    // FFN conv) — double reverse over the same axes/lengths is the
    // identity, so alias the outer result to the inner input.
    {
        fn word_replace(s: &str, from: &str, to: &str) -> String {
            let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
            let mut out_s = String::with_capacity(s.len());
            let b = s.as_bytes();
            let mut i = 0;
            while i < s.len() {
                if s[i..].starts_with(from)
                    && (i == 0 || !word(b[i - 1]))
                    && b.get(i + from.len()).map(|&c| !word(c)).unwrap_or(true)
                {
                    out_s.push_str(to);
                    i += from.len();
                } else {
                    out_s.push(b[i] as char);
                    i += 1;
                }
            }
            out_s
        }
        let arg_get = |t: &str, k: &str| -> Option<String> {
            let pat = format!("{k} = ");
            let mut from = 0usize;
            while let Some(rel) = t[from..].find(&pat) {
                let i = from + rel;
                let boundary_ok = i == 0
                    || matches!(t.as_bytes()[i - 1], b' ' | b'(' | b',');
                if boundary_ok {
                    let rest = &t[i + pat.len()..];
                    return rest
                        .split(',')
                        .next()
                        .map(|s| {
                            s.trim()
                                .trim_end_matches([')', ';'])
                                .trim()
                                .to_string()
                        });
                }
                from = i + pat.len();
            }
            None
        };
        let mut alias: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        let mut rev_of: std::collections::HashMap<String, (String, String)> =
            std::collections::HashMap::new();
        let pass_text = out.join("\n");
        let mut new_out: Vec<String> = Vec::with_capacity(out.len());
        for line in out {
            let mut l = line.clone();
            for (a, v) in &alias {
                l = word_replace(&l, a, v);
            }
            if l.contains("= reverse_sequence(") {
                let lhs = l.trim().split(" = ").next().unwrap_or("").trim();
                let rname = lhs.rsplit(' ').next().unwrap_or("").to_string();
                let resolve = |nm: &str| -> String {
                    let pat = format!(" {nm} = const()[val = ");
                    for cl in text.lines() {
                        if let Some(idx) = cl.find(&pat) {
                            let v = &cl[idx + pat.len()..];
                            if let Some(inner) =
                                v.split('(').nth(1).and_then(|s| s.split(')').next())
                            {
                                return inner
                                    .trim()
                                    .trim_start_matches('[')
                                    .trim_end_matches(']')
                                    .trim()
                                    .to_string();
                            }
                        }
                    }
                    nm.to_string()
                };
                let key = format!(
                    "{}|{}|{}",
                    resolve(&arg_get(&l, "batch_axis").unwrap_or_default()),
                    resolve(&arg_get(&l, "seq_axis").unwrap_or_default()),
                    resolve(&arg_get(&l, "lengths").unwrap_or_default())
                );
                let xin = arg_get(&l, "x").unwrap_or_default();
                if let Some((inner, k2)) = rev_of.get(&xin) {
                    if *k2 == key {
                        alias.insert(rname.clone(), inner.clone());
                        // Drop the inner reverse too when its only use
                        // was this outer one (def + this use == 2 hits).
                        if word_count(&pass_text, &xin) <= 2 {
                            alias.insert(xin.clone(), inner.clone());
                            let defpat = format!(" {xin} = reverse_sequence(");
                            new_out.retain(|l| !l.contains(&defpat));
                        }
                        continue;
                    }
                }
                rev_of.insert(rname, (xin, key));
            }
            new_out.push(l);
        }
        out = new_out;
    }
    // Append the weight params to the func signature.
    for l in out.iter_mut() {
        if l.contains("func main<") {
            if let Some(open) = l.find('(') {
                if let Some(close) = l[open..].find(')') {
                    let at = open + close;
                    let add = params
                        .iter()
                        .map(|p| format!(", {p}"))
                        .collect::<String>();
                    l.insert_str(at, &add);
                }
            }
            break;
        }
    }
    // Drop unreferenced BLOBFILE const decls to a fixpoint: a decl whose
    // name occurs nowhere else in the text (word-boundary count == 1,
    // its own definition) is dead weight aned may still try to resolve.
    loop {
        let body = out.join("\n");
        let mut dropped = false;
        let mut next: Vec<String> = Vec::with_capacity(out.len());
        for l in out {
            let t = l.trim();
            let droppable = t.contains("BLOBFILE")
                && t.contains(" = const()")
                && t.split(" = ")
                    .next()
                    .and_then(|lhs| lhs.rsplit(' ').next())
                    .map(|nm| !nm.is_empty() && word_count(&body, nm) <= 1)
                    .unwrap_or(false);
            if droppable {
                dropped = true;
            } else {
                next.push(l);
            }
        }
        out = next;
        if !dropped {
            break;
        }
    }
    std::fs::create_dir_all(cache_dir)?;
    std::fs::write(
        cache_dir.join(format!("dense_{hash:016x}.bin")),
        &dense,
    )?;
    std::fs::write(
        &manifest_path,
        serde_json::json!(entries).to_string().as_bytes(),
    )?;
    std::fs::write(&folded_path, out.join("\n"))?;
    Ok(Some((folded_path, manifest_path)))
}

/// Host-dequantized weight buffers for a MIL file's folded constexprs:
/// `(input_name, fp16_le_bytes)` per weight, empty when the file has
/// no constexpr weights. Callers bind+fill these as input ports.
pub fn folded_weights(mil: &Path, cache_dir: &Path) -> Result<Vec<(String, Vec<u8>)>, E5Error> {
    let Some((_, manifest)) = fold_constexpr_weights(mil, cache_dir)? else {
        return Ok(Vec::new());
    };
    let entries: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest)?).map_err(|e| {
            E5Error::Parse(format!("fold manifest {}: {e}", manifest.display()))
        })?;
    let dense_path = manifest.with_extension("bin");
    let dense = std::fs::read(&dense_path)?;
    let mut out = Vec::new();
    for e in entries.as_array().cloned().unwrap_or_default() {
        let name = e["name"].as_str().unwrap_or_default().to_string();
        let off = e["offset"].as_u64().unwrap_or(0) as usize;
        let elems = e["elems"].as_u64().unwrap_or(0) as usize;
        let end = (off + elems * 2).min(dense.len());
        out.push((name, dense[off.min(dense.len())..end].to_vec()));
    }
    Ok(out)
}


impl Default for CompileCfg {
    fn default() -> Self {
        Self {
            cache_dir: std::env::temp_dir().join("e5_cache"),
            force_recompile: true,
            profiling: std::env::var_os("E5_PROFILE").is_some(),
        }
    }
}

macro_rules! e5sym {
    ($h:expr, $name:literal, ($($a:ty),*) -> $r:ty) => {{
        let c = CString::new($name).unwrap();
        let p = unsafe { dlsym($h, c.as_ptr()) };
        if p.is_null() {
            return Err(E5Error::Missing($name));
        }
        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) -> $r>(p) }
    }};
}

pub(crate) struct Api {
    cfg_create: unsafe extern "C" fn(*mut *mut c_void) -> Rc,
    cfg_set_cache: unsafe extern "C" fn(*mut c_void, *const c_char) -> Rc,
    comp_create_cfg: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> Rc,
    opts_create: unsafe extern "C" fn(*mut *mut c_void) -> Rc,
    opts_set_mask: unsafe extern "C" fn(*mut c_void, u64) -> Rc,
    opts_set_recomp: unsafe extern "C" fn(*mut c_void, i32) -> Rc,
    opts_set_segmenter: unsafe extern "C" fn(*mut c_void, *const c_char) -> Rc,
    opts_set_profiling: unsafe extern "C" fn(*mut c_void, i32) -> Rc,
    compile: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *mut *mut c_void) -> Rc,
    lib_num_fns: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    lib_fn_names: unsafe extern "C" fn(*mut c_void, u64, *mut *const c_char) -> Rc,
    lib_retain_fn: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
    op_opts_create: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> Rc,
    op_opts_set_name: unsafe extern "C" fn(*mut c_void, *const c_char) -> Rc,
    op_opts_set_intermed: unsafe extern "C" fn(*mut c_void, i32) -> Rc,
    op_create: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> Rc,
    op_in_port: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
    op_out_port: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
    op_inout_port: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
    op_num_inputs: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    op_input_names: unsafe extern "C" fn(*mut c_void, u64, *mut *const c_char) -> Rc,
    op_num_outputs: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    op_output_names: unsafe extern "C" fn(*mut c_void, u64, *mut *const c_char) -> Rc,
    op_num_inouts: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    op_inout_names: unsafe extern "C" fn(*mut c_void, u64, *mut *const c_char) -> Rc,
    port_tensor_desc: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Rc,
    td_num_elems: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    #[allow(dead_code)]
    td_size: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    td_release: unsafe extern "C" fn(*mut *mut c_void) -> Rc,
    #[allow(dead_code)]
    op_prepare: unsafe extern "C" fn(*mut c_void) -> Rc,
    port_bind: unsafe extern "C" fn(*mut c_void, *mut c_void) -> Rc,
    buf_alloc: unsafe extern "C" fn(*mut *mut c_void, u64, u32) -> Rc,
    buf_ptr: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> Rc,
    buf_size: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
    stream_create: unsafe extern "C" fn(*mut *mut c_void) -> Rc,
    stream_encode: unsafe extern "C" fn(*mut c_void, *mut c_void) -> Rc,
    stream_exec: unsafe extern "C" fn(*mut c_void) -> Rc,
}

impl Api {
    pub(crate) fn open() -> Result<Self, E5Error> {
        let path = CString::new(ESPRESSO).unwrap();
        let h = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
        if h.is_null() {
            return Err(E5Error::LoadFailed);
        }
        Ok(Api {
            cfg_create: e5sym!(h, "e5rt_e5_compiler_config_options_create", (*mut *mut c_void) -> Rc),
            cfg_set_cache: e5sym!(h, "e5rt_e5_compiler_config_options_set_cache_bundle_location", (*mut c_void, *const c_char) -> Rc),
            comp_create_cfg: e5sym!(h, "e5rt_e5_compiler_create_with_config", (*mut *mut c_void, *mut c_void) -> Rc),
            opts_create: e5sym!(h, "e5rt_e5_compiler_options_create", (*mut *mut c_void) -> Rc),
            opts_set_mask: e5sym!(h, "e5rt_e5_compiler_options_set_compute_device_types_mask", (*mut c_void, u64) -> Rc),
            opts_set_recomp: e5sym!(h, "e5rt_e5_compiler_options_set_force_recompilation", (*mut c_void, i32) -> Rc),
            opts_set_segmenter: e5sym!(h, "e5rt_e5_compiler_options_set_segmenter", (*mut c_void, *const c_char) -> Rc),
            opts_set_profiling: e5sym!(h, "e5rt_e5_compiler_options_set_enable_profiling", (*mut c_void, i32) -> Rc),
            compile: e5sym!(h, "e5rt_e5_compiler_compile", (*mut c_void, *const c_char, *mut c_void, *mut *mut c_void) -> Rc),
            lib_num_fns: e5sym!(h, "e5rt_program_library_get_num_functions", (*mut c_void, *mut u64) -> Rc),
            lib_fn_names: e5sym!(h, "e5rt_program_library_get_function_names", (*mut c_void, u64, *mut *const c_char) -> Rc),
            lib_retain_fn: e5sym!(h, "e5rt_program_library_retain_program_function", (*mut c_void, *const c_char, *mut *mut c_void) -> Rc),
            op_opts_create: e5sym!(h, "e5rt_precompiled_compute_op_create_options_create_with_program_function", (*mut *mut c_void, *mut c_void) -> Rc),
            op_opts_set_name: e5sym!(h, "e5rt_precompiled_compute_op_create_options_set_operation_name", (*mut c_void, *const c_char) -> Rc),
            op_opts_set_intermed: e5sym!(h, "e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers", (*mut c_void, i32) -> Rc),
            op_create: e5sym!(h, "e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options", (*mut *mut c_void, *mut c_void) -> Rc),
            op_in_port: e5sym!(h, "e5rt_execution_stream_operation_retain_input_port", (*mut c_void, *const c_char, *mut *mut c_void) -> Rc),
            op_out_port: e5sym!(h, "e5rt_execution_stream_operation_retain_output_port", (*mut c_void, *const c_char, *mut *mut c_void) -> Rc),
            op_inout_port: e5sym!(h, "e5rt_execution_stream_operation_retain_inout_port", (*mut c_void, *const c_char, *mut *mut c_void) -> Rc),
            op_num_inouts: e5sym!(h, "e5rt_execution_stream_operation_get_num_inouts", (*mut c_void, *mut u64) -> Rc),
            op_inout_names: e5sym!(h, "e5rt_execution_stream_operation_get_inout_names", (*mut c_void, u64, *mut *const c_char) -> Rc),
            op_num_inputs: e5sym!(h, "e5rt_execution_stream_operation_get_num_inputs", (*mut c_void, *mut u64) -> Rc),
            op_input_names: e5sym!(h, "e5rt_execution_stream_operation_get_input_names", (*mut c_void, u64, *mut *const c_char) -> Rc),
            op_num_outputs: e5sym!(h, "e5rt_execution_stream_operation_get_num_outputs", (*mut c_void, *mut u64) -> Rc),
            op_output_names: e5sym!(h, "e5rt_execution_stream_operation_get_output_names", (*mut c_void, u64, *mut *const c_char) -> Rc),
            port_tensor_desc: e5sym!(h, "e5rt_io_port_retain_tensor_desc", (*mut c_void, *mut *mut c_void) -> Rc),
            td_num_elems: e5sym!(h, "e5rt_tensor_desc_get_num_elements", (*mut c_void, *mut u64) -> Rc),
            td_size: e5sym!(h, "e5rt_tensor_desc_get_size", (*mut c_void, *mut u64) -> Rc),
            td_release: e5sym!(h, "e5rt_tensor_desc_release", (*mut *mut c_void) -> Rc),
            op_prepare: e5sym!(h, "e5rt_execution_stream_operation_prepare_op_for_encode", (*mut c_void) -> Rc),
            port_bind: e5sym!(h, "e5rt_io_port_bind_buffer_object", (*mut c_void, *mut c_void) -> Rc),
            buf_alloc: e5sym!(h, "e5rt_buffer_object_alloc", (*mut *mut c_void, u64, u32) -> Rc),
            buf_ptr: e5sym!(h, "e5rt_buffer_object_get_data_ptr", (*mut c_void, *mut *mut c_void) -> Rc),
            buf_size: e5sym!(h, "e5rt_buffer_object_get_size", (*mut c_void, *mut u64) -> Rc),
            stream_create: e5sym!(h, "e5rt_execution_stream_create", (*mut *mut c_void) -> Rc),
            stream_encode: e5sym!(h, "e5rt_execution_stream_encode_operation", (*mut c_void, *mut c_void) -> Rc),
            stream_exec: e5sym!(h, "e5rt_execution_stream_execute_sync", (*mut c_void) -> Rc),
        })
    }
}

impl Api {
    /// Retain an input/output/inout port on `op`.
    pub(crate) fn port(
        &self,
        op: *mut c_void,
        kind: PortKind,
        name: &str,
    ) -> Result<*mut c_void, E5Error> {
        let f = match kind {
            PortKind::In => self.op_in_port,
            PortKind::Out => self.op_out_port,
            PortKind::InOut => self.op_inout_port,
        };
        let mut p = std::ptr::null_mut();
        check(unsafe { f(op, cstr(name).as_ptr(), &mut p) }, "retain_port")?;
        Ok(p)
    }

    /// Port names by kind.
    pub(crate) fn port_names(&self, op: *mut c_void, kind: PortKind) -> Vec<String> {
        let (num, get) = match kind {
            PortKind::In => (self.op_num_inputs, self.op_input_names),
            PortKind::Out => (self.op_num_outputs, self.op_output_names),
            PortKind::InOut => (self.op_num_inouts, self.op_inout_names),
        };
        unsafe {
            let mut n = 0u64;
            if num(op, &mut n) != 0 || n == 0 {
                return vec![];
            }
            let mut ptrs = vec![std::ptr::null::<c_char>(); n as usize];
            if get(op, n, ptrs.as_mut_ptr()) != 0 {
                return vec![];
            }
            ptrs.iter()
                .filter(|p| !p.is_null())
                .map(|p| std::ffi::CStr::from_ptr(*p).to_string_lossy().into_owned())
                .collect()
        }
    }

    /// Element count for a port's tensor descriptor.
    pub(crate) fn port_elems(&self, port: *mut c_void) -> u64 {
        unsafe {
            let mut td = std::ptr::null_mut();
            if (self.port_tensor_desc)(port, &mut td) != 0 || td.is_null() {
                return 0;
            }
            let mut elems = 0u64;
            let _ = (self.td_num_elems)(td, &mut elems);
            let _ = (self.td_release)(&mut td);
            elems
        }
    }

    /// Allocate a CPU-type buffer of `bytes`.
    pub(crate) fn buf(&self, bytes: u64) -> Result<*mut c_void, E5Error> {
        let mut b = std::ptr::null_mut();
        check(
            unsafe { (self.buf_alloc)(&mut b, bytes, 0) },
            "buffer_object_alloc",
        )?;
        Ok(b)
    }

    /// Bind `buf` to `port`.
    pub(crate) fn bind(&self, port: *mut c_void, buf: *mut c_void) -> Result<(), E5Error> {
        check(unsafe { (self.port_bind)(port, buf) }, "io_port_bind")
    }

    /// Host data pointer for a buffer.
    pub(crate) fn ptr(&self, buf: *mut c_void) -> Result<*mut u16, E5Error> {
        let mut p = std::ptr::null_mut();
        check(
            unsafe { (self.buf_ptr)(buf, &mut p) },
            "buffer_get_data_ptr",
        )?;
        Ok(p as *mut u16)
    }

    /// New execution stream.
    pub(crate) fn stream(&self) -> Result<*mut c_void, E5Error> {
        let mut s = std::ptr::null_mut();
        check(unsafe { (self.stream_create)(&mut s) }, "stream_create")?;
        Ok(s)
    }

    pub(crate) fn encode(&self, stream: *mut c_void, op: *mut c_void) -> Result<(), E5Error> {
        check(
            unsafe { (self.stream_encode)(stream, op) },
            "encode_operation",
        )
    }

    pub(crate) fn exec(&self, stream: *mut c_void) -> Result<(), E5Error> {
        check(unsafe { (self.stream_exec)(stream) }, "execute_sync")
    }
}

/// Which of an op's three port families.
#[derive(Clone, Copy)]
pub(crate) enum PortKind {
    In,
    Out,
    InOut,
}

fn check(rc: Rc, what: &'static str) -> Result<(), E5Error> {
    if rc == 0 {
        Ok(())
    } else {
        Err(E5Error::Call(what, rc))
    }
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// A bound port: retained IOPort + its backing BufferObject.
struct Bound {
    #[allow(dead_code)]
    port: *mut c_void,
    buf: *mut c_void,
    bytes: u64,
}

/// Every port the op declares, with element counts from its own
/// tensor descriptors.
#[derive(Debug, Default)]
pub struct PortMap {
    pub inputs: Vec<(String, u64)>,
    pub inouts: Vec<(String, u64)>,
    pub outputs: Vec<(String, u64)>,
}

/// A compiled, bound, encoded program — compile once, eval many.
pub struct Program {
    api: Api,
    stream: *mut c_void,
    inputs: Vec<(String, Bound)>,
    /// InOut (state) ports — readable and writable, resident across calls.
    pub inouts: Vec<String>,
    inout_bounds: Vec<(String, Bound)>,
    outputs: Vec<(String, Bound)>,
    /// Function names exported by the compiled library.
    pub functions: Vec<String>,
}

impl Program {
    /// Compile `mil` (path to a `.mil` text file, or `.mlmodelc`) through
    /// `aned` for the given device, then build the bound op + stream.
    ///
    /// `inputs`/`inouts`/`outputs`: `(port_name, n_elems)` fp16 ports to
    /// bind. Stateful models: `state<>` params are *inout* ports —
    /// read and written in place by the engine across calls.
    /// Compile `mil` for `mask` and return (op, function_names) on `api`.
    pub(crate) fn make_op_on(
        api: &Api,
        mil: &Path,
        mask: DeviceMask,
    ) -> Result<(*mut c_void, Vec<String>), E5Error> {
        Self::make_op_on_cfg(api, mil, mask, &CompileCfg::default())
    }

    /// Like `make_op_on` but with explicit cache location / recompilation.
    pub(crate) fn make_op_on_cfg(
        api: &Api,
        mil: &Path,
        mask: DeviceMask,
        cc: &CompileCfg,
    ) -> Result<(*mut c_void, Vec<String>), E5Error> {
        // aned's MIL frontend rejects `constexpr_*` dequant ops (the
        // coremlc pre-lowering spelling) — const-fold them host-side
        // into dense fp16 BLOBFILEs before handing the text over.
        let folded = fold_constexpr_weights(mil, &cc.cache_dir)?;
        let mil: &Path = folded.as_ref().map(|(p, _)| p.as_path()).unwrap_or(mil);
        unsafe {
            let mut cfg = std::ptr::null_mut();
            check((api.cfg_create)(&mut cfg), "config_options_create")?;
            let _ = std::fs::create_dir_all(&cc.cache_dir);
            let cache = cstr(&cc.cache_dir.to_string_lossy());
            check(
                (api.cfg_set_cache)(cfg, cache.as_ptr()),
                "set_cache_bundle_location",
            )?;
            let mut comp = std::ptr::null_mut();
            check((api.comp_create_cfg)(&mut comp, cfg), "e5_compiler_create")?;

            let mut opts = std::ptr::null_mut();
            check((api.opts_create)(&mut opts), "compiler_options_create")?;
            check(
                (api.opts_set_mask)(opts, mask as u64),
                "set_compute_device_types_mask",
            )?;
            check(
                (api.opts_set_recomp)(opts, cc.force_recompile as i32),
                "set_force_recompilation",
            )?;
            let segmenter = std::env::var("E5_SEGMENTER").unwrap_or_else(|_| "graph".into());
            check(
                (api.opts_set_segmenter)(opts, cstr(&segmenter).as_ptr()),
                "set_segmenter",
            )?;
            if cc.profiling {
                check((api.opts_set_profiling)(opts, 1), "set_enable_profiling")?;
            }

            let mil_c = cstr(&mil.to_string_lossy());
            let mut lib = std::ptr::null_mut();
            check(
                (api.compile)(comp, mil_c.as_ptr(), opts, &mut lib),
                "e5_compiler_compile",
            )?;
            Self::make_op_from_lib(api, lib)
        }
    }

    /// Turn an already-created program library into a bound op: enumerate
    /// functions, retain `main`, build the precompiled compute op.
    fn make_op_from_lib(
        api: &Api,
        lib: *mut c_void,
    ) -> Result<(*mut c_void, Vec<String>), E5Error> {
        unsafe {
            // Enumerate exported functions (diagnostics).
            let mut n = 0u64;
            let _ = (api.lib_num_fns)(lib, &mut n);
            let mut names = vec![std::ptr::null::<c_char>(); n as usize];
            let functions = if n > 0 && (api.lib_fn_names)(lib, n, names.as_mut_ptr()) == 0 {
                names
                    .iter()
                    .filter(|p| !p.is_null())
                    .map(|p| std::ffi::CStr::from_ptr(*p).to_string_lossy().into_owned())
                    .collect()
            } else {
                vec![]
            };

            let mut func = std::ptr::null_mut();
            check(
                (api.lib_retain_fn)(lib, cstr("main").as_ptr(), &mut func),
                "retain_program_function(main)",
            )?;
            let mut oo = std::ptr::null_mut();
            check((api.op_opts_create)(&mut oo, func), "op_create_options")?;
            check(
                (api.op_opts_set_name)(oo, cstr("main").as_ptr()),
                "op_set_name",
            )?;
            check(
                (api.op_opts_set_intermed)(oo, 1),
                "op_set_intermediate_buffers",
            )?;
            let mut op = std::ptr::null_mut();
            check((api.op_create)(&mut op, oo), "op_create")?;
            Ok((op, functions))
        }
    }

    fn bind_ports(
        api: &Api,
        op: *mut c_void,
        port_fn: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
        names: &[(String, u64)],
    ) -> Result<Vec<(String, Bound)>, E5Error> {
        names
            .iter()
            .map(|(n, e)| {
                let mut port = std::ptr::null_mut();
                check(
                    unsafe { port_fn(op, cstr(n).as_ptr(), &mut port) },
                    "retain_port",
                )?;
                let mut buf = std::ptr::null_mut();
                let bytes = e * 2;
                check(
                    unsafe { (api.buf_alloc)(&mut buf, bytes, 0) },
                    "buffer_object_alloc",
                )?;
                check(unsafe { (api.port_bind)(port, buf) }, "io_port_bind")?;
                Ok((n.clone(), Bound { port, buf, bytes }))
            })
            .collect()
    }

    /// Names/sizes for every port the op declares, discovered from the
    /// op's own descriptors — no caller-supplied port list needed.
    fn port_map(op: *mut c_void, api: &Api) -> PortMap {
        let names = |num: unsafe extern "C" fn(*mut c_void, *mut u64) -> Rc,
                     get: unsafe extern "C" fn(*mut c_void, u64, *mut *const c_char) -> Rc|
         -> Vec<String> {
            unsafe {
                let mut n = 0u64;
                if num(op, &mut n) != 0 || n == 0 {
                    return vec![];
                }
                let mut ptrs = vec![std::ptr::null::<c_char>(); n as usize];
                if get(op, n, ptrs.as_mut_ptr()) != 0 {
                    return vec![];
                }
                ptrs.iter()
                    .filter(|p| !p.is_null())
                    .map(|p| std::ffi::CStr::from_ptr(*p).to_string_lossy().into_owned())
                    .collect()
            }
        };
        let size_of =
            |port_fn: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Rc,
             name: &str|
             -> u64 {
                unsafe {
                    let mut port = std::ptr::null_mut();
                    if port_fn(op, cstr(name).as_ptr(), &mut port) != 0 || port.is_null() {
                        return 0;
                    }
                    let mut td = std::ptr::null_mut();
                    if (api.port_tensor_desc)(port, &mut td) != 0 || td.is_null() {
                        return 0;
                    }
                    let mut elems = 0u64;
                    let _ = (api.td_num_elems)(td, &mut elems);
                    let _ = (api.td_release)(&mut td);
                    elems
                }
            };
        let inputs = names(api.op_num_inputs, api.op_input_names);
        let outputs = names(api.op_num_outputs, api.op_output_names);
        let inouts = names(api.op_num_inouts, api.op_inout_names);
        PortMap {
            inputs: inputs
                .iter()
                .map(|n| (n.clone(), size_of(api.op_in_port, n)))
                .collect(),
            outputs: outputs
                .iter()
                .map(|n| (n.clone(), size_of(api.op_out_port, n)))
                .collect(),
            inouts: inouts
                .iter()
                .map(|n| (n.clone(), size_of(api.op_inout_port, n)))
                .collect(),
        }
    }

    /// Compile + self-configuring bind: port names and element counts
    /// are read back from the op's tensor descriptors.
    pub fn compile_auto(mil: &Path, mask: DeviceMask) -> Result<(Self, PortMap), E5Error> {
        Self::compile_auto_cfg(mil, mask, &CompileCfg::default())
    }

    /// `compile_auto` with explicit cache location / recompilation control.
    pub fn compile_auto_cfg(
        mil: &Path,
        mask: DeviceMask,
        cc: &CompileCfg,
    ) -> Result<(Self, PortMap), E5Error> {
        let api = Api::open()?;
        let (op, functions) = Self::make_op_on_cfg(&api, mil, mask, cc)?;
        let map = Self::port_map(op, &api);
        let ins = Self::bind_ports(&api, op, api.op_in_port, &map.inputs)?;
        // Folded constexpr weights ride in as input buffers — fill them.
        for (wname, bytes) in folded_weights(mil, &cc.cache_dir)? {
            if let Some((_, bound)) = ins.iter().find(|(n, _)| n == &wname) {
                if (bytes.len() as u64) <= bound.bytes {
                    let mut ptr: *mut c_void = std::ptr::null_mut();
                    check(
                        unsafe { (api.buf_ptr)(bound.buf, &mut ptr) },
                        "buffer_ptr(weights)",
                    )?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            ptr as *mut u8,
                            bytes.len(),
                        );
                    }
                }
            }
        }
        let inouts = Self::bind_ports(&api, op, api.op_inout_port, &map.inouts)?;
        let outs = Self::bind_ports(&api, op, api.op_out_port, &map.outputs)?;
        unsafe {
            let mut stream = std::ptr::null_mut();
            check((api.stream_create)(&mut stream), "stream_create")?;
            check((api.stream_encode)(stream, op), "encode_operation")?;
            Ok((
                Program {
                    api,
                    stream,
                    inputs: ins,
                    inouts: inouts.iter().map(|(n, _)| n.clone()).collect(),
                    inout_bounds: inouts,
                    outputs: outs,
                    functions,
                },
                map,
            ))
        }
    }

    pub fn compile(
        mil: &Path,
        mask: DeviceMask,
        inputs: &[(&str, u64)],
        outputs: &[(&str, u64)],
        inouts: &[(&str, u64)],
    ) -> Result<Self, E5Error> {
        Self::compile_cfg(mil, mask, inputs, outputs, inouts, &CompileCfg::default())
    }

    /// `compile` with explicit cache location / recompilation control.
    pub fn compile_cfg(
        mil: &Path,
        mask: DeviceMask,
        inputs: &[(&str, u64)],
        outputs: &[(&str, u64)],
        inouts: &[(&str, u64)],
        cc: &CompileCfg,
    ) -> Result<Self, E5Error> {
        let api = Api::open()?;
        let (op, functions) = Self::make_op_on_cfg(&api, mil, mask, cc)?;
        unsafe {
            let ins = Self::bind_ports(
                &api,
                op,
                api.op_in_port,
                &inputs
                    .iter()
                    .map(|(n, e)| (n.to_string(), *e))
                    .collect::<Vec<_>>(),
            )?;
            let inouts = Self::bind_ports(
                &api,
                op,
                api.op_inout_port,
                &inouts
                    .iter()
                    .map(|(n, e)| (n.to_string(), *e))
                    .collect::<Vec<_>>(),
            )?;
            let outs = Self::bind_ports(
                &api,
                op,
                api.op_out_port,
                &outputs
                    .iter()
                    .map(|(n, e)| (n.to_string(), *e))
                    .collect::<Vec<_>>(),
            )?;

            let mut stream = std::ptr::null_mut();
            check((api.stream_create)(&mut stream), "stream_create")?;
            check((api.stream_encode)(stream, op), "encode_operation")?;
            Ok(Program {
                api,
                stream,
                inputs: ins,
                inouts: inouts.iter().map(|(n, _)| n.clone()).collect(),
                inout_bounds: inouts,
                outputs: outs,
                functions,
            })
        }
    }

    fn data_ptr(&self, b: &Bound) -> Result<*mut u16, E5Error> {
        let mut p = std::ptr::null_mut();
        check(
            unsafe { (self.api.buf_ptr)(b.buf, &mut p) },
            "buffer_get_data_ptr",
        )?;
        Ok(p as *mut u16)
    }

    /// Write fp16 (as raw `u16` half-bits) into a bound input port.
    pub fn set_input_f16(&self, name: &str, data: &[u16]) -> Result<(), E5Error> {
        let b = self
            .inputs
            .iter()
            .chain(self.inout_bounds.iter())
            .find(|(n, _)| n == name)
            .map(|(_, b)| b)
            .ok_or(E5Error::Call("set_input: no such port", -1))?;
        if data.len() as u64 * 2 > b.bytes {
            return Err(E5Error::Call("set_input: overflow", -1));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.data_ptr(b)?, data.len()) };
        Ok(())
    }

    /// Read fp16 bits from a bound output port.
    pub fn output_f16(&self, name: &str) -> Result<Vec<u16>, E5Error> {
        let b = self
            .outputs
            .iter()
            .chain(self.inout_bounds.iter())
            .find(|(n, _)| n == name)
            .map(|(_, b)| b)
            .ok_or(E5Error::Call("output: no such port", -1))?;
        let mut n = 0u64;
        unsafe { (self.api.buf_size)(b.buf, &mut n) };
        let p = self.data_ptr(b)?;
        Ok(unsafe { std::slice::from_raw_parts(p, (n / 2) as usize) }.to_vec())
    }

    /// Run the encoded stream synchronously on the hardware lane.
    pub fn execute(&self) -> Result<(), E5Error> {
        check(
            unsafe { (self.api.stream_exec)(self.stream) },
            "execute_sync",
        )
    }
}

unsafe impl Send for Program {}
unsafe impl Sync for Program {}
