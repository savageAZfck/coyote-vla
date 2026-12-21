//! ane_hwx_runner.rs — bare HWX ANE policy compiler + zero-allocation runner.
//!
//! At startup the typed `.cy` policy is typechecked, lowered to MIL, emitted
//! to a single precompiled HWX Mach-O by `mil_infer::hwx::emit_from_mil`, and
//! loaded through `_ANEModel` / `_ANEClient` with wired IOSurface buffers.
//! The hot tick loop never constructs Rust `Vec`s: the `_ANERequest` and
//! options dictionary are built once, and each inference only writes the
//! input surface and reads the output surface.

use half::f16;
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{fence, Ordering};

use crate::gpu_emit;
use crate::gpu_rt;

type Id = *mut c_void;
type Sel = *mut c_void;

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_NOW: i32 = 2;
const ANE_FW: &str =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
const IOSURFACE_FW: &str = "/System/Library/Frameworks/IOSurface.framework/IOSurface";
const FOUNDATION_FW: &str = "/System/Library/Frameworks/Foundation.framework/Foundation";
const COREFOUNDATION_FW: &str =
    "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";

macro_rules! msg {
    (($($t:ty),*) -> $r:ty) => {
        std::mem::transmute::<usize, unsafe extern "C" fn(Id, Sel $(, $t)*) -> $r>(
            objc_msgSend as *const () as usize,
        )
    };
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("CString")
}

fn selp(name: &str) -> Sel {
    unsafe { sel_registerName(cstr(name).as_ptr()) }
}

fn dlopen_checked(path: &str) -> Result<*mut c_void, String> {
    let h = unsafe { dlopen(cstr(path).as_ptr(), RTLD_NOW) };
    if h.is_null() {
        Err(format!("dlopen failed: {path}"))
    } else {
        Ok(h)
    }
}

struct Objc {
    ane_model: Id,
    ane_client: Id,
    ane_request: Id,
    ane_surf: Id,
    ns_string: Id,
    ns_url: Id,
    ns_array: Id,
    ns_number: Id,
    ns_dict: Id,
    sel_shared: Sel,
    sel_model_at: Sel,
    sel_url: Sel,
    sel_string: Sel,
    sel_num: Sel,
    sel_array: Sel,
    sel_dict: Sel,
    sel_empty_dict: Sel,
    sel_value: Sel,
    sel_obj_at: Sel,
    sel_count: Sel,
    sel_u64: Sel,
    sel_retain: Sel,
    sel_release: Sel,
    sel_surf: Sel,
    sel_wrap_surf: Sel,
    sel_load_model: Sel,
    sel_unload_model: Sel,
    sel_purge_model: Sel,
    sel_request: Sel,
    sel_validate: Sel,
}

impl Objc {
    fn open() -> Result<Self, String> {
        for fw in [FOUNDATION_FW, IOSURFACE_FW, ANE_FW] {
            dlopen_checked(fw)?;
        }
        let cls = |n: &str| -> Result<Id, String> {
            let c = unsafe { objc_getClass(cstr(n).as_ptr()) };
            if c.is_null() {
                Err(format!("ObjC class {n} not found"))
            } else {
                Ok(c)
            }
        };
        Ok(Objc {
            ane_model: cls("_ANEModel")?,
            ane_client: cls("_ANEClient")?,
            ane_request: cls("_ANERequest")?,
            ane_surf: cls("_ANEIOSurfaceObject")?,
            ns_string: cls("NSString")?,
            ns_url: cls("NSURL")?,
            ns_array: cls("NSArray")?,
            ns_number: cls("NSNumber")?,
            ns_dict: cls("NSDictionary")?,
            sel_shared: selp("sharedConnection"),
            sel_model_at: selp("modelAtURL:key:"),
            sel_url: selp("fileURLWithPath:"),
            sel_string: selp("stringWithUTF8String:"),
            sel_num: selp("numberWithUnsignedLongLong:"),
            sel_array: selp("arrayWithObjects:count:"),
            sel_dict: selp("dictionaryWithObjects:forKeys:count:"),
            sel_empty_dict: selp("dictionary"),
            sel_value: selp("valueForKey:"),
            sel_obj_at: selp("objectAtIndex:"),
            sel_count: selp("count"),
            sel_u64: selp("unsignedLongLongValue"),
            sel_retain: selp("retain"),
            sel_release: selp("release"),
            sel_surf: selp("createIOSurfaceWithWidth:pixel_size:height:"),
            sel_wrap_surf: selp("objectWithIOSurface:"),
            sel_load_model: selp("loadModel:options:qos:error:"),
            sel_unload_model: selp("unloadModel:options:qos:error:"),
            sel_purge_model: selp("purgeCompiledModel:"),
            sel_request: selp(
                "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:",
            ),
            sel_validate: selp("validate"),
        })
    }

    fn ns_string(&self, s: &str) -> Id {
        unsafe {
            msg!((*const c_char) -> Id)(
                self.ns_string,
                self.sel_string,
                cstr(s).as_ptr(),
            )
        }
    }

    fn ns_url(&self, path: &Path) -> Id {
        unsafe {
            let f = msg!((Id) -> Id);
            f(
                self.ns_url,
                self.sel_url,
                self.ns_string(&path.to_string_lossy()),
            )
        }
    }

    fn ns_int(&self, v: u64) -> Id {
        unsafe { msg!((u64) -> Id)(self.ns_number, self.sel_num, v) }
    }

    fn ns_arr(&self, objs: &[Id]) -> Id {
        unsafe {
            msg!((*const Id, usize) -> Id)(
                self.ns_array,
                self.sel_array,
                objs.as_ptr(),
                objs.len(),
            )
        }
    }

    fn empty_dict(&self) -> Id {
        unsafe { msg!(() -> Id)(self.ns_dict, self.sel_empty_dict) }
    }

    fn dict_get(&self, dict: Id, key: &str) -> Id {
        if dict.is_null() {
            return ptr::null_mut();
        }
        unsafe { msg!((Id) -> Id)(dict, self.sel_value, self.ns_string(key)) }
    }

    fn arr_at(&self, arr: Id, i: usize) -> Id {
        if arr.is_null() {
            return ptr::null_mut();
        }
        unsafe { msg!((usize) -> Id)(arr, self.sel_obj_at, i) }
    }

    fn arr_count(&self, arr: Id) -> usize {
        if arr.is_null() {
            0
        } else {
            unsafe { msg!(() -> usize)(arr, self.sel_count) }
        }
    }

    fn num(&self, n: Id) -> u64 {
        if n.is_null() {
            0
        } else {
            unsafe { msg!(() -> u64)(n, self.sel_u64) }
        }
    }

    fn retain(&self, o: Id) {
        if !o.is_null() {
            unsafe {
                msg!(() -> Id)(o, self.sel_retain);
            }
        }
    }

    fn release(&self, o: Id) {
        if !o.is_null() {
            unsafe {
                msg!(() -> ())(o, self.sel_release);
            }
        }
    }
}

struct IoApi {
    get_base: unsafe extern "C" fn(Id) -> *mut c_void,
    alloc_size: unsafe extern "C" fn(Id) -> usize,
    cf_release: unsafe extern "C" fn(Id),
}

impl IoApi {
    fn open() -> Result<Self, String> {
        let hi = dlopen_checked(IOSURFACE_FW)?;
        let hc = dlopen_checked(COREFOUNDATION_FW)?;
        let sym = |h: *mut c_void, n: &'static str| -> Result<*mut c_void, String> {
            let p = unsafe { dlsym(h, cstr(n).as_ptr()) };
            if p.is_null() {
                Err(format!("symbol {n} missing"))
            } else {
                Ok(p)
            }
        };
        Ok(IoApi {
            get_base: unsafe {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id) -> *mut c_void>(
                    sym(hi, "IOSurfaceGetBaseAddress")?,
                )
            },
            alloc_size: unsafe {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id) -> usize>(sym(
                    hi,
                    "IOSurfaceGetAllocSize",
                )?)
            },
            cf_release: unsafe {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id)>(
                    sym(hc, "CFRelease")?,
                )
            },
        })
    }
}

fn u64v(o: Id, name: &str) -> u64 {
    unsafe {
        let ns = objc_getClass(cstr("NSString").as_ptr());
        let k = msg!((*const c_char) -> Id)(
            ns,
            selp("stringWithUTF8String:"),
            cstr(name).as_ptr(),
        );
        let v = msg!((Id) -> Id)(o, selp("valueForKey:"), k);
        if v.is_null() {
            0
        } else {
            msg!(() -> u64)(v, selp("unsignedLongLongValue"))
        }
    }
}

fn err_desc(err: Id) -> String {
    if err.is_null() {
        return "unknown".into();
    }
    unsafe {
        let d = msg!(() -> Id)(err, selp("localizedDescription"));
        if d.is_null() {
            return "NSError".into();
        }
        let p = msg!(() -> *const c_char)(d, selp("UTF8String"));
        if p.is_null() {
            "NSError".into()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TensorDesc {
    n: u64,
    k: u64,
    h: u64,
    w: u64,
    plane_stride: u64,
    row_stride: u64,
    batch_stride: u64,
    depth_stride: u64,
    elem: u64,
}

impl TensorDesc {
    fn offset(&self, b: u64, d: u64, c: u64, h: u64, w: u64) -> usize {
        (b * self.batch_stride
            + d * self.depth_stride
            + c * self.plane_stride
            + h * self.row_stride
            + w * self.elem) as usize
    }

    fn linear_offset(&self, i: u64) -> usize {
        if self.k > 1 {
            self.offset(0, 0, i, 0, 0)
        } else if self.n > 1 {
            self.offset(i, 0, 0, 0, 0)
        } else if self.h > 1 {
            self.offset(0, 0, 0, i, 0)
        } else {
            self.offset(0, 0, 0, 0, i)
        }
    }

    fn bytes(&self) -> usize {
        let span = self
            .batch_stride
            .max(self.depth_stride * self.n.max(1))
            .max(self.plane_stride * self.k.max(1))
            .max(self.row_stride * self.h.max(1))
            .max(self.elem * self.w.max(1));
        span.max(16384) as usize
    }
}

fn parse_attrs(objc: &Objc, model: Id) -> (Vec<TensorDesc>, Vec<TensorDesc>) {
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    unsafe {
        let attrs = msg!((Id) -> Id)(model, objc.sel_value, objc.ns_string("modelAttributes"));
        if attrs.is_null() {
            return (ins, outs);
        }
        let nsl = objc.dict_get(attrs, "NetworkStatusList");
        let first = objc.arr_at(nsl, 0);
        let parse = |key: &str| -> Vec<TensorDesc> {
            let list = objc.dict_get(first, key);
            let n = objc.arr_count(list);
            (0..n)
                .map(|i| {
                    let d = objc.arr_at(list, i);
                    let g = |k: &str| objc.num(objc.dict_get(d, k));
                    TensorDesc {
                        n: g("Batches"),
                        k: g("Channels"),
                        h: g("Height"),
                        w: g("Width"),
                        plane_stride: g("PlaneStride"),
                        row_stride: g("RowStride"),
                        batch_stride: g("BatchStride"),
                        depth_stride: g("DepthStride"),
                        elem: 2,
                    }
                })
                .collect()
        };
        ins = parse("LiveInputList");
        outs = parse("LiveOutputList");
    }
    (ins, outs)
}

/// Minimal zero-heap-allocation wrapper around one precompiled ANE program.
pub struct AneHwxRunner {
    objc: Objc,
    io: IoApi,
    model: Id,
    client: Id,
    request: Id,
    eval_opts: Id,
    input_surf: Id,
    input_wrap: Id,
    output_surf: Id,
    output_wrap: Id,
    input_base: *mut u8,
    output_base: *mut u8,
    input_offsets: [usize; 96],
    output_offsets: [usize; 64],
    sel_eval: Sel,
    pub eval_count: u64,
}

impl AneHwxRunner {
    pub fn load_precompiled(macho: &Path) -> Result<Self, String> {
        let objc = Objc::open()?;
        let io = IoApi::open()?;
        let pool = unsafe { objc_autoreleasePoolPush() };
        let r = Self::load_inner(objc, io, macho);
        unsafe { objc_autoreleasePoolPop(pool) };
        r
    }

    fn load_inner(objc: Objc, io: IoApi, macho: &Path) -> Result<Self, String> {
        unsafe {
            let url = objc.ns_url(macho);
            let key = objc.ns_string("probe");
            let model = msg!((Id, Id) -> Id)(objc.ane_model, objc.sel_model_at, url, key);
            if model.is_null() {
                return Err("_ANEModel modelAtURL: returned nil".into());
            }
            objc.retain(model);

            let client = msg!(() -> Id)(objc.ane_client, objc.sel_shared);
            if client.is_null() {
                objc.release(model);
                return Err("_ANEClient sharedConnection nil".into());
            }
            objc.retain(client);

            let keys = [
                objc.ns_string("kANEFModelType"),
                objc.ns_string("kANEFPerformanceStatsMask"),
                objc.ns_string("kANEFModelLoadPerformanceStats"),
            ];
            let vals = [
                objc.ns_string("kANEFModelPreCompiled"),
                objc.ns_int(0x7f),
                objc.ns_int(1),
            ];
            let load_opts = msg!((*const Id, *const Id, usize) -> Id)(
                objc.ns_dict,
                objc.sel_dict,
                vals.as_ptr(),
                keys.as_ptr(),
                keys.len(),
            );
            let mut err: Id = ptr::null_mut();
            let ok = msg!((Id, Id, u64, *mut Id) -> bool)(
                client,
                objc.sel_load_model,
                model,
                load_opts,
                0u64,
                &mut err,
            );
            if !ok {
                let e = err_desc(err);
                objc.release(client);
                objc.release(model);
                return Err(format!("loadModel failed: {e}"));
            }

            let num_inputs = u64v(model, "numInputs");
            let num_outputs = u64v(model, "numOutputs");
            if num_inputs != 1 || num_outputs != 1 {
                objc.release(client);
                objc.release(model);
                return Err(format!(
                    "VLA policy expects 1 input and 1 output, aned reports {num_inputs}/{num_outputs}"
                ));
            }
            let (in_descs, out_descs) = parse_attrs(&objc, model);
            let in_desc = *in_descs
                .first()
                .ok_or_else(|| "aned reported no input descriptor".to_string())?;
            let out_desc = *out_descs
                .first()
                .ok_or_else(|| "aned reported no output descriptor".to_string())?;

            let mk_surface = |bytes: usize| -> Result<(Id, Id, *mut u8, usize), String> {
                let surf = msg!((usize, usize, usize) -> Id)(
                    objc.ane_surf,
                    objc.sel_surf,
                    bytes / 2,
                    2usize,
                    1usize,
                );
                if surf.is_null() {
                    return Err(format!("createIOSurfaceWithWidth failed ({bytes} bytes)"));
                }
                let wrap = msg!((Id) -> Id)(objc.ane_surf, objc.sel_wrap_surf, surf);
                if wrap.is_null() {
                    (io.cf_release)(surf);
                    return Err("objectWithIOSurface: returned nil".into());
                }
                objc.retain(wrap);
                let base = (io.get_base)(surf) as *mut u8;
                let len = (io.alloc_size)(surf);
                if base.is_null() || len == 0 {
                    objc.release(wrap);
                    (io.cf_release)(surf);
                    return Err("IOSurface base address unavailable".into());
                }
                Ok((surf, wrap, base, len))
            };

            let (input_surf, input_wrap, input_base, input_len) = mk_surface(in_desc.bytes())?;
            let (output_surf, output_wrap, output_base, output_len) = mk_surface(out_desc.bytes())?;

            let in_idx = objc.ns_int(0);
            let out_idx = objc.ns_int(0);
            let proc_idx = objc.ns_int(0);
            let ins = objc.ns_arr(&[input_wrap]);
            let ins_i = objc.ns_arr(&[in_idx]);
            let outs = objc.ns_arr(&[output_wrap]);
            let outs_i = objc.ns_arr(&[out_idx]);
            let req = msg!((Id, Id, Id, Id, Id) -> Id)(
                objc.ane_request,
                objc.sel_request,
                ins,
                ins_i,
                outs,
                outs_i,
                proc_idx,
            );
            if req.is_null() {
                objc.release(input_wrap);
                objc.release(output_wrap);
                (io.cf_release)(input_surf);
                (io.cf_release)(output_surf);
                objc.release(client);
                objc.release(model);
                return Err("_ANERequest requestWithInputs failed".into());
            }
            objc.retain(req);
            if !msg!(() -> bool)(req, objc.sel_validate) {
                objc.release(req);
                objc.release(input_wrap);
                objc.release(output_wrap);
                (io.cf_release)(input_surf);
                (io.cf_release)(output_surf);
                objc.release(client);
                objc.release(model);
                return Err("_ANERequest validate failed".into());
            }

            let eval_opts = objc.empty_dict();
            objc.retain(eval_opts);

            let mut input_offsets = [0usize; 96];
            for (i, off) in input_offsets.iter_mut().enumerate() {
                *off = in_desc.linear_offset(i as u64);
                if *off + 2 > input_len {
                    return Err(format!(
                        "input offset {off} outside IOSurface {input_len} bytes"
                    ));
                }
            }
            let mut output_offsets = [0usize; 64];
            for (j, off) in output_offsets.iter_mut().enumerate() {
                *off = out_desc.linear_offset(j as u64);
                if *off + 2 > output_len {
                    return Err(format!(
                        "output offset {off} outside IOSurface {output_len} bytes"
                    ));
                }
            }

            Ok(AneHwxRunner {
                objc,
                io,
                model,
                client,
                request: req,
                eval_opts,
                input_surf,
                input_wrap,
                output_surf,
                output_wrap,
                input_base,
                output_base,
                input_offsets,
                output_offsets,
                sel_eval: selp("evaluateRealTimeWithModel:options:request:error:"),
                eval_count: 0,
            })
        }
    }

    /// One deterministic NPU pass. No Rust heap allocation on this path.
    #[inline]
    pub fn infer(&mut self, input_bits: &[u16; 96], out: &mut [f32; 64]) -> Result<(), ()> {
        for i in 0..96 {
            unsafe {
                ptr::write_unaligned(
                    self.input_base.add(self.input_offsets[i]) as *mut u16,
                    input_bits[i],
                );
            }
        }
        fence(Ordering::SeqCst);
        let pool = unsafe { objc_autoreleasePoolPush() };
        let mut err: Id = ptr::null_mut();
        let ok = unsafe {
            msg!((Id, Id, Id, *mut Id) -> bool)(
                self.client,
                self.sel_eval,
                self.model,
                self.eval_opts,
                self.request,
                &mut err,
            )
        };
        unsafe { objc_autoreleasePoolPop(pool) };
        if !ok {
            return Err(());
        }
        for j in 0..64 {
            let bits = unsafe {
                ptr::read_unaligned(
                    self.output_base.add(self.output_offsets[j]) as *const u16
                )
            };
            out[j] = f16::from_bits(bits).to_f32();
        }
        self.eval_count = self.eval_count.wrapping_add(1);
        Ok(())
    }
}

impl Drop for AneHwxRunner {
    fn drop(&mut self) {
        let pool = unsafe { objc_autoreleasePoolPush() };
        unsafe {
            msg!((Id) -> ())(self.client, self.objc.sel_purge_model, self.model);
            let opts = self.objc.empty_dict();
            let mut err: Id = ptr::null_mut();
            let _ = msg!((Id, Id, u64, *mut Id) -> bool)(
                self.client,
                self.objc.sel_unload_model,
                self.model,
                opts,
                0u64,
                &mut err,
            );
        }
        self.objc.release(self.request);
        self.objc.release(self.eval_opts);
        self.objc.release(self.input_wrap);
        self.objc.release(self.output_wrap);
        unsafe {
            (self.io.cf_release)(self.input_surf);
            (self.io.cf_release)(self.output_surf);
        }
        self.objc.release(self.model);
        self.objc.release(self.client);
        unsafe { objc_autoreleasePoolPop(pool) };
    }
}

/// Exact integer CPU evaluator for the same `[64,96]` policy matrix.
pub struct IntegerCpuPolicy {
    pub w: [i16; 64 * 96],
}

impl IntegerCpuPolicy {
    fn from_weights(src: &str) -> Result<Self, String> {
        let vals = coyote::weights::resolve(
            "w1",
            Some(&[64, 96]),
            Some(src),
            coyote::weights::param_fallback,
        )?;
        if vals.len() != 64 * 96 {
            return Err(format!("w1 gave {} elements, expected 6144", vals.len()));
        }
        let mut w = [0i16; 64 * 96];
        for (i, &v) in vals.iter().enumerate() {
            let r = v.round();
            if (r - v).abs() > 1e-6 || r.abs() > 7.0 {
                return Err(format!("w1[{i}] is not a small exact integer: {v}"));
            }
            w[i] = r as i16;
        }
        Ok(IntegerCpuPolicy { w })
    }

    #[inline]
    pub fn eval(&self, x: &[i32; 96], out: &mut [i32; 64]) {
        for j in 0..64 {
            let row = &self.w[j * 96..(j + 1) * 96];
            let mut acc = 0i32;
            for k in 0..96 {
                acc += x[k] * row[k] as i32;
            }
            out[j] = acc;
        }
    }
}

#[derive(Clone, Copy)]
pub struct ParityResult {
    pub vectors: usize,
    pub max_abs_diff_ane_gpu: f32,
    pub max_abs_diff_ane_cpu: f32,
    pub max_abs_diff_gpu_cpu: f32,
    pub mismatches: usize,
}

pub struct VlaPolicy {
    pub ane: AneHwxRunner,
    pub cpu: IntegerCpuPolicy,
    pub gpu: gpu_rt::GpuRuntime,
    pub gpu_in_port: String,
    pub cy_sha256: String,
    pub hwx_sha256: String,
    pub weights_sha256: String,
    pub hwx_path: String,
    pub hwx_bytes: usize,
    pub weights_path: String,
}

fn sha256_hex_bytes(b: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b);
    let d = h.finalize();
    let mut s = String::with_capacity(64);
    for x in d {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{x:02x}");
    }
    s
}

impl VlaPolicy {
    pub fn build(cy_src: &str, build_root: &str) -> Result<Self, String> {
        let cy_path = Path::new(cy_src);
        let src_text = std::fs::read_to_string(cy_path)
            .map_err(|e| format!("read {}: {e}", cy_path.display()))?;
        let (parsed_src, ast) =
            coyote::parser::parse_file(cy_path).map_err(|d| d.to_string())?;
        let checked = coyote::typeck::check_all(&ast).map_err(|d| d.to_string())?;
        let ane_tp = checked
            .ane
            .iter()
            .find_map(|(n, p)| if n == "policy_ane" { Some(p) } else { None })
            .ok_or_else(|| "cy/vla_policy.cy has no policy_ane fn".to_string())?;
        let gpu_tp = checked
            .ane
            .iter()
            .find_map(|(n, p)| if n == "policy_gpu" { Some(p) } else { None })
            .ok_or_else(|| "cy/vla_policy.cy has no policy_gpu fn".to_string())?;

        let ane_dir = Path::new(build_root).join("hwx").join("policy_ane");
        std::fs::create_dir_all(&ane_dir)
            .map_err(|e| format!("create {}: {e}", ane_dir.display()))?;
        let _mil = coyote::emit_program(&parsed_src, ane_tp, &ane_dir, true)?;
        let net_mil = ane_dir.join("net.mil");
        let hwx_path_buf = Path::new(build_root).join("hwx").join("policy_ane.macho");
        if let Some(parent) = hwx_path_buf.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let hwx = mil_infer::hwx::emit_from_mil(
            net_mil.to_str().ok_or("bad net.mil path")?,
            hwx_path_buf.to_str().ok_or("bad hwx path")?,
        )?;
        std::fs::write(&hwx_path_buf, &hwx)
            .map_err(|e| format!("write {}: {e}", hwx_path_buf.display()))?;
        let hwx_sha = sha256_hex_bytes(&hwx);

        let gpu_out = gpu_emit::emit(&parsed_src, "policy_gpu", gpu_tp)?;
        let gpu_in_port = gpu_out
            .inputs
            .first()
            .map(|(n, _, _)| n.clone())
            .unwrap_or_else(|| "x".to_string());
        let gpu = gpu_rt::GpuRuntime::load(gpu_tp, "policy_gpu", &gpu_out, None)?;

        let weights_path = "cy/vla_policy_weights.safetensors";
        let cpu = IntegerCpuPolicy::from_weights(&format!("{weights_path}::w1"))?;
        let ane = AneHwxRunner::load_precompiled(&hwx_path_buf)?;
        let weights_bytes = std::fs::read(weights_path)
            .map_err(|e| format!("read {weights_path}: {e}"))?;

        Ok(VlaPolicy {
            ane,
            cpu,
            gpu,
            gpu_in_port,
            cy_sha256: sha256_hex_bytes(src_text.as_bytes()),
            hwx_sha256: hwx_sha,
            weights_sha256: sha256_hex_bytes(&weights_bytes),
            hwx_path: hwx_path_buf.to_string_lossy().to_string(),
            hwx_bytes: hwx.len(),
            weights_path: weights_path.to_string(),
        })
    }

    /// Live ANE + exact integer CPU pass, comparing the two on every tick.
    #[inline]
    pub fn infer_ane_and_cpu(
        &mut self,
        x: &[i32; 96],
        deltas: &mut [i32; 64],
    ) -> Result<f32, ()> {
        let mut bits = [0u16; 96];
        for i in 0..96 {
            bits[i] = f16::from_f32(x[i] as f32).to_bits();
        }
        let mut ane_f = [0f32; 64];
        self.ane.infer(&bits, &mut ane_f)?;
        let mut cpu_i = [0i32; 64];
        self.cpu.eval(x, &mut cpu_i);
        let mut maxd = 0f32;
        for j in 0..64 {
            let d = (ane_f[j] - cpu_i[j] as f32).abs();
            if d > maxd {
                maxd = d;
            }
            deltas[j] = ane_f[j].round() as i32;
        }
        Ok(maxd)
    }

    /// Three-plane bit-exact parity over deterministic feature vectors.
    pub fn run_parity(&mut self, vectors: usize) -> Result<ParityResult, String> {
        let mut res = ParityResult {
            vectors: 0,
            max_abs_diff_ane_gpu: 0.0,
            max_abs_diff_ane_cpu: 0.0,
            max_abs_diff_gpu_cpu: 0.0,
            mismatches: 0,
        };
        for v in 0..vectors {
            let mut x = [0i32; 96];
            for i in 0..96 {
                x[i] = (((v * 17 + i * 13 + 5) % 9) as i32) - 4;
            }
            let mut bits = [0u16; 96];
            for i in 0..96 {
                bits[i] = f16::from_f32(x[i] as f32).to_bits();
            }
            let mut ane_f = [0f32; 64];
            self.ane.infer(&bits, &mut ane_f).map_err(|_| "ANE parity eval failed".to_string())?;
            let mut cpu_i = [0i32; 64];
            self.cpu.eval(&x, &mut cpu_i);
            let gpu_in: Vec<f32> = x.iter().map(|&q| q as f32).collect();
            let gpu_out = self
                .gpu
                .run(&[(self.gpu_in_port.clone(), gpu_in)])
                .map_err(|e| format!("GPU parity eval failed: {e}"))?;
            if gpu_out.len() != 64 {
                return Err(format!("GPU parity returned {} values", gpu_out.len()));
            }
            for j in 0..64 {
                let g = gpu_out[j];
                let c = cpu_i[j] as f32;
                let a = ane_f[j];
                res.max_abs_diff_ane_gpu = res.max_abs_diff_ane_gpu.max((a - g).abs());
                res.max_abs_diff_ane_cpu = res.max_abs_diff_ane_cpu.max((a - c).abs());
                res.max_abs_diff_gpu_cpu = res.max_abs_diff_gpu_cpu.max((g - c).abs());
                if a != g || a != c || g != c {
                    res.mismatches += 1;
                }
            }
            res.vectors += 1;
        }
        Ok(res)
    }
}
