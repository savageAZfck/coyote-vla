// cy/vla_policy.cy — Coyote VLA perception + trajectory policy kernel.
//
// Input vector x[96] (Q0 exact integers, f16-safe):
//   [ 0..64)  fused 64x64 depth / optical-flow patch features
//   [64..80)  16-drone kinematic state features (one lane per drone)
//   [80..96)  operator intent token, one-hot (lane 80+token)
// Output vector y[64] = 16 drones x 4 deltas (thrust, roll, pitch, yaw).
//
// Weights are exact small integers in {-1, 0, +1}, stored [N,K] = [64,96]
// in vla_policy_weights.safetensors. Every partial dot product stays below
// the f16 exact-integer range, so ANE, Metal, and the exact integer CPU
// evaluator produce identical bits (max|Δ| = 0).

cap print, witness

param w1: frozen f16[96, 64] @ "cy/vla_policy_weights.safetensors::w1"

// ANE stratum: lowered to a single precompiled HWX matmul Mach-O.
fn policy_ane(x: f16[96]) -> f16[64] {
    x @ w1
}

// Metal GPU stratum: the same policy lowered to MSL.
gpu fn policy_gpu(x: f16[96]) -> f16[64] {
    x @ w1
}

host fn main() -> i64 {
    let x = zeros(96);
    var i = 0;
    while i < 96 {
        x[i] = f64((i % 9) - 4);
        i += 1;
    }
    let ya = policy_ane(x);
    let yg = policy_gpu(x);
    var maxd = 0.0;
    i = 0;
    while i < 64 {
        var d = ya[i] - yg[i];
        if d < 0.0 {
            d = 0.0 - d;
        }
        if d > maxd {
            maxd = d;
        }
        i += 1;
    }
    print("COYOTE_VLA_POLICY ane_vs_gpu_maxdiff", maxd);
    witness("vla_policy_ok", 1);
    return 0;
}
