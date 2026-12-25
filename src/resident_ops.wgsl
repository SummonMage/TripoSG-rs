struct Params {
    op: u32,
    rows: u32,
    cols: u32,
    aux: u32,
    p0: u32,
    p1: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> c: array<f32>;
@group(0) @binding(3) var<storage, read> d: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

const LANES: u32 = 128u;
var<workgroup> sums: array<vec2<f32>, LANES>;

fn normalize(row: u32, lane: u32) {
    let cols = params.cols;
    let base = row * cols;
    let layer = params.op == 0u;
    var sum = 0.0;
    var sum_sq = 0.0;
    for (var col = lane; col < cols; col += LANES) {
        let x = a[base + col];
        if layer {
            sum += x;
        }
        sum_sq += x * x;
    }
    sums[lane] = vec2<f32>(sum, sum_sq);
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
        if lane < stride {
            sums[lane] += sums[lane + stride];
        }
        workgroupBarrier();
    }

    let moments = sums[0] / f32(cols);
    let eps = bitcast<f32>(params.p0);
    if layer {
        let mean = moments.x;
        // Candle uses E[x²] - E[x]²; clamp negative roundoff before adding epsilon.
        let inv_std = inverseSqrt(max(moments.y - mean * mean, 0.0) + eps);
        for (var col = lane; col < cols; col += LANES) {
            output[base + col] = (a[base + col] - mean) * inv_std * b[col] + c[col];
        }
    } else {
        let rms = sqrt(moments.y + eps);
        for (var col = lane; col < cols; col += LANES) {
            output[base + col] = a[base + col] / rms * b[col];
        }
    }
}

fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (erf, not the tanh GELU approximation).
    let z = x * 0.7071067811865476;
    let t = 1.0 / (1.0 + 0.3275911 * abs(z));
    var poly = fma(1.061405429, t, -1.453152027);
    poly = fma(poly, t, 1.421413741);
    poly = fma(poly, t, -0.284496736);
    poly = fma(poly, t, 0.254829592);
    let erf = sign(z) * (1.0 - poly * t * exp(-z * z));
    return (erf + 1.0) * 0.5 * x;
}

@compute @workgroup_size(LANES)
fn element(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(global_invocation_id) global: vec3<u32>,
) {
    // pad0 is the X dispatch width when the host tiles across Y.
    let group_offset = group.y * params.pad0;
    if params.op <= 1u {
        let row = group.x + group_offset;
        if row < params.rows && params.cols != 0u {
            normalize(row, local.x);
        }
        return;
    }

    let cols = params.cols;
    let i = global.x + group_offset * LANES;
    if i >= params.rows * cols {
        return;
    }
    switch params.op {
        case 2u: { output[i] = a[i] + b[i]; }
        case 3u: { output[i] = a[i] + b[i % cols]; }
        case 4u: { output[i] = gelu_erf(a[i]); }
        case 5u: {
            let row = i / cols;
            let col = i % cols;
            let split = params.aux;
            if col < split {
                output[i] = a[row * split + col];
            } else {
                output[i] = b[row * (cols - split) + (col - split)];
            }
        }
        case 6u: {
            if i < cols {
                output[i] = a[i];
            } else {
                output[i] = b[i - cols];
            }
        }
        case 7u: { output[i] = a[i + cols]; }
        case 8u: {
            let guidance = bitcast<f32>(params.p0);
            let inv_steps = bitcast<f32>(params.p1);
            var pred = b[i];
            if guidance != 1.0 {
                let uncond = c[i];
                pred = uncond + (pred - uncond) * guidance;
            }
            output[i] = a[i] + pred * inv_steps;
        }
        // The checkpoint packs [head, Q/K/V or K/V, channel] across the
        // concatenated projections, not in each projection independently.
        case 9u: {
            let column = i % cols;
            let parts = params.aux;
            let packed = (column / 128u * parts + params.p0) * 128u + column % 128u;
            let source = i / cols * cols + packed % cols;
            switch packed / cols {
                case 0u: { output[i] = a[source]; }
                case 1u: { output[i] = b[source]; }
                case 2u: { output[i] = c[source]; }
                default: { output[i] = d[source]; }
            }
        }
        default: {}
    }
}
