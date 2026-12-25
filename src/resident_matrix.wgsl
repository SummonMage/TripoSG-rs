// 16x16 cooperative projection using the same wave layout as TRELLIS.
enable f16;
enable wgpu_cooperative_matrix;

struct Shape {
    rows: u32,
    cols: u32,
    inner: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f16>;
@group(0) @binding(1) var<storage, read> input: array<f16>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Shape;
var<workgroup> zero: array<f32, 256>;
var<workgroup> result: array<f32, 256>;

// Both storage inputs and the output have full tiles, including padded rows.
@compute @workgroup_size(64)
fn project(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) tile: vec3<u32>) {
    let row_base = tile.y * 16u;
    let col_base = tile.x * 16u;
    var acc = coopLoadT<coop_mat16x16<f32, C>>(&zero[0], 16u);
    for (var start = 0u; start < dims.inner; start += 32u) {
        let lhs = row_base * dims.inner + start;
        let rhs = start * dims.cols + col_base;
        let a0 = coopLoadT<coop_mat16x16<f16, A>>(&input[lhs], dims.inner);
        let b0 = coopLoadT<coop_mat16x16<f16, B>>(&weights[rhs], dims.cols);
        acc = coopMultiplyAdd(a0, b0, acc);
        let a1 = coopLoadT<coop_mat16x16<f16, A>>(&input[lhs + 16u], dims.inner);
        let b1 = coopLoadT<coop_mat16x16<f16, B>>(&weights[rhs + 16u * dims.cols], dims.cols);
        acc = coopMultiplyAdd(a1, b1, acc);
    }
    coopStoreT(acc, &result[0], 16u);
    workgroupBarrier();
    for (var i = lane; i < 256u; i += 64u) {
        output[(row_base + i / 16u) * dims.cols + col_base + i % 16u] = result[i];
    }
}
