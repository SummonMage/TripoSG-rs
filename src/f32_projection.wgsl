// A 64x64 output tile, 16 K values per load, and a 4x4 accumulator per lane.
// The extra shared-memory column avoids power-of-two bank aliases.
struct Shape { rows: u32, cols: u32, inner: u32, }
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;
var<workgroup> lhs: array<array<f32, 65>, 16>;
var<workgroup> rhs: array<array<f32, 65>, 16>;

@compute @workgroup_size(16, 16)
fn project(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let row_base = group.y * 64u;
    let col_base = group.x * 64u;
    let lane_row = local.y * 4u;
    let lane_col = local.x * 4u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var base = 0u; base < shape.inner; base += 16u) {
        let k = base + local.x;
        for (var i = 0u; i < 4u; i++) {
            let offset = lane_row + i;
            var a = 0.0;
            var b = 0.0;
            if (k < shape.inner) {
                if (row_base + offset < shape.rows) {
                    a = input[(row_base + offset) * shape.inner + k];
                }
                if (col_base + offset < shape.cols) {
                    b = weights[(col_base + offset) * shape.inner + k];
                }
            }
            lhs[local.x][offset] = a;
            rhs[local.x][offset] = b;
        }
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            let b = vec4<f32>(rhs[j][lane_col], rhs[j][lane_col+1u], rhs[j][lane_col+2u], rhs[j][lane_col+3u]);
            c0 = fma(vec4<f32>(lhs[j][lane_row]), b, c0);
            c1 = fma(vec4<f32>(lhs[j][lane_row+1u]), b, c1);
            c2 = fma(vec4<f32>(lhs[j][lane_row+2u]), b, c2);
            c3 = fma(vec4<f32>(lhs[j][lane_row+3u]), b, c3);
        }
        workgroupBarrier();
    }
    let accum = array<vec4<f32>, 4>(c0, c1, c2, c3);
    for (var i = 0u; i < 4u; i++) {
        let row = row_base + lane_row + i;
        if (row < shape.rows) {
            for (var j = 0u; j < 4u; j++) {
                let col = col_base + lane_col + j;
                if (col < shape.cols) {
                    output[row * shape.cols + col] = accum[i][j];
                }
            }
        }
    }
}
