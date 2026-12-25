enable f16;

struct Shape {
    cols: u32,
    inner: u32,
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> packed: array<f16>;
@group(0) @binding(2) var<uniform> dims: Shape;
var<workgroup> tile: array<f32, 272>;

// Transpose the checkpoint's [output, input] matrices for cooperative loads.
// Both dimensions are multiples of 32.
@compute @workgroup_size(16, 16)
fn pack(@builtin(local_invocation_id) lane: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    tile[lane.y * 17u + lane.x] = source[(group.y * 16u + lane.y) * dims.inner + group.x * 16u + lane.x];
    workgroupBarrier();
    packed[(group.x * 16u + lane.y) * dims.cols + group.y * 16u + lane.x] = f16(tile[lane.x * 17u + lane.y]);
}

// Convert each activation once instead of once per output tile.
@compute @workgroup_size(16, 16)
fn pack_input(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * dims.inner + id.x;
    var value = 0.0;
    if id.y < dims.cols {
        value = source[index];
    }
    packed[index] = f16(value);
}
