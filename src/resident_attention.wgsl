struct Params {
    query_tokens: u32,
    key_tokens: u32,
    channels: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> result: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: Params;

const LANES: u32 = 64u;
const PACKS: u32 = 128u / 4u;
const KEY_LANES: u32 = 8u;
const KEY_GROUPS: u32 = LANES / KEY_LANES;
// Pad the transposed partials so writes from neighboring lanes hit different
// LDS banks while reads for consecutive keys use consecutive addresses.
const PARTIAL_STRIDE: u32 = LANES + KEY_GROUPS;

var<workgroup> partials: array<f32, KEY_LANES * PARTIAL_STRIDE>;
var<workgroup> block_scores: array<f32, LANES>;
var<workgroup> group_maxima: array<f32, KEY_GROUPS>;
var<workgroup> block_weights: array<f32, LANES>;
var<workgroup> norms: array<f32, LANES>;
var<workgroup> acc_hi: array<vec4<f32>, PACKS>;
var<workgroup> final_norm: f32;

// Dispatch (query_tokens, heads, 1). Each workgroup owns one (token, head)
// in the [token, head, channel] layout; the uniform retains the shared ABI.
@compute @workgroup_size(LANES)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
             @builtin(num_workgroups) grid: vec3<u32>) {
    let token_stride = grid.y * PACKS;
    let head_base = group.y * PACKS;
    let query_base = group.x * token_stride + head_base;
    let key_lane = lane % KEY_LANES;
    let key_group = lane / KEY_LANES;
    let q = query_base + key_lane;
    let q0 = queries[q];
    let q1 = queries[q + KEY_LANES];
    let q2 = queries[q + 2u * KEY_LANES];
    let q3 = queries[q + 3u * KEY_LANES];

    let pack = lane % PACKS;
    let value_first = (lane / PACKS) * PACKS;
    var acc = vec4<f32>(0.0);
    var norm = 0.0;
    var running_max = 0.0;
    for (var block = 0u; block < params.key_tokens; block += LANES) {
        let count = min(LANES, params.key_tokens - block);
        let block_base = block * token_stride + head_base;
        // Each group reads consecutive F32 packs of one key at a time, rather
        // than reading one scalar from a different token in each lane.
        for (var k = key_group; k < count; k += KEY_GROUPS) {
            let base = block_base + k * token_stride + key_lane;
            var dot4 = q0 * keys[base];
            dot4 = fma(q1, keys[base + KEY_LANES], dot4);
            dot4 = fma(q2, keys[base + 2u * KEY_LANES], dot4);
            dot4 = fma(q3, keys[base + 3u * KEY_LANES], dot4);
            partials[key_lane * PARTIAL_STRIDE + k] = (dot4.x + dot4.y) + (dot4.z + dot4.w);
        }
        workgroupBarrier();

        // A partial tile duplicates its last real score for the max only.
        let key = min(lane, count - 1u);
        var score = partials[key];
        for (var i = 1u; i < KEY_LANES; i++) {
            score += partials[i * PARTIAL_STRIDE + key];
        }
        score *= params.scale;
        block_scores[lane] = score;
        workgroupBarrier();

        if lane < KEY_GROUPS {
            var group_max = block_scores[lane];
            for (var k = lane + KEY_GROUPS; k < LANES; k += KEY_GROUPS) {
                group_max = max(group_max, block_scores[k]);
            }
            group_maxima[lane] = group_max;
        }
        workgroupBarrier();

        var next_max = group_maxima[0];
        for (var i = 1u; i < KEY_GROUPS; i++) {
            next_max = max(next_max, group_maxima[i]);
        }
        var keep = 0.0;
        if block != 0u {
            next_max = max(next_max, running_max);
            keep = exp(running_max - next_max);
        }
        running_max = next_max;
        let weight = select(0.0, exp(score - next_max), lane < count);
        block_weights[lane] = weight;
        workgroupBarrier();

        // Keep the numerator and per-lane denominator in the running max's
        // scale. Sum the denominator and divide only once, after all tiles.
        norm = fma(norm, keep, weight);
        acc *= keep;
        let value_end = min(count, value_first + PACKS);
        for (var k = value_first; k < value_end; k++) {
            let base = block_base + k * token_stride + pack;
            acc = fma(vec4<f32>(block_weights[k]), values[base], acc);
        }
        // The next tile's partials barrier also orders these weight reads
        // before any lane can overwrite the weights.
    }

    norms[lane] = norm;
    if lane >= PACKS {
        acc_hi[pack] = acc;
    }
    workgroupBarrier();
    if lane == 0u {
        var total = 0.0;
        for (var i = 0u; i < LANES; i++) {
            total += norms[i];
        }
        final_norm = total;
    }
    workgroupBarrier();
    if lane < PACKS {
        result[query_base + pack] = (acc + acc_hi[pack]) / max(final_norm, 1.0);
    }
}
