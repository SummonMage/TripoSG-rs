use std::{cell::Cell, collections::HashMap, error::Error};

use crate::mesh::Mesh;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
pub(crate) const BATCH: usize = 1024;

fn point(i: usize, resolution: usize) -> [f32; 3] {
    let n = resolution + 1;
    let axis = |v| -1.01 + 2.02 * (v as f32 / resolution as f32);
    [axis(i % n), axis(i / n % n), axis(i / n / n)]
}

fn sample(
    resolution: usize,
    ids: impl Iterator<Item = usize>,
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    mut store: impl FnMut(usize, f32),
) -> Result<()> {
    let mut ids = ids;
    let mut batch_ids = Vec::with_capacity(BATCH);
    let mut points = Vec::with_capacity(BATCH);
    loop {
        batch_ids.extend(ids.by_ref().take(BATCH));
        if batch_ids.is_empty() {
            return Ok(());
        }
        points.extend(batch_ids.iter().map(|&i| point(i, resolution)));
        let batch = eval(&points, sdf)?;
        for (i, v) in batch_ids.drain(..).zip(batch) {
            store(i, v);
        }
        points.clear();
    }
}

fn eval(
    points: &[[f32; 3]],
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let batch = sdf(points)?;
    if batch.len() != points.len() || batch.iter().any(|v| !v.is_finite()) {
        return Err("invalid SDF batch".into());
    }
    Ok(batch)
}

/// Double the grid, querying the field only in cells that straddle zero and
/// in a one-cell halo. Reuse sampled coarse corners and interpolate elsewhere.
fn refine(
    coarse: Vec<f32>,
    cells: usize,
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<f32>> {
    let c = cells + 1;
    let n = 2 * cells + 1;
    let ci = |x, y, z| (z * c + y) * c + x;
    let fi = |x, y, z| (z * n + y) * n + x;
    let mut query = vec![false; n * n * n];
    for z in 0..cells {
        for y in 0..cells {
            for x in 0..cells {
                let i = ci(x, y, z);
                let sign = coarse[i] < 0.;
                if [1, c, c + 1, c * c, c * c + 1, c * c + c, c * c + c + 1]
                    .iter()
                    .all(|&offset| (coarse[i + offset] < 0.) == sign)
                {
                    continue;
                }
                let halo = |axis: usize| 2 * axis.saturating_sub(1)..=2 * (axis + 2).min(cells);
                for zz in halo(z) {
                    for yy in halo(y) {
                        for xx in halo(x) {
                            if (xx | yy | zz) & 1 != 0 {
                                query[fi(xx, yy, zz)] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut fine = Vec::with_capacity(query.len());
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let mut sum = 0.;
                for dz in 0..=(z & 1) {
                    for dy in 0..=(y & 1) {
                        for dx in 0..=(x & 1) {
                            sum += coarse[ci(x / 2 + dx, y / 2 + dy, z / 2 + dz)];
                        }
                    }
                }
                fine.push(sum / (1 << ((x & 1) + (y & 1) + (z & 1))) as f32);
            }
        }
    }
    let total = query.iter().filter(|&&q| q).count();
    let mut done = 0;
    sample(
        2 * cells,
        query
            .iter()
            .enumerate()
            .filter_map(|(i, &q)| q.then_some(i)),
        &mut |points: &[[f32; 3]]| {
            let values = sdf(points)?;
            done += points.len();
            progress(done, total)?;
            Ok(values)
        },
        |i, v| fine[i] = v,
    )?;
    Ok(fine)
}

const SPARSE_RESOLUTIONS: [usize; 3] = [1024, 1536, 2048];

/// Sample a dense base and refine the surface before the tetrahedral split.
#[cfg(test)]
pub(crate) fn extract(
    resolution: usize,
    sdf: impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
) -> Result<Mesh> {
    extract_progress(resolution, BATCH, sdf, |_, _| Ok(()))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExtractionStats {
    /// Decoder calls and points sampled so far, including the coarse grid.
    pub batches: usize,
    pub points: usize,
    /// Tiles finished and total tiles, when using sparse tiled extraction.
    pub tiles: Option<(usize, usize)>,
}

/// Adaptive refinement discovers its query count as it goes. Measure coarse
/// samples first, then spatial work units; percentage is not a time estimate.
pub(crate) fn extract_progress(
    resolution: usize,
    tile_batch: usize,
    mut sdf: impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    mut progress: impl FnMut(usize, ExtractionStats) -> Result<()>,
) -> Result<Mesh> {
    let batches = Cell::new(0);
    let sampled = Cell::new(0);
    extract_impl(
        resolution,
        tile_batch,
        &mut |points| {
            let values = sdf(points)?;
            batches.set(batches.get() + 1);
            sampled.set(sampled.get() + points.len());
            Ok(values)
        },
        &mut |percent, tiles| {
            progress(
                percent,
                ExtractionStats {
                    batches: batches.get(),
                    points: sampled.get(),
                    tiles,
                },
            )
        },
    )
}

fn extract_impl(
    resolution: usize,
    tile_batch: usize,
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    progress: &mut impl FnMut(usize, Option<(usize, usize)>) -> Result<()>,
) -> Result<Mesh> {
    let mut cells = resolution;
    while cells > 64 && cells % 2 == 0 {
        cells /= 2;
    }
    let count = (cells + 1).pow(3);
    let mut values = Vec::with_capacity(count);
    progress(0, None)?;
    let mut sampled = 0;
    sample(
        cells,
        0..count,
        &mut |points: &[[f32; 3]]| {
            let values = sdf(points)?;
            sampled += points.len();
            progress(20 * sampled / count, None)?;
            Ok(values)
        },
        |_, v| values.push(v),
    )?;
    if SPARSE_RESOLUTIONS.contains(&resolution) {
        return extract_tiled(resolution, cells, &values, tile_batch, sdf, progress);
    }
    let coarse = cells;
    let levels = (resolution / coarse).ilog2().max(1) as usize;
    while cells < resolution {
        let level = (cells / coarse).ilog2() as usize;
        let from = 20 + 65 * level / levels;
        let to = 20 + 65 * (level + 1) / levels;
        values = refine(values, cells, sdf, |done, total| {
            progress(from + (to - from) * done / total.max(1), None)
        })?;
        cells *= 2;
        progress(to, None)?;
    }

    let grid = Grid::new(resolution);
    let mut mesh = empty_mesh();
    let mut edges = HashMap::new();
    for z in 0..resolution {
        progress(85 + 15 * z / resolution, None)?;
        for y in 0..resolution {
            for x in 0..resolution {
                let cube = grid.cube([x, y, z]);
                polygonize(
                    resolution,
                    cube,
                    cube.map(|i| values[i]),
                    &mut mesh,
                    &mut edges,
                    None,
                );
            }
        }
    }
    let mesh = nonempty(mesh)?;
    progress(100, None)?;
    Ok(mesh)
}

#[derive(Clone, Copy)]
struct Grid {
    n: usize,
    offsets: [usize; 8],
}

impl Grid {
    fn new(cells: usize) -> Self {
        let n = cells + 1;
        let plane = n * n;
        Self {
            n,
            offsets: [0, 1, n, n + 1, plane, plane + 1, plane + n, plane + n + 1],
        }
    }

    fn id(self, [x, y, z]: [usize; 3]) -> usize {
        (z * self.n + y) * self.n + x
    }

    fn coords(self, i: usize) -> [usize; 3] {
        [i % self.n, i / self.n % self.n, i / self.n / self.n]
    }

    fn cube(self, xyz: [usize; 3]) -> [usize; 8] {
        let i = self.id(xyz);
        self.offsets.map(|offset| i + offset)
    }
}

fn empty_mesh() -> Mesh {
    Mesh {
        vertices: Vec::new(),
        triangles: Vec::new(),
    }
}

fn nonempty(mesh: Mesh) -> Result<Mesh> {
    if mesh.triangles.is_empty() {
        return Err("SDF has no surface in the sampled grid".into());
    }
    Ok(mesh)
}

type EdgeCache = HashMap<(usize, usize), u32>;

#[derive(Default)]
struct SeamEdges {
    planes: EdgeCache,
    rows: EdgeCache,
}

fn mixed(values: [f32; 8]) -> bool {
    let sign = values[0] < 0.;
    values[1..].iter().any(|&v| (v < 0.) != sign)
}

fn polygonize(
    resolution: usize,
    cube: [usize; 8],
    values: [f32; 8],
    mesh: &mut Mesh,
    local: &mut EdgeCache,
    mut seam: Option<(&mut SeamEdges, Grid, Region)>,
) {
    if !mixed(values) {
        return;
    }
    let point = |i| point(i, resolution);
    let mut crossing = |i: usize, j: usize, vertices: &mut Vec<[f32; 3]>| {
        let (a, b) = (cube[i], cube[j]);
        let (va, vb) = (values[i], values[j]);
        let key = if va == 0. {
            (a, a)
        } else if vb == 0. {
            (b, b)
        } else {
            (a.min(b), a.max(b))
        };
        let edges = match &mut seam {
            Some((seams, grid, region)) => {
                let (a, b) = (grid.coords(key.0), grid.coords(key.1));
                if region.on_face(2, a, b) {
                    &mut seams.planes
                } else if region.on_face(1, a, b) || region.on_face(0, a, b) {
                    &mut seams.rows
                } else {
                    &mut *local
                }
            }
            _ => &mut *local,
        };
        *edges.entry(key).or_insert_with(|| {
            let (p, q) = (point(a), point(b));
            let t = va / (va - vb);
            let p = std::array::from_fn(|i| p[i] + (q[i] - p[i]) * t);
            let id = vertices.len() as u32;
            vertices.push(p);
            id
        })
    };
    let sub = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| a[i] - b[i]);
    for ids in [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ] {
        let mut inside = [0; 4];
        let mut outside = [0; 4];
        let (mut ni, mut no) = (0, 0);
        for j in ids {
            if values[j] < 0. {
                inside[ni] = j;
                ni += 1;
            } else {
                outside[no] = j;
                no += 1;
            }
        }
        if ni == 0 || no == 0 {
            continue;
        }
        let direction: [f32; 3] = sub(point(cube[outside[0]]), point(cube[inside[0]]));
        let mut emit = |pairs: [(usize, usize); 3]| {
            let mut tri = pairs.map(|(a, b)| crossing(a, b, &mut mesh.vertices));
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return;
            }
            let [p, q, r] = tri.map(|i| mesh.vertices[i as usize]);
            let [ax, ay, az] = sub(q, p);
            let [bx, by, bz] = sub(r, p);
            let [dx, dy, dz] = direction;
            if (ay * bz - az * by) * dx + (az * bx - ax * bz) * dy + (ax * by - ay * bx) * dz < 0. {
                tri.swap(1, 2);
            }
            mesh.triangles.push(tri);
        };
        match ni {
            1 => emit([outside[0], outside[1], outside[2]].map(|o| (inside[0], o))),
            3 => emit([inside[0], inside[1], inside[2]].map(|i| (i, outside[0]))),
            _ => {
                let [i, j, ..] = inside;
                let [a, b, ..] = outside;
                emit([(i, a), (i, b), (j, a)]);
                emit([(i, b), (j, b), (j, a)]);
            }
        }
    }
}

// A 64-cell tile needs 65 point bits per row. The ancestors include a clipped
// halo, but halve at every step, so their rows are always narrower.
const TILE: usize = 64;
const TILES_PER_GROUP: usize = 4;

#[derive(Clone, Copy)]
struct Region {
    lo: [usize; 3],
    hi: [usize; 3],
    width: [usize; 3],
}

impl Region {
    fn new(lo: [usize; 3], hi: [usize; 3]) -> Self {
        Self {
            lo,
            hi,
            width: std::array::from_fn(|i| hi[i] - lo[i] + 1),
        }
    }

    fn parent(self, cells: usize) -> Self {
        // A fine point v can be queried by any mixed cell c for which
        // 2(c-1) <= v <= 2(c+2). Include those parent cells' corners, which
        // also cover the parent corners needed for interpolation.
        Self::new(
            self.lo.map(|v| v.div_ceil(2).saturating_sub(2)),
            self.hi.map(|v| (v / 2 + 2).min(cells)),
        )
    }

    fn row(self, y: usize, z: usize) -> usize {
        (z - self.lo[2]) * self.width[1] + y - self.lo[1]
    }

    fn index(self, [x, y, z]: [usize; 3]) -> usize {
        self.row(y, z) * self.width[0] + x - self.lo[0]
    }

    fn cube(self, [x, y, z]: [usize; 3], values: &[f32]) -> [f32; 8] {
        let i = self.index([x, y, z]);
        let w = self.width[0];
        let p = w * self.width[1];
        [0, 1, w, w + 1, p, p + 1, p + w, p + w + 1].map(|d| values[i + d])
    }

    fn on_face(self, axis: usize, a: [usize; 3], b: [usize; 3]) -> bool {
        a[axis] == b[axis] && (a[axis] == self.lo[axis] || a[axis] == self.hi[axis])
    }
}

fn set_bits(mut bits: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let x = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(x)
    })
}

fn interpolate(parent: Region, values: &[f32], [x, y, z]: [usize; 3]) -> f32 {
    let mut sum = 0.;
    for dz in 0..=(z & 1) {
        for dy in 0..=(y & 1) {
            for dx in 0..=(x & 1) {
                sum += values[parent.index([x / 2 + dx, y / 2 + dy, z / 2 + dz])];
            }
        }
    }
    sum / (1 << ((x & 1) + (y & 1) + (z & 1))) as f32
}

// Adjacent tiles overlap more at coarse levels. Memoize decoder results (not
// interpolated values) in a fixed-size direct-mapped cache; collisions only
// cause resampling. Final tiles share just their boundary points.
const MEMO_SLOTS: usize = 1 << 17;

struct CoarseSampler {
    memo: Vec<(u64, f32)>,
    batch: usize,
    pending: Vec<(Option<u64>, usize, usize)>,
    indices: HashMap<u64, usize>,
    shared: Vec<(usize, usize, usize)>,
    points: Vec<[f32; 3]>,
}

impl CoarseSampler {
    fn new(batch: usize) -> Self {
        Self {
            memo: vec![(0, 0.); MEMO_SLOTS],
            batch,
            pending: Vec::with_capacity(batch),
            indices: HashMap::new(),
            shared: Vec::new(),
            points: Vec::with_capacity(batch),
        }
    }

    fn index(key: u64) -> usize {
        let hash = (key ^ (key >> 23)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (hash >> (64 - MEMO_SLOTS.ilog2())) as usize
    }

    fn sample(
        &mut self,
        cells: usize,
        last: bool,
        regions: &mut [Option<Refinement>],
        sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    ) -> Result<()> {
        let grid = Grid::new(cells);
        for slot in 0..regions.len() {
            let Some(refinement) = &regions[slot] else {
                continue;
            };
            let region = refinement.region;
            let [min_x, min_y, min_z] = region.lo;
            for z in min_z..=region.hi[2] {
                for y in min_y..=region.hi[1] {
                    let row = region.row(y, z);
                    let start = grid.id([min_x, y, z]);
                    let bits = regions[slot].as_ref().unwrap().queries[row];
                    for dx in set_bits(bits) {
                        let id = start + dx;
                        let dest = row * region.width[0] + dx;
                        // Every grid handled here has fewer than 2^34 vertices.
                        let key = ((cells as u64) << 34) | id as u64;
                        // Interior points of final tiles cannot be reused.
                        let reusable = !last
                            || dx == 0
                            || dx + 1 == region.width[0]
                            || y == min_y
                            || y == region.hi[1]
                            || z == min_z
                            || z == region.hi[2];
                        let (cached, value) = if reusable {
                            self.memo[Self::index(key)]
                        } else {
                            (0, 0.)
                        };
                        if cached == key {
                            regions[slot].as_mut().unwrap().values[dest] = value;
                        } else {
                            if reusable {
                                match self.indices.entry(key) {
                                    std::collections::hash_map::Entry::Occupied(entry) => {
                                        self.shared.push((*entry.get(), slot, dest));
                                        continue;
                                    }
                                    std::collections::hash_map::Entry::Vacant(entry) => {
                                        entry.insert(self.points.len());
                                    }
                                }
                            }
                            self.pending.push((reusable.then_some(key), slot, dest));
                            self.points.push(point(id, cells));
                            if self.points.len() == self.batch {
                                self.flush(regions, sdf)?;
                            }
                        }
                    }
                }
            }
        }
        if !self.points.is_empty() {
            self.flush(regions, sdf)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        regions: &mut [Option<Refinement>],
        sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    ) -> Result<()> {
        let values = eval(&self.points, sdf)?;
        for ((key, slot, dest), &value) in self.pending.drain(..).zip(&values) {
            if let Some(key) = key {
                self.memo[Self::index(key)] = (key, value);
            }
            regions[slot].as_mut().unwrap().values[dest] = value;
        }
        for (index, slot, dest) in self.shared.drain(..) {
            regions[slot].as_mut().unwrap().values[dest] = values[index];
        }
        self.indices.clear();
        self.points.clear();
        Ok(())
    }
}

struct Refinement {
    region: Region,
    values: Vec<f32>,
    candidates: Vec<u128>,
    queries: Vec<u128>,
}

fn plan_refinement(
    parent: Region,
    coarse: &[f32],
    region: Region,
    last: bool,
) -> Option<Refinement> {
    let [width, height, depth] = region.width;
    let [min_x, min_y, min_z] = region.lo;
    let [_, max_y, max_z] = region.hi;
    let mut halo = vec![0; height * depth];
    let halo_bounds = |axis: usize, v: usize| {
        (
            (2 * v.saturating_sub(1)).max(region.lo[axis]),
            (2 * (v + 2)).min(region.hi[axis]),
        )
    };
    for z in parent.lo[2]..parent.hi[2] {
        let (z0, z1) = halo_bounds(2, z);
        for y in parent.lo[1]..parent.hi[1] {
            let (y0, y1) = halo_bounds(1, y);
            for x in parent.lo[0]..parent.hi[0] {
                if mixed(parent.cube([x, y, z], coarse)) {
                    let (x0, x1) = halo_bounds(0, x);
                    let bits = ((1u128 << (x1 - x0 + 1)) - 1) << (x0 - min_x);
                    for zz in z0..=z1 {
                        for yy in y0..=y1 {
                            halo[region.row(yy, zz)] |= bits;
                        }
                    }
                }
            }
        }
    }
    if !halo.iter().any(|&row| row != 0) {
        return None;
    }

    let mut needed = Vec::new();
    let mut candidates = Vec::new();
    let point_mask = (1u128 << width) - 1;
    if last {
        // A fine cube can be mixed only if its parent is mixed or a queried
        // point touches it. Its parent being mixed already puts the entire
        // cube in the halo. Include cubes on the outside of the halo too.
        needed = vec![0; halo.len()];
        candidates = vec![0; halo.len()];
        for z in min_z..max_z {
            for y in min_y..max_y {
                let i = region.row(y, z);
                let rows = [i, i + 1, i + height, i + height + 1];
                let bits = rows.iter().fold(0, |bits, &i| bits | halo[i]);
                let cubes = (bits | (bits >> 1)) & (point_mask >> 1);
                candidates[i] = cubes;
                for j in rows {
                    needed[j] |= cubes | (cubes << 1);
                }
            }
        }
    }

    // Exclude even/even/even points from the decoder queries.
    let odd_x = 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaau128 >> (min_x & 1);
    let mut values = vec![0.; width * height * depth];
    for z in min_z..=max_z {
        for y in min_y..=max_y {
            let row = region.row(y, z);
            let target = if last { needed[row] } else { point_mask };
            if (z | y) & 1 == 0 {
                halo[row] &= odd_x;
            }
            for dx in set_bits(target & !halo[row]) {
                let xyz = [min_x + dx, y, z];
                values[row * width + dx] = interpolate(parent, coarse, xyz);
            }
        }
    }
    Some(Refinement {
        region,
        values,
        candidates,
        queries: halo,
    })
}

fn extract_tiled(
    resolution: usize,
    base: usize,
    values: &[f32],
    batch: usize,
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
    progress: &mut impl FnMut(usize, Option<(usize, usize)>) -> Result<()>,
) -> Result<Mesh> {
    (resolution + 1)
        .checked_pow(3)
        .ok_or("surface grid indices overflow usize")?;
    let grid = Grid::new(resolution);
    let base_grid = Grid::new(base);
    let mut mesh = empty_mesh();
    let mut local_edges = HashMap::new();
    let mut seam_edges = SeamEdges::default();
    let mut sampler = CoarseSampler::new(batch);
    let mut profile = std::env::var_os("TRIPOSG_PROFILE_SURFACE").map(|_| {
        vec![
            (0usize, 0usize, std::time::Duration::ZERO);
            resolution.ilog2() as usize - base.ilog2() as usize
        ]
    });
    let started = profile.as_ref().map(|_| std::time::Instant::now());
    let axis_tiles = resolution.div_ceil(TILE);
    let total_tiles = axis_tiles.pow(3);
    for z in (0..resolution).step_by(TILE) {
        for y in (0..resolution).step_by(TILE) {
            for start in (0..resolution).step_by(TILE * TILES_PER_GROUP) {
                let mut done = (z / TILE * axis_tiles + y / TILE) * axis_tiles + start / TILE;
                progress(20 + 80 * done / total_tiles, Some((done, total_tiles)))?;
                let end = (start + TILE * TILES_PER_GROUP).min(resolution);
                let mut levels = Vec::new();
                let mut regions = Vec::new();
                for x in (start..end).step_by(TILE) {
                    let lo = [x, y, z];
                    let tile = Region::new(lo, lo.map(|v| (v + TILE).min(resolution)));
                    let mut tile_levels = vec![tile];
                    let mut cells = resolution;
                    let mut parent = tile;
                    while cells > base {
                        cells /= 2;
                        parent = parent.parent(cells);
                        if cells > base {
                            tile_levels.push(parent);
                        }
                    }
                    let [bx, by, bz] = parent.lo;
                    let [ex, ey, ez] = parent.hi;
                    let mut coarse = Vec::with_capacity(parent.width.iter().product());
                    for zz in bz..=ez {
                        for yy in by..=ey {
                            coarse.extend_from_slice(
                                &values[base_grid.id([bx, yy, zz])..=base_grid.id([ex, yy, zz])],
                            );
                        }
                    }
                    levels.push(tile_levels);
                    regions.push(Some(Refinement {
                        region: parent,
                        values: coarse,
                        candidates: Vec::new(),
                        queries: Vec::new(),
                    }));
                }
                // Only tiles at the same level are independent. Pool their
                // queries, then scatter results before advancing that level.
                let mut cells = base;
                while cells < resolution && regions.iter().any(Option::is_some) {
                    cells *= 2;
                    let last = cells == resolution;
                    for (slot, tile_levels) in regions.iter_mut().zip(&mut levels) {
                        if let Some(parent) = slot.take() {
                            let region = tile_levels.pop().unwrap();
                            *slot = plan_refinement(parent.region, &parent.values, region, last);
                        }
                    }
                    let level = (cells.ilog2() - base.ilog2() - 1) as usize;
                    sampler.sample(cells, last, &mut regions, &mut |points| {
                        let stats = profile.as_mut().map(|levels| &mut levels[level]);
                        let began = stats.as_ref().map(|_| std::time::Instant::now());
                        let decoded = sdf(points)?;
                        if let Some((samples, batches, time)) = stats {
                            *samples += points.len();
                            *batches += 1;
                            *time += began.unwrap().elapsed();
                        }
                        progress(20 + 80 * done / total_tiles, Some((done, total_tiles)))?;
                        Ok(decoded)
                    })?;
                }
                // Keep polygonization and seam eviction in the original tile order.
                for region in regions {
                    done += 1;
                    if let Some(Refinement {
                        region: tile,
                        values,
                        candidates,
                        ..
                    }) = region
                    {
                        local_edges.clear();
                        let x = tile.lo[0];
                        for zz in z..tile.hi[2] {
                            for yy in y..tile.hi[1] {
                                for dx in set_bits(candidates[tile.row(yy, zz)]) {
                                    let xyz = [x + dx, yy, zz];
                                    let corners = tile.cube(xyz, &values);
                                    if !mixed(corners) {
                                        continue;
                                    }
                                    polygonize(
                                        resolution,
                                        grid.cube(xyz),
                                        corners,
                                        &mut mesh,
                                        &mut local_edges,
                                        Some((&mut seam_edges, grid, tile)),
                                    );
                                }
                            }
                        }
                        if done < total_tiles {
                            progress(20 + 80 * done / total_tiles, Some((done, total_tiles)))?;
                        }
                    }
                }
            }
            // Edges on x faces cannot be reused after this row unless they
            // are also on its far y face.
            let next_y = (y + TILE).min(resolution);
            seam_edges
                .rows
                .retain(|&(a, b), _| grid.coords(a)[1] == next_y && grid.coords(b)[1] == next_y);
        }
        // Only edges on the top face can be referenced by a later z layer.
        let next_z = (z + TILE).min(resolution);
        seam_edges
            .planes
            .retain(|&(a, b), _| grid.coords(a)[2] == next_z && grid.coords(b)[2] == next_z);
        seam_edges.rows.clear();
    }
    let mesh = nonempty(mesh)?;
    if let (Some(profile), Some(started)) = (profile, started) {
        let decode_time = profile
            .iter()
            .map(|entry| entry.2)
            .sum::<std::time::Duration>();
        for (level, (samples, batches, time)) in profile.into_iter().enumerate() {
            eprintln!(
                "TripoSG surface {}: {samples} exact points, {batches} decoder batches, {:.2}s decoding",
                base << (level + 1),
                time.as_secs_f64()
            );
        }
        eprintln!(
            "TripoSG tiled surface: {:.2}s outside decoder, {} vertices, {} triangles",
            started.elapsed().saturating_sub(decode_time).as_secs_f64(),
            mesh.vertices.len(),
            mesh.triangles.len()
        );
    }
    progress(100, Some((total_tiles, total_tiles)))?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_sphere_at(resolution: usize, center: [f32; 3], radius: f32) -> (usize, usize) {
        let mut samples = 0;
        let mesh = extract(resolution, |xs| {
            assert!(!xs.is_empty() && xs.len() <= 1024);
            samples += xs.len();
            Ok(xs
                .iter()
                .map(|&p| {
                    let [x, y, z] = std::array::from_fn(|i| p[i] - center[i]);
                    x * x + y * y + z * z - radius
                })
                .collect())
        })
        .unwrap();
        let triangles = mesh.triangles.len();
        let mut edges = HashMap::new();
        let mut volume = 0.;
        for [a, b, c] in mesh.triangles {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
            }
            let [[x, y, z], [a, b, c], [p, q, r]] = [a, b, c].map(|i| mesh.vertices[i as usize]);
            volume += x * (b * r - c * q) + y * (c * p - a * r) + z * (a * q - b * p);
        }
        assert!(edges.values().all(|&n| n == 2));
        assert!(volume > 0.);
        (samples, triangles)
    }

    fn check_sphere(resolution: usize) -> (usize, usize) {
        check_sphere_at(resolution, [0.; 3], 0.36)
    }

    #[test]
    fn sphere_is_closed_and_outward() {
        check_sphere(12);
    }

    #[test]
    fn refinement_adds_detail_without_sampling_the_dense_fine_grid() {
        let (coarse_samples, coarse_triangles) = check_sphere(64);
        let (fine_samples, fine_triangles) = check_sphere(128);
        let (detail_samples, detail_triangles) = check_sphere(256);
        assert_eq!(coarse_samples, 65usize.pow(3));
        assert!(fine_samples > coarse_samples);
        assert!(fine_samples < 129usize.pow(3) / 2);
        assert!(fine_triangles > 3 * coarse_triangles);
        assert!(detail_samples > fine_samples);
        assert!(detail_samples < 257usize.pow(3) / 8);
        assert!(detail_triangles > 3 * fine_triangles);
    }

    #[test]
    fn rejects_invalid_fields() {
        assert!(extract(8, |_| Ok(vec![])).is_err());
        assert!(extract(8, |xs| Ok(vec![1.; xs.len()])).is_err());
    }

    #[test]
    fn tiled_refinement_matches_dense_with_zero_corners_and_seams() {
        fn field(points: &[[f32; 3]]) -> Result<Vec<f32>> {
            Ok(points
                .iter()
                .map(|&[x, y, z]| x.abs() + y.abs() + z.abs() - 0.505)
                .collect())
        }

        fn triangles(mesh: Mesh) -> Vec<[[u32; 3]; 3]> {
            let mut triangles: Vec<_> = mesh
                .triangles
                .into_iter()
                .map(|tri| {
                    let tri = tri.map(|i| mesh.vertices[i as usize].map(f32::to_bits));
                    let first = (0..3).min_by_key(|&i| tri[i]).unwrap();
                    [tri[first], tri[(first + 1) % 3], tri[(first + 2) % 3]]
                })
                .collect();
            triangles.sort_unstable();
            triangles
        }

        let mut values = Vec::new();
        sample(64, 0..65usize.pow(3), &mut field, |_, v| values.push(v)).unwrap();
        let mut percentages = Vec::new();
        let tiled = extract_tiled(256, 64, &values, 4096, &mut field, &mut |done, tiles| {
            let (finished, total) = tiles.unwrap();
            assert!(finished <= total);
            assert_eq!(done, 20 + 80 * finished / total);
            percentages.push(done);
            Ok(())
        })
        .unwrap();
        assert_eq!(percentages.first(), Some(&20));
        assert_eq!(percentages.last(), Some(&100));
        assert!(percentages.windows(2).all(|pair| pair[0] <= pair[1]));
        let dense = extract(256, field).unwrap();
        assert_eq!(tiled.vertices.len(), dense.vertices.len());
        assert_eq!(triangles(tiled), triangles(dense));
    }

    #[test]
    fn sampler_combines_partial_batches_and_scatters_to_each_tile() {
        let refinement = |x| {
            Some(Refinement {
                region: Region::new([x, 0, 0], [x + 1, 0, 0]),
                values: vec![0.; 2],
                candidates: Vec::new(),
                queries: vec![0b11],
            })
        };
        let mut regions = [refinement(0), refinement(2)];
        let mut calls = 0;
        CoarseSampler::new(BATCH)
            .sample(4, true, &mut regions, &mut |points| {
                calls += 1;
                assert_eq!(points.len(), 4);
                Ok(points.iter().map(|p| p[0]).collect())
            })
            .unwrap();
        assert_eq!(calls, 1);
        for (slot, region) in regions.into_iter().enumerate() {
            let expected = [slot * 2, slot * 2 + 1].map(|id| point(id, 4)[0]);
            assert_eq!(region.unwrap().values.as_slice(), &expected);
        }
    }

    #[test]
    fn sampler_reuses_exact_final_boundary_values_within_and_across_batches() {
        let refinement = |x| {
            Some(Refinement {
                region: Region::new([x, 0, 0], [x + 1, 0, 0]),
                values: vec![f32::NAN; 2],
                candidates: vec![],
                queries: vec![0b11],
            })
        };
        for batch in [2, 4] {
            let mut regions = [refinement(0), refinement(1)];
            let mut sampled = Vec::new();
            CoarseSampler::new(batch)
                .sample(4, true, &mut regions, &mut |points| {
                    sampled.extend(points.iter().map(|p| p[0]));
                    Ok(points.iter().map(|p| p[0]).collect())
                })
                .unwrap();
            assert_eq!(sampled, [0, 1, 2].map(|id| point(id, 4)[0]));
            for (slot, region) in regions.into_iter().enumerate() {
                assert_eq!(
                    region.unwrap().values,
                    [slot, slot + 1].map(|id| point(id, 4)[0])
                );
            }
        }
    }

    #[test]
    fn high_resolutions_are_sparse_closed_and_outward() {
        let mut previous = 0;
        for resolution in [1024, 1536, 2048] {
            let (samples, triangles) = check_sphere_at(resolution, [0.004, 0.005, -0.002], 0.0016);
            assert!(samples < 1_000_000, "{resolution}: {samples} samples");
            assert!(
                triangles > 3 * previous / 2,
                "{resolution}: {triangles} triangles"
            );
            previous = triangles;
            eprintln!("{resolution}: {samples} samples, {triangles} triangles");
        }
    }

    #[test]
    fn empty_high_resolution_stops_at_the_base() {
        let mut samples = 0;
        let error = extract(2048, |xs| {
            samples += xs.len();
            Ok(vec![1.; xs.len()])
        })
        .err()
        .unwrap();
        assert_eq!(samples, 65usize.pow(3));
        assert_eq!(error.to_string(), "SDF has no surface in the sampled grid");
    }
}
