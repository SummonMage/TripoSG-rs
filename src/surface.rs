use std::{collections::HashMap, error::Error};

use crate::mesh::Mesh;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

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
    let mut batch_ids = Vec::with_capacity(1024);
    let mut points = Vec::with_capacity(1024);
    loop {
        batch_ids.extend(ids.by_ref().take(1024));
        if batch_ids.is_empty() {
            return Ok(());
        }
        points.extend(batch_ids.iter().map(|&i| point(i, resolution)));
        let batch = sdf(&points)?;
        if batch.len() != points.len() || batch.iter().any(|v| !v.is_finite()) {
            return Err("invalid SDF batch".into());
        }
        for (i, v) in batch_ids.drain(..).zip(batch) {
            store(i, v);
        }
        points.clear();
    }
}

/// Double the grid, querying the field only in cells that straddle zero and
/// in a one-cell halo. Reuse sampled coarse corners and interpolate elsewhere.
fn refine(
    coarse: Vec<f32>,
    cells: usize,
    sdf: &mut impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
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
    sample(
        2 * cells,
        query
            .iter()
            .enumerate()
            .filter_map(|(i, &q)| q.then_some(i)),
        sdf,
        |i, v| fine[i] = v,
    )?;
    Ok(fine)
}

/// Sample a dense base and refine the surface before the tetrahedral split.
pub(crate) fn extract(
    resolution: usize,
    mut sdf: impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
) -> Result<Mesh> {
    let mut cells = resolution;
    while cells > 64 && cells % 2 == 0 {
        cells /= 2;
    }
    let count = (cells + 1).pow(3);
    let mut values = Vec::with_capacity(count);
    sample(cells, 0..count, &mut sdf, |_, v| values.push(v))?;
    while cells < resolution {
        values = refine(values, cells, &mut sdf)?;
        cells *= 2;
    }

    let n = resolution + 1;
    let point = |i| point(i, resolution);
    let mut mesh = Mesh {
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let mut edges = HashMap::new();
    let mut crossing = |a: usize, b: usize, vertices: &mut Vec<[f32; 3]>| {
        let (va, vb) = (values[a], values[b]);
        let key = if va == 0. {
            (a, a)
        } else if vb == 0. {
            (b, b)
        } else {
            (a.min(b), a.max(b))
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
    for z in 0..resolution {
        for y in 0..resolution {
            for x in 0..resolution {
                let i = (z * n + y) * n + x;
                let cube = [
                    i,
                    i + 1,
                    i + n,
                    i + n + 1,
                    i + n * n,
                    i + n * n + 1,
                    i + n * n + n,
                    i + n * n + n + 1,
                ];
                if cube
                    .iter()
                    .all(|&i| (values[i] < 0.) == (values[cube[0]] < 0.))
                {
                    continue;
                }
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
                        let v = cube[j];
                        if values[v] < 0. {
                            inside[ni] = v;
                            ni += 1;
                        } else {
                            outside[no] = v;
                            no += 1;
                        }
                    }
                    if ni == 0 || no == 0 {
                        continue;
                    }
                    let direction: [f32; 3] = sub(point(outside[0]), point(inside[0]));
                    let mut emit = |pairs: [(usize, usize); 3]| {
                        let mut tri = pairs.map(|(a, b)| crossing(a, b, &mut mesh.vertices));
                        if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                            return;
                        }
                        let [p, q, r] = tri.map(|i| mesh.vertices[i as usize]);
                        let [ax, ay, az] = sub(q, p);
                        let [bx, by, bz] = sub(r, p);
                        let [dx, dy, dz] = direction;
                        if (ay * bz - az * by) * dx
                            + (az * bx - ax * bz) * dy
                            + (ax * by - ay * bx) * dz
                            < 0.
                        {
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
        }
    }
    if mesh.triangles.is_empty() {
        return Err("SDF has no surface in the sampled grid".into());
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_sphere(resolution: usize) -> (usize, usize) {
        let mut samples = 0;
        let mesh = extract(resolution, |xs| {
            samples += xs.len();
            Ok(xs
                .iter()
                .map(|p| p.iter().map(|x| x * x).sum::<f32>() - 0.36)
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
}
