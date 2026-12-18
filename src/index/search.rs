use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::index::build_index::Chunk;

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub id: usize,
    pub score: f32,
}

/// Inner product. Equals cosine similarity when both vectors are unit length.
/// Panics if the dimensions differ (means a different model produced them).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector dimension mismatch");
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    let mut acc = [0f32; 8];
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Heap entry. Higher score is "greater"; on ties the lower id is "greater",
/// so results are deterministic.
struct Scored {
    score: f32,
    id: usize,
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Step 2: exact MIPS. Returns up to `k` hits, best first.
/// Keeps a min-heap of size k: O(N log k) instead of sorting all N scores.
pub fn top_k(query: &[f32], index: &[Chunk], k: usize) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Reverse<Scored>> = BinaryHeap::with_capacity(k + 1);

    for chunk in index {
        let score = dot(query, &chunk.vector);
        if !score.is_finite() {
            continue; // NaN/inf would corrupt the ranking
        }
        let cand = Scored {
            score,
            id: chunk.id,
        };
        if heap.len() < k {
            heap.push(Reverse(cand));
        } else if cand > heap.peek().unwrap().0 {
            heap.pop(); // evict current worst
            heap.push(Reverse(cand));
        }
    }

    let mut hits: Vec<Hit> = heap
        .into_iter()
        .map(|Reverse(s)| Hit {
            id: s.id,
            score: s.score,
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(id: usize, v: &[f32]) -> Chunk {
        Chunk {
            id,
            text: format!("chunk {id}"),
            vector: v.to_vec(),
        }
    }

    #[test]
    fn dot_basic() {
        assert_eq!(dot(&[1.0, 2.0], &[2.0, 1.0]), 4.0);
        assert_eq!(dot(&[1.0, 2.0], &[0.0, 1.0]), 2.0);
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    #[should_panic]
    fn dot_dimension_mismatch_panics() {
        dot(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    fn paper_example_scores() {
        // q = [1,2], A = [2,1], B = [0,1] -> scores 4 and 2
        let idx = vec![c(0, &[2.0, 1.0]), c(1, &[0.0, 1.0])];
        let hits = top_k(&[1.0, 2.0], &idx, 2);
        assert_eq!(hits[0], Hit { id: 0, score: 4.0 });
        assert_eq!(hits[1], Hit { id: 1, score: 2.0 });
    }

    #[test]
    fn results_sorted_best_first() {
        let idx = vec![c(0, &[0.1]), c(1, &[0.9]), c(2, &[0.5]), c(3, &[0.7])];
        let ids: Vec<usize> = top_k(&[1.0], &idx, 3).iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![1, 3, 2]);
    }

    #[test]
    fn k_larger_than_index_returns_all() {
        let idx = vec![c(0, &[1.0]), c(1, &[2.0])];
        assert_eq!(top_k(&[1.0], &idx, 10).len(), 2);
    }

    #[test]
    fn k_zero_and_empty_index() {
        let idx = vec![c(0, &[1.0])];
        assert!(top_k(&[1.0], &idx, 0).is_empty());
        assert!(top_k(&[1.0], &[], 5).is_empty());
    }

    #[test]
    fn ties_are_deterministic_lowest_id_first() {
        let idx = vec![c(0, &[1.0]), c(1, &[1.0]), c(2, &[1.0])];
        let ids: Vec<usize> = top_k(&[1.0], &idx, 2).iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![0, 1]);
    }

    #[test]
    fn non_finite_scores_are_skipped() {
        let idx = vec![c(0, &[f32::NAN]), c(1, &[0.5]), c(2, &[f32::INFINITY])];
        let hits = top_k(&[1.0], &idx, 3);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 1);
    }

    #[test]
    fn matches_full_sort_on_pseudo_random_data() {
        // deterministic LCG, no rand crate
        let mut state: u64 = 12345;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let dim = 8;
        let idx: Vec<Chunk> = (0..200)
            .map(|id| Chunk {
                id,
                text: String::new(),
                vector: (0..dim).map(|_| next()).collect(),
            })
            .collect();
        let q: Vec<f32> = (0..dim).map(|_| next()).collect();

        let mut expected: Vec<(usize, f32)> =
            idx.iter().map(|ch| (ch.id, dot(&q, &ch.vector))).collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let got = top_k(&q, &idx, 10);
        let got_ids: Vec<usize> = got.iter().map(|h| h.id).collect();
        let want_ids: Vec<usize> = expected.iter().take(10).map(|e| e.0).collect();
        assert_eq!(got_ids, want_ids);
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    const DIM: usize = 384;
    const K: usize = 4;

    fn rand_unit(state: &mut u64) -> Vec<f32> {
        let mut v: Vec<f32> = (0..DIM)
            .map(|_| {
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// cargo test --release bench_top_k -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_top_k() {
        for &n in &[1_000usize, 10_000, 100_000] {
            let mut state = 42u64;
            let index: Vec<Chunk> = (0..n)
                .map(|id| Chunk {
                    id,
                    text: String::new(),
                    vector: rand_unit(&mut state),
                })
                .collect();
            let query = rand_unit(&mut state);

            for _ in 0..50 {
                std::hint::black_box(top_k(&query, &index, K));
            }

            let runs = 1000;
            let mut ns: Vec<u128> = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = Instant::now();
                std::hint::black_box(top_k(&query, &index, K));
                ns.push(t.elapsed().as_nanos());
            }
            ns.sort_unstable();
            println!(
                "n={n:>7}  p50={:>8.1} us  p99={:>8.1} us",
                ns[runs / 2] as f64 / 1000.0,
                ns[runs * 99 / 100] as f64 / 1000.0
            );
        }
    }
}
