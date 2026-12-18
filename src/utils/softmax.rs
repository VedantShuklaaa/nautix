pub fn softmax(score: &[f32]) -> Vec<f32> {
    if score.is_empty() {
        return Vec::new();
    }

    let m = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    let exp: Vec<f32> = score.iter().map(|&s| (s - m).exp()).collect();
    let sum: f32 = exp.iter().sum();

    exp.iter().map(|&e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn basic() {
        let out = softmax(&[4.0, 2.0]);
        assert!(approx(out[0], 0.8808) && approx(out[1], 0.1192));
    }

    #[test]
    fn uniform() {
        let out = softmax(&[1.0, 1.0, 1.0]);
        assert!(out.iter().all(|&p| approx(p, 1.0 / 3.0)));
    }

    #[test]
    fn large_values_no_nan() {
        let out = softmax(&[1000.0, 1000.0]);
        assert!(approx(out[0], 0.5) && approx(out[1], 0.5));
        let out = softmax(&[1000.0, 0.0]);
        assert!(approx(out[0], 1.0) && approx(out[1], 0.0));
    }

    #[test]
    fn negatives() {
        let out = softmax(&[-1.0, -2.0, -3.0]);
        assert!(approx(out[0], 0.6652) && approx(out[1], 0.2447) && approx(out[2], 0.0900));
    }

    #[test]
    fn sums_to_one() {
        let out = softmax(&[0.3, -1.2, 5.0, 2.2]);
        assert!(approx(out.iter().sum::<f32>(), 1.0));
    }

    #[test]
    fn shift_invariant() {
        let a = softmax(&[1.0, 2.0, 3.0]);
        let b = softmax(&[101.0, 102.0, 103.0]);
        assert!(a.iter().zip(&b).all(|(x, y)| approx(*x, *y)));
    }

    #[test]
    fn empty_and_single() {
        assert!(softmax(&[]).is_empty());
        assert_eq!(softmax(&[7.0]), vec![1.0]);
    }
}
