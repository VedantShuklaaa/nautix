pub fn softmax(score: &[f32]) -> Vec<f32> {
    if score.is_empty() {
        return Vec::new();
    }

    let m = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    let exp: Vec<f32> = score.iter().map(|&s| (s - m).exp()).collect();
    let sum: f32 = exp.iter().sum();

    exp.iter().map(|&e| e / sum).collect()
}
