//! Static Hyper-Connections (`hc=4`) default parameters.

/// Default static 4-stream Hyper-Connections weights `[h_pre(4), h_post(4), h_res(16)]`.
pub const DEFAULT_HC_PARAMS: [f32; 24] = [
    0.25, 0.25, 0.25, 0.25, // h_pre
    1.0, 1.0, 1.0, 1.0, // h_post
    1.0, 0.0, 0.0, 0.0, // h_res row 0
    0.0, 1.0, 0.0, 0.0, // h_res row 1
    0.0, 0.0, 1.0, 0.0, // h_res row 2
    0.0, 0.0, 0.0, 1.0, // h_res row 3
];
