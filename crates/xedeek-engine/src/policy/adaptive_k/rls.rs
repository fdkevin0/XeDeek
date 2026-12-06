//! Within-request Huber-clamped centered 1D forgetting RLS marginal verify slope estimator.

/// Cold-start marginal verify slope prior (ms/tok).
pub const DEFAULT_RLS_SLOPE_MS: f64 = 5.0;
/// Lower clamp on live RLS verify slope (ms/tok).
pub const MIN_RLS_SLOPE_MS: f64 = 1.0;
/// Upper clamp on live RLS verify slope (ms/tok).
pub const MAX_RLS_SLOPE_MS: f64 = 15.0;
/// Upper clamp on explicit slope overrides (ms/tok).
pub const MAX_OVERRIDE_SLOPE_MS: f64 = 50.0;
/// Exponential forgetting factor for within-request RLS.
pub const VERIFY_RLS_LAMBDA: f64 = 0.98;
/// Huber residual clamp (ms) bounding single-round leverage.
pub const HUBER_DELTA_MS: f64 = 10.0;
/// Stall rejection multiplier (`verify_ms > 1.75 * predicted`).
pub const VERIFY_STALL_GATE: f64 = 1.75;
/// Minimum centered updates before trusting live RLS slope.
pub const VERIFY_RLS_MIN_SAMPLES: u64 = 6;

#[derive(Clone, Debug)]
pub(crate) struct VerifySlopeRls {
    req_m_mean: f64,
    req_v_mean: f64,
    req_v_count: u64,
    rls_sxx: f64,
    rls_sxy: f64,
    rls_samples: u64,
    rls_m_mask: u32,
    has_override: bool,
    override_val: f64,
}

impl VerifySlopeRls {
    pub fn new(config_override: f64) -> Self {
        let mut has_override = false;
        let mut override_val = DEFAULT_RLS_SLOPE_MS;
        if config_override.is_finite() && config_override >= 0.0 {
            has_override = true;
            override_val = config_override.clamp(0.0, MAX_OVERRIDE_SLOPE_MS);
        }
        Self {
            req_m_mean: 0.0,
            req_v_mean: 0.0,
            req_v_count: 0,
            rls_sxx: 0.0,
            rls_sxy: 0.0,
            rls_samples: 0,
            rls_m_mask: 0,
            has_override,
            override_val,
        }
    }

    pub fn reset_all(&mut self) {
        self.reset_request();
        self.rls_sxx = 0.0;
        self.rls_sxy = 0.0;
        self.rls_samples = 0;
        self.rls_m_mask = 0;
    }

    pub fn reset_request(&mut self) {
        self.req_m_mean = 0.0;
        self.req_v_mean = 0.0;
        self.req_v_count = 0;
    }

    pub fn record(&mut self, verify_m: usize, verify_ms: f64) {
        if verify_m == 0 || !verify_ms.is_finite() || verify_ms <= 0.0 {
            return;
        }
        let x = verify_m as f64;
        if self.req_v_count == 0 {
            if verify_m < 32 {
                self.rls_m_mask |= 1u32 << (verify_m as u32);
            }
            self.req_m_mean = x;
            self.req_v_mean = verify_ms;
            self.req_v_count = 1;
            return;
        }
        // Guard against a cold/paging spike on sample 0 poisoning the request mean.
        if self.req_v_count == 1 && verify_ms < 0.5 * self.req_v_mean {
            if verify_m < 32 {
                self.rls_m_mask |= 1u32 << (verify_m as u32);
            }
            self.req_m_mean = x;
            self.req_v_mean = verify_ms;
            return;
        }
        let beta_cur = self.slope_ms();
        let dm_prev = x - self.req_m_mean;
        if verify_ms > VERIFY_STALL_GATE * (self.req_v_mean + beta_cur * dm_prev.max(0.0)) {
            return;
        }
        if verify_m < 32 {
            self.rls_m_mask |= 1u32 << (verify_m as u32);
        }
        let dv_prev = verify_ms - self.req_v_mean;
        self.req_v_count += 1;
        let inv_n = 1.0 / (self.req_v_count as f64);
        self.req_m_mean += dm_prev * inv_n;
        self.req_v_mean += dv_prev * inv_n;
        let dm = x - self.req_m_mean;
        let dv = verify_ms - self.req_v_mean;
        if dm_prev.abs() > 1e-9 {
            let resid = dv - beta_cur * dm;
            let dv_huber = if resid.abs() <= HUBER_DELTA_MS {
                dv
            } else {
                beta_cur * dm + resid.clamp(-HUBER_DELTA_MS, HUBER_DELTA_MS)
            };
            self.rls_sxx = VERIFY_RLS_LAMBDA * self.rls_sxx + dm_prev * dm;
            self.rls_sxy = VERIFY_RLS_LAMBDA * self.rls_sxy + dm_prev * dv_huber;
            self.rls_samples += 1;
        }
    }

    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.rls_samples
    }

    #[must_use]
    pub const fn distinct_m(&self) -> usize {
        self.rls_m_mask.count_ones() as usize
    }

    #[must_use]
    pub fn ready(&self) -> bool {
        self.rls_samples >= VERIFY_RLS_MIN_SAMPLES && self.distinct_m() >= 2 && self.rls_sxx > 1e-6
    }

    #[must_use]
    pub fn slope_ms(&self) -> f64 {
        if self.has_override {
            return self.override_val;
        }
        if !self.ready() {
            return DEFAULT_RLS_SLOPE_MS;
        }
        let beta1 = self.rls_sxy / self.rls_sxx;
        if !beta1.is_finite() {
            return DEFAULT_RLS_SLOPE_MS;
        }
        beta1.clamp(MIN_RLS_SLOPE_MS, MAX_RLS_SLOPE_MS)
    }
}
