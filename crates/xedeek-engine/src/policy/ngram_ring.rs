//! Shared fixed-capacity rolling N-gram ring buffer and 4-way recency hash index.

/// Rolling history and hash table capacity (power of two).
pub(crate) const NGRAM_RING_CAP: usize = 16_384;
const NGRAM_RING_MASK: usize = NGRAM_RING_CAP - 1;
/// Number of recency-ordered candidate positions stored per hash bucket.
pub(crate) const NGRAM_WAYS: usize = 4;

/// Fixed-capacity rolling N-gram ring with an $O(1)$-resettable 4-way recency hash table.
#[derive(Clone, Debug)]
pub(crate) struct NgramRingIndex<const N: usize> {
    hist: Vec<i32>,
    count: u32,
    gen_id: u16,
    table_hash: Vec<u64>,
    table_pos: Vec<[u32; NGRAM_WAYS]>,
    table_gen: Vec<u16>,
}

impl<const N: usize> Default for NgramRingIndex<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> NgramRingIndex<N> {
    #[must_use]
    pub(crate) fn new() -> Self {
        const { assert!(N >= 1 && N <= 4, "NgramRingIndex requires 1 <= N <= 4") };
        Self {
            hist: vec![0; NGRAM_RING_CAP],
            count: 0,
            gen_id: 1,
            table_hash: vec![0; NGRAM_RING_CAP],
            table_pos: vec![[0; NGRAM_WAYS]; NGRAM_RING_CAP],
            table_gen: vec![0; NGRAM_RING_CAP],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.count = 0;
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.table_gen.fill(0);
            self.gen_id = 1;
        }
    }

    pub(crate) fn push(&mut self, tok: i32) {
        self.hist[(self.count as usize) & NGRAM_RING_MASK] = tok;
        self.count = self.count.wrapping_add(1);
        if self.count >= N as u32 {
            let key: [i32; N] = core::array::from_fn(|i| self.at(self.count - N as u32 + i as u32));
            let h = hash_ngram(key);
            let slot = (h as usize) & NGRAM_RING_MASK;
            if self.table_gen[slot] == self.gen_id && self.table_hash[slot] == h {
                self.table_pos[slot].rotate_right(1);
                self.table_pos[slot][0] = self.count;
            } else {
                self.table_hash[slot] = h;
                self.table_pos[slot] = [self.count, 0, 0, 0];
                self.table_gen[slot] = self.gen_id;
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn count(&self) -> u32 {
        self.count
    }

    #[inline]
    #[must_use]
    pub(crate) fn at(&self, abs_idx: u32) -> i32 {
        self.hist[(abs_idx as usize) & NGRAM_RING_MASK]
    }

    #[inline]
    #[must_use]
    pub(crate) fn lookup_candidates(&self, key: [i32; N]) -> Option<&[u32; NGRAM_WAYS]> {
        let h = hash_ngram(key);
        let slot = (h as usize) & NGRAM_RING_MASK;
        (self.table_gen[slot] == self.gen_id && self.table_hash[slot] == h)
            .then_some(&self.table_pos[slot])
    }

    #[must_use]
    pub(crate) fn best_suffix_match(
        &self,
        key: [i32; N],
        min_ml: u32,
        max_check: u32,
        cand_end: u32,
        min_avail: usize,
        total_len: u32,
        seq_at: impl Fn(u32) -> i32,
    ) -> Option<u32> {
        let win_lo = self.count.saturating_sub(NGRAM_RING_CAP as u32);
        let (mut best_cand, mut best_ml) = (0u32, 0u32);
        for &cand in self.lookup_candidates(key)? {
            if cand == 0
                || cand >= cand_end
                || cand < min_ml
                || cand - min_ml < win_lo
                || ((cand_end - cand) as usize) < min_avail
            {
                continue;
            }
            let cap = max_check.min(cand - win_lo);
            let mut ml = 0u32;
            while ml < cap && self.at(cand - 1 - ml) == seq_at(total_len - 1 - ml) {
                ml += 1;
            }
            if ml >= min_ml && ml > best_ml {
                (best_ml, best_cand) = (ml, cand);
                if ml >= max_check {
                    break;
                }
            }
        }
        (best_cand != 0).then_some(best_cand)
    }

    pub(crate) fn copy_from(&self, start: u32, out: &mut [i32]) -> usize {
        for (j, dst) in out.iter_mut().enumerate() {
            *dst = self.at(start + j as u32);
        }
        out.len()
    }
}

#[inline]
fn hash_ngram<const N: usize>(tokens: [i32; N]) -> u64 {
    const MULTS: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
        0x9E37_79B9_7F4A_7C15,
    ];
    let mut h = u64::from(tokens[0] as u32).wrapping_mul(MULTS[0]);
    for (i, &tok) in tokens.iter().enumerate().skip(1) {
        h = (h ^ u64::from(tok as u32)).wrapping_mul(MULTS[i & 3]);
    }
    h ^ (h >> 31)
}
