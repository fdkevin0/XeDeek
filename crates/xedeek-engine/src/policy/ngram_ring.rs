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
        let idx = (self.count as usize) & NGRAM_RING_MASK;
        self.hist[idx] = tok;
        self.count = self.count.wrapping_add(1);

        if self.count >= N as u32 {
            let mut key = [0i32; N];
            for (offset, dst) in key.iter_mut().enumerate() {
                *dst = self.at(self.count - (N as u32) + (offset as u32));
            }
            let h = hash_ngram(key);
            let slot = (h as usize) & NGRAM_RING_MASK;
            if self.table_gen[slot] == self.gen_id && self.table_hash[slot] == h {
                let pos = &mut self.table_pos[slot];
                pos.rotate_right(1);
                pos[0] = self.count;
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
        if self.table_gen[slot] == self.gen_id && self.table_hash[slot] == h {
            Some(&self.table_pos[slot])
        } else {
            None
        }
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
