//! Arena reservation and GPU upload builders for Dynamic HC-4, Real Layer-1 PLE, and shared
//! Pass-1/Pass-2 `flash_next` linear/tensor streaming helpers.

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    load_dynamic_hc, load_linear, load_norm_f32, load_ple_meta, load_ple_proj,
    load_tensor_f16_bytes, probe_linear_dtype, DynamicHcPacked, HfDynamicHcMeta, HfPleMeta,
    PackedLinear, PleRamQuant, SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList};

use crate::causal_target::{upload_bytes_arena, UploadStagingRing, ZERO_ALLOC};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LinearWeight, PleTableState, WeightQuant,
};
use crate::flash_next::prep::budget::{HostMemoryPlan, PleHostStrategy};
use crate::flash_next::prep::ple_table::{
    open_direct_io_uring_with_cache, PleCache, PleTableBacking, PLE_CACHE_SETS, PLE_CACHE_WAYS,
};
use crate::lm_head::upload_packed_linear_arena;
use crate::EngineError;

#[inline]
pub(super) fn reserve_if(
    a: &mut DeviceArena,
    c: bool,
    n: usize,
) -> Result<ArenaAlloc, EngineError> {
    if c {
        Ok(a.reserve(n)?)
    } else {
        Ok(ZERO_ALLOC)
    }
}

pub(super) fn reserve_many<const N: usize>(
    a: &mut DeviceArena,
    sz: [usize; N],
) -> Result<[ArenaAlloc; N], EngineError> {
    let mut out = [ZERO_ALLOC; N];
    for (d, n) in out.iter_mut().zip(sz) {
        *d = a.reserve(n)?;
    }
    Ok(out)
}

#[inline]
pub(super) fn opt_slice(a: &DeviceArena, h: ArenaAlloc) -> Result<DevSlice, EngineError> {
    if h == ZERO_ALLOC {
        Ok(DevSlice::null())
    } else {
        Ok(DevSlice::from_alloc(a, h)?)
    }
}

pub(super) fn slices_from<const N: usize>(
    a: &DeviceArena,
    hs: [ArenaAlloc; N],
) -> Result<[DevSlice; N], EngineError> {
    let mut out = [DevSlice::null(); N];
    for (d, h) in out.iter_mut().zip(hs) {
        *d = opt_slice(a, h)?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LinearAlloc {
    pub(super) w: ArenaAlloc,
    pub(super) s: ArenaAlloc,
}

impl LinearAlloc {
    pub(super) fn reserve(
        a: &mut DeviceArena,
        q: WeightQuant,
        r: usize,
        c: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            w: a.reserve(q.qweight_bytes(r, c))?,
            s: a.reserve(q.scale_bytes(r, c))?,
        })
    }
    pub(super) fn probe(
        a: &mut DeviceArena,
        l: &SafetensorsLoader,
        p: &str,
        r: usize,
        c: usize,
    ) -> Result<Self, EngineError> {
        let q = WeightQuant::from_tensor_dtype(probe_linear_dtype(l, p, TensorDType::W4A16G128))?;
        Self::reserve(a, q, r, c)
    }
}

/// Scoped Pass-2 streaming uploader bundling `(arena, list, ring, loader, fp8, prefix)`.
pub(super) struct ArenaUploader<'a> {
    pub(super) arena: &'a mut DeviceArena,
    pub(super) list: &'a mut ImmediateList,
    pub(super) ring: &'a mut UploadStagingRing,
    pub(super) loader: &'a SafetensorsLoader,
    pub(super) fp8: (usize, usize),
    pub(super) prefix: &'a str,
}

impl ArenaUploader<'_> {
    pub(super) fn key(&self, rel: &str) -> String {
        if self.prefix.is_empty() {
            rel.to_owned()
        } else {
            format!("{}.{rel}", self.prefix)
        }
    }
    pub(super) fn bytes(&mut self, a: ArenaAlloc, d: &[u8]) -> Result<DevSlice, EngineError> {
        let dst = opt_slice(self.arena, a)?;
        if a != ZERO_ALLOC {
            upload_bytes_arena(self.arena, self.list, self.ring, dst, d)?;
        }
        Ok(dst)
    }
    pub(super) fn f32s(&mut self, a: ArenaAlloc, d: &[f32]) -> Result<DevSlice, EngineError> {
        self.bytes(a, bytemuck::cast_slice(d))
    }
    pub(super) fn f32(&mut self, rel: &str, a: ArenaAlloc) -> Result<DevSlice, EngineError> {
        if a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let d = self.loader.load_f32(&self.key(rel))?.1;
        self.f32s(a, &d)
    }
    pub(super) fn f16(&mut self, rel: &str, a: ArenaAlloc) -> Result<DevSlice, EngineError> {
        if a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let d = load_tensor_f16_bytes(self.loader, &self.key(rel))?.1;
        self.bytes(a, &d)
    }
    pub(super) fn norm(
        &mut self,
        rel: &str,
        zc: bool,
        a: ArenaAlloc,
    ) -> Result<DevSlice, EngineError> {
        if a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let w = load_norm_f32(self.loader, &self.key(rel), zc)?;
        self.f32s(a, &w)
    }
    pub(super) fn load_lin(&self, rel: &str) -> Result<PackedLinear, EngineError> {
        Ok(load_linear(
            self.loader,
            &self.key(rel),
            TensorDType::W4A16G128,
            self.fp8,
        )?)
    }
    pub(super) fn packed_at(
        &mut self,
        w: DevSlice,
        s: DevSlice,
        p: &PackedLinear,
    ) -> Result<(WeightQuant, f32), EngineError> {
        upload_bytes_arena(self.arena, self.list, self.ring, w, p.qweight_bytes())?;
        upload_bytes_arena(self.arena, self.list, self.ring, s, p.scale_bytes())?;
        Ok((WeightQuant::from_tensor_dtype(p.dtype())?, p.global_scale()))
    }
    pub(super) fn linear_dt(
        &mut self,
        a: LinearAlloc,
        rel: &str,
        dt: TensorDType,
    ) -> Result<LinearWeight, EngineError> {
        let p = load_linear(self.loader, &self.key(rel), dt, self.fp8)?;
        let [w, s] = slices_from(self.arena, [a.w, a.s])?;
        upload_packed_linear_arena(self.arena, self.list, self.ring, &p, w, s)
    }
    pub(super) fn linear(
        &mut self,
        a: LinearAlloc,
        rel: &str,
    ) -> Result<LinearWeight, EngineError> {
        self.linear_dt(a, rel, TensorDType::W4A16G128)
    }
    pub(super) fn dhc(
        &mut self,
        rel: &str,
        a: &DhcAllocs,
        norm: DevSlice,
        h: usize,
    ) -> Result<DynamicHcDeviceWeights, EngineError> {
        let p = load_dynamic_hc(
            self.loader,
            &self.key(rel),
            a.quant == WeightQuant::Q8G128,
            a.inject_w != ZERO_ALLOC,
        )?;
        upload_dhc(self.arena, self.list, self.ring, &p, a, norm, h)
    }
}

fn upload_raw_linear(
    a: &mut DeviceArena,
    l: &mut ImmediateList,
    r: &mut UploadStagingRing,
    al: LinearAlloc,
    data: (&[u8], &[u8]),
    quant: WeightQuant,
    dims: (usize, usize),
) -> Result<LinearWeight, EngineError> {
    let [w, s] = slices_from(a, [al.w, al.s])?;
    upload_bytes_arena(a, l, r, w, data.0)?;
    upload_bytes_arena(a, l, r, s, data.1)?;
    Ok(LinearWeight {
        quant,
        w,
        s,
        global_scale: 1.0,
        out_features: dims.0 as i32,
        in_features: dims.1 as i32,
    })
}

/// Intermediate arena handles for one Dynamic HC-4 block prior to `materialize()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DhcAllocs {
    quant: WeightQuant,
    lowrank: i32,
    up_k_pad: i32,
    down: LinearAlloc,
    up: LinearAlloc,
    inject_w: ArenaAlloc,
}

/// Reserves Dynamic HC-4 device tensors inside `weight_arena` from Pass-1 [`HfDynamicHcMeta`].
pub(crate) fn reserve_dhc(
    arena: &mut DeviceArena,
    meta: HfDynamicHcMeta,
    hidden: usize,
) -> Result<DhcAllocs, EngineError> {
    let (quant, hc_h) = (WeightQuant::from_tensor_dtype(meta.dtype)?, 4 * hidden);
    let (down, up) = (
        LinearAlloc::reserve(arena, quant, meta.lowrank, hc_h)?,
        LinearAlloc::reserve(arena, quant, hc_h, meta.up_k_pad)?,
    );
    let inject_w = reserve_if(arena, meta.has_inject, 4 * hc_h * 2)?;
    Ok(DhcAllocs {
        quant,
        lowrank: meta.lowrank as i32,
        up_k_pad: meta.up_k_pad as i32,
        down,
        up,
        inject_w,
    })
}

/// Uploads a typed [`DynamicHcPacked`] into materialized `weight_arena` handles.
pub(crate) fn upload_dhc(
    a: &mut DeviceArena,
    l: &mut ImmediateList,
    r: &mut UploadStagingRing,
    p: &DynamicHcPacked,
    al: &DhcAllocs,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let (hc_h, q) = (4 * hidden, al.quant);
    let (dd, ud) = ((al.lowrank as usize, hc_h), (hc_h, al.up_k_pad as usize));
    let (dp, up_d) = (
        (&p.down_qw[..], &p.down_sc[..]),
        (&p.up_qw[..], &p.up_sc[..]),
    );
    let down = upload_raw_linear(a, l, r, al.down, dp, q, dd)?;
    let up = upload_raw_linear(a, l, r, al.up, up_d, q, ud)?;
    let inject_w = if let Some(ij) = p
        .inject_f16
        .as_deref()
        .filter(|_| al.inject_w != ZERO_ALLOC)
    {
        let dst = DevSlice::from_alloc(a, al.inject_w)?;
        upload_bytes_arena(a, l, r, dst, ij)?;
        dst
    } else {
        DevSlice::null()
    };
    Ok(DynamicHcDeviceWeights {
        active: true,
        quant: q,
        lowrank: al.lowrank,
        up_k_pad: al.up_k_pad,
        hc_norm,
        down,
        up,
        inject_w,
    })
}

/// Real PLE arena allocation handles reserved prior to `weight_arena.materialize()`.
#[derive(Debug, Clone, Copy)]
pub(super) struct PleTableAllocs(WeightQuant, LinearAlloc, LinearAlloc, [ArenaAlloc; 4]);

/// Reserves Real Layer-1 PLE tensors in `weight_arena`.
pub(super) fn reserve_ple_table(
    a: &mut DeviceArena,
    h: usize,
    ck: usize,
    q: WeightQuant,
) -> Result<PleTableAllocs, EngineError> {
    let (hc, c4) = (4 * h, 16 * h);
    Ok(PleTableAllocs(
        q,
        LinearAlloc::reserve(a, q, hc, h)?,
        LinearAlloc::reserve(a, q, h, h)?,
        reserve_many(a, [c4, c4, c4, ck * c4])?,
    ))
}

/// Uploads Real Layer-1 PLE weights from HF safetensors and initializes the direct mmap / in-RAM backing.
pub(super) fn upload_ple_table(
    up: &mut ArenaUploader<'_>,
    cfg: &ModelConfig,
    lp: &str,
    hf_ple: &HfPleMeta,
    plan: (PleRamQuant, HostMemoryPlan),
    al: PleTableAllocs,
    conv_hist: DevSlice,
) -> Result<PleTableState, EngineError> {
    let (h, (ple_quant, host_plan), q) = (cfg.hidden_size as usize, plan, al.0);
    let proj = load_ple_proj(
        up.loader,
        lp,
        cfg.ple_layer,
        hf_ple.proj_dtype == TensorDType::Q8_0,
    )?;
    if WeightQuant::from_tensor_dtype(proj.dtype)? != q {
        return Err(EngineError::InvalidPle(
            "PLE projection quant mismatch between reserve and upload",
        ));
    }
    let meta = load_ple_meta(up.loader, lp, cfg.ple_layer, hf_ple.eos_token_id)?;
    let (kp, vp) = (
        (&proj.key_qw[..], &proj.key_sc[..]),
        (&proj.val_qw[..], &proj.val_sc[..]),
    );
    let key_proj = upload_raw_linear(up.arena, up.list, up.ring, al.1, kp, q, (4 * h, h))?;
    let val_proj = upload_raw_linear(up.arena, up.list, up.ring, al.2, vp, q, (h, h))?;
    let norm_key_w = up.f32s(al.3[0], &meta.norm_key_w)?;
    let norm_query_w = up.f32s(al.3[1], &meta.norm_query_w)?;
    let norm_conv_w = up.f32s(al.3[2], &meta.norm_conv_w)?;
    let conv_w = up.f32s(al.3[3], &meta.conv_w)?;

    let ple_dim = hf_ple.ple_dim;
    let ple_gib = hf_ple.shards.iter().map(|s| s.byte_len).sum::<u64>() as f64 / 1_073_741_824.0;
    let (backing, cache, cache_sets) = if host_plan.ple_strategy == PleHostStrategy::DirectIoUring {
        let init = open_direct_io_uring_with_cache(hf_ple, host_plan.ple_cache_sets)?;
        let mib = init.cache_bytes as f64 / 1_048_576.0;
        tracing::info!(
            ple_mmap_mode = "direct_io_uring",
            io_uring = init.io_uring_active,
            direct_io = init.direct_io_active,
            shards = hf_ple.shards.len(),
            ple_gib,
            cache_sets = init.cache_sets,
            cache_mib = format_args!("{mib:.1}"),
            "configured direct HF PLE O_DIRECT + io_uring strategy"
        );
        (init.backing, init.cache, init.cache_sets)
    } else {
        let b = if host_plan.ple_strategy == PleHostStrategy::RamPrewarmMmap {
            let b = PleTableBacking::open_direct_hf_mmap(hf_ple)?;
            if let PleTableBacking::DirectHfMmap {
                ref mmaps,
                ref spans,
                ..
            } = b
            {
                let mut per = vec![Vec::new(); mmaps.len()];
                for s in spans {
                    let len = (s.row_count as usize).saturating_mul(s.row_bytes);
                    if len > 0 {
                        per[s.mmap_idx].push((s.byte_offset, s.byte_offset.saturating_add(len)));
                    }
                }
                for (m, r) in mmaps.iter().zip(per) {
                    let _ = m.advise_hugepage();
                    m.prewarm_ranges_then_advise_random(r, 1);
                }
            }
            b
        } else {
            PleTableBacking::open_from_hf(hf_ple, ple_quant)?
        };
        let cache = PleCache::new(ple_dim, b.total_rows())?;
        (b, cache, PLE_CACHE_SETS)
    };
    tracing::info!(
        backing = backing.mode_name(),
        ple_dim,
        total_rows = backing.total_rows(),
        cache_sets,
        cache_ways = PLE_CACHE_WAYS,
        "initialized Layer-1 PLE table"
    );
    Ok(PleTableState {
        backing,
        cache,
        meta,
        key_proj,
        val_proj,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv_w,
        conv_hist,
    })
}
