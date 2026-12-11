//! AMD host workarounds, ported from `iceboerg00/larp-amd` (GPL-3.0-or-later,
//! amd-4.6.1). Everything here is off unless [`set_host_amd`] said the host GPU
//! is AMD, so NVIDIA and Intel translations are unchanged.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static HOST_AMD: AtomicBool = AtomicBool::new(false);
static HOST_RDNA2: AtomicBool = AtomicBool::new(false);

/// The optimiser passes larp-amd runs (dead code, folding, reuse, facts, loads,
/// first-lane, fixed). VODKA's further passes are left off on AMD: its driver
/// compiler is not tested against what they make.
pub(super) const AMD_PASSES: u32 = 0x7F;

/// Tells the translator whether the host GPU is AMD (`VendorId == 0x1002`).
pub fn set_host_amd(on: bool) {
    HOST_AMD.store(on, Relaxed);
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`host_amd`] as given.
    static TEST_HOST_AMD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether [`set_host_amd`] said the host GPU is AMD.
pub fn host_amd() -> bool {
    #[cfg(test)]
    if let Some(amd) = TEST_HOST_AMD.get() {
        return amd;
    }
    HOST_AMD.load(Relaxed)
}

/// Tells the translator whether the host GPU is AMD RDNA 2 (RX 6000).
pub fn set_host_rdna2(on: bool) {
    HOST_RDNA2.store(on, Relaxed);
}

/// Whether [`set_host_rdna2`] said the host GPU is RDNA 2.
pub fn host_rdna2() -> bool {
    HOST_RDNA2.load(Relaxed)
}

fn switch(name: &str) -> Option<bool> {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// UAV fences ahead of the BVH builder's atomics (`LARP_BVH_FENCES=0|1`,
/// default on AMD).
pub fn bvh_fences_enabled() -> bool {
    switch("LARP_BVH_FENCES").unwrap_or_else(host_amd)
}

/// Whether a pixel program's heap index not marked non-uniform is read as one
/// value for the wave before its handle is made (`LARP_HEAP_FIRST_LANE=0|1`,
/// default on AMD). AMD's Windows driver makes a wrong address from a per-lane
/// loaded index in a pixel program's divergent code, and the device is lost
/// (larp-amd issues 13 and 247).
pub fn heap_first_lane() -> bool {
    switch("LARP_HEAP_FIRST_LANE").unwrap_or_else(host_amd)
}

/// RX 6000: the compute program whose every heap index is marked non-uniform
/// (first-cutscene and damage-effect crash, larp-amd issue 13).
const RDNA2_NONUNIFORM: [u64; 1] = [0x3e28_ebd6_128b_d351];

/// `LARP_HEAP_NONUNIFORM`: `off` none, `on` the RX 6000 list on any host, or
/// 16-digit program hashes separated by commas.
fn heap_nonuniform_programs() -> Vec<u64> {
    let value = std::env::var("LARP_HEAP_NONUNIFORM").unwrap_or_default();
    parse_nonuniform(&value, host_amd() && host_rdna2())
}

fn parse_nonuniform(value: &str, rdna2: bool) -> Vec<u64> {
    let host = || if rdna2 { RDNA2_NONUNIFORM.to_vec() } else { Vec::new() };
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "default" => host(),
        "off" | "0" | "none" => Vec::new(),
        "on" | "1" => RDNA2_NONUNIFORM.to_vec(),
        list => {
            let named: Vec<u64> = list
                .split(',')
                .map(str::trim)
                .filter(|h| h.len() == 16)
                .filter_map(|h| u64::from_str_radix(h, 16).ok())
                .collect();
            if named.is_empty() { host() } else { named }
        }
    }
}

/// Whether the program being emitted has every heap index marked non-uniform.
pub(super) fn heap_nonuniform_here() -> bool {
    let hash = super::by_hash::current_hash();
    hash != 0 && heap_nonuniform_programs().contains(&hash)
}

/// Pixel programs that removed the device on AMD cards unless their killed
/// lanes leave at the kill, in order.
const NO_LIVE_QUADS: [u64; 5] = [
    0x35df_f737_5942_8365,
    0x43fc_2af1_f709_20f1,
    0x59b1_ba49_4f18_c894,
    0xb375_6505_5f2f_7d3b,
    0xc10e_7d95_d826_6d2a,
];

/// Whether the pixel program `hash` is translated with its killed lanes leaving
/// at the kill (`LARP_NO_LIVE_QUADS`: `0` none, `1` every one, unset the AMD
/// list on an AMD host).
pub(super) fn leaves_at_kill(hash: u64) -> bool {
    match switch("LARP_NO_LIVE_QUADS") {
        Some(all) => all,
        None => host_amd() && NO_LIVE_QUADS.binary_search(&hash).is_ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `waveReadLaneFirst` calls a pixel program's one heap handle adds.
    fn first_lane_reads(amd: bool, pixel: bool, nonuniform: bool) -> bool {
        use crate::emit::shader::{HEAP_HANDLES, Shader};
        let was = TEST_HOST_AMD.replace(Some(amd));
        let mut s = Shader::new(pixel);
        let b = s.entry;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let index = s.op(b, "binary.i32", crate::emit::bitcode::Attr::ReadNone, i32t, 40, &[zero, zero]);
        let before = s.flags;
        s.heap_handle(b, index, false, nonuniform, (11, 0));
        HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        TEST_HOST_AMD.set(was);
        before & crate::emit::shader::flags::WAVE_OPS == 0 && s.flags & crate::emit::shader::flags::WAVE_OPS != 0
    }

    #[test]
    fn heap_index_is_read_once_per_wave_on_amd_pixel_programs_only() {
        assert!(first_lane_reads(true, true, false));
        assert!(!first_lane_reads(false, true, false), "NVIDIA unchanged");
        assert!(!first_lane_reads(true, false, false), "compute keeps each lane's index");
        assert!(!first_lane_reads(true, true, true), "a non-uniform index stays one");
    }

    #[test]
    fn amd_keeps_only_larp_amds_passes() {
        let was = TEST_HOST_AMD.replace(Some(true));
        let amd = crate::emit::shader_opt();
        TEST_HOST_AMD.set(Some(false));
        let other = crate::emit::shader_opt();
        TEST_HOST_AMD.set(was);
        if std::env::var_os("LARP_SHADER_OPT").is_none() {
            assert_eq!(amd, AMD_PASSES);
            assert!(other & !AMD_PASSES != 0);
        }
    }

    #[test]
    fn known_crashing_pixel_programs_leave_at_the_kill_on_amd_only() {
        let was = TEST_HOST_AMD.replace(Some(true));
        let amd = leaves_at_kill(NO_LIVE_QUADS[0]);
        TEST_HOST_AMD.set(Some(false));
        let other = leaves_at_kill(NO_LIVE_QUADS[0]);
        TEST_HOST_AMD.set(was);
        if std::env::var_os("LARP_NO_LIVE_QUADS").is_none() {
            assert!(amd && !other);
        }
    }

    #[test]
    fn no_live_quads_list_is_sorted() {
        assert!(NO_LIVE_QUADS.is_sorted());
    }

    #[test]
    fn nonuniform_list_follows_the_host() {
        assert_eq!(parse_nonuniform("", true), RDNA2_NONUNIFORM);
        assert!(parse_nonuniform("", false).is_empty());
        assert!(parse_nonuniform("off", true).is_empty());
        assert_eq!(parse_nonuniform("on", false), RDNA2_NONUNIFORM);
        assert_eq!(parse_nonuniform("3e7c51f5a390d0f0", false), [0x3e7c_51f5_a390_d0f0]);
    }
}
