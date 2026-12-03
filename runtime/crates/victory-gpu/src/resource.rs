//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// Width, height, format and levels (`crate::texstore`).
    pub(crate) fn shape(&self) -> [u32; 4] {
        [self.width as u32, self.height, self.format, u32::from(self.mip_levels)]
    }

    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (A4B4G4R4: 2 bytes).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 | 191 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(windows)]
impl Twin {
    /// The bytes the host gives its textures (`host::retired_bytes`).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.colour.host_bytes() + self.plane.as_ref().map_or(0, |p| p.host_bytes())
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The textures shaders write for `this`, a depth texture with twins: its
/// colour twin ([`twin_resource`]) and, with a stencil plane, the twin of its
/// depth plane ([`twin_plane_resource`]); one look for both.
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))] // (tests; barriers take `host_copy_and_twin`)
pub(crate) fn twin_textures<'a>(
    this: This,
) -> Option<(
    &'a windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
)> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    unsafe {
        Some((
            &*std::ptr::from_ref(&twin.colour.texture),
            twin.plane
                .as_ref()
                .map(|p| &*std::ptr::from_ref(&p.texture)),
        ))
    }
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::made(&host.device, &texture, false, false, std::panic::Location::caller());
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::made(&host.device, &texture, false, false, std::panic::Location::caller());
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// For tests: a location's subresource index, as a copy location of
    /// type 0 holds it in this place.
    #[cfg(test)]
    pub(crate) fn subresource(index: u32) -> Self {
        Self { offset: u64::from(index), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 }
    }

    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: u32::MAX,
    width: u32::MAX,
    height: u32::MAX,
    depth: u32::MAX,
    row_pitch: u32::MAX,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.checked_next_multiple_of(PITCH)?).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = desc.width.checked_shr(mip)?.max(1).checked_next_multiple_of(block)?;
    let height = u64::from(desc.height)
        .checked_shr(mip)?
        .max(1)
        .checked_next_multiple_of(block)?;
    let depth = if desc.dimension == TEXTURE_3D {
        u32::from(desc.depth_or_array_size).checked_shr(mip)?.max(1)
    } else {
        1
    };
    let row_size = (width / block).checked_mul(element)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.checked_next_multiple_of(pitch_alignment)?).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries relative to the upload buffer's base offset.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let write = |i, layout, row_count, row_size| {
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    };
    let total_bytes = desc.and_then(|desc| {
        if desc.sample_count > 1 && desc.mip_levels != 1 {
            return None;
        }
        let stop = first.checked_add(count)?;
        let mut end = 0u64;
        for (i, index) in (first..stop).enumerate() {
            let (mut footprint, row_count, row_size) = subresource(desc, index)?;
            let offset = end.checked_next_multiple_of(PLACEMENT)?;
            let lines = u64::from(row_count) * u64::from(footprint.depth);
            let preceding_rows = u64::from(footprint.row_pitch).checked_mul(lines.saturating_sub(1))?;
            end = offset.checked_add(preceding_rows)?.checked_add(row_size)?;
            // D3D12 adds BaseOffset after placement. It does not affect the relative size.
            footprint.offset = base.wrapping_add(offset);
            write(i, footprint, row_count, row_size);
        }
        Some(end)
    });
    if total_bytes.is_none() {
        for i in 0..count as usize {
            write(i, NO_FOOTPRINT, u32::MAX, u64::MAX);
        }
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(total_bytes.unwrap_or(u64::MAX)) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one's fields, then a sampler feedback
/// mip region (width, height, depth) straight after the last of them, where
/// the plain one has its padding: 64 bytes, not the plain one's 56 and 12
/// more. (Laid out as 72, every description after the first in an array was
/// read 8 bytes further off than the one before.)
#[repr(C, align(8))]
pub(crate) struct ResourceDesc1 {
    fields: [u8; RESOURCE_DESC_FIELDS],
    mip_region: [u32; 3],
}
/// The bytes of a description before its trailing padding.
const RESOURCE_DESC_FIELDS: usize = 52;
const _: () = assert!(size_of::<ResourceDesc1>() == 64);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

impl ResourceDesc1 {
    /// The plain description this one starts with.
    fn plain(&self) -> ResourceDesc {
        let mut desc = std::mem::MaybeUninit::<ResourceDesc>::zeroed();
        // SAFETY: the fields are the plain description's first 52 bytes, the
        // rest of it padding (zeroed); every bit pattern the title can pass
        // is read as the plain one is read from its own memory.
        unsafe {
            std::ptr::copy_nonoverlapping(self.fields.as_ptr(), desc.as_mut_ptr().cast::<u8>(), RESOURCE_DESC_FIELDS);
            desc.assume_init()
        }
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x2f8 (`ID3D12Device4`): [`allocation_info`], also telling
/// where each resource goes.
pub(crate) extern "system" fn allocation_info1(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter(), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let plain: Vec<ResourceDesc> = descs.iter().map(ResourceDesc1::plain).collect();
    let total = place(plain.iter(), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        crate::heapbook::note(crate::heapbook::Part::TitleHeaps, layout.size() as u64, true);
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            _ => {
                crate::heapbook::note(crate::heapbook::Part::TitleHeaps, self.layout.size() as u64, false);
                // SAFETY: allocated in `new` with this layout.
                unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
            }
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Made whole from the store (`crate::texstore`): its levels below the
    /// first one title memory holds, until a list copies them; then how
    /// many levels the copy put in (its views show them).
    pub(crate) prefill: std::sync::Mutex<Option<(u32, std::sync::Arc<Vec<u8>>)>>,
    pub(crate) prefilled: std::sync::atomic::AtomicU32,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Plane-1 (stencil) state for two-plane depth/stencil textures only
    /// (`planes == 2`). Never read or written for colour or single-plane textures.
    stencil_state: std::sync::atomic::AtomicU32,
    /// Number of D3D12 format planes (`2` for DXGI 19/20/44/45 depth-stencil
    /// formats, `1` for every colour and single-plane depth format).
    planes: u8,
    /// Subresources per plane (`mip_levels * array_size`, `mip_levels` for 3D).
    /// Plane 0 covers `0..plane_stride`, plane 1 covers `plane_stride..2*plane_stride`.
    plane_stride: u32,
}

/// What a host copy was filled with last: the first level of it, the hash
/// of the title memory it was read from (`[base, base + bytes_from(first))`),
/// and samples of the same bytes level by level, taken as it was filled
/// ([`crate::texture::level_prints`]; only with `VICTORY_KEEP_CHECKED=1`).
/// The last two tell whether another texture a slot is rewritten with holds
/// the bytes this one shows (`crate::descriptor::host` `same_texture`).
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest, crate::texture::Prints)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// Its last release waited and it left the tables it is entered in only
    /// when made (the textures' table, the buffers') then
    /// ([`released_waiting`], `VICTORY_RELEASE_LEAVE_ONCE`): its drop does
    /// not take their locks again.
    left: std::sync::atomic::AtomicBool,
    /// What a look or a slice last found of its copy ([`Pass`]; 0: nothing
    /// yet), with `VICTORY_SWEEP_SLICES=1`. Written by the sweep, which the
    /// thread that submits runs and, while nothing is submitted, another
    /// (`crate::host::quiet_sweep`): at once only if a submission begins
    /// while the latter sweeps. It is read and then written, not in one
    /// step, so one of two such writes can be lost: a look then asks the
    /// texture once more than it had to, or passes it for [`PASS_AGAIN`]
    /// where it need not have. Nothing is done to a copy by the note alone;
    /// what a look does, it asks under the copy's lock.
    passed: std::sync::atomic::AtomicU64,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The first level the first view of it the title wrote showed, and the
    /// lowest any has shown since ([`note_shown`]; `u32::MAX`: no view yet):
    /// a later view of lower levels is the title's word that their bytes are
    /// there ([`shown_levels`], `crate::texture::levels` mode 3). Begun
    /// again at every card write of the title's into it ([`restart_shown`]).
    /// Kept while `VICTORY_CARD_LEVELS` is on.
    shown: [std::sync::atomic::AtomicU32; 2],
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// Its host copy was made from fewer levels than it would be with room
    /// on the card (`crate::vram`): it grows back when the card is calm.
    capped: std::sync::atomic::AtomicBool,
    /// Made smaller down to its mip tail for being cold
    /// (`VICTORY_TEXTURE_MIP_TAIL`, [`mip_tail_pass`]): when
    /// (`crate::host::moment`; 0: not). Its next copies keep to the tail
    /// until it is used again ([`tail_used_again`]).
    tail: std::sync::atomic::AtomicU64,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// `VICTORY_TEXTURE_MAX`, if set (0: uncapped).
#[cfg(windows)]
fn over_cap_set() -> Option<u64> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

/// How many of a texture's largest levels to skip so that no side passes
/// `max` (0: none).
#[cfg(windows)]
fn skip_over(desc: &ResourceDesc, max: u64) -> u32 {
    if max == 0 {
        return 0;
    }
    let mut skip = 0u32;
    while (desc.width >> skip) > max || (u64::from(desc.height) >> skip) > max {
        if skip + 1 >= u32::from(desc.mip_levels) {
            break;
        }
        skip += 1;
    }
    skip
}

/// How many of a streamed placed 2D texture's largest mips to skip so no side
/// passes `VICTORY_TEXTURE_MAX` (0: uncapped; unset: what the card's budget
/// allows now, `crate::vram::side_now`: 1024 under the texture line, 512 up
/// to 97 % of the budget, 256 past it; after `VIctory-vitesse` 7ada43b6,
/// which had 92 and 97 % of the budget as the system counts it).
/// Keeps 16 GB cards from filling VRAM and stalling thousands of textures.
#[cfg(windows)]
fn over_cap(desc: &ResourceDesc) -> u32 {
    skip_over(desc, over_cap_set().unwrap_or_else(|| u64::from(crate::vram::side_now())))
}

/// [`over_cap`] while the card has room: what a copy made from fewer
/// levels for want of room grows back to.
#[cfg(windows)]
fn over_cap_roomy(desc: &ResourceDesc) -> u32 {
    skip_over(desc, over_cap_set().unwrap_or(u64::from(crate::vram::SIDE_ROOMY)))
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`], [`over_cap`];
/// block-compressed formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    base_level_from(desc, first.max(over_cap(desc)))
}

/// [`base_level`] while the card has room ([`over_cap_roomy`]).
#[cfg(windows)]
fn base_level_roomy(desc: &ResourceDesc, first: u32) -> u32 {
    base_level_from(desc, first.max(over_cap_roomy(desc)))
}

/// [`base_level`] of a first level already capped.
#[cfg(windows)]
fn base_level_from(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// The larger levels of placed texture `r`, first viewed from level
/// `first`, if the store has them (`crate::texstore`): the level the title's
/// memory is read from, and the levels below it as the host lays them out.
#[cfg(windows)]
fn stored_levels(r: &Resource, first: u32) -> Option<(u32, std::sync::Arc<Vec<u8>>)> {
    if !crate::texstore::on() || r.desc.depth_or_array_size != 1 || r.desc.sample_count > 1 {
        return None;
    }
    let t = texture_layout(&r.desc).filter(|t| t.planes.len() == 1)?;
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return None;
    }
    let level = read_from(layout, first);
    let len = crate::texstore::key_levels(layout, u32::from(r.desc.mip_levels))
        .into_iter()
        .find(|&(k, _)| k == level)?
        .1 as usize;
    let mut smaller = vec![0u8; len];
    if crate::host::read_there(r.data().cast_const(), &mut smaller) != len {
        return None;
    }
    crate::texstore::find(r.desc.shape(), level, &smaller).map(|bytes| (level, bytes))
}

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether a view of `this` from level `first` shows only levels its host
/// copy holds already, so that showing it makes no host texture
/// ([`want_level`] would not take the copy): the copy is made and starts at
/// that level or before. Asks nothing of the copy but that: no side effect.
/// (A copy the card wrote is replaced as any other here: [`want_level`]
/// takes it.)
#[cfg(windows)]
pub(crate) fn covers_level(this: This, first: u32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        return false;
    };
    // A copy the card wrote is kept at its levels whatever a view asks
    // (`VICTORY_CARD_LEVELS` 1 to 3), so admitting the view makes no larger
    // one; at 0 it is replaced like any other and must cover the level.
    card_kept(this as usize)
        || !held_only()
        || !r.host.placed.load(Relaxed)
        || host.base == 0
        || host.base <= base_level(&r.desc, first)
}

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    if r.desc.mip_levels > 1 {
        crate::texlate::viewed(this as usize, first);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    let base = base_level(&r.desc, first);
    if host.base == 0 || host.base <= base {
        return;
    }
    // A copy the card wrote by a copy or resolve is kept, as the shrink,
    // residency and ahead paths keep it (`crate::texture::host_wrote`): the
    // new one would be made from title memory, which never held the card's
    // bytes, and the subresource indices `crate::texture::levels` keeps
    // would name other levels in it (`VICTORY_CARD_LEVELS=0`: replaced, as
    // before).
    if card_kept(this as usize) {
        CARD_KEPT[0].fetch_add(1, Relaxed);
        return;
    }
    // Made a mip tail lately: the view written meanwhile is no use of it
    // yet (the copy is made again at the tail); later it is, and the tail
    // ends.
    let tail = r.host.tail.load(Relaxed);
    if tail != 0 {
        if !crate::host::long_ago(tail, TAIL_SETTLE_MS, TAIL_SETTLE_FRAMES) {
            return;
        }
        r.host.tail.store(0, Relaxed);
        TAIL[2].fetch_add(1, Relaxed);
    }
    // A copy made from fewer levels for want of room (`crate::vram`) grows
    // back only while the card is calm, a budget of bytes a second: all of
    // them at once, the moment the card had room again, would fill it again.
    if r.host.capped.load(Relaxed) {
        let more = host.bytes.saturating_mul(1 << (2 * (host.base - base)).min(12)).saturating_sub(host.bytes);
        if !crate::vram::take_grow(more) {
            return;
        }
        crate::vram::COUNTS[crate::vram::GROWN].fetch_add(1, Relaxed);
        crate::vram::COUNTS[crate::vram::GROWN_BYTES].fetch_add(more, Relaxed);
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed. Several can lie at one
/// address (the title makes a second before it lets the first go): the
/// newest is the one shown, and one leaving takes only itself (a second
/// one's entry took the first one's place, and the first one leaving then
/// took nothing, or the second one's leaving took the first one's).
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// [`TARGETS_AT`]: texture `texture` was made at `at`.
#[cfg(windows)]
fn target_made(targets: &mut std::collections::BTreeMap<u64, Vec<usize>>, at: u64, texture: usize) {
    targets.entry(at).or_default().push(texture);
}

/// [`TARGETS_AT`]: texture `texture` at `at` is going; the others there stay.
#[cfg(windows)]
fn target_gone(targets: &mut std::collections::BTreeMap<u64, Vec<usize>>, at: u64, texture: usize) {
    if let Some(all) = targets.get_mut(&at) {
        all.retain(|&t| t != texture);
        if all.is_empty() {
            targets.remove(&at);
        }
    }
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture comes back held: a reference is taken while the table's lock
/// is still held, since once it is let go the title can drop its last
/// reference while the caller's copy still reads the texture (a copy from
/// freed memory, or from the next texture at that address: blocks of
/// another texture's texels in the view, as on clothing in cutscenes). One
/// already being freed is not returned.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_with(this, Held::from_live_table).flatten()
}

/// Whether [`alias_of`] finds a texture for `this`, for callers that only
/// ask: nothing is held (none of them can end up freeing the texture).
#[cfg(windows)]
pub(crate) fn is_aliased(this: This) -> bool {
    alias_with(this, |_| ()).is_some()
}

/// A title texture kept alive by a reference of ours ([`alias_of`]), let go
/// when this is dropped.
#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Held {
    /// Keep a resource found under a table lock that its destructor takes
    /// before freeing it. The caller must still hold that lock.
    pub(crate) fn from_live_table(this: This) -> Option<Self> {
        (!this.is_null() && object::add_ref_alive(this)).then(|| Self(this))
    }

    /// The texture kept alive.
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        object::release_recorded::<Resource>(self.0, released_waiting);
    }
}

/// The lookup behind [`alias_of`]: `found` runs on the texture while the
/// table's lock is still held.
/// Whether a texture of `d` takes part in [`alias_of`]'s pairs: a level count
/// of 0 asks for a full chain and is not counted; `VICTORY_ALIAS_COPY=1`
/// takes textures of one level and one layer only.
#[cfg(windows)]
fn alias_one(d: &ResourceDesc) -> bool {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    d.dimension != BUFFER
        && d.mip_levels >= 1
        && d.depth_or_array_size >= 1
        && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
        && d.sample_count <= 1
}

/// Whether [`alias_of`] pairs a texture of `r` placed where a texture of `o`
/// the host writes starts: the same size, levels and layers, texels of the
/// same width, and `o` no depth texture.
#[cfg(windows)]
fn alias_alike(r: &ResourceDesc, o: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    alias_one(r)
        && alias_one(o)
        && o.dimension == r.dimension
        && o.width == r.width
        && o.height == r.height
        && o.mip_levels == r.mip_levels
        && o.depth_or_array_size == r.depth_or_array_size
        && o.flags & DEPTH == 0
        && target_format(o.format) == o.format
        && element(o.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.format))
}

#[cfg(windows)]
fn alias_with<R>(this: This, found: impl FnOnce(This) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !alias_one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))?.last()? as This;
    let o = resource(other);
    let same = alias_alike(&r.desc, &o.desc);
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    // (Still under the table's lock: a texture leaves it before it is freed.)
    same.then(|| found(other))
}

/// For a texture the title places at `address` (description words `desc`):
/// whether any of its bytes lie in memory the host writes where [`alias_of`]
/// would not pair it with what is written there, and how (the most telling
/// kind found): 0, at the start of a texture the host writes but unlike it
/// (`alias_alike`); 1, overlapping one elsewhere; 2, block-compressed and
/// overlapping one; 3, overlapping a buffer the view heap shows unordered
/// views of or shaders wrote (declared). `None`: none of these, or only a
/// pair. Every texture the host writes that overlaps it is looked at, not
/// only the nearest start.
/// shortcut: what is written there after the texture is made is not seen.
#[cfg(windows)]
pub(crate) fn placed_over_written(address: u64, desc: &[u32; 14]) -> Option<usize> {
    // SAFETY: 56 bytes in the description's layout.
    let r = unsafe { std::ptr::from_ref(desc).cast::<ResourceDesc>().read_unaligned() };
    let end = address.saturating_add(placed_bytes(desc).unwrap_or(1).max(1));
    let compressed = element(r.format).is_some_and(|e| e.1 != 1);
    // A texture the host writes is at most this long.
    const LONGEST: u64 = 1 << 30;
    let mut kind: Option<usize> = None;
    {
        // Under the table's lock while their descriptions are read: a
        // texture leaves it before it is freed (as in `alias_with`).
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        for (&at, all) in targets.range(address.saturating_sub(LONGEST)..end) {
            for &other in all {
                let o = &resource(other as This).desc;
                // SAFETY: as above.
                let words = unsafe { std::ptr::from_ref(o).cast::<[u32; 14]>().read_unaligned() };
                if at.saturating_add(placed_bytes(&words).unwrap_or(0)) <= address {
                    continue;
                }
                let k = if compressed {
                    2
                } else if at != address {
                    1
                } else if alias_alike(&r, o) {
                    continue;
                } else {
                    0
                };
                kind = Some(kind.map_or(k, |was: usize| was.max(k)));
            }
        }
    }
    kind.or_else(|| {
        crate::shadow::overlapping(address, end)
            .filter(|s| s.unordered_shown() || s.written())
            .map(|_| 3)
    })
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// Host textures made since the start, and the nanoseconds that took: cut
/// from a block (a piece, or a block made for it), committed. For the
/// card's line: making a committed texture takes some 300 us on one thread
/// (`pool.rs`), and they are made where the title's textures are first
/// asked for.
pub(crate) static MADE_TEXTURES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts a texture made by way `kind` (0: tried in a block, 1: committed)
/// since `began`.
fn made_in(kind: usize, began: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    MADE_TEXTURES[kind * 2].fetch_add(1, Relaxed);
    MADE_TEXTURES[kind * 2 + 1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

thread_local! {
    /// [`host_texture_as`] on this thread may make a committed texture
    /// where the card's plan refused a block (the last try of [`hosted`]).
    static COMMITTED_ALL_THE_SAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The last [`host_texture_as`] on this thread gave nothing because the
    /// plan refused a block.
    static PLAN_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The levels a copy refused a block by the plan is made from, tried in
/// turn after `base`: one, two and three levels fewer, as far as the
/// texture has them (`levels`).
fn fewer_levels(base: u32, levels: u32) -> impl Iterator<Item = u32> {
    (base + 1..=base + 3).filter(move |&b| b < levels)
}

#[cfg(test)]
mod fewer_levels_tests {
    #[test]
    fn a_refused_copy_tries_up_to_three_levels_fewer() {
        assert_eq!(super::fewer_levels(0, 10).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(super::fewer_levels(2, 4).collect::<Vec<_>>(), vec![3]);
        assert!(super::fewer_levels(0, 1).next().is_none());
    }
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        let mut prefill = None;
        // Made from fewer levels before (for the line: made whole again).
        let was_capped = r.host.capped.load(Relaxed);
        if texture.is_none() && shape_fits && r.host.placed.load(Relaxed) && held_only() && !is_aliased(this) {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            let first = if first == u32::MAX { 0 } else { first };
            base = base_level(&r.desc, first);
            // Cold and made a mip tail (`VICTORY_TEXTURE_MIP_TAIL`): made
            // again from its tail until it is used again.
            if r.host.tail.load(Relaxed) != 0 {
                base = base.max(tail_base(&r.desc, first, mip_tail_side()));
            }
            // From fewer levels than with room on the card (`crate::vram`):
            // grown back once it is calm ([`grow_capped`]).
            let capped = base > base_level_roomy(&r.desc, first);
            r.host.capped.store(capped, Relaxed);
            if capped {
                capped_textures().insert(this as usize);
            }
            // The store has its larger levels: made whole at once.
            if over_cap(&r.desc) == 0
                && base > 0
                && tiled.is_none()
                && let Some(found) = stored_levels(r, first)
            {
                base = 0;
                prefill = Some(found);
            }
        }
        let mut texture = match texture {
            Some(texture) => Some(texture),
            None => {
                PLAN_REFUSED.set(false);
                host_texture(&r.desc.from_level(base), r.host.state, clear)
            }
        };
        // No block for it and none new by the card's plan
        // (`VICTORY_BLOCKS_BY_PLAN`): from fewer levels, into a block's
        // free range, the slot showing a blurrier texture now; grown back
        // once the card is calm ([`grow_capped`]). Only where the copy can
        // be made from fewer levels (as `crate::vram`'s capped admission);
        // else, or if none fits, one block all the same (`pool::grow_all_the_same`).
        if texture.is_none() && PLAN_REFUSED.replace(false) {
            let can_cap = shape_fits && r.host.placed.load(Relaxed) && held_only() && !is_aliased(this) && tiled.is_none();
            if can_cap {
                // (Only levels the copy can begin at: whole blocks of a
                // compressed format, as `base_level` has them.)
                let mut tried = base;
                for fewer in fewer_levels(base, u32::from(r.desc.mip_levels)) {
                    let fewer = base_level_from(&r.desc, fewer);
                    if fewer <= tried {
                        continue;
                    }
                    tried = fewer;
                    PLAN_REFUSED.set(false);
                    texture = host_texture(&r.desc.from_level(fewer), r.host.state, clear);
                    if texture.is_some() {
                        base = fewer;
                        prefill = None;
                        r.host.capped.store(true, Relaxed);
                        capped_textures().insert(this as usize);
                        crate::pool::BY_PLAN[1].fetch_add(1, Relaxed);
                        break;
                    }
                }
            }
            if texture.is_none() {
                // One block all the same (`pool::grow_all_the_same`), and a
                // committed texture only if not even that is had.
                COMMITTED_ALL_THE_SAME.set(true);
                texture = host_texture(&r.desc.from_level(base), r.host.state, clear);
                COMMITTED_ALL_THE_SAME.set(false);
                if texture.as_ref().is_some_and(|t| !crate::pool::in_block(t)) {
                    crate::pool::BY_PLAN[2].fetch_add(1, Relaxed);
                }
            }
        }
        let Some(texture) = texture else {
            r.host.refused.store(true, Relaxed);
            return None;
        };
        if was_capped && !r.host.capped.load(Relaxed) {
            crate::vram::COUNTS[crate::vram::MADE_WHOLE].fetch_add(1, Relaxed);
        }
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        *host.prefill.get_mut().unwrap_or_else(|e| e.into_inner()) = prefill;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    // What is kept for card copies of title buffers not made yet
    // (`crate::shadow::card_room_kept`) and for the render targets a world
    // makes in its first frame ([`targets_room_kept`]) counts as used, what
    // our blocks have free as free (`crate::vram::Card::effective`). Under
    // the line a copy is made as before; past it, while the policy lets it
    // (`crate::vram::plan`), from fewer levels ([`over_cap`] asks the same
    // plan) rather than not at all: the slot shows a blurrier texture now
    // instead of nothing for seconds. Only well past the budget is it
    // refused, and the policy makes room meanwhile ([`let_go_idle`]).
    // Without copies of fewer levels ([`held_only`] off) refused past the
    // line, as before.
    match crate::vram::plan_for(memory) {
        Some(plan) => crate::vram::admits(plan.admit, held_only() && over_cap_set().is_none()),
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
/// Bytes of every host texture alive.
#[cfg(windows)]
pub(crate) fn host_texture_bytes() -> u64 {
    HOST_TEXTURES[1].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    most.saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let k = if map.contains_key(&(address, key)) { (address, key) } else { (address, *desc) };
    let found = map.get_mut(&k)?;
    // Handed out: not freed for a while ([`placed_let_go`]).
    found.1 = crate::host::moment();
    Some(found.0 as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    // Idle copies go to make room for copies drawn lately to grow back.
    let mut for_growth = false;
    let (idle_ms, most) = match memory {
        // With the card's honest count (`crate::vram`): what goes is the
        // plan's eviction, past its line and down to five points under it,
        // of copies idle for seconds ([`plan_idle_ms`]). `vram_keep`'s band
        // let go down to 80 % from 85 % on, five points under the plan's
        // line that the queue then refilled: 5,000 to 14,000 copies (0.6 to
        // 1.6 GB) at once every half minute in the run of 2026-11-27 18:39,
        // each idle 5 s, and the same trees' textures made again.
        Some(_) if keep && crate::vram::honest() => match crate::vram::plan_for(memory) {
            Some(plan) if plan.evict > 0 => (plan_idle_ms(plan.state), plan.evict),
            // Copies made from fewer levels and drawn lately want more than
            // the growth budget has (`VICTORY_VRAM_GROW=1`): copies nothing
            // holds and nothing used for 30 s go for them (no slot shows
            // them; made again when used). Not past the line, where the
            // plan evicts anyway; held copies are not made smaller for this.
            Some(plan) if crate::vram::let_go_for_growth(&plan) > 0 => {
                for_growth = true;
                (GROWTH_IDLE_MS, crate::vram::let_go_for_growth(&plan))
            }
            _ => (600_000, u64::MAX),
        },
        Some([budget, used, ..]) if keep => {
            let used = used.saturating_sub(crate::pool::texture_room())
                + crate::shadow::card_room_kept()
                + targets_room_kept();
            crate::host::vram_keep(budget, used)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    // What the slices saw of every texture, if they are on and went round
    // lately ([`seen_step`]): the walks below go by it. Taken before the
    // table's lock, as the slices take theirs.
    let seen = seen_lately();
    // Whether a round took the place of a walk of the table in this look,
    // and whether one was walked whole ([`SLICED`]).
    let (mut by_round, mut walked) = (false, false);
    let all = textures();
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if let (Some(seen), true) = (&seen, most != u64::MAX) {
        // (Idle by the slice's look at them; the loop below asks each
        // again, all of it, and only those still in the table: one there
        // now may be another texture at the address of one freed.)
        by_age = seen_idle(
            &seen.textures,
            |used| crate::host::long_ago(used, idle_ms, IDLE_FRAMES),
            |at| live_note(&all, at),
            crate::host::moment(),
            SEEN_OLDEST,
            2 * SHRINK_MOST,
            // (What the look before this one can have found since.)
            SEEN_OLDEST + 2 * SHRINK_MOST,
        );
        by_age.retain(|(_, at)| all.contains(at));
        by_round = true;
    } else if most != u64::MAX {
        walked = true;
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let began = std::time::Instant::now();
    // Idle copies slots hold, the longest idle first ([`shrink_held`]).
    let mut held: Vec<usize> = Vec::new();
    let moment = crate::host::moment();
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if part == PART {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
            continue;
        }
        // (By a round: one a look since its slice found nothing to do
        // with is not asked again, [`Pass`].)
        if by_round && Pass(r.host.passed.load(Relaxed)).of(used, moment).is_some_and(|(found, age)| Pass::settled(found, age)) {
            continue;
        }
        if crate::texture::host_wrote(at) {
            if by_round {
                pass_add(r, used, Pass::LATER, moment);
            }
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let used = r.host.used.load(Relaxed);
            let idle_now = crate::host::long_ago(used, idle_ms, IDLE_FRAMES);
            let alone = kept_of(&made) == Kept::Alone;
            let idle = made.is_some() && idle_now && alone;
            if !idle && idle_now && made.is_some() && most != u64::MAX {
                // Held by a slot (or a list): made smaller below if the
                // card needs it, the longest idle first.
                held.push(at);
            }
            if by_round && idle_now {
                // What the next looks go by: without a copy (none, or let
                // go here) it is not looked at until it is used; held, it
                // is asked again in some seconds.
                if made.is_none() || idle {
                    r.host.passed.store(Pass::new(used, Pass::NONE, moment).0, Relaxed);
                } else {
                    pass_held(r, used, moment);
                }
            }
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            // (Its key read here, where the table of textures keeps it alive.)
            placed_idle(r, at);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    crate::vram::COUNTS[crate::vram::LET_GO].fetch_add(went, Relaxed);
    crate::vram::COUNTS[crate::vram::LET_GO_BYTES].fetch_add(bytes, Relaxed);
    if for_growth {
        crate::vram::COUNTS[crate::vram::LET_GO_FOR_GROWTH].fetch_add(went, Relaxed);
        crate::vram::COUNTS[crate::vram::LET_GO_FOR_GROWTH_BYTES].fetch_add(bytes, Relaxed);
    }
    // The copies nothing held were not enough to bring the card under its
    // line (`crate::vram::Plan::evict`): idle copies that slots hold are made
    // again from fewer levels (the slots go on showing them until then).
    let need = crate::vram::plan_for(memory).map_or(0, |p| p.evict).saturating_sub(bytes);
    if need > 0 && !held.is_empty() && held_only() && over_cap_set().is_none() {
        let mut refused = Vec::new();
        shrink_held(&held, need, None, by_round.then_some(&mut refused));
        // (By a round: those that cannot be made smaller leave their seats
        // among the held ones to younger ones, for some seconds.)
        for at in refused {
            // SAFETY: in the table, under its lock, as above.
            let r = unsafe { &*(at as *const Resource) };
            pass_add(r, r.host.used.load(Relaxed), Pass::NO_SHRINK, crate::host::moment());
        }
    }
    for whole in [mip_tail_pass(&all, seen.as_deref()), crate::pool::draining_any().then(|| move_out_of_draining(&all, seen.as_deref())).flatten()] {
        match whole {
            Some(true) => walked = true,
            Some(false) => by_round = true,
            None => {}
        }
    }
    drop(all);
    if sweep_slices() {
        SLICED[4].fetch_add(u64::from(by_round), Relaxed);
        SLICED[5].fetch_add(u64::from(walked), Relaxed);
    }
    grow_capped(memory);
    // Placed resources whose host copy went long ago (`VICTORY_PLACED_LET_GO=1`;
    // without it, one cached look at the switch). With no lock held: freeing
    // one takes the table of textures (`Drop for Resource`).
    placed_let_go();
    let us = began.elapsed().as_micros() as u64;
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(us, Relaxed);
    SWEPT_US[2].fetch_max(us, Relaxed);
    SWEPT_LATELY[0].fetch_add(1, Relaxed);
    SWEPT_LATELY[1].fetch_add(us, Relaxed);
    SWEPT_LATELY[2].fetch_max(us, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Title textures whose host copy was made from fewer levels for want of
/// room on the card ([`Hosted::capped`]), by address: [`grow_capped`]
/// looks at them once the card is calm. (Taken while a texture's `made`
/// lock is held, never the other way round.)
#[cfg(windows)]
static CAPPED: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn capped_textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    CAPPED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The most host copies made smaller in one sweep (each is made and
/// uploaded again).
#[cfg(windows)]
const SHRINK_MOST: usize = 2048;

/// Frames a host copy a slot holds must have gone unused before it is made
/// smaller (and at least three seconds): the slots of a texture shaders
/// pick by index are no use of it, a draw that reads it through a table
/// is, and so is the texture pass's look at it.
#[cfg(windows)]
const SHRINK_IDLE_FRAMES: u64 = 60;

/// The card is past its line and the copies nothing holds did not make
/// enough room: of the idle host copies slots hold (`held`, under the
/// textures' lock, the longest idle first), those larger than the card
/// allows now ([`over_cap`]) are made again from fewer levels, until about
/// `need` bytes are saved. A copy taken out goes on being shown by its
/// slots; its replacement is made and uploaded when the texture pass looks
/// at those slots again (they are made due here), and the slots are made
/// from it once that upload has run (`texture.rs` `finish_refresh`, as
/// for a copy replaced by one with more levels). What is shown is never
/// nothing: a blurrier level of it, a moment later.
///
/// With `tail` (a largest side), down to the texture's mip tail
/// ([`mip_tail_pass`]): its copies keep to the tail until it is used again.
/// Returns the bytes saved (an estimate). `refused` is given the textures
/// it passed that cannot be made smaller, whatever their idle time: not
/// placed, written by the host, without a copy, tiled, under 256 KiB or at
/// that size already (those not idle long enough yet are not among them).
#[cfg(windows)]
fn shrink_held(held: &[usize], need: u64, tail: Option<u64>, mut refused: Option<&mut Vec<usize>>) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    const SMALLEST: u64 = 256 << 10;
    let (mut saved, mut count) = (0u64, 0usize);
    let mut refuse = |at: usize| {
        if let Some(refused) = refused.as_mut() {
            refused.push(at);
        }
    };
    for &at in held {
        if saved >= need || count >= SHRINK_MOST {
            break;
        }
        // SAFETY: under the textures' lock, as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.placed.load(Relaxed) {
            refuse(at);
            continue;
        }
        if !crate::host::long_ago(r.host.used.load(Relaxed), 3000, SHRINK_IDLE_FRAMES) {
            continue;
        }
        if crate::texture::host_wrote(at) {
            refuse(at);
            continue;
        }
        let less = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let Some((host, _)) = made.as_ref() else {
                refuse(at);
                continue;
            };
            if host.tiled.is_some() || host.bytes < SMALLEST {
                refuse(at);
                continue;
            }
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = match wanted.min(viewed) {
                u32::MAX => 0,
                first => first,
            };
            let mut base = base_level(&r.desc, first);
            if let Some(side) = tail {
                base = base.max(tail_base(&r.desc, first, side));
            }
            if base <= host.base {
                refuse(at);
                continue;
            }
            let less = host.bytes - (host.bytes >> (2 * (base - host.base)).min(62));
            if tail.is_some() {
                r.host.tail.store(crate::host::moment(), Relaxed);
            }
            // Under the lock, as in `let_go_idle` and `want_level`.
            crate::texture::unstage(at as This);
            r.host.wanted.store(first, Relaxed);
            // The slots that show the old copy are made again once the new
            // one's upload has run.
            r.host.grown.store(true, Relaxed);
            if let Some(old) = made.take() {
                REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
            }
            less
        };
        let len = footprint(&r.desc).map_or(1, |f| f.size.max(1));
        crate::descriptor::host::remapped(r.data() as usize, len as usize);
        saved += less;
        count += 1;
    }
    crate::vram::COUNTS[crate::vram::SHRUNK].fetch_add(count as u64, Relaxed);
    crate::vram::COUNTS[crate::vram::SHRUNK_BYTES].fetch_add(saved, Relaxed);
    if tail.is_some() {
        TAIL[0].fetch_add(count as u64, Relaxed);
        TAIL[1].fetch_add(saved, Relaxed);
    }
    saved
}

/// `VICTORY_TEXTURE_MIP_TAIL`: the largest side cold held copies are made
/// smaller to (0: off, the default). 1A of `docs/memory-and-remap-review.md`.
#[cfg(windows)]
pub(crate) fn mip_tail_side() -> u64 {
    static SIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIDE.get_or_init(|| parse_mip_tail(std::env::var("VICTORY_TEXTURE_MIP_TAIL").ok().as_deref()))
}

/// A side of 16 to 1024 (rounded down to a power of two); 0 off.
fn parse_mip_tail(v: Option<&str>) -> u64 {
    match v.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) | None => 0,
        Some(side) => {
            let side = side.clamp(16, 1024);
            1 << (63 - side.leading_zeros())
        }
    }
}

/// The bytes of host copies of textures the title fills above which cold
/// held copies are made mip tails: `VICTORY_TEXTURE_MIP_TAIL_MB`, else
/// `VICTORY_TEXTURE_BUDGET_MB` less a tenth (so tails make room before new
/// copies are refused there), else by the console (Series S 3,072 MB,
/// Series X 4,608 MB).
#[cfg(windows)]
fn mip_tail_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        tail_budget_from(mb("VICTORY_TEXTURE_MIP_TAIL_MB"), mb("VICTORY_TEXTURE_BUDGET_MB"), crate::console::current())
    })
}

fn tail_budget_from(tail_mb: Option<u64>, budget_mb: Option<u64>, console: crate::console::Console) -> u64 {
    let mb = tail_mb.or(budget_mb.map(|b| b - b / 10)).unwrap_or(match console {
        crate::console::Console::SeriesS => 3072,
        crate::console::Console::SeriesX => 4608,
    });
    mb << 20
}

/// How long a held copy must have gone unused to be made a mip tail:
/// `VICTORY_TEXTURE_MIP_TAIL_IDLE_S` (20 s; at least 3).
#[cfg(windows)]
fn mip_tail_idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MIP_TAIL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(20_000, |s| s.max(3) * 1000)
    })
}

/// The bytes the tails are to save: what the copies hold over the budget,
/// and a tenth of the budget more, so a pass is not run for every copy
/// made past it.
fn mip_tail_need(filled: u64, budget: u64) -> u64 {
    if filled <= budget { 0 } else { filled - budget + budget / 10 }
}

/// The level a copy of a texture made a mip tail of largest side `side`
/// begins at, for views from `first` (whole blocks of a compressed format,
/// as [`base_level_from`]).
#[cfg(windows)]
fn tail_base(desc: &ResourceDesc, first: u32, side: u64) -> u32 {
    base_level_from(desc, first.max(skip_over(desc, side)))
}

/// After a mip tail is made, the copy is made again at the next look at
/// its slots, which counts as a use: uses in that time are none of the
/// texture's.
#[cfg(windows)]
const TAIL_SETTLE_MS: u64 = 5000;
#[cfg(windows)]
const TAIL_SETTLE_FRAMES: u64 = 30;

/// Whether a texture made a mip tail at `tail` was used since (`used`):
/// lately, and well after the tail was made.
#[cfg(windows)]
fn tail_used_again(tail: u64, used: u64) -> bool {
    crate::host::long_ago(tail, TAIL_SETTLE_MS, TAIL_SETTLE_FRAMES) && used != 0 && !crate::host::long_ago(used, 2000, 1)
}

/// Since the start: copies made mip tails and the bytes that saves (an
/// estimate); tails grown back on use; passes that found the budget passed.
#[cfg(windows)]
pub(crate) static TAIL: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether title texture `at` (`r`, in the table, under its lock) is one to
/// make a mip tail of at `now` (a `crate::host::moment`), and when it was
/// last used: one the title fills and places, used once and not for `idle`
/// ms, without a tail; `noted` (by a round of the slices): and not one a
/// look found no tail to make of lately ([`Pass`]).
#[cfg(windows)]
fn cold_now(at: usize, r: &Resource, now: u64, idle: u64, noted: bool) -> Option<(u64, usize)> {
    use std::sync::atomic::Ordering::Relaxed;
    let used = r.host.used.load(Relaxed);
    (used != 0
        && fills(&r.desc)
        && r.host.placed.load(Relaxed)
        && r.host.tail.load(Relaxed) == 0
        && before(now, used, idle, SHRINK_IDLE_FRAMES)
        && !(noted && Pass(r.host.passed.load(Relaxed)).of(used, now).is_some_and(|(found, age)| Pass::tail_settled(found, age))))
    .then_some((used & 0xffff_ffff, at))
}

/// [`crate::host::long_ago`] of `moment` at `now`, for what is asked of a
/// round of the slices at one moment (and of the tests' own).
#[cfg(windows)]
fn before(now: u64, moment: u64, ms: u64, frames: u64) -> bool {
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// `VICTORY_TEXTURE_MIP_TAIL`: once a second, while the host copies of
/// textures the title fills hold more than [`mip_tail_budget`], the
/// copies slots hold that went unused for [`mip_tail_idle_ms`] are made
/// again from their mip tail, the longest idle first, through
/// [`shrink_held`]: the old copy stays shown (`REPLACED`) until the
/// new one is uploaded and the slots are flipped to it
/// (`descriptor::host::texture_slots_flip`), so a slot never shows the
/// neutral texture for it. Nothing is let go here. A tail grows back once
/// the texture is used again ([`grow_capped`], [`want_level`]).
///
/// Returns whether it walked the whole table (`None`: it had nothing to
/// look for; `Some(false)`: it went by `seen`).
#[cfg(windows)]
fn mip_tail_pass(all: &std::collections::BTreeSet<usize>, seen: Option<&Seen>) -> Option<bool> {
    use std::sync::atomic::Ordering::Relaxed;
    let side = mip_tail_side();
    if side == 0 || !held_only() || over_cap_set().is_some() {
        return None;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 1000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return None;
    }
    let budget = mip_tail_budget();
    let need = mip_tail_need(KINDS[1].load(Relaxed), budget);
    if need == 0 {
        return None;
    }
    TAIL[3].fetch_add(1, Relaxed);
    let idle = mip_tail_idle_ms();
    let moment = crate::host::moment();
    // A texture of the table that is cold now, and when it was last used.
    // SAFETY: in the table, under its lock (`let_go_idle`).
    let cold = |at: usize| cold_now(at, unsafe { &*(at as *const Resource) }, moment, idle, seen.is_some());
    let mut cold: Vec<(u64, usize)> = if let Some(seen) = seen {
        // By the slices' look ([`seen_step`]): the cold ones it saw, those
        // no look refused first and those refused the longest ago after
        // them ([`seen_cold`]), each asked again now, all of it, if it is
        // still in the table (one there now may be another texture at the
        // address of one freed).
        let seen_cold = seen_cold(
            &seen.textures,
            |used| before(moment, used, idle, SHRINK_IDLE_FRAMES),
            |at| live_note(all, at),
            moment,
            2 * SHRINK_MOST,
            2 * SHRINK_MOST,
        );
        seen_cold.into_iter().filter(|(_, at)| all.contains(at)).filter_map(|(_, at)| cold(at)).collect()
    } else {
        all.iter().filter_map(|&at| cold(at)).collect()
    };
    cold.sort_unstable();
    let held: Vec<usize> = cold.into_iter().map(|(_, at)| at).collect();
    let mut refused = Vec::new();
    let saved = shrink_held(&held, need, Some(side), seen.is_some().then_some(&mut refused));
    for at in refused {
        // SAFETY: in the table, under its lock, as above.
        let r = unsafe { &*(at as *const Resource) };
        pass_add(r, r.host.used.load(Relaxed), Pass::NO_TAIL, moment);
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if saved > 0 && now >= SAID.load(Relaxed) + 10_000 {
        SAID.store(now, Relaxed);
        tracing::info!(
            "mip tails (VICTORY_TEXTURE_MIP_TAIL={side}): host copies of textures the title fills {} MB, a budget of {} MB; \
             {} cold copies made tails since the start (about {} MB less), {} grown back on use",
            KINDS[1].load(Relaxed) >> 20,
            budget >> 20,
            TAIL[0].load(Relaxed),
            TAIL[1].load(Relaxed) >> 20,
            TAIL[2].load(Relaxed),
        );
    }
    Some(seen.is_none())
}

/// How long a host copy nothing holds must have gone unused before it goes
/// to make room for copies drawn lately to grow back
/// (`crate::vram::let_go_for_growth`).
#[cfg(windows)]
const GROWTH_IDLE_MS: u64 = 30_000;

/// How long a host copy nothing holds must have gone unused before the
/// card's plan lets it go in `state`: 10 s while tight, 3 s past the budget.
/// (A texture of trees a few steps behind the camera is drawn again within
/// seconds; one let go is a slot that shows the neutral texture until it is
/// made and uploaded again.)
#[cfg(windows)]
pub(crate) fn plan_idle_ms(state: crate::vram::State) -> u64 {
    match state {
        crate::vram::State::Over => 3_000,
        _ => 10_000,
    }
}

/// The bytes of copies in draining texture blocks made again elsewhere per
/// sweep (`VICTORY_COMPACT_MB`, 64; 0: none, only those nothing holds go);
/// `urgent` (the system counts the card at or past its line):
/// `VICTORY_COMPACT_URGENT_MB` (192), within the texture pass's staging of
/// some 192 MB a frame.
#[cfg(windows)]
fn compact_bytes(urgent: bool) -> u64 {
    static MB: std::sync::OnceLock<[u64; 2]> = std::sync::OnceLock::new();
    let mb = *MB.get_or_init(|| {
        let of = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        [of("VICTORY_COMPACT_MB", 64), of("VICTORY_COMPACT_URGENT_MB", 192)]
    });
    mb[usize::from(urgent)] << 20
}


/// Copies in texture blocks being drained (`crate::vram::Plan::drain`,
/// `crate::pool`): those nothing holds go once no draw used them for 10 s
/// and 30 frames (4 frames before: textures of trees drawn every few
/// frames went and came back, the slots meanwhile neutral); those slots hold and no
/// draw used for some seconds are made again as [`shrink_held`] makes them
/// (their slots go on showing the old copy until the new one's upload has
/// run), in another block, [`compact_bytes`] a sweep. A block left with
/// nothing in it is let go. `all`: the textures' table, under its lock.
#[cfg(windows)]
/// Returns whether it walked the whole table (`None`: no block drains;
/// `Some(false)`: it went by `seen`).
fn move_out_of_draining(all: &std::collections::BTreeSet<usize>, seen: Option<&Seen>) -> Option<bool> {
    use std::sync::atomic::Ordering::Relaxed;
    use DRAIN_IDLE_FRAMES as IDLE_FRAMES;
    use DRAIN_IDLE_MS as IDLE_MS;
    // At or past the line by the system's count (the plan drains): copies
    // slots hold move whatever their last use (their slots show the old
    // copy until the new one's upload has run), a larger budget.
    let urgent = crate::vram::plan_lately().is_some_and(|p| p.drain > 0 && !p.new_blocks);
    let mut budget = compact_bytes(urgent);
    // 1. What the draining blocks hold, by block: copies that can go now
    // (nothing holds them, idle), copies that can move (placed, held), and
    // bytes that cannot (texture objects, tiled, written by the host, made
    // this second) or not yet (nothing holds them, not idle yet).
    let mut draining = crate::pool::draining_blocks();
    if draining.is_empty() {
        return None;
    }
    let moment = crate::host::moment();
    let mut walked = std::collections::BTreeMap::new();
    let blocks = match seen {
        // By the slices' look ([`seen_step`]), of the blocks that drained
        // through its whole round and drain now: of one that began to drain
        // during the round the slices before saw nothing, and what cannot
        // leave it would not be counted.
        Some(seen) => {
            draining.retain(|b| seen.draining.contains(b));
            if seen.busy.is_empty() {
                &seen.blocks
            } else {
                // The copies whose lock a slice found taken (it does not
                // wait) are noted here, where the look waits as it always
                // did.
                walked = seen.blocks.clone();
                for &at in seen.busy.iter().filter(|at| all.contains(at)) {
                    // SAFETY: under the textures' lock, as in `let_go_idle`.
                    drained_note(&mut walked, &seen.draining, at, unsafe { &*(at as *const Resource) }, urgent, moment, true);
                }
                &walked
            }
        }
        None => {
            for &at in all.iter() {
                // SAFETY: under the textures' lock, as in `let_go_idle`.
                drained_note(&mut walked, &draining, at, unsafe { &*(at as *const Resource) }, urgent, moment, true);
            }
            &walked
        }
    };
    // 2. The block to empty: of those that can be emptied, the one with the
    // fewest bytes to move. Those that cannot are given up for a minute
    // (they kept their free room out of use: nine blocks, 2.1 GB free, of
    // which one drained in the run of 2026-11-27 21:27).
    let stuck: Vec<usize> = blocks.iter().filter(|(b, h)| h.stuck > 0 && draining.contains(b)).map(|(&b, _)| b).collect();
    for b in &stuck {
        for (sum, &bytes) in GIVEN_UP_WHY.iter().zip(&blocks[b].why) {
            sum.fetch_add(bytes, Relaxed);
        }
    }
    if !stuck.is_empty() {
        crate::pool::give_up_draining(&stuck);
    }
    let mut order: Vec<(u64, usize)> = blocks
        .iter()
        .filter(|(b, h)| h.stuck == 0 && !h.movable.is_empty() && draining.contains(b))
        .map(|(&b, h)| (h.movable.iter().map(|m| m.1).sum::<u64>(), b))
        .collect();
    order.sort_unstable();
    // By a round, the copies of the block picked are asked again first:
    // with one that can no longer leave it (written by the card, held with
    // no way to make it again, since its slice) the block would be emptied
    // in part for nothing, and the next one is taken (of three at most).
    let stuck_now = |block: usize| {
        let stuck = blocks[&block].movable.iter().filter(|m| all.contains(&m.0)).any(|&(at, ..)| {
            // SAFETY: under the textures' lock, as above.
            let r = unsafe { &*(at as *const Resource) };
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            made.as_ref().is_some_and(|(host, _)| {
                crate::pool::block_of(&host.texture) == Some(block) && drain_of(drain_facts(at, r, host, urgent, moment)) == Drain::Stuck
            })
        });
        SLICED[12].fetch_add(u64::from(stuck), Relaxed);
        stuck
    };
    let target = order.iter().map(|&(_, b)| b).take(if seen.is_some() { 3 } else { 1 }).find(|&b| seen.is_none() || !stuck_now(b));
    let Some(target) = target else { return Some(seen.is_none()) };
    let (mut went, mut went_bytes, mut moved, mut moved_bytes) = (0u64, 0u64, 0u64, 0u64);
    for &(at, bytes, alone) in &blocks[&target].movable {
        // (Seen by a slice: it may have left the table since.)
        if seen.is_some() && !all.contains(&at) {
            continue;
        }
        // SAFETY: under the textures' lock, as above.
        let r = unsafe { &*(at as *const Resource) };
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.is_none() {
            continue;
        }
        // (And it may be another texture at that address, its copy another
        // one or elsewhere, written by the card or used since: asked again,
        // all that the slice asked.)
        if seen.is_some()
            && !made.as_ref().is_some_and(|(host, _)| {
                crate::pool::block_of(&host.texture) == Some(target) && drain_still(alone, drain_of(drain_facts(at, r, host, urgent, moment)))
            })
        {
            SLICED[8].fetch_add(1, Relaxed);
            continue;
        }
        if alone {
            // Again under the lock (F3a): between the passes another thread
            // may have taken the copy (an `Arc`, or a slot's COM reference)
            // or used the texture, or the copy may be another one now.
            // (`VICTORY_RETIRE_BY_OWNER=0`: not looked at again, as RC2.)
            let still = made.as_ref().is_some_and(|(host, _)| {
                std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
                    && crate::pool::block_of(&host.texture) == Some(target)
            }) && crate::host::long_ago(r.host.used.load(Relaxed), IDLE_MS, IDLE_FRAMES);
            if !still && crate::host::retire_by_owner() {
                crate::host::BY_OWNER[1].fetch_add(1, Relaxed);
                continue;
            }
            crate::texture::unstage(at as This);
            r.host.wanted.store(u32::MAX, Relaxed);
            if let Some((host, _)) = made.take() {
                r.host.gone.store(true, Relaxed);
                placed_idle(r, at);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                went += 1;
                went_bytes += host.bytes;
                crate::host::retire(host);
            }
            continue;
        }
        if budget < bytes {
            continue;
        }
        budget -= bytes;
        let wanted = r.host.wanted.load(Relaxed);
        let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
        let first = match wanted.min(viewed) {
            u32::MAX => 0,
            first => first,
        };
        crate::texture::unstage(at as This);
        r.host.wanted.store(first, Relaxed);
        r.host.grown.store(true, Relaxed);
        if let Some(old) = made.take() {
            moved += 1;
            moved_bytes += old.0.bytes;
            REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        }
        drop(made);
        let len = footprint(&r.desc).map_or(1, |f| f.size.max(1));
        crate::descriptor::host::remapped(r.data() as usize, len as usize);
    }
    crate::vram::COUNTS[crate::vram::LET_GO].fetch_add(went, Relaxed);
    crate::vram::COUNTS[crate::vram::LET_GO_BYTES].fetch_add(went_bytes, Relaxed);
    crate::vram::COUNTS[crate::vram::MOVED].fetch_add(moved, Relaxed);
    crate::vram::COUNTS[crate::vram::MOVED_BYTES].fetch_add(moved_bytes, Relaxed);
    Some(seen.is_none())
}

/// [`move_out_of_draining`]'s idle time of a copy nothing holds.
#[cfg(windows)]
const DRAIN_IDLE_FRAMES: u64 = 30;
#[cfg(windows)]
const DRAIN_IDLE_MS: u64 = 10_000;

/// What a draining block holds ([`move_out_of_draining`]): the copies that
/// can go or move (texture, bytes, whether nothing holds it), and the bytes
/// that cannot.
#[cfg(windows)]
#[derive(Default, Clone)]
struct Drained {
    movable: Vec<(usize, u64, bool)>,
    stuck: u64,
    /// The stuck bytes by why ([STUCK_WHY]).
    why: [u64; STUCK_WHYS],
}

/// Why a copy cannot leave a draining block, in the order [stuck_why]
/// asks: never used, not one the title fills (the host renders to or writes
/// it), written by the host, tiled, made this second, held by a slot or a
/// list with no way to make it again elsewhere.
#[cfg(windows)]
pub(crate) const STUCK_WHYS: usize = 6;
#[cfg(windows)]
const STUCK_NAMES: [&str; STUCK_WHYS] =
    ["never used", "not filled by the title", "written by the host", "tiled", "made this second", "held, not to be made again"];

/// Bytes of the copies that kept blocks from draining, by why, summed over
/// the blocks given up since the start (B3: the vram line says them).
#[cfg(windows)]
static GIVEN_UP_WHY: [std::sync::atomic::AtomicU64; STUCK_WHYS] = [const { std::sync::atomic::AtomicU64::new(0) }; STUCK_WHYS];

/// The text of [GIVEN_UP_WHY], in MB.
#[cfg(windows)]
pub(crate) fn given_up_why_text() -> String {
    STUCK_NAMES
        .iter()
        .zip(&GIVEN_UP_WHY)
        .map(|(n, b)| format!("{n} {} MB", b.load(std::sync::atomic::Ordering::Relaxed) >> 20))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Why  is stuck (an index into [STUCK_NAMES]): the first that applies.
#[cfg(windows)]
fn stuck_why(why: [bool; 5]) -> usize {
    why.iter().position(|&w| w).unwrap_or(STUCK_WHYS - 1)
}

/// Notes title texture `at` (`r`, in the table, under its lock) in `blocks`
/// if its host copy lies in one of the blocks `draining`.
#[cfg(windows)]
///
/// At `now` (a `crate::host::moment`). Without `wait` it does not wait for
/// the copy's lock (a slice: a texture's copy is made under it, which takes
/// as long as the host takes): `false` if it was taken, nothing noted.
#[cfg(windows)]
fn drained_note(
    blocks: &mut std::collections::BTreeMap<usize, Drained>,
    draining: &[usize],
    at: usize,
    r: &Resource,
    urgent: bool,
    now: u64,
    wait: bool,
) -> bool {
    let made = match r.host.made.try_lock() {
        Ok(made) => made,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) if wait => r.host.made.lock().unwrap_or_else(|e| e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let Some((host, _)) = made.as_ref() else { return true };
    let Some(block) = crate::pool::block_of(&host.texture).filter(|b| draining.contains(b)) else { return true };
    let entry = blocks.entry(block).or_default();
    match drain_of(drain_facts(at, r, host, urgent, now)) {
        Drain::Stuck => {
            entry.stuck += host.bytes;
            entry.why[stuck_why(fixed_why(at, r, host))] += host.bytes;
        }
        Drain::Go => entry.movable.push((at, host.bytes, true)),
        Drain::Move => entry.movable.push((at, host.bytes, false)),
        Drain::Wait => {}
    }
    true
}

/// What [`move_out_of_draining`] asks of a copy in a draining block.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct DrainFacts {
    /// Never used, not one the title fills, written by the host, tiled, or
    /// made this second.
    fixed: bool,
    /// Nothing but its texture holds it.
    alone: bool,
    /// Unused for [`DRAIN_IDLE_MS`] and [`DRAIN_IDLE_FRAMES`].
    idle: bool,
    /// A placed texture's, with copies of the levels viewed alone
    /// ([`held_only`]): it can be made again elsewhere.
    remakable: bool,
    /// Unused for some seconds, or the card past its line (`urgent`).
    cold: bool,
}

/// What becomes of such a copy: it cannot leave the block; it goes once it
/// is idle; it goes now; it is made again elsewhere.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Drain {
    Stuck,
    Wait,
    Go,
    Move,
}

#[cfg(windows)]
fn drain_of(f: DrainFacts) -> Drain {
    if f.fixed {
        Drain::Stuck
    } else if f.alone {
        // Goes once idle: not stuck, nothing to do yet otherwise.
        if f.idle { Drain::Go } else { Drain::Wait }
    } else if f.remakable {
        if f.cold { Drain::Move } else { Drain::Wait }
    } else {
        // Held, and no way to make it again elsewhere.
        Drain::Stuck
    }
}

/// Whether a copy a slice noted as going (`alone`) or as moving is to be
/// acted on, by what it is `now`: only if it is still the same.
#[cfg(windows)]
fn drain_still(alone: bool, now: Drain) -> bool {
    now == if alone { Drain::Go } else { Drain::Move }
}

/// The parts of [`DrainFacts::fixed`] of title texture `at`, in the order of
/// [`STUCK_NAMES`]; none true: the copy is not fixed.
#[cfg(windows)]
fn fixed_why(at: usize, r: &Resource, host: &std::sync::Arc<HostTexture>) -> [bool; 5] {
    [
        r.host.used.load(std::sync::atomic::Ordering::Relaxed) == 0,
        !fills(&r.desc),
        crate::texture::host_wrote(at),
        host.tiled.is_some(),
        crate::pool::fresh(&host.texture),
    ]
}

/// [`DrainFacts`] of title texture `at` (`r`) and its copy `host`, under
/// the copy's lock, at `now` (a `crate::host::moment`).
#[cfg(windows)]
fn drain_facts(at: usize, r: &Resource, host: &std::sync::Arc<HostTexture>, urgent: bool, now: u64) -> DrainFacts {
    use std::sync::atomic::Ordering::Relaxed;
    let used = r.host.used.load(Relaxed);
    DrainFacts {
        fixed: fixed_why(at, r, host).iter().any(|&w| w),
        alone: std::sync::Arc::strong_count(host) == 1 && crate::host::references(&host.texture) == 1,
        idle: before(now, used, DRAIN_IDLE_MS, DRAIN_IDLE_FRAMES),
        remakable: held_only() && r.host.placed.load(Relaxed),
        cold: urgent || before(now, used, 3000, SHRINK_IDLE_FRAMES),
    }
}

/// Whether the look for textures to let go ([`let_go_idle`]) goes by what
/// slices of the table saw, a slice a frame ([`seen_step`]), where it
/// walked the whole table, once or more, in the one frame of each second
/// it runs in (on; `VICTORY_SWEEP_SLICES=0`: the walks, as before the
/// sitting of 2026-12-02, whose session 5 had the look at 0.85 ms each
/// where session 2, with the walks, had 9.0, and the stand's p99 at 35.1 ms
/// against 46.4).
///
/// Off with `VICTORY_TEXTURE_MIP_TAIL` on, whatever is asked, with one
/// warning ([`slices_with`]).
///
/// The look ran on the thread that submits, before a submission: with a
/// limit on what goes (the card past its line, or copies let go for others
/// to grow back) it read every title texture to sort the idle ones by age,
/// read them all again for the mip tails when those are due, and locked
/// each one's copy to see which lie in draining blocks: over 100,000
/// textures in a play, 7 ms a look in the heavy scenes of 2026-12-02's RC2
/// session and 15 ms (22 at most) in RC3's, where the growth path ran
/// every second. One frame in some 43 carried it.
///
/// In slices the same reads are spread over the frames of about a second,
/// and the look sorts and acts on what they noted. It lets go of the same
/// copies by the same rules, each asked again under its lock at the look
/// as before; what differs is that a texture's idleness and its block are
/// as a slice saw them up to a round ago, so a copy that turned idle since
/// goes a look later, and that a look asks at most [`SEEN_OLDEST`] idle
/// copies who holds them, the oldest it knows nothing of first, where the
/// walk asked all: what it finds it can do nothing with it notes with the
/// texture ([`Pass`]) and passes at the next looks, so the copies that can
/// go are reached, [`SEEN_OLDEST`] a look, and one a slot let go of without
/// a use is found within some seconds ([`PASS_AGAIN`]) and not at once. A
/// slice waits for no lock ([`slice_step`]). Not off the submitting thread: what the look lets go of is
/// retired by submission, and it relies on no submission being prepared
/// beside it.
///
/// May change while the title runs (`VICTORY_AB`): a look that finds no
/// round ended in the last [`SEEN_FRESH_MS`] walks the table as before.
#[cfg(windows)]
pub(crate) fn sweep_slices() -> bool {
    let tail = mip_tail_side();
    if tail != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            if std::env::var_os("VICTORY_SWEEP_SLICES").is_none_or(|v| v != "0") {
                tracing::warn!(
                    "VICTORY_TEXTURE_MIP_TAIL={tail} turns the slices of the look for textures to let go off (VICTORY_SWEEP_SLICES):                      the looks walk the whole table of textures, as with VICTORY_SWEEP_SLICES=0"
                );
            }
        });
    }
    slices_with(tail, || crate::toggled!("VICTORY_SWEEP_SLICES"))
}

/// Whether the slices run, with mip tails of side `tail` (0: none) and the
/// switch as `asked`: the mip tails win. They are asked for by name where
/// the slices are a default; the look for tails to make by a round of the
/// slices ([`seen_cold`]) has unit tests of its seating and never ran in a
/// session, while the walk it replaces did; and no session ran both. (The
/// switch is not read then, so `VICTORY_AB` does not alternate it.)
#[cfg(windows)]
fn slices_with(tail: u64, asked: impl FnOnce() -> bool) -> bool {
    tail == 0 && asked()
}

/// The most idle copies a look sorts by age from what the slices saw.
#[cfg(windows)]
const SEEN_OLDEST: usize = 8192;

/// How old a round of the slices may be for a look to go by it, ms.
#[cfg(windows)]
const SEEN_FRESH_MS: u64 = 5_000;

/// A title texture as a slice saw it: one the title fills that was ever
/// used, when, whether it is placed and has no mip tail, and what was last
/// found of its copy ([`Pass`], as the slice read or wrote it).
#[cfg(windows)]
#[derive(Clone, Copy)]
struct SeenTexture {
    at: usize,
    used: u64,
    tail_free: bool,
    pass: u64,
}

/// Who keeps a texture's host copy.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kept {
    /// It has none: nothing to let go.
    No,
    /// Nothing but its texture holds it: it goes once idle.
    Alone,
    /// A slot or a list holds it: only made smaller ([`shrink_held`]).
    Held,
}

/// [`Kept`] of a texture's copy, under its lock.
#[cfg(windows)]
fn kept_of(made: &Option<Made>) -> Kept {
    match made {
        None => Kept::No,
        Some((host, _)) if std::sync::Arc::strong_count(host) == 1 && crate::host::references(&host.texture) == 1 => Kept::Alone,
        Some(_) => Kept::Held,
    }
}

/// What a slice or a look last found of a texture's copy, kept with the
/// texture (`Hosted::passed`), so that a look by a round of the slices
/// ([`seen_idle`]) does not take the same textures it can do nothing with
/// look after look, their idle stamps unchanged, while younger copies that
/// can go are never reached; the walk of the whole table reaches them.
///
/// It is of one use of the texture: its low half is the stamp of
/// `Hosted::used` it was found at, folded, and a texture used since has
/// none. Then what was found, and when (tenths of a second, 24 bits).
/// Nothing to do for good, until it is used: it has no copy. For
/// [`PASS_AGAIN`] only, as these change without a use: a slot or a list
/// holds its copy, the card wrote it, it cannot be made smaller, no mip
/// tail can be made of it.
///
/// A new texture at the address of one freed has none: it is the
/// texture's, not the address's.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Pass(u64);

#[cfg(windows)]
impl Pass {
    /// It has no copy (it never had, or it was let go).
    const NONE: u8 = 1;
    /// It has one; who holds it is not known (a slice's: it asks once a
    /// use, without waiting for the copy's lock).
    const HAS: u8 = 2;
    /// A slot or a list holds its copy.
    const HELD: u8 = 4;
    /// The card wrote it: its copy stays.
    const LATER: u8 = 8;
    /// [`shrink_held`] refused it.
    const NO_SHRINK: u8 = 16;
    /// [`shrink_held`] refused to make a mip tail of it.
    const NO_TAIL: u8 = 32;

    fn stamp(used: u64) -> u64 {
        (used ^ (used >> 32).wrapping_mul(0x9e37_79b1)) & 0xffff_ffff
    }

    /// `found` of the texture as used at `used`, at `now` (both a
    /// `crate::host::moment`).
    fn new(used: u64, found: u8, now: u64) -> Pass {
        Pass(Self::stamp(used) | u64::from(found) << 32 | (now & 0xff_ffff) << 40)
    }

    /// What was found, and how many tenths of a second before `now`, if it
    /// is of the texture as used at `used`.
    fn of(self, used: u64, now: u64) -> Option<(u8, u64)> {
        (self.0 != 0 && self.0 & 0xffff_ffff == Self::stamp(used))
            .then(|| ((self.0 >> 32) as u8, (now & 0xff_ffff).wrapping_sub(self.0 >> 40) & 0xff_ffff))
    }

    /// Whether a look for copies to let go or to make smaller passes it.
    fn settled(found: u8, age: u64) -> bool {
        found & Self::NONE != 0 || (age < PASS_AGAIN && (found & Self::LATER != 0 || (found & Self::HELD != 0 && found & Self::NO_SHRINK != 0)))
    }

    /// Whether the look for mip tails to make passes it.
    fn tail_settled(found: u8, age: u64) -> bool {
        found & Self::NONE != 0 || (age < PASS_AGAIN && found & Self::NO_TAIL != 0)
    }

    /// Where a look for copies to let go or to make smaller seats a
    /// texture used at `used`, at `now` ([`seen_idle`]).
    fn seat(self, used: u64, now: u64) -> Seat {
        match self.of(used, now) {
            Some((found, age)) if Self::settled(found, age) => Seat::Skip,
            Some((found, age)) if found & (Self::HELD | Self::LATER) != 0 => {
                if age >= PASS_AGAIN { Seat::Again(age) } else { Seat::Held }
            }
            _ => Seat::Unknown,
        }
    }

    /// Where the look for mip tails to make seats it ([`seen_cold`]).
    fn tail_seat(self, used: u64, now: u64) -> Seat {
        match self.of(used, now) {
            Some((found, age)) if Self::tail_settled(found, age) => Seat::Skip,
            Some((found, age)) if found & Self::NO_TAIL != 0 => Seat::Again(age),
            _ => Seat::Unknown,
        }
    }
}

/// Where a look seats a texture by what is known of it ([`Pass`]): not at
/// all; among those nothing is known of, the oldest first; among those to
/// ask again, the longest since (tenths of a second) first; among the held
/// ones to make smaller.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seat {
    Skip,
    Unknown,
    Again(u64),
    Held,
}

/// Tenths of a second after which what was found of a copy that can change
/// without a use is asked again.
#[cfg(windows)]
const PASS_AGAIN: u64 = 50;

/// When the texture at `at` was last used and what is known of it now
/// (`Hosted::used`, `Hosted::passed`), if it is in the table `all` (under
/// its lock): what a look by a round asks of those it seats ([`seated`]).
#[cfg(windows)]
fn live_note(all: &std::collections::BTreeSet<usize>, at: usize) -> Option<(u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    all.contains(&at).then(|| {
        // SAFETY: in the table, under its lock (`let_go_idle`).
        let r = unsafe { &*(at as *const Resource) };
        (r.host.used.load(Relaxed), r.host.passed.load(Relaxed))
    })
}

/// Adds `found` to what is known of `r` as used at `used`, at `now`: to
/// what was found lately, else in place of it.
#[cfg(windows)]
fn pass_add(r: &Resource, used: u64, found: u8, now: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let was = Pass(r.host.passed.load(Relaxed));
    let pass = match was.of(used, now) {
        Some((known, age)) if age < PASS_AGAIN => Pass(was.0 | u64::from(found & !known) << 32),
        _ => Pass::new(used, found, now),
    };
    r.host.passed.store(pass.0, Relaxed);
}

/// A look found the copy of `r` held: noted, unless it was lately (it is
/// then one of the held ones the look took to make smaller, and what
/// [`shrink_held`] refuses of it is kept beside).
#[cfg(windows)]
fn pass_held(r: &Resource, used: u64, now: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let lately = Pass(r.host.passed.load(Relaxed)).of(used, now).is_some_and(|(found, age)| found & Pass::HELD != 0 && age < PASS_AGAIN);
    if !lately {
        r.host.passed.store(Pass::new(used, Pass::HELD, now).0, Relaxed);
    }
}

/// A round of the slices over the table.
#[cfg(windows)]
#[derive(Default)]
struct Seen {
    textures: Vec<SeenTexture>,
    blocks: std::collections::BTreeMap<usize, Drained>,
    /// The blocks that drained at every slice of the round: `blocks` is of
    /// these alone.
    draining: Vec<usize>,
    /// The textures whose copy's lock a slice found taken while blocks
    /// drained: not in `blocks`; the look notes them ([`move_out_of_draining`]).
    busy: Vec<usize>,
}

/// The slices: where the next begins, the round under way, the last one
/// ended and when, and when the last slice ran.
#[cfg(windows)]
#[derive(Default)]
struct Slices {
    from: usize,
    round: Seen,
    last: Option<(std::sync::Arc<Seen>, u64)>,
    stepped: Option<u64>,
}

#[cfg(windows)]
impl Slices {
    /// Before a slice at `now`: with none in the last [`SEEN_GAP_MS`] (the
    /// switch was off, `VICTORY_AB`, or nothing was submitted) the round
    /// under way and the last one are dropped, as what they hold is that
    /// much older than a round's end would say. Returns whether they were.
    fn begin(&mut self, now: u64) -> bool {
        let old = self.stepped.replace(now).is_some_and(|at| now.saturating_sub(at) > SEEN_GAP_MS);
        if old {
            (self.from, self.round, self.last) = (0, Seen::default(), None);
        }
        old
    }
}

/// The longest between two slices of one round, ms.
#[cfg(windows)]
const SEEN_GAP_MS: u64 = 1_000;

/// How long unused a texture is for a slice to ask whether it has a copy,
/// ms (under any idle time a look with a limit asks for).
#[cfg(windows)]
const SEEN_KEPT_MS: u64 = 1_000;

/// The idle textures of a round for a look with a limit, at `now`, the
/// longest idle first. At most `most` to ask who holds their copy: the
/// oldest of those nothing is known of, and, in the seats they leave (an
/// eighth of the seats at least), those found held or written by the card
/// [`PASS_AGAIN`] ago or longer, the longest ago first, to be asked again.
/// And the `most_held` oldest found held lately that were not refused, to
/// be made smaller. Those without a copy, and those a look could do
/// nothing with lately, are left out ([`Pass`]).
#[cfg(windows)]
fn seen_idle(
    textures: &[SeenTexture],
    idle: impl Fn(u64) -> bool,
    live: impl Fn(usize) -> Option<(u64, u64)>,
    now: u64,
    most: usize,
    most_held: usize,
    spare: usize,
) -> Vec<(u64, usize)> {
    let (mut unknown, mut again, mut held) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in textures.iter().enumerate().filter(|(_, t)| idle(t.used)) {
        match Pass(t.pass).seat(t.used, now) {
            Seat::Skip => {}
            Seat::Unknown => unknown.push((t.used & 0xffff_ffff, i)),
            Seat::Again(age) => again.push((0xff_ffff - age, i)),
            Seat::Held => held.push((t.used & 0xffff_ffff, i)),
        }
    }
    // As it is now: the same seat, of a texture still idle.
    let now_seat = |t: &SeenTexture| live(t.at).filter(|&(used, _)| idle(used)).map(|(used, pass)| Pass(pass).seat(used, now));
    let mut all = seated(textures, unknown, again, most, spare, |t, again| match now_seat(t) {
        Some(Seat::Unknown) => !again,
        Some(Seat::Again(_)) => again,
        _ => false,
    });
    let held = oldest(held, most_held + spare).into_iter().map(|(_, i)| &textures[i]).filter(|t| now_seat(*t) == Some(Seat::Held));
    all.extend(held.take(most_held).map(|t| (t.used & 0xffff_ffff, t.at)));
    all.sort_unstable();
    all
}

/// The cold textures of a round for the look for mip tails to make
/// ([`mip_tail_pass`]), at `now`, the longest unused first: at most `most`,
/// seated as [`seen_idle`] seats those it asks, the oldest of those no look
/// refused a tail first, then those refused [`PASS_AGAIN`] ago or longer,
/// the longest ago first. By the use stamp alone the same oldest ones would
/// be taken every time their refusal has aged, and with more of them than
/// a look takes in that time younger ones never.
#[cfg(windows)]
fn seen_cold(
    textures: &[SeenTexture],
    cold: impl Fn(u64) -> bool,
    live: impl Fn(usize) -> Option<(u64, u64)>,
    now: u64,
    most: usize,
    spare: usize,
) -> Vec<(u64, usize)> {
    let (mut unknown, mut again) = (Vec::new(), Vec::new());
    for (i, t) in textures.iter().enumerate().filter(|(_, t)| t.tail_free && cold(t.used)) {
        match Pass(t.pass).tail_seat(t.used, now) {
            Seat::Skip | Seat::Held => {}
            Seat::Unknown => unknown.push((t.used & 0xffff_ffff, i)),
            Seat::Again(age) => again.push((0xff_ffff - age, i)),
        }
    }
    let mut all = seated(textures, unknown, again, most, spare, |t, again| {
        match live(t.at).filter(|&(used, _)| cold(used)).map(|(used, pass)| Pass(pass).tail_seat(used, now)) {
            Some(Seat::Unknown) => !again,
            Some(Seat::Again(_)) => again,
            _ => false,
        }
    });
    all.sort_unstable();
    all
}

/// The `most` seats of a look, of `textures` by their place in it: the
/// oldest of `unknown` (keyed by use stamp), and in the seats they leave, an
/// eighth of all at least, those of `again` asked the longest ago (keyed by
/// that, the longest first). Each with its use stamp.
///
/// What is known of a texture is here as its slice read it, up to a round
/// and the round under way ago; a look since may have found more (at 30
/// frames a second and under, a round takes a second and longer, and the
/// look before this one is not in it). So each texture seated is asked
/// `still` (itself, and whether it is one of `again`): whether it is seated
/// the same by what is known of it now. One that is not leaves its seat to
/// the next, of up to `spare` more than the seats (what the looks since
/// can have found). Only those seated are read, not every idle texture:
/// they are read by the look in any case.
#[cfg(windows)]
fn seated(
    textures: &[SeenTexture],
    unknown: Vec<(u64, usize)>,
    again: Vec<(u64, usize)>,
    most: usize,
    spare: usize,
    still: impl Fn(&SeenTexture, bool) -> bool,
) -> Vec<(u64, usize)> {
    let seats = |of: Vec<(u64, usize)>, most: usize, again: bool| {
        let of = oldest(of, if most == 0 { 0 } else { most + spare }).into_iter().map(|(_, i)| &textures[i]);
        of.filter(|t| still(*t, again)).take(most).map(|t| (t.used & 0xffff_ffff, t.at)).collect::<Vec<_>>()
    };
    let mut all = seats(unknown, most - (most / 8).min(again.len()), false);
    let more = seats(again, most - all.len(), true);
    all.extend(more);
    all
}

#[cfg(windows)]
static SLICES: std::sync::Mutex<Option<Slices>> = std::sync::Mutex::new(None);

/// Since the start: slices, their microseconds, the longest; rounds ended;
/// looks in which a round took the place of a walk of the table, and looks
/// that walked it whole with the switch on (no round ended lately; a look
/// that walks nothing is in neither); the slices with a block draining
/// (each then takes the lock of every copy it passes) and their
/// microseconds; copies a round noted in a draining block that were no
/// longer so at the look, and left; rounds dropped for a gap between slices;
/// the copies' locks the slices tried (one a use of a texture, and one a
/// copy a slice while blocks drain) and those they found taken and did not
/// wait for; blocks a look passed over as a copy could no longer leave them;
/// slices put off as their own lock, the pool's or the table's was taken.
/// On the textures' line.
#[cfg(windows)]
pub(crate) static SLICED: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// The last round of the slices, if they are on and it ended lately.
#[cfg(windows)]
fn seen_lately() -> Option<std::sync::Arc<Seen>> {
    if !sweep_slices() {
        return None;
    }
    let slices = SLICES.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, at) = slices.as_ref()?.last.as_ref()?;
    (crate::host::now_ms().saturating_sub(*at) <= SEEN_FRESH_MS).then(|| seen.clone())
}

/// The textures a slice looks at, of `all` in the table: a round in some
/// 32 frames, and no fewer than 1,024 nor more than 8,192 a frame.
#[cfg(windows)]
fn slice_of(all: usize) -> usize {
    (all / 32).clamp(1024, 8192)
}

/// The `most` smallest of `aged`, in order (the longest idle first).
#[cfg(windows)]
fn oldest(mut aged: Vec<(u64, usize)>, most: usize) -> Vec<(u64, usize)> {
    if most == 0 {
        aged.clear();
    } else if aged.len() > most {
        aged.select_nth_unstable(most - 1);
        aged.truncate(most);
    }
    aged.sort_unstable();
    aged
}

/// A slice of the table for [`let_go_idle`] ([`sweep_slices`]): once a
/// frame, before a submission starts, by the thread that submits.
#[cfg(windows)]
pub(crate) fn seen_step() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sweep_slices() {
        return;
    }
    // (One load for the submissions of a frame after its first.)
    static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) == frame {
        return;
    }
    let began = std::time::Instant::now();
    // A slice waits for none of its three locks: with one taken there is
    // no slice at this submission (the next one of the frame tries again).
    // Its own (a look reads the last round under it, and the sweep also
    // runs while nothing is submitted, `crate::host::quiet_sweep`); the
    // pool's (a block of it is made under that lock, which takes as long as
    // the host takes to make a heap); the table's (the memory lines' thread
    // walks it and waits for each copy's lock, so for a copy being made).
    let put_off = || {
        FRAME.store(u64::MAX, Relaxed);
        SLICED[13].fetch_add(1, Relaxed);
    };
    let Some(mut slices) = free_now(&SLICES) else { return put_off() };
    let draining = match crate::pool::draining_any().then(crate::pool::draining_blocks_now) {
        None => Vec::new(),
        Some(Some(draining)) => draining,
        Some(None) => return put_off(),
    };
    let Some(all) = free_now(&TEXTURES) else { return put_off() };
    let slices = slices.get_or_insert_with(Slices::default);
    // (The card's plan: asked of the system at most once a tenth of a
    // second, and only while blocks drain.)
    let urgent = !draining.is_empty() && crate::vram::plan_lately().is_some_and(|p| p.drain > 0 && !p.new_blocks);
    let did = slice_step(slices, &all, draining, urgent, crate::host::moment(), crate::host::now_ms(), slice_of(all.len()));
    drop(all);
    let us = began.elapsed().as_micros() as u64;
    SLICED[0].fetch_add(1, Relaxed);
    SLICED[1].fetch_add(us, Relaxed);
    SLICED[2].fetch_max(us, Relaxed);
    SLICED[3].fetch_add(u64::from(did.ended), Relaxed);
    SLICED[9].fetch_add(u64::from(did.dropped), Relaxed);
    SLICED[10].fetch_add(did.tried, Relaxed);
    SLICED[11].fetch_add(did.busy, Relaxed);
    if did.drains {
        SLICED[6].fetch_add(1, Relaxed);
        SLICED[7].fetch_add(us, Relaxed);
    }
}

/// A lock if it is free now: no waiting for it.
#[cfg(windows)]
fn free_now<T>(lock: &'static std::sync::Mutex<T>) -> Option<std::sync::MutexGuard<'static, T>> {
    match lock.try_lock() {
        Ok(held) => Some(held),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// What a slice did: whether it dropped the rounds before for a gap,
/// whether it ended a round, whether blocks drained through it, the copies'
/// locks it tried and those it found taken.
#[cfg(windows)]
#[derive(Default, Debug, PartialEq, Eq)]
struct SliceDone {
    dropped: bool,
    ended: bool,
    drains: bool,
    tried: u64,
    busy: u64,
}

/// A slice ([`seen_step`]) of the textures `all` (the table, under its
/// lock), `most` of them from where the one before ended, at `now` (a
/// `crate::host::moment`) and `at_ms`; `draining` are the blocks that drain
/// now.
///
/// What it costs, a texture: the reads of its description, of when it was
/// used and of what is known of it, all in the texture itself. One try of
/// its copy's lock, to see whether it has a copy, once for each use of a
/// texture that then stays unused for [`SEEN_KEPT_MS`] (the lock lies in
/// the texture; the copy is not read). While blocks drain, also a try of
/// the lock and the copy's block (`crate::pool::block_of`, a lock and a
/// lookup) for every texture not known to be without a copy, and for a
/// copy in a draining block what [`drain_facts`] reads (its count of
/// holders, two calls of the host's).
///
/// The locks: none that another thread holds while it waits or while the
/// host works. Those tried, and left if taken: the slices' own, the
/// pool's and the table's ([`seen_step`]), and each copy's. Those waited
/// for, all only while blocks drain, each held by others for a lookup or
/// an insertion in a map or a list and nothing else: the map of the copies'
/// blocks (`crate::pool::block_of`: under it a copy's piece is noted or
/// forgotten), and for a copy in a draining block the set of textures the
/// host wrote (`crate::texture::host_wrote`) and the list of the copies
/// made this second (`crate::pool::fresh`, at most as long as that list).
/// And the card's plan (`crate::vram::plan_lately`), a value copied under
/// its lock; the asking itself is this thread's, of the system, once a
/// tenth of a second at most.
#[cfg(windows)]
fn slice_step(
    slices: &mut Slices,
    all: &std::collections::BTreeSet<usize>,
    draining: Vec<usize>,
    urgent: bool,
    now: u64,
    at_ms: u64,
    most: usize,
) -> SliceDone {
    use std::sync::atomic::Ordering::Relaxed;
    let mut did = SliceDone { dropped: slices.begin(at_ms), ..Default::default() };
    // Only the blocks that drain through the whole round are noted: of one
    // that begins during it the slices before saw nothing, and what cannot
    // leave it would not be counted (it waits for the next round).
    if slices.from == 0 {
        slices.round.draining = draining;
    } else {
        slices.round.draining.retain(|b| draining.contains(b));
    }
    did.drains = !slices.round.draining.is_empty();
    let mut looked = 0;
    for &at in all.range(slices.from..).take(most) {
        looked += 1;
        slices.from = at + 1;
        // SAFETY: in the table, under its lock (`let_go_idle`).
        let r = unsafe { &*(at as *const Resource) };
        let mut used = r.host.used.load(Relaxed);
        let mut copyless = false;
        if used != 0 && fills(&r.desc) {
            let mut pass = Pass(r.host.passed.load(Relaxed));
            if pass.of(used, now).is_none() && before(now, used, SEEN_KEPT_MS, 4) {
                // Unused for a while and nothing known of it as used then:
                // whether it has a copy, if its lock is free (one being
                // made is not idle; it is asked at the next round).
                did.tried += 1;
                let made = match r.host.made.try_lock() {
                    Ok(made) => Some(made),
                    Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                    Err(std::sync::TryLockError::WouldBlock) => None,
                };
                match made {
                    Some(made) => {
                        // (Written under that lock.) Noted only if it is
                        // still unused for that long: of one used meanwhile
                        // whose copy was just taken out to be made again
                        // with more levels ([`want_level`]), "no copy"
                        // would stay true of that use's stamp when the new
                        // copy is made within the same tenth of a second,
                        // and no look would take it until its next use.
                        used = r.host.used.load(Relaxed);
                        if before(now, used, SEEN_KEPT_MS, 4) {
                            pass = Pass::new(used, if made.is_none() { Pass::NONE } else { Pass::HAS }, now);
                            r.host.passed.store(pass.0, Relaxed);
                        }
                    }
                    None => did.busy += 1,
                }
            }
            copyless = pass.of(used, now).is_some_and(|(found, _)| found & Pass::NONE != 0);
            let tail_free = r.host.placed.load(Relaxed) && r.host.tail.load(Relaxed) == 0;
            slices.round.textures.push(SeenTexture { at, used, tail_free, pass: pass.0 });
        }
        if did.drains && !copyless {
            did.tried += 1;
            let Seen { blocks, draining, busy, .. } = &mut slices.round;
            if !drained_note(blocks, draining, at, r, urgent, now, false) {
                did.busy += 1;
                busy.push(at);
            }
        }
    }
    if looked < most {
        // The table's end: the round is the one looks go by from now on.
        let round = std::mem::take(&mut slices.round);
        slices.last = Some((std::sync::Arc::new(round), at_ms));
        slices.from = 0;
        did.ended = true;
    }
    did
}

/// Once a second with the card calm (`crate::vram::Plan::grow`): the
/// textures whose host copy was made from fewer levels for want of room,
/// the most lately used first, are made due in the texture pass, within
/// the bytes they may grow by; the pass's look at their slots grows them
/// back ([`want_level`], which takes from the same budget), and their slots
/// are made from the larger copy once it is uploaded.
#[cfg(windows)]
fn grow_capped(memory: Option<[u64; 4]>) {
    use std::sync::atomic::Ordering::Relaxed;
    if !held_only() || over_cap_set().is_some() {
        return;
    }
    let Some(plan) = crate::vram::plan_for(memory) else { return };
    // Short of calm (`VICTORY_VRAM_GROW=1`): also what the copies used in
    // the last two seconds would take past the budget, for `let_go_idle`
    // to make room for. Not past the budget.
    let pressed = crate::vram::grow_pressed() && plan.state < crate::vram::State::Over;
    crate::vram::GROW_WANTED.store(0, Relaxed);
    if plan.grow == 0 && !pressed {
        return;
    }
    let listed: Vec<usize> = capped_textures().iter().copied().collect();
    if listed.is_empty() {
        return;
    }
    grow_listed(listed, plan.grow.min(crate::vram::grow_per_tick(&plan)), pressed);
}

/// [`grow_capped`]'s sweep of the copies `listed` made from fewer levels,
/// within `budget` bytes (and past it for those used lately, if
/// `pressed`); returns what is left of it.
#[cfg(windows)]
pub(crate) fn grow_listed(listed: Vec<usize>, mut budget: u64, pressed: bool) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    const MOST: usize = 1024;
    let mut wanted = 0u64;
    let mut done = Vec::new();
    {
        let all = textures();
        let mut by_use: Vec<(u64, usize)> = Vec::with_capacity(listed.len());
        for at in listed {
            if !all.contains(&at) {
                done.push(at);
                continue;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            if !r.host.capped.load(Relaxed) {
                done.push(at);
                continue;
            }
            // The card wrote it: never made anew from more levels
            // ([`want_level`]), so it would take the budget and remake its
            // slots every sweep for nothing (`VICTORY_CARD_LEVELS=0`: listed).
            if card_kept(at) {
                CARD_KEPT[1].fetch_add(1, Relaxed);
                done.push(at);
                continue;
            }
            by_use.push((r.host.used.load(Relaxed) & 0xffff_ffff, at));
        }
        by_use.sort_unstable_by(|a, b| b.cmp(a));
        for &(_, at) in by_use.iter().take(MOST) {
            // SAFETY: as above.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            let lately = used != 0 && !crate::host::long_ago(used, 2000, 1);
            if budget == 0 && !(pressed && lately) {
                break;
            }
            let more = {
                let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                // Let go meanwhile: made anew when used, at what the card
                // allows then (and listed or not by that).
                let Some((host, _)) = made.as_ref() else { continue };
                let wanted = r.host.wanted.load(Relaxed);
                let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
                let first = match wanted.min(viewed) {
                    u32::MAX => 0,
                    first => first,
                };
                let base = base_level(&r.desc, first);
                if base >= host.base {
                    continue;
                }
                // A cold mip tail grows back only once used again.
                let tail = r.host.tail.load(Relaxed);
                if tail != 0 {
                    if !tail_used_again(tail, used) {
                        continue;
                    }
                    r.host.tail.store(0, Relaxed);
                    TAIL[2].fetch_add(1, Relaxed);
                }
                host.bytes.saturating_mul(1 << (2 * (host.base - base)).min(12)).saturating_sub(host.bytes)
            };
            if more > budget {
                // (The most lately used first: once one used lately does
                // not fit, the rest wait; those used lately are what room
                // is made for.)
                if pressed && lately {
                    wanted = wanted.saturating_add(more);
                    budget = 0;
                    continue;
                }
                break;
            }
            budget -= more;
            let len = footprint(&r.desc).map_or(1, |f| f.size.max(1));
            crate::descriptor::host::remapped(r.data() as usize, len as usize);
        }
        if pressed {
            crate::vram::GROW_WANTED.store(wanted, Relaxed);
        }
        // Gone, or made whole since: out of the list (looked at again
        // under the table's lock; a copy made meanwhile lists itself anew).
        if !done.is_empty() {
            let mut capped = capped_textures();
            for at in done {
                // SAFETY: as above, while in the table.
                if !all.contains(&at) || !unsafe { &*(at as *const Resource) }.host.capped.load(Relaxed) || card_kept(at) {
                    capped.remove(&at);
                }
            }
        }
    }
    budget
}

/// A test's host copy of `this` made from fewer levels for want of room,
/// with level `wanted` wanted of it (for [`grow_listed`]).
#[cfg(all(test, windows))]
pub(crate) fn mark_capped(this: This, wanted: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    r.host.capped.store(true, Relaxed);
    r.host.wanted.store(wanted, Relaxed);
    capped_textures().insert(this as usize);
}

/// Whether `this` is on [`grow_capped`]'s list (tests).
#[cfg(all(test, windows))]
pub(crate) fn capped_listed(this: This) -> bool {
    capped_textures().contains(&(this as usize))
}

/// The title wrote a view of title texture `this` from level `first`
/// ([`Hosted::shown`]): called only where the title writes a view of a
/// texture it made (`crate::descriptor` `create_srv`, through
/// [`note_shown_if_live`]), never where the runtime resolves or mirrors
/// one, nor for its own wants. Two loads once a texture's views stop widening; a
/// write only when one lowers what is kept. Nothing with
/// `VICTORY_CARD_LEVELS=0`.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_shown(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !crate::texture::levels::on() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    let [first_view, lowest] = &r.host.shown;
    if first_view.load(Relaxed) == u32::MAX {
        let _ = first_view.compare_exchange(u32::MAX, first, Relaxed, Relaxed);
    }
    if lowest.load(Relaxed) > first {
        lowest.fetch_min(first, Relaxed);
    }
}

/// [`note_shown`] for a pointer the title passed in a view call, which
/// may not be a live texture of ours (stale, foreign, made up): noted only
/// if the table of live title textures holds it, under that table's lock,
/// which a texture's release takes to leave it before it is freed. Nothing
/// is read through the pointer otherwise.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_shown_if_live(this: This, first: u32) {
    let live = textures();
    if live.contains(&(this as usize)) {
        note_shown(this, first);
    }
}

/// The title's card writes texture `this` (its copy or resolve into it,
/// `crate::texture::card_copied`): the record of its views begins again
/// ([`Hosted::shown`]), whatever it held. What the card writes is then
/// this texture's, and only views the title writes after it are evidence
/// for it: a texture the title copies into first (a bake target, the
/// atlas) cannot take the record of the texture before it in the same
/// resource, narrow or widened, as its own. The cost is a texture grown
/// whose narrow view the title wrote before it recorded the copy: its
/// evidence is lost, and it is left out as at `1` (zeros, never another
/// texture's bytes). Counted by what was begun again ([`SHOWN_RESTARTED`]).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn restart_shown(this: This) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((first, lowest)) = shown_levels(this) else { return };
    // (First the first view, then the lowest: a view between them sets a
    // first view no lower than the lowest it leaves, so nothing reads as
    // widened that was not; a lowering between them is lost, evidence only.)
    let [first_view, lowest_view] = &resource(this).host.shown;
    first_view.store(u32::MAX, Relaxed);
    lowest_view.store(u32::MAX, Relaxed);
    SHOWN_RESTARTED[usize::from(lowest == first)].fetch_add(1, Relaxed);
}

/// Since the start: records of views begun again by a card write
/// ([`restart_shown`]): of views that had widened, and of views that had
/// not (a narrow view the title wrote before its copy: evidence a grow may
/// lose).
#[cfg(windows)]
pub(crate) static SHOWN_RESTARTED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The first level the first view of title texture `this` showed, and the
/// lowest any view of it has shown since; `None` before its first view.
#[cfg(windows)]
pub(crate) fn shown_levels(this: This) -> Option<(u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    #[cfg(test)]
    SHOWN_READS.fetch_add(1, Relaxed);
    let [first_view, lowest] = &resource(this).host.shown;
    let first = first_view.load(Relaxed);
    (first != u32::MAX).then(|| (first, lowest.load(Relaxed).min(first)))
}

/// Test only: [`shown_levels`] calls since the start (each reads a title
/// texture through its pointer).
#[cfg(test)]
static SHOWN_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`SHOWN_READS`].
#[cfg(test)]
pub(crate) fn shown_reads() -> u64 {
    SHOWN_READS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Since the start: views of more levels of a host copy the card wrote that
/// [`want_level`] did not make it anew for, and copies made from fewer
/// levels for want of room that [`grow_capped`] took off its list because
/// the card wrote them (`crate::texture::levels`); on the card's line.
#[cfg(windows)]
pub(crate) static CARD_KEPT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A host copy the card wrote, kept at its levels ([`want_level`]).
#[cfg(windows)]
fn card_kept(at: usize) -> bool {
    crate::texture::levels::on() && crate::texture::host_wrote(at)
}

/// For the card's line: host copies alive made from fewer levels for want
/// of room ([`Hosted::capped`]), their bytes, and how many of them were
/// used in the last five seconds (a draw read it, or the texture pass
/// looked at its slot). Once every five seconds: the list is a few
/// thousand at most.
#[cfg(windows)]
pub(crate) fn capped_census() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 3];
    let all = textures();
    let listed: Vec<usize> = capped_textures().iter().copied().collect();
    for at in listed {
        if !all.contains(&at) {
            continue;
        }
        // SAFETY: in the table, under its lock (as `grow_capped`).
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.capped.load(Relaxed) {
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, _)) = made.as_ref() else { continue };
        c[0] += 1;
        c[1] += host.bytes;
        let used = r.host.used.load(Relaxed);
        if used != 0 && !crate::host::long_ago(used, 5000, 1) {
            c[2] += 1;
        }
    }
    c
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The same since the line before, which takes them.
#[cfg(windows)]
pub(crate) static SWEPT_LATELY: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line's accounts, in release builds: of the host copies
/// the host renders to or writes (targets, depth, unordered access; not the
/// textures the title fills): count, bytes; their twins' bytes (colour,
/// plane, and the buffer they are copied through); of them the placed ones:
/// count, bytes, and the bytes of the union of the title ranges they stand
/// for (what pages shared by title address would hold, xcl's model); those
/// whose first page the title has unmapped and that nothing used for 30 s
/// and 60 frames, held by no list and no slot: count, bytes.
#[cfg(windows)]
pub(crate) fn target_accounts() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 8];
    let mut spans: Vec<(u64, u64)> = Vec::new();
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let Some((host, twin)) = made.as_ref() else { continue };
            if host.filled {
                continue;
            }
            c[0] += 1;
            c[1] += host.bytes;
            if let Some(t) = twin {
                c[2] += t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes);
                // SAFETY: a plain query of a live buffer.
                c[2] += t.through.as_ref().map_or(0, |b| unsafe { b.GetDesc() }.Width);
            }
            if r.host.placed.load(Relaxed) {
                c[3] += 1;
                c[4] += host.bytes;
                let len = footprint(&r.desc).map_or(0, |f| f.size);
                spans.push((r.data() as u64, len));
                let unmapped = !crate::texture::committed(r.data().cast_const(), 1);
                let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1;
                if unmapped && idle {
                    c[6] += 1;
                    c[7] += host.bytes;
                }
            }
        }
    }
    c[5] = union_bytes(spans);
    c
}

/// The bytes of the union of `spans` (start, bytes).
fn union_bytes(mut spans: Vec<(u64, u64)>) -> u64 {
    spans.sort_unstable();
    let (mut total, mut reached) = (0u64, 0u64);
    for (start, len) in spans {
        let end = start + len;
        if end > reached {
            total += end - start.max(reached);
            reached = end;
        }
    }
    total
}

#[cfg(test)]
mod union_tests {
    #[test]
    fn overlapping_targets_count_their_addresses_once() {
        assert_eq!(super::union_bytes(vec![(0, 100), (50, 100), (300, 10)]), 160);
        assert_eq!(super::union_bytes(vec![(0, 100), (0, 100), (10, 20)]), 100);
        assert_eq!(super::union_bytes(Vec::new()), 0);
    }
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

/// Number of D3D12 format planes for a host texture format: `2` for
/// depth+stencil formats (`R32G8X24_TYPELESS = 19`, `D32_FLOAT_S8X24_UINT = 20`,
/// `R24G8_TYPELESS = 44`, `D24_UNORM_S8_UINT = 45`), `1` for all other formats.
#[cfg(windows)]
pub(crate) const fn format_planes(dxgi_format: i32) -> u8 {
    match dxgi_format {
        19 | 20 | 44 | 45 => 2,
        _ => 1,
    }
}

#[cfg(windows)]
fn desc_plane_info(desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> (u8, u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let planes = format_planes(desc.Format.0);
    let mips = u32::from(desc.MipLevels.max(1));
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize.max(1))
    };
    (planes, mips.saturating_mul(slices).max(1))
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// The bytes the host gives it (`host::retired_bytes`).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.bytes
    }

    #[inline(always)]
    pub(crate) fn two_planes(&self) -> bool {
        self.planes == 2
    }

    #[inline(always)]
    pub(crate) fn plane_stride(&self) -> u32 {
        self.plane_stride
    }

    #[inline(always)]
    pub(crate) fn stencil_state(&self) -> &std::sync::atomic::AtomicU32 {
        &self.stencil_state
    }
}

/// Subresources per plane (`mips * slices`) of the title resource `this`,
/// computed from the title's own [`ResourceDesc`] rather than the host copy's
/// mip count. Maps a title subresource index to its plane (`0` depth, `1`
/// stencil).
#[cfg(windows)]
pub(crate) fn title_plane_stride(this: This) -> u32 {
    const TEXTURE3D: u32 = 4;
    let desc = &resource(this).desc;
    let mips = u32::from(desc.mip_levels.max(1));
    let slices = if desc.dimension == TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    };
    mips.saturating_mul(slices).max(1)
}

#[cfg(windows)]
impl HostTexture {

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let (planes, plane_stride) = desc_plane_info(&desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            stencil_state: std::sync::atomic::AtomicU32::new(state),
            planes,
            plane_stride,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let (planes, plane_stride) = desc_plane_info(&desc);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            stencil_state: std::sync::atomic::AtomicU32::new(state),
            planes,
            plane_stride,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        crate::host::audit::freed(&self.texture, || crate::host::references(&self.texture) == 1);
        // (Without `VICTORY_TILES_BY_RESOURCE` the tiles stay in their
        // field and go after the texture's reference, in the order of
        // the fields, as before.)
        if self.tiled.is_some() {
            if !crate::tiles::by_resource() {
                crate::host::audit::outlived(crate::host::audit::TILES, || crate::host::references(&self.texture));
            } else if let Some(tiled) = self.tiled.take() {
                crate::tiles::let_go(&self.texture, tiled);
            }
        }
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether a list holds the host copy a command of it names by raw pointer
/// from the look that gave the pointer (`VICTORY_HOLD_NAMED=1`; off by
/// default; `VICTORY_AB` may turn it, diagnostics builds; retirement by
/// ownership, F3b). Copies, resolves, clears and read-backs took the
/// pointer from [`host_resource`], which keeps no reference, and the list's
/// state for the texture from a second look: a copy replaced between the
/// two (`want_level`, the draining move, `shrink_held_to`) left the list
/// holding the new copy while its command names the old one, which only
/// the time [`REPLACED`] waits kept alive. Safe to turn at any moment: a
/// hold only adds a reference. Needs `VICTORY_RETIRE_BY_OWNER` on (off, no
/// list holds anything).
#[cfg(windows)]
pub(crate) fn hold_named() -> bool {
    crate::asked!("VICTORY_HOLD_NAMED")
}

/// [`host_resource`] for a command of `list` to name: with
/// [`hold_named`] the list holds that very copy until its reset
/// (`HostList::hold`: once a list and copy, a lookup in the list's set
/// after), so the pointer the command records is of a copy the list
/// holds whatever replaces it in the resource meanwhile. (The retirement
/// audit notes the pointer where the command is recorded, not here: a
/// caller may look and then record nothing.)
#[cfg(windows)]
pub(crate) fn host_resource_for<'a>(
    list: &crate::host::HostList,
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if !hold_named() {
        return host_resource(this);
    }
    let copy = host_copy(this)?;
    // SAFETY: the list holds the copy until its reset, past the commands
    // that name it; without `VICTORY_RETIRE_BY_OWNER` the resource holds
    // it, as for `host_resource`.
    let texture = unsafe { &*std::ptr::from_ref(&copy.texture) };
    if list.hold(copy) {
        crate::host::BY_OWNER[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Some(texture)
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// Authoritative set of live guest `Resource` COM pointers maintained while
/// `VICTORY_PREBUILD_V2=1` is active (zero overhead when V2 is off).
///
/// Entries are inserted at resource creation and removed in both
/// `released_waiting()` and `Drop for Resource`, letting `CompactRecording`
/// validate copied `RtvRecord`/`DsvRecord` handles without probing potentially
/// reused heap memory (N-01).
#[cfg(windows)]
static LIVE_RESOURCES: std::sync::OnceLock<std::sync::RwLock<std::collections::HashSet<usize>>> =
    std::sync::OnceLock::new();

#[cfg(all(test, windows))]
thread_local! {
    static TEST_LIVE_REGISTER_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, windows))]
pub(crate) fn test_live_register_calls() -> u64 {
    TEST_LIVE_REGISTER_CALLS.with(std::cell::Cell::get)
}

#[cfg(windows)]
fn live_resources_register(addr: usize) {
    if !crate::prebuild_v2::on() || addr == 0 {
        return;
    }
    #[cfg(test)]
    TEST_LIVE_REGISTER_CALLS.with(|c| c.set(c.get() + 1));
    LIVE_RESOURCES
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashSet::new()))
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(addr);
}

#[cfg(windows)]
pub(crate) fn live_resources_remove(addr: usize) {
    if let Some(set) = LIVE_RESOURCES.get() {
        set.write().unwrap_or_else(|e| e.into_inner()).remove(&addr);
    }
}

/// Returns `true` iff `this` is currently registered in the authoritative
/// [`LIVE_RESOURCES`] registry (never probes raw heap memory and never falls
/// back to tables updated after `object::release_with`'s deferral check,
/// N-01, R3-3).
#[cfg(windows)]
pub(crate) fn is_live_resource(this: This) -> bool {
    let addr = this as usize;
    if addr == 0 {
        return false;
    }
    LIVE_RESOURCES
        .get()
        .is_some_and(|set| set.read().unwrap_or_else(|e| e.into_inner()).contains(&addr))
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy and its twins, from one look, for a list
/// to name and hold the same ones.
#[cfg(windows)]
pub(crate) fn host_copy_and_twin(
    this: This,
) -> Option<(std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>)> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// Run a staged view publication while the texture still owns the
/// prepared host copy. The caller holds a title reference. An allocator
/// holding the resource lock may be submitting, so this path cannot wait.
#[cfg(windows)]
pub(crate) fn with_made_copy_now(this: This, expected: *mut c_void, publish: impl FnOnce() -> bool) -> bool {
    use windows::core::Interface;
    let Ok(made) = resource(this).host.made.try_lock() else { return false };
    if !made.as_ref().is_some_and(|(copy, _)| copy.texture.as_raw() == expected) {
        return false;
    }
    publish()
}

/// For tests: whether `this`'s host copy was made from fewer levels for want
/// of room ([`Hosted::capped`]).
#[cfg(all(windows, test))]
pub(crate) fn copy_capped(this: This) -> bool {
    !this.is_null() && resource(this).host.capped.load(std::sync::atomic::Ordering::Relaxed)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel). Not one asked for without memory (levels on demand,
    // `crate::tiles`): a texture placed in a block has all its memory, the
    // card will not cut it into tiles, and levels on demand made none at
    // all while the pool was on (the owner's run of 2026-11-27: no line of
    // `crate::tiles::status`, and every such texture made twice).
    if !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
    {
        let began = std::time::Instant::now();
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        // SAFETY: the description has the host layout, as below.
        let pooled = unsafe {
            if COMMITTED_ALL_THE_SAME.get() {
                // Refused a block and nothing smaller fitted: one block all
                // the same, not a committed texture.
                crate::pool::grow_all_the_same(&host.device, (&raw const d).cast(), state)
            } else {
                crate::pool::texture(&host.device, (&raw const d).cast(), state)
            }
        };
        made_in(0, began);
        if let Some(t) = pooled {
            crate::host::name(&t, || {
                format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
            });
            return Some(t);
        }
        // No room in the blocks and the card's plan refuses a new one
        // (`VICTORY_BLOCKS_BY_PLAN`): not a committed texture, which would
        // take the room the plan refused; the caller makes it from fewer
        // levels ([`hosted`]), and only then, if even that does not fit,
        // asks again for a committed one.
        if crate::pool::take_refused_by_plan() && !COMMITTED_ALL_THE_SAME.get() {
            PLAN_REFUSED.set(true);
            return None;
        }
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        let began = std::time::Instant::now();
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        };
        made_in(1, began);
        made
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::made(&host.device, t, false, true, std::panic::Location::caller())
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // Validate requested interface and non-null output pointer BEFORE
    // constructing `Box<Resource>` or publishing its address into `textures()`,
    // `TARGETS_AT`, `shadow::BUFFERS`, or `LIVE_RESOURCES` so D3D12 capability
    // probes (`out == NULL` -> `S_FALSE`) and bad IIDs never expose a transient
    // pointer that drops outside `UNTRANSLATED` (R3-3).
    if !object::is(iid, &RESOURCE_IIDS) {
        return object::answer(RESOURCE, iid, None, out);
    }
    if out.is_null() {
        return object::S_FALSE;
    }
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            left: std::sync::atomic::AtomicBool::new(false),
            passed: std::sync::atomic::AtomicU64::new(0),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            shown: [const { std::sync::atomic::AtomicU32::new(u32::MAX) }; 2],
            grown: std::sync::atomic::AtomicBool::new(false),
            capped: std::sync::atomic::AtomicBool::new(false),
            tail: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            target_made(&mut TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()), resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        if desc.dimension == BUFFER {
            crate::shadow::register(at, resource.data() as u64, desc.width);
        }
        live_resources_register(at);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        live_resources_remove(std::ptr::from_ref::<Resource>(self) as usize);
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        // (Windows only: elsewhere no release waits.)
        #[cfg(windows)]
        let left = *self.host.left.get_mut();
        #[cfg(not(windows))]
        let left = false;
        if left {
            // It left the textures' table or the buffers' at its release,
            // and they are entered only when a resource is made: one take
            // of their lock less (the buffers' also makes every thread look
            // its buffers up again).
            object::LEFT_ONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            crate::texlate::gone(address);
            if !left {
                textures().remove(&address);
            }
            if !fills(&self.desc) {
                target_gone(&mut TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()), self.data() as u64, address);
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER && !left {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Tests: creates a real committed 2D title texture through [`create_committed`].
#[cfg(all(test, windows))]
pub(crate) fn test_create_committed_tex2d(
    width: u64,
    height: u32,
    format: u32,
    flags: u32,
    state: u32,
    clear: Option<&windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_VALUE>,
) -> This {
    let heap = HeapProperties {
        kind: 1, // D3D12_HEAP_TYPE_DEFAULT
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let desc = ResourceDesc {
        dimension: 3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let clear_ptr = clear
        .map(|c| std::ptr::from_ref(c).cast::<c_void>())
        .unwrap_or(std::ptr::null());
    let mut out: This = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        state,
        clear_ptr,
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, crate::object::S_OK, "create_committed failed: {hr:#x}");
    out
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept (views and lists name its address); its host
/// texture is let go when nothing names it any more ([`let_go_idle`]) and
/// made again on the next use. With `VICTORY_PLACED_LET_GO=1` the resource
/// itself goes too, long after its host copy did ([`placed_let_go`]).
/// The value: the resource, and when it was last handed out of this table
/// (`crate::host::moment`, written under the table's lock).
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), (usize, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether a placed resource whose host copy was let go long ago, that
/// nothing names, is freed ([`placed_let_go`]). Off by default
/// (`VICTORY_PLACED_LET_GO=1` turns it on): without it they are kept for the
/// run and grow without bound (104,000 in 5 minutes of walking upstream;
/// 65,000-86,000 alive over 31 minutes with it on there), but the rule
/// below does not prove that nothing still holds a pointer to one.
#[cfg(windows)]
fn placed_let_go_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_LET_GO").is_some_and(|v| v == "1"))
}

/// How long a placed resource must go without its host copy, and without
/// being handed out of [`PLACED_TEXTURES`], before it is freed; and the
/// frames that must pass as well.
#[cfg(windows)]
const PLACED_IDLE_MS: u64 = 120_000;
#[cfg(windows)]
const PLACED_IDLE_FRAMES: u64 = 60;

/// A placed resource made again this soon after it was freed counts as
/// made again early ([`PLACED_COUNTS`]).
#[cfg(windows)]
const PLACED_BACK_MS: u64 = 10_000;

/// Placed resources whose host copy was let go, to be looked at once
/// [`PLACED_IDLE_MS`] have passed: when (`crate::host::moment`), their key
/// in [`PLACED_TEXTURES`] and the resource. Nothing here is read through
/// the pointer before the table says it still holds it under that key.
#[cfg(windows)]
type PlacedIdle = (u64, (u64, [u32; 14]), usize);
#[cfg(windows)]
static PLACED_IDLE: std::sync::Mutex<std::collections::VecDeque<PlacedIdle>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Keys of placed resources freed in the last [`PLACED_BACK_MS`], with
/// when (`crate::host::now_ms`): oldest first, and by key (the newest).
#[cfg(windows)]
type PlacedFreed = (
    std::collections::VecDeque<(u64, (u64, [u32; 14]))>,
    std::collections::BTreeMap<(u64, [u32; 14]), u64>,
);
#[cfg(windows)]
static PLACED_FREED: std::sync::Mutex<PlacedFreed> =
    std::sync::Mutex::new((std::collections::VecDeque::new(), std::collections::BTreeMap::new()));

/// Since the start: placed resources alive (in [`PLACED_TEXTURES`]),
/// freed, made again within [`PLACED_BACK_MS`] of being freed, and kept
/// though taken out of the table because something named them meanwhile.
#[cfg(windows)]
static PLACED_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `VICTORY_PLACED_FILLER=1`: the padding words of a placed texture's
/// description stay in its key ([`texture_at`]).
#[cfg(windows)]
fn placed_filler_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1"))
}

/// The key of placed resource `r` in [`PLACED_TEXTURES`]: its memory and
/// the words of the description it was made from ([`texture_at`]), built
/// from the fields (words 1 and 13 are the layout's padding, 0 in the
/// key). `None` with `VICTORY_PLACED_FILLER=1`, whose keys keep what the
/// title left in the padding: not known here.
#[cfg(windows)]
fn placed_key(r: &Resource) -> Option<(u64, [u32; 14])> {
    if placed_filler_kept() {
        return None;
    }
    let d = &r.desc;
    let words = [
        d.dimension,
        0,
        d.alignment as u32,
        (d.alignment >> 32) as u32,
        d.width as u32,
        (d.width >> 32) as u32,
        d.height,
        u32::from(d.depth_or_array_size) | u32::from(d.mip_levels) << 16,
        d.format,
        d.sample_count,
        d.sample_quality,
        d.layout,
        d.flags,
        0,
    ];
    Some((r.data() as u64, words))
}

/// Notes placed resource `at`, whose host copy was just let go, for
/// [`placed_let_go`] (with `VICTORY_PLACED_LET_GO=1` only).
#[cfg(windows)]
fn placed_idle(r: &Resource, at: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if r.host.placed.load(Relaxed)
        && placed_let_go_on()
        && let Some(key) = placed_key(r)
    {
        PLACED_IDLE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((crate::host::moment(), key, at));
    }
}

/// `VICTORY_PLACED_LET_GO=1`: frees the placed resources ([`texture_at`])
/// whose host copy was let go [`PLACED_IDLE_MS`] ago and that nothing
/// names. Called by [`let_go_idle`] with no lock held; it looks only at the
/// textures let go that long ago ([`PLACED_IDLE`]), not at every one made.
///
/// A placed resource is a box of ours the title never sees (the title names
/// the memory and a description, never the resource): its one reference is
/// the table's. It is freed when, all at once:
/// 1. the table still holds it under its key (checked under the table's
///    lock before it is read through the pointer: only this function frees
///    placed resources, after taking them out of the table);
/// 2. nothing took it out of the table ([`texture_at`], [`placed_known`],
///    [`texture_at_made`], each under the lock) for [`PLACED_IDLE_MS`] and
///    [`PLACED_IDLE_FRAMES`];
/// 3. it has no host copy, had one that was let go, and none was asked for
///    that long ([`hosted`] stamps `used`);
/// 4. its reference count is 1 (the table's): nobody added one;
/// 5. no descriptor table entry names it and no slot waits for its copy
///    (`crate::descriptor::names`), and the host never copied into it
///    (`crate::texture::host_wrote`): checked before and again after it is
///    taken out of the table; if something names it after, it goes back.
///
/// Its going then forgets it everywhere a title texture's release does
/// (`Drop for Resource`). What this does not prove, and why it is off by
/// default: that no thread holds a pointer it was handed that long ago, and
/// that no list stays open that long holding one as a key.
#[cfg(windows)]
fn placed_let_go() {
    // One at a time (several threads submit).
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Ok(_one) = ONE.try_lock() else {
        return;
    };
    if !placed_let_go_on() {
        return;
    }
    placed_counts_line();
    // Keys freed more than PLACED_BACK_MS ago are forgotten.
    {
        let now = crate::host::now_ms();
        let mut freed = PLACED_FREED.lock().unwrap_or_else(|e| e.into_inner());
        let (order, by_key) = &mut *freed;
        while let Some(&(at, key)) = order.front()
            && now.saturating_sub(at) > PLACED_BACK_MS
        {
            order.pop_front();
            if by_key.get(&key) == Some(&at) {
                by_key.remove(&key);
            }
        }
    }
    let due: Vec<PlacedIdle> = {
        let mut idle = PLACED_IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let n = idle
            .iter()
            .take_while(|(at, ..)| crate::host::long_ago(*at, PLACED_IDLE_MS, PLACED_IDLE_FRAMES))
            .count();
        idle.drain(..n).collect()
    };
    let mut again = Vec::new();
    for (when, key, at) in due {
        if placed_free(key, at, PLACED_IDLE_MS, PLACED_IDLE_FRAMES) == Placed::Later {
            again.push((crate::host::moment().max(when), key, at));
        }
    }
    if !again.is_empty() {
        PLACED_IDLE.lock().unwrap_or_else(|e| e.into_inner()).extend(again);
    }
}

/// What [`placed_free`] did with one placed resource.
#[cfg(windows)]
#[derive(Debug, PartialEq, Eq)]
enum Placed {
    /// Freed.
    Freed,
    /// Not freed, and not to be looked at again from here: it is not in the
    /// table any more, or has a host copy again (it comes back here when
    /// that is let go).
    Done,
    /// Not freed now: something named it lately; looked at again later.
    Later,
}

/// Whether anything but the table names placed resource `at`, by its
/// address only (never read through): a descriptor entry, a slot waiting
/// for its copy, a host copy into it.
#[cfg(windows)]
fn placed_named(at: usize) -> bool {
    crate::descriptor::names(at) || crate::texture::host_wrote(at)
}

/// Frees placed resource `at`, under `key` in [`PLACED_TEXTURES`], if the
/// rule of [`placed_let_go`] allows; idle for `ms` and `frames`
/// ([`PLACED_IDLE_MS`] and [`PLACED_IDLE_FRAMES`] but in tests).
#[cfg(windows)]
fn placed_free(key: (u64, [u32; 14]), at: usize, ms: u64, frames: u64) -> Placed {
    use std::sync::atomic::Ordering::Relaxed;
    // (By its address only: nothing is read through it yet.)
    if placed_named(at) {
        return Placed::Later;
    }
    {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&(found, asked)) = map.get(&key) else {
            return Placed::Done;
        };
        if found != at {
            return Placed::Done;
        }
        if !crate::host::long_ago(asked, ms, frames) {
            return Placed::Later;
        }
        // SAFETY: in the table under its key (see above): alive, and only
        // freed here after leaving the table, under this lock.
        let r = unsafe { &*(at as *const Resource) };
        // (The texture's lock only tried, never waited for, while the
        // table's is held: `hosted` takes other locks under the texture's,
        // and no order between them and the table's is promised. Held
        // elsewhere: someone is using it.)
        let made = match r.host.made.try_lock() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Placed::Later,
        };
        if made.is_some() {
            return Placed::Done;
        }
        if !crate::host::long_ago(r.host.used.load(Relaxed), ms, frames)
            || !r.host.gone.load(Relaxed)
            || !r.host.placed.load(Relaxed)
            || crate::object::references(at as This) != 1
        {
            return Placed::Later;
        }
        drop(made);
        map.remove(&key);
    }
    // Out of the table: nothing hands it out any more. Named meanwhile (a
    // look that began before): back, or kept if its key has a new one.
    if placed_named(at) {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let std::collections::btree_map::Entry::Vacant(v) = map.entry(key) {
            v.insert((at, crate::host::moment()));
            return Placed::Later;
        }
        PLACED_COUNTS[3].fetch_add(1, Relaxed);
        PLACED_COUNTS[0].fetch_sub(1, Relaxed);
        return Placed::Done;
    }
    {
        let now = crate::host::now_ms();
        let mut freed = PLACED_FREED.lock().unwrap_or_else(|e| e.into_inner());
        freed.0.push_back((now, key));
        freed.1.insert(key, now);
    }
    PLACED_COUNTS[0].fetch_sub(1, Relaxed);
    PLACED_COUNTS[1].fetch_add(1, Relaxed);
    // The table's reference, the last: `Drop for Resource` forgets it
    // everywhere a title texture's release does. No lock is held here.
    resource_release(at as This);
    Placed::Freed
}

/// Every 30 s while they change (with `VICTORY_PLACED_LET_GO=1`): placed
/// resources alive, freed and made again early since the start.
#[cfg(windows)]
fn placed_counts_line() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::Mutex<(Option<std::time::Instant>, [u64; 4])> = std::sync::Mutex::new((None, [0; 4]));
    let now: [u64; 4] = std::array::from_fn(|i| PLACED_COUNTS[i].load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.0.is_some_and(|t| t.elapsed().as_secs() < 30) || last.1 == now {
        return;
    }
    *last = (Some(std::time::Instant::now()), now);
    drop(last);
    let waiting = PLACED_IDLE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "placed resources: {} alive, {} freed since the start (VICTORY_PLACED_LET_GO=1), {} of them made again within 10 s, {} kept though named after leaving the table; {} let go of their host copy and waiting",
        now[0],
        now[1],
        now[2],
        now[3],
        waiting
    );
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`].
#[cfg(windows)]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(windows)]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The layout in console memory of a texture placed with the resource
/// description `desc` (as words); `None` for buffers.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    texture_layout(&d)?.planes.into_iter().next().map(|plane| plane.layout)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let k = if map.contains_key(&(address, key)) { (address, key) } else { (address, *desc) };
    let found = map.get_mut(&k)?;
    // Handed out: not freed for a while ([`placed_let_go`]).
    found.1 = crate::host::moment();
    Some(found.0 as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    let held = *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner());
    held.map(|(from, digest, _)| (from, digest))
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: neither made here nor
/// counted as handed out (a slot's texture is told apart from another
/// without keeping either alive longer).
#[cfg(windows)]
pub(crate) fn placed_seen(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    if !placed_filler_kept() {
        key[1] = 0;
        key[13] = 0;
    }
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).map(|found| found.0 as This)
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    texture_at_with(address, desc, Some)
}

/// Pin the title-side object under its registry lock before staging a view
/// which may have to wait for earlier GPU readers.
#[cfg(windows)]
pub(crate) fn texture_at_held(address: u64, desc: &[u32; 14]) -> Option<Held> {
    texture_at_with(address, desc, Held::from_live_table)
}

#[cfg(windows)]
fn texture_at_with<T>(address: u64, desc: &[u32; 14], found: impl FnOnce(This) -> Option<T>) -> Option<T> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    let raw = *desc;
    let mut key = *desc;
    if !placed_filler_kept() {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(entry) = map.get_mut(&(address, *desc)) {
        // Handed out: not freed for a while ([`placed_let_go`]).
        let now = crate::host::moment();
        if entry.1 != now {
            entry.1 = now;
        }
        return found(entry.0 as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), (out as usize, crate::host::moment()));
    {
        use std::sync::atomic::Ordering::Relaxed;
        PLACED_COUNTS[0].fetch_add(1, Relaxed);
        // Freed a moment ago and asked for again: the rule was too eager.
        if placed_let_go_on() {
            let now = crate::host::now_ms();
            let freed = PLACED_FREED.lock().unwrap_or_else(|e| e.into_inner());
            if freed.1.get(&(address, *desc)).is_some_and(|&at| now.saturating_sub(at) <= PLACED_BACK_MS) {
                PLACED_COUNTS[2].fetch_add(1, Relaxed);
            }
        }
    }
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    found(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
/// For a last release that waits for thin lists to be translated
/// (`object::release_recorded`), run at the release: the resource leaves
/// what finds it by title address or by its own (the textures' table and
/// `TARGETS_AT`, the late and read-back uploads, the staging and
/// host-written notes, the views, the buffers' copies), as its drop would,
/// so a resource the title makes in the same memory meanwhile is the only
/// one found there (`shadow::lookup` takes, among buffers starting at one
/// address, the one at the higher object address, not the newer one). What
/// the translator reads stays until the drop: the object and its host copy
/// and twins, whose bytes are returned for the count. The drop does it all
/// again, which finds nothing; with `VICTORY_RELEASE_LEAVE_ONCE` (on) not for
/// the textures' table and the buffers', entered only when a resource is
/// made (`Hosted::left`).
fn released_waiting(this: This) -> u64 {
    #[cfg(windows)]
    {
        let r = resource(this);
        let address = this as usize;
        live_resources_remove(address);
        if r.desc.dimension != BUFFER {
            crate::texback::released(address);
            crate::texlate::gone(address);
            textures().remove(&address);
            if !fills(&r.desc) {
                target_gone(&mut TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()), r.data() as u64, address);
            }
        }
        crate::texture::forget(address);
        crate::descriptor::forget(address);
        if r.desc.dimension == BUFFER {
            crate::shadow::unregister(address, r.data() as u64);
        }
        if object::leave_once() {
            r.host.left.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        made.as_ref().map_or(0, |(host, twin)| host.host_bytes() + twin.as_ref().map_or(0, |t| t.host_bytes()))
    }
    #[cfg(not(windows))]
    {
        let _ = this;
        0
    }
}

extern "system" fn resource_release(this: This) -> u32 {
    object::release_recorded::<Resource>(this, released_waiting)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

/// Test-only helper calling real `create_committed` for a buffer or Texture2D
/// with a null output pointer (D3D12 capability probe -> `S_FALSE`) or an
/// invalid IID (`E_NOINTERFACE` + zeroed `out`) to verify `hand_out_resource`
/// never publishes transient pointers into global registries (R3-3).
#[cfg(all(test, windows))]
pub(crate) fn test_probe_committed_resource(
    is_texture: bool,
    bad_iid: bool,
    null_out: bool,
) -> (HRESULT, This) {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = if is_texture {
        ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    } else {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width: 64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    };
    let bad = [0xFFu8; 16];
    let iid = if bad_iid { &bad } else { &RESOURCE_IIDS[0] };
    let mut out = 0x1usize as This;
    let out_ptr = if null_out { std::ptr::null_mut() } else { &mut out };
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        iid,
        out_ptr,
    );
    (hr, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// An aliased texture handed out by `alias_of` stays alive while the
    /// copy from it is recorded, though the title lets it go meanwhile.
    #[cfg(windows)]
    #[test]
    fn a_held_texture_outlives_the_titles_release() {
        let r = test_buffer(64);
        let refs = || slot::<extern "system" fn(This) -> u32>(r, 0x08)(r);
        assert!(object::add_ref_alive(r));
        let held = Held(r);
        assert_eq!(held.get(), r);
        let release = slot::<extern "system" fn(This) -> u32>(r, 0x10);
        assert_eq!(release(r), 1, "the title's reference gone, ours holds it");
        // Still a live object: a reference can be taken and given back.
        assert_eq!(refs(), 2);
        assert_eq!(release(r), 1);
        // Ours, the last: freed here.
        drop(held);
    }

    /// 1A (`VICTORY_TEXTURE_MIP_TAIL`): a 2048 x 2048 BC7 texture's tail
    /// of side 64 begins at level 5, a valid level of the texture (never
    /// past its last, never a side short of a block), and 0 keeps it off.
    #[cfg(windows)]
    #[test]
    fn a_cold_texture_shrinks_to_its_mip_tail() {
        const BC7_UNORM: u32 = 98;
        let desc = texture(2048, 2048, BC7_UNORM, 12);
        assert_eq!(tail_base(&desc, 0, 64), 5);
        assert_eq!(tail_base(&desc, 0, 128), 4);
        // The console packs the levels from 32 x 32 on into one block,
        // read together (`read_from`): a copy never begins inside it.
        assert_eq!(tail_base(&desc, 7, 64), 6);
        // A texture already within the tail keeps all its levels.
        assert_eq!(tail_base(&texture(64, 64, BC7_UNORM, 7), 0, 64), 0);
        // So a 16-side tail stops at that block's first level (32, level
        // 6): about 1 KiB of levels left of 5.3 MiB.
        assert_eq!(tail_base(&desc, 0, 16), 6);
        // Only one level: nothing to drop.
        assert_eq!(tail_base(&texture(2048, 2048, BC7_UNORM, 1), 0, 64), 0);
        assert_eq!(parse_mip_tail(None), 0);
        assert_eq!(parse_mip_tail(Some("0")), 0);
        assert_eq!(parse_mip_tail(Some("64")), 64);
        assert_eq!(parse_mip_tail(Some("100")), 64);
        assert_eq!(parse_mip_tail(Some("4")), 16);
        assert_eq!(parse_mip_tail(Some("x")), 0);
        use crate::console::Console;
        assert_eq!(tail_budget_from(None, None, Console::SeriesS), 3072 << 20);
        assert_eq!(tail_budget_from(None, None, Console::SeriesX), 4608 << 20);
        assert_eq!(tail_budget_from(None, Some(4000), Console::SeriesS), 3600 << 20);
        assert_eq!(tail_budget_from(Some(2000), Some(4000), Console::SeriesS), 2000 << 20);
        assert_eq!(mip_tail_need(100, 1000), 0);
        assert_eq!(mip_tail_need(1500, 1000), 600);
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    /// The newer descriptions are 64 bytes each: the second of two is read
    /// where the title put it, and both newer methods place as the first.
    #[test]
    fn newer_allocation_infos_read_every_description() {
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        let mut plain = AllocationInfo { size: 0, alignment: 0 };
        allocation_info(&mut plain, std::ptr::null(), 0, 2, descs.as_ptr());

        // As the title lays them out: 52 bytes of fields, a mip region of
        // 12 (set to ones, to show it is not read as the next description).
        let mut raw = [[0u64; 8]; 2];
        for (to, from) in raw.iter_mut().zip(&descs) {
            // SAFETY: 52 bytes of a 56-byte description into 64.
            unsafe {
                std::ptr::copy_nonoverlapping(std::ptr::from_ref(from).cast::<u8>(), to.as_mut_ptr().cast::<u8>(), 52);
                to.as_mut_ptr().cast::<u8>().add(52).write_bytes(0xff, 12);
            }
        }
        let zero = || AllocationInfo1 { offset: 0, alignment: 0, size: 0 };
        let mut each = [zero(), zero()];
        let mut info = AllocationInfo { size: 0, alignment: 0 };
        allocation_info2(&mut info, std::ptr::null(), 0, 2, raw.as_ptr().cast(), each.as_mut_ptr());
        assert_eq!(info, plain);
        assert_eq!(each[1].offset, KIB_64);
        assert_eq!(each[1].size, footprint(&descs[1]).unwrap().size);

        let mut each = [zero(), zero()];
        let mut info = AllocationInfo { size: 0, alignment: 0 };
        allocation_info1(&mut info, std::ptr::null(), 0, 2, descs.as_ptr(), each.as_mut_ptr());
        assert_eq!(info, plain);
        assert_eq!(each[1].offset, KIB_64);
    }

    /// `VICTORY_PLACED_LET_GO`'s rule: a placed resource something holds
    /// (asked for lately, a reference of its own, never let go of its host
    /// copy) stays; without holders, its host copy gone and idle, it goes;
    /// one asked for again is made again and is a working resource.
    #[cfg(windows)]
    #[test]
    fn a_placed_resource_goes_only_without_holders() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // 256x256 BC7, nine levels; the padding words (1, 13) as a title
        // leaves them: not part of the key.
        let mut desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        // SAFETY: memory of our own that stays (a test's).
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        desc[1] = 0xdead;
        desc[13] = 0xbeef;
        let texture = texture_at(at, &desc).unwrap();
        let mut blank = desc;
        (blank[1], blank[13]) = (0, 0);
        let key = placed_key(resource(texture)).unwrap();
        assert_eq!(key, (at, blank));
        let this = texture as usize;
        // Its host copy was never let go: not freed.
        assert_eq!(placed_free(key, this, 0, 0), Placed::Later);
        // As the sweep leaves one whose host copy it let go.
        resource(texture).host.gone.store(true, Relaxed);
        // Handed out a moment ago: stays.
        assert_eq!(placed_free(key, this, 60_000, 0), Placed::Later);
        // A reference of someone else's: stays.
        crate::object::add_ref(texture);
        assert_eq!(placed_free(key, this, 0, 0), Placed::Later);
        crate::object::release(texture);
        // Still the table's, and still a working resource.
        assert_eq!(placed_known(at, &desc), Some(texture));
        assert_eq!(texture_kind(texture), Some((256, 256, 98)));
        // Nothing holds it: it goes, and leaves the table.
        let freed = PLACED_COUNTS[1].load(Relaxed);
        assert_eq!(placed_free(key, this, 0, 0), Placed::Freed);
        assert!(PLACED_COUNTS[1].load(Relaxed) > freed);
        assert!(placed_known(at, &desc).is_none());
        assert!(PLACED_FREED.lock().unwrap().1.contains_key(&key));
        // Found again in the queue: nothing is read through the pointer.
        assert_eq!(placed_free(key, this, 0, 0), Placed::Done);
        // Asked for again: made again, a working resource.
        let again = texture_at(at, &desc).unwrap();
        assert_eq!(texture_memory(again).map(|(p, _)| p as u64), Some(at));
        assert_eq!(texture_kind(again), Some((256, 256, 98)));
        assert_eq!(placed_known(at, &blank), Some(again));
    }

    /// Two textures at one address: the newest is the one shown, and the
    /// first one leaving takes only itself.
    #[cfg(windows)]
    #[test]
    fn textures_at_one_address_leave_one_by_one() {
        let mut targets = std::collections::BTreeMap::new();
        target_made(&mut targets, 0x1000, 1);
        target_made(&mut targets, 0x1000, 2);
        assert_eq!(targets[&0x1000].last(), Some(&2));
        target_gone(&mut targets, 0x1000, 1);
        assert_eq!(targets[&0x1000], [2]);
        target_gone(&mut targets, 0x1000, 3);
        assert_eq!(targets[&0x1000], [2]);
        target_gone(&mut targets, 0x1000, 2);
        assert!(targets.is_empty());
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn upload_footprint_base_is_added_after_layout() {
        let desc = texture(100, 60, 28, 2);
        for base in [0u64, 17, 512, u64::MAX] {
            let mut layouts = [NO_FOOTPRINT; 2];
            let mut total = 0;
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                2,
                base,
                layouts.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            assert_eq!(layouts.map(|layout| layout.offset), [base, base.wrapping_add(30_720)]);
            assert_eq!(total, 38_344);
        }
    }

    #[test]
    fn invalid_upload_footprint_range_clears_every_output() {
        let desc = texture(100, 60, 28, 2);
        for first in [1, u32::MAX] {
            let mut layouts = [PlacedFootprint { offset: 0, ..NO_FOOTPRINT }; 2];
            let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                first,
                2,
                17,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );
            assert_eq!(layouts, [NO_FOOTPRINT; 2]);
            assert_eq!(rows, [u32::MAX; 2]);
            assert_eq!(sizes, [u64::MAX; 2]);
            assert_eq!(total, u64::MAX);
        }
    }

    #[test]
    fn multisampled_upload_footprint_requires_an_explicit_single_mip() {
        let mut desc = texture(64, 48, 28, 1);
        desc.sample_count = 4;
        for (mips, expected) in [(0, u64::MAX), (1, 12_288), (2, u64::MAX)] {
            desc.mip_levels = mips;
            let mut total = 0;
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                1,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            assert_eq!(total, expected, "mip count {mips}");
        }
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    /// A title's unordered access barrier on a depth texture with a stencil
    /// plane, recorded on a real texture: on both twins shaders write
    /// (`VICTORY_UAV_TWINS`), or on the colour twin alone with the switch at
    /// 0; the debug layer (`VICTORY_D3D12_DEBUG=1`) accepts what is recorded.
    #[test]
    fn a_uav_barrier_on_a_depth_texture_names_its_twins() {
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let Some((colour, Some(plane))) = twin_textures(depth) else {
            return; // these twins are turned off
        };
        let raw = |t: &windows::Win32::Graphics::Direct3D12::ID3D12Resource| -> This {
            t.as_raw().cast_const().cast()
        };
        let _ = host.log_messages();
        let list = host.new_list().unwrap();
        let named = crate::list::test_uav_barrier(&list, depth);
        let both = std::env::var_os("VICTORY_UAV_TWINS").is_none_or(|v| v != "0");
        let wanted = if both {
            vec![raw(colour), raw(plane)]
        } else {
            vec![raw(colour)]
        };
        assert_eq!(
            named,
            wanted,
            "VICTORY_UAV_TWINS {}",
            if both { "on" } else { "0" }
        );
        assert_eq!(
            host.log_messages(),
            None,
            "the debug layer refused a barrier"
        );
        list.close();
        host.execute(&[&list]);
        eprintln!(
            "UAV_TWINS {}: a UAV barrier on a depth-stencil texture names {} host resources (colour twin{})",
            if both { "on" } else { "0" },
            named.len(),
            if both { ", depth plane twin" } else { "" }
        );
        let _ = slot::<Release>(depth, 0x10)(depth);
    }

    /// Retirement by ownership, G1: a list whose only use of a depth
    /// texture's twins is a title's unordered access barrier, which names
    /// them by raw pointer, holds the twins until its reset (once however
    /// often it names them), so the title's release of the texture before it
    /// executes the list cannot free them; and a texture without twins, its
    /// host copy.
    #[test]
    fn a_uav_barrier_holds_what_it_names_until_the_reset() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::host::retire_by_owner() {
            return; // `VICTORY_RETIRE_BY_OWNER=0`: nothing is held
        }
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &desc, DEPTH_WRITE, null.cast(), &RESOURCE_IIDS[0], &mut depth),
            S_OK
        );
        let Some(twin) = twin(depth) else {
            return; // these twins are turned off
        };
        let held = std::sync::Arc::downgrade(&twin);
        let at = std::sync::Arc::as_ptr(&twin) as usize;
        let before = std::sync::Arc::strong_count(&twin);
        let list = host.new_list().unwrap();
        crate::list::test_uav_barrier(&list, depth);
        crate::list::test_uav_barrier(&list, depth);
        assert!(list.holds(at), "the list does not hold the twins its barrier names");
        assert_eq!(std::sync::Arc::strong_count(&twin), before + 1, "held once");
        // (Retirement counts a twin's bytes: `host::retired_bytes`.)
        assert_eq!(crate::host::retired_size(&twin), twin.host_bytes());
        assert!(twin.host_bytes() > 0);
        drop(twin);
        // The title releases the texture before it executes the list: the
        // list's hold keeps the twins whatever retirement does with its own.
        let _ = slot::<Release>(depth, 0x10)(depth);
        assert!(held.upgrade().is_some(), "the twins went with the title's release");
        list.close();
        host.execute(&[&list]);

        // A texture without twins: its host copy.
        let mut plain = null;
        let desc = ResourceDesc { flags: 4, ..texture(4, 4, 28, 1) };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut plain),
            S_OK
        );
        let Some(copy) = host_copy(plain) else {
            let _ = slot::<Release>(plain, 0x10)(plain);
            return;
        };
        let other = host.new_list().unwrap();
        crate::list::test_uav_barrier(&other, plain);
        assert!(other.holds(std::sync::Arc::as_ptr(&copy) as usize), "the list does not hold the host copy its barrier names");
        other.close();
        host.execute(&[&other]);
        let _ = slot::<Release>(plain, 0x10)(plain);
    }

    /// F3b: with `VICTORY_HOLD_NAMED=1` the list holds the host copy a copy,
    /// resolve, clear or read-back of it names, from the look that gave the
    /// pointer and once however often; without it nothing changes (the
    /// pointer is the resource's copy's, the list holds nothing for it).
    #[test]
    fn a_command_that_names_a_copy_by_pointer_holds_it_when_asked() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let mut plain = null;
        let desc = ResourceDesc { flags: 4, ..texture(4, 4, 28, 1) };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut plain),
            S_OK
        );
        let Some(copy) = host_copy(plain) else {
            let _ = slot::<Release>(plain, 0x10)(plain);
            return;
        };
        let at = std::sync::Arc::as_ptr(&copy) as usize;
        let list = host.new_list().unwrap();
        let named = host_resource_for(&list, plain).expect("no host texture").as_raw();
        assert_eq!(named, copy.texture.as_raw(), "another copy's texture");
        if hold_named() && crate::host::retire_by_owner() {
            assert!(list.holds(at), "the list does not hold the copy its command names");
            let count = std::sync::Arc::strong_count(&copy);
            let holds = crate::host::BY_OWNER[2].load(Relaxed);
            assert!(holds > 0);
            let _ = host_resource_for(&list, plain);
            assert_eq!(std::sync::Arc::strong_count(&copy), count, "held twice");
            // The title releases the texture before it executes the list:
            // the list's hold keeps the copy.
            let held = std::sync::Arc::downgrade(&copy);
            drop(copy);
            let _ = slot::<Release>(plain, 0x10)(plain);
            assert!(held.upgrade().is_some(), "the copy went with the title's release");
            list.close();
            host.execute(&[&list]);
            eprintln!("VICTORY_HOLD_NAMED=1: held, once, past the title's release");
        } else {
            assert!(!list.holds(at), "held without being asked");
            drop(copy);
            list.close();
            host.execute(&[&list]);
            let _ = slot::<Release>(plain, 0x10)(plain);
        }
    }

    /// The retirement audit (`VICTORY_RETIRE_AUDIT=1`, diagnostics builds):
    /// a pointer a barrier names is noted, checked at the list's close
    /// against what the list holds, and checked again when it is executed.
    /// With the owner rule on the list holds it and nothing is reported;
    /// with `VICTORY_RETIRE_BY_OWNER=0` what the close reports is said.
    #[test]
    fn the_audit_checks_a_closed_list_against_what_it_holds() {
        if !crate::host::audit::on() {
            return; // run with `VICTORY_RETIRE_AUDIT=1`
        }
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let mut plain = null;
        let desc = ResourceDesc { flags: 4, ..texture(4, 4, 28, 1) };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut plain),
            S_OK
        );
        if host_copy(plain).is_none() {
            let _ = slot::<Release>(plain, 0x10)(plain);
            return;
        }
        let before = crate::host::audit::counts();
        let list = host.new_list().unwrap();
        crate::list::test_uav_barrier(&list, plain);
        list.close();
        let closed = crate::host::audit::counts();
        assert!(closed[0] > before[0], "the barrier's pointer was not noted");
        assert!(closed[1] > before[1], "nothing was checked at the close");
        if crate::host::retire_by_owner() {
            assert_eq!(closed[2], before[2], "the list holds what it names, and the audit reported it");
        }
        eprintln!(
            "the audit: {} pointers noted, {} checked at the close, {} of them not held (the owner rule is {})",
            closed[0] - before[0],
            closed[1] - before[1],
            closed[2] - before[2],
            if crate::host::retire_by_owner() { "on" } else { "off" }
        );
        host.execute(&[&list]);
        let ran = crate::host::audit::counts();
        assert!(ran[3] > before[3], "nothing was checked at the execution");
        assert_eq!(ran[4], before[4], "a live texture was reported freed");
        let _ = slot::<Release>(plain, 0x10)(plain);
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }
}

#[cfg(all(test, windows))]
mod slices_tests {
    use super::*;

    #[test]
    fn the_oldest_are_the_smallest_stamps_in_order() {
        let aged: Vec<(u64, usize)> = [50, 10, 40, 30, 20, 60].iter().map(|&t| (t, t as usize * 16)).collect();
        assert_eq!(oldest(aged.clone(), 3), [(10, 160), (20, 320), (30, 480)]);
        // Fewer than the most: all of them, in order.
        assert_eq!(oldest(aged.clone(), 100).iter().map(|a| a.0).collect::<Vec<_>>(), [10, 20, 30, 40, 50, 60]);
        assert_eq!(oldest(aged.clone(), 6).len(), 6);
        assert_eq!(oldest(aged, 1), [(10, 160)]);
        assert!(oldest(Vec::new(), 4).is_empty());
        // None asked for: none, not all.
        assert!(oldest(vec![(1, 16), (2, 32)], 0).is_empty());
    }

    #[test]
    fn a_round_of_slices_takes_some_32_frames_within_bounds() {
        assert_eq!(slice_of(0), 1024);
        assert_eq!(slice_of(20_000), 1024);
        assert_eq!(slice_of(110_000), 3437);
        assert_eq!(slice_of(1_000_000), 8192);
    }

    #[test]
    fn the_slices_are_on_unless_turned_off_or_mip_tails_are_asked_for() {
        let unset = |name: &str| std::env::var_os(name).is_none();
        if unset("VICTORY_SWEEP_SLICES") && unset("VICTORY_AB") && unset("VICTORY_TEXTURE_MIP_TAIL") {
            assert!(sweep_slices());
        }
        // Mip tails win, whatever the switch says, and it is not read then.
        assert!(slices_with(0, || true) && !slices_with(0, || false));
        assert!(!slices_with(256, || panic!("read with mip tails on")));
    }

    /// The moment the tests ask at, and one long before it. (Stamps the
    /// process's own clock has not reached: nothing else in it takes the
    /// tests' textures for idle.)
    const NOW: u64 = 1000 << 32 | 10_000;
    const LONG_AGO: u64 = 10 << 32 | 100;

    fn seen(at: usize, used: u64, pass: Option<(u8, u64)>) -> SeenTexture {
        let used = 10 << 32 | used;
        SeenTexture { at, used, tail_free: false, pass: pass.map_or(0, |(found, ago)| Pass::new(used, found, NOW - ago).0) }
    }

    #[test]
    fn what_is_known_of_a_copy_is_of_one_use_and_for_a_while() {
        let pass = Pass::new(LONG_AGO, Pass::HELD | Pass::NO_SHRINK, NOW - 7);
        assert_eq!(pass.of(LONG_AGO, NOW), Some((Pass::HELD | Pass::NO_SHRINK, 7)));
        // Used since, or another texture's stamp: nothing is known.
        assert_eq!(pass.of(LONG_AGO + 1, NOW), None);
        assert_eq!(pass.of(LONG_AGO + (1 << 32), NOW), None);
        assert_eq!(Pass(0).of(0, NOW), None);
        // The clock's 24 bits may wrap between the two.
        assert_eq!(Pass::new(LONG_AGO, Pass::NONE, 0xff_fffe).of(LONG_AGO, 0x100_0003), Some((Pass::NONE, 5)));
        // Without a copy: passed for good. Held and refused, or written by
        // the card: for a while. Held alone: not passed (to be made smaller).
        assert!(Pass::settled(Pass::NONE, 100_000));
        assert!(Pass::settled(Pass::HELD | Pass::NO_SHRINK, PASS_AGAIN - 1) && !Pass::settled(Pass::HELD | Pass::NO_SHRINK, PASS_AGAIN));
        assert!(Pass::settled(Pass::LATER, 0) && !Pass::settled(Pass::LATER, PASS_AGAIN));
        assert!(!Pass::settled(Pass::HELD, 0) && !Pass::settled(Pass::HAS, 0) && !Pass::settled(Pass::NO_TAIL, 0));
        assert!(Pass::tail_settled(Pass::NONE, 100_000) && Pass::tail_settled(Pass::NO_TAIL | Pass::HELD, 0));
        assert!(!Pass::tail_settled(Pass::NO_TAIL, PASS_AGAIN) && !Pass::tail_settled(Pass::HELD | Pass::NO_SHRINK, 0));
    }

    #[test]
    fn held_and_copyless_textures_first_by_age_do_not_stop_younger_free_ones() {
        // The longest idle: ten held ones no smaller copy can be made of,
        // ten without a copy, one the card wrote. Then four nothing is
        // known of (one of them not idle), two held ones that can be made
        // smaller, and two found held or written 6 s ago. Look after look
        // the stamps are the same.
        let mut textures: Vec<SeenTexture> = (1..=10).map(|i| seen(i * 16, i as u64, Some((Pass::HELD | Pass::NO_SHRINK, 10)))).collect();
        textures.extend((11..=20).map(|i| seen(i * 16, i as u64, Some((Pass::NONE, 500)))));
        textures.push(seen(20 * 16 + 8, 20, Some((Pass::LATER, 10))));
        textures.extend((21..=24).map(|i| seen(i * 16, i as u64, None)));
        textures.extend((25..=26).map(|i| seen(i * 16, i as u64, Some((Pass::HELD, 10)))));
        textures.push(seen(27 * 16, 27, Some((Pass::HELD | Pass::NO_SHRINK, 60))));
        textures.push(seen(28 * 16, 28, Some((Pass::LATER, 60))));
        let idle = |used: u64| used & 0xffff_ffff != 24;
        for _ in 0..2 {
            // The unknown idle ones all, those to ask again, and the held
            // ones to make smaller; the longest idle first.
            let by_age = seen_idle(&textures, idle, noted(&textures), NOW, 8, 2, 0);
            assert_eq!(by_age, [(21, 336), (22, 352), (23, 368), (25, 400), (26, 416), (27, 432), (28, 448)]);
        }
        // No more than asked: the oldest unknown ones, no held ones.
        assert_eq!(seen_idle(&textures, idle, noted(&textures), NOW, 2, 0, 0), [(21, 336), (22, 352)]);
        assert!(seen_idle(&[], idle, |_| None, NOW, 8, 2, 0).is_empty());
    }

    /// What is known of the textures now is what their notes say.
    fn noted(textures: &[SeenTexture]) -> impl Fn(usize) -> Option<(u64, u64)> + '_ {
        move |at| textures.iter().find(|t| t.at == at).map(|t| (t.used, t.pass))
    }

    #[test]
    fn a_texture_a_look_settled_since_its_slice_leaves_its_seat_to_the_next() {
        // Ten idle textures a round knows nothing of; since their slice a
        // look found the four oldest held or without a copy, one was used
        // and one freed. Four seats, with as many to spare.
        let textures: Vec<SeenTexture> = (1..=10).map(|i| seen(i * 16, i as u64, None)).collect();
        let idle = |used: u64| used & 0xffff_ffff != 99;
        let now = |at: usize| {
            let t = textures.iter().find(|t| t.at == at)?;
            match t.used & 0xffff_ffff {
                1 | 2 => Some((t.used, Pass::new(t.used, Pass::HELD | Pass::NO_SHRINK, NOW - 5).0)),
                3 | 4 => Some((t.used, Pass::new(t.used, Pass::NONE, NOW - 5).0)),
                5 => Some((10 << 32 | 99, 0)),
                6 => None,
                _ => Some((t.used, t.pass)),
            }
        };
        let seats = |spare: usize| seen_idle(&textures, idle, now, NOW, 4, 4, spare).iter().map(|a| a.0).collect::<Vec<_>>();
        assert_eq!(seats(8), [7, 8, 9, 10]);
        // With fewer to spare, the seats those took are lost to this look.
        assert_eq!(seats(4), [7, 8]);
        assert!(seats(0).is_empty());
        // One found held (and not refused) since is not asked who holds
        // it: it is among the held ones only once a round has its note.
        let held = |at: usize| textures.iter().find(|t| t.at == at).map(|t| (t.used, Pass::new(t.used, Pass::HELD, NOW - 5).0));
        assert!(seen_idle(&textures, idle, held, NOW, 4, 4, 8).is_empty());
        // And the look for mip tails: one refused since its slice.
        let cold: Vec<SeenTexture> = textures.iter().map(|t| SeenTexture { tail_free: true, ..*t }).collect();
        let refused = |at: usize| {
            let t = cold.iter().find(|t| t.at == at)?;
            Some((t.used, if t.used & 0xffff_ffff <= 2 { Pass::new(t.used, Pass::NO_TAIL, NOW - 5).0 } else { 0 }))
        };
        assert_eq!(seen_cold(&cold, |_| true, refused, NOW, 3, 2).iter().map(|a| a.0).collect::<Vec<_>>(), [3, 4, 5]);
    }

    #[test]
    fn those_to_ask_again_have_an_eighth_of_the_seats_and_what_is_left() {
        // Ten unknown ones and two found held, 7 s and 6 s ago: of eight
        // seats one is for the one asked the longest ago.
        let mut textures: Vec<SeenTexture> = (1..=10).map(|i| seen(i * 16, i as u64, None)).collect();
        textures.push(seen(11 * 16, 11, Some((Pass::HELD, 70))));
        textures.push(seen(12 * 16, 12, Some((Pass::HELD, 60))));
        let by_age = seen_idle(&textures, |_| true, noted(&textures), NOW, 8, 4, 0);
        assert_eq!(by_age.iter().map(|a| a.0).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6, 7, 11]);
        // With seats to spare, both.
        assert_eq!(seen_idle(&textures, |_| true, noted(&textures), NOW, 16, 4, 0).len(), 12);
    }

    #[test]
    fn old_held_copies_that_cannot_be_made_smaller_do_not_stop_younger_ones() {
        // 5,000 small held textures, the longest idle, each refused at a
        // look before; three larger ones, younger. And for the mip tails.
        let mut textures: Vec<SeenTexture> =
            (1..=5000).map(|i| seen(i * 16, i as u64, Some((Pass::HELD | Pass::NO_SHRINK | Pass::NO_TAIL, 10)))).collect();
        textures.extend((5001..=5003).map(|i| seen(i * 16, i as u64, Some((Pass::HELD, 10)))));
        let by_age = seen_idle(&textures, |_| true, noted(&textures), NOW, SEEN_OLDEST, 2 * SHRINK_MOST, 0);
        assert_eq!(by_age.iter().map(|a| a.0).collect::<Vec<_>>(), [5001, 5002, 5003]);
        let tails = textures.iter().filter(|t| !Pass(t.pass).of(t.used, NOW).is_some_and(|(found, age)| Pass::tail_settled(found, age)));
        assert_eq!(tails.map(|t| t.used & 0xffff_ffff).collect::<Vec<_>>(), [5001, 5002, 5003]);
    }

    #[test]
    fn more_cold_textures_no_tail_can_be_made_of_than_looks_take_do_not_stop_younger_ones() {
        // 25,000 cold placed textures no tail can be made of (more than
        // the 20,480 five looks take, a look a second, a refusal aged in
        // five), and three younger ones a tail can be made of. Each look
        // refuses what it takes of the first, as `shrink_held` does.
        const MOST: usize = 2 * SHRINK_MOST;
        let mut textures: Vec<SeenTexture> = (1..=25_003).map(|i| SeenTexture { tail_free: true, ..seen(i * 16, i as u64, None) }).collect();
        let mut tailed = Vec::new();
        let mut looks = 0;
        while tailed.len() < 3 {
            looks += 1;
            assert!(looks <= 10, "the younger ones were not reached: {tailed:?}");
            let now = NOW + 10 * looks;
            let taken = seen_cold(&textures, |_| true, |at| textures.get(at / 16 - 1).map(|t| (t.used, t.pass)), now, MOST, 0);
            assert!(taken.len() <= MOST && !taken.is_empty());
            for (stamp, at) in taken {
                let t = &mut textures[at / 16 - 1];
                assert_eq!((t.used & 0xffff_ffff, t.at), (stamp, at));
                if stamp > 25_000 {
                    // A tail is made of it: it is no longer one without.
                    t.tail_free = false;
                    tailed.push(stamp);
                } else {
                    t.pass = Pass::new(t.used, Pass::NO_TAIL, now).0;
                }
            }
        }
        tailed.sort_unstable();
        assert_eq!(tailed, [25_001, 25_002, 25_003]);
        // Those refused are asked again, the longest ago first: none that
        // is left was asked longer ago than one that is taken.
        let now = NOW + 10 * looks + PASS_AGAIN;
        let again = seen_cold(&textures, |_| true, |at| textures.get(at / 16 - 1).map(|t| (t.used, t.pass)), now, MOST, 0);
        assert_eq!(again.len(), MOST);
        let age = |t: &SeenTexture| Pass(t.pass).of(t.used, now).unwrap().1;
        let taken: std::collections::BTreeSet<usize> = again.iter().map(|a| a.1).collect();
        let newest_taken = textures.iter().filter(|t| taken.contains(&t.at)).map(age).min().unwrap();
        let oldest_left = textures.iter().filter(|t| t.tail_free && !taken.contains(&t.at)).map(age).max().unwrap();
        assert!(newest_taken >= oldest_left && newest_taken >= PASS_AGAIN, "{newest_taken} {oldest_left}");
        // Not cold, or with a tail: not taken.
        assert!(seen_cold(&textures, |_| false, |at| textures.get(at / 16 - 1).map(|t| (t.used, t.pass)), now, MOST, 0).is_empty());
    }

    /// The three methods every host object has, of an object that is no
    /// texture: a count of holders, as [`crate::host::references`] reads it
    /// and as the copies' handles keep it. Never freed.
    #[repr(C)]
    struct NoTexture {
        methods: *const [unsafe extern "system" fn(*mut c_void) -> u32; 3],
        count: std::sync::atomic::AtomicU32,
    }

    unsafe extern "system" fn hold(this: *mut c_void) -> u32 {
        // SAFETY: a `NoTexture` of `no_texture`.
        unsafe { &*this.cast::<NoTexture>() }.count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn unhold(this: *mut c_void) -> u32 {
        // SAFETY: a `NoTexture` of `no_texture`.
        unsafe { &*this.cast::<NoTexture>() }.count.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) - 1
    }

    static METHODS: [unsafe extern "system" fn(*mut c_void) -> u32; 3] = [hold, hold, unhold];

    /// A host copy of `bytes` with such an object for its texture.
    fn copy(bytes: u64) -> Made {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        let object = Box::leak(Box::new(NoTexture { methods: &METHODS, count: std::sync::atomic::AtomicU32::new(1) }));
        // SAFETY: an object with the methods of `IUnknown`, which are all
        // these tests have called (holding, letting go).
        let texture = unsafe { windows::Win32::Graphics::Direct3D12::ID3D12Resource::from_raw(std::ptr::from_mut(object).cast()) };
        // (As `HostTexture::new` counts them; `Drop` takes them away.)
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let host = HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(0),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: 0,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags: 0,
            stencil_state: std::sync::atomic::AtomicU32::new(0),
            planes: 1,
            plane_stride: 1,
        };
        (std::sync::Arc::new(host), None)
    }

    /// `n` title textures as the title places them (256x256 BC7, in memory
    /// of the test's own that stays), each last used at `used`.
    fn placed(n: usize, used: u64) -> Vec<usize> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let step = placed_bytes(&desc).unwrap().next_multiple_of(1 << 16);
        // SAFETY: memory of our own that stays (a test's); not touched.
        let at = unsafe { VirtualAlloc(std::ptr::null(), step as usize * n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        (0..n as u64)
            .map(|i| {
                let texture = texture_at(at + i * step, &desc).unwrap();
                resource(texture).host.used.store(used, std::sync::atomic::Ordering::Relaxed);
                texture as usize
            })
            .collect()
    }

    fn of(at: usize) -> &'static Resource {
        resource(at as This)
    }

    fn give(at: usize, made: Option<Made>) {
        *of(at).host.made.lock().unwrap() = made;
    }

    fn known(at: usize) -> Option<(u8, u64)> {
        let r = of(at);
        Pass(r.host.passed.load(std::sync::atomic::Ordering::Relaxed)).of(r.host.used.load(std::sync::atomic::Ordering::Relaxed), NOW)
    }

    #[test]
    fn a_slice_asks_once_a_use_whether_an_idle_texture_has_a_copy_and_waits_for_no_lock() {
        use std::sync::atomic::Ordering::Relaxed;
        // Idle without a copy; idle with one; used lately, with one; idle,
        // its copy's lock taken (its copy is being made).
        let t = placed(4, LONG_AGO);
        give(t[1], Some(copy(1 << 20)));
        give(t[2], Some(copy(1 << 20)));
        of(t[2]).host.used.store(NOW - 2, Relaxed);
        let all: std::collections::BTreeSet<usize> = t.iter().copied().collect();
        let mut slices = Slices::default();
        let making = of(t[3]).host.made.lock().unwrap();
        let did = slice_step(&mut slices, &all, Vec::new(), false, NOW, 5, 8);
        assert_eq!(did, SliceDone { dropped: false, ended: true, drains: false, tried: 3, busy: 1 });
        assert_eq!(known(t[0]), Some((Pass::NONE, 0)));
        assert_eq!(known(t[1]), Some((Pass::HAS, 0)));
        assert_eq!((known(t[2]), known(t[3])), (None, None));
        // The round holds all four, each with what was known at its slice.
        let round = slices.last.as_ref().unwrap().0.clone();
        assert_eq!(round.textures.len(), 4);
        let noted = |at: usize| round.textures.iter().find(|s| s.at == at).map(|s| Pass(s.pass).of(s.used, NOW).map(|k| k.0));
        assert_eq!([noted(t[0]), noted(t[1]), noted(t[3])], [Some(Some(Pass::NONE)), Some(Some(Pass::HAS)), Some(None)]);
        // The next round asks only the one whose lock was taken; the one
        // after none: no lock at all for textures left as they are.
        drop(making);
        let did = slice_step(&mut slices, &all, Vec::new(), false, NOW, 10, 8);
        assert_eq!((did.tried, did.busy, did.ended), (1, 0, true));
        assert_eq!(known(t[3]), Some((Pass::NONE, 0)));
        assert_eq!(slice_step(&mut slices, &all, Vec::new(), false, NOW, 15, 8).tried, 0);
        // Used again and idle again: asked once more. And a round that
        // takes two slices ends at the second.
        of(t[1]).host.used.store(LONG_AGO + 7, Relaxed);
        let did = slice_step(&mut slices, &all, Vec::new(), false, NOW, 20, 3);
        assert_eq!((did.ended, slices.round.textures.len()), (false, 3));
        let did2 = slice_step(&mut slices, &all, Vec::new(), false, NOW, 25, 3);
        assert_eq!((did.tried + did2.tried, did2.ended), (1, true));
        assert_eq!(slices.last.as_ref().unwrap().0.textures.len(), 4);
        for &at in &t {
            give(at, None);
        }
    }

    #[test]
    fn a_slice_notes_the_copies_in_draining_blocks_and_leaves_a_taken_lock_to_the_look() {
        let t = placed(4, LONG_AGO);
        let copies: Vec<Made> = (0..3).map(|_| copy(1 << 20)).collect();
        // In block 7, which drains: nothing else holds the first; a slot
        // holds the second; the third's lock is taken. The fourth has no
        // copy.
        for (i, made) in copies.iter().enumerate() {
            crate::pool::test_placed(&made.0.texture, 7);
            give(t[i], Some(made.clone()));
        }
        let (first, second) = (copies[0].0.bytes, copies[1].0.clone());
        drop(copies);
        let all: std::collections::BTreeSet<usize> = t.iter().copied().collect();
        let mut slices = Slices::default();
        let making = of(t[2]).host.made.lock().unwrap();
        let did = slice_step(&mut slices, &all, vec![7], false, NOW, 5, 8);
        drop(making);
        assert!(did.drains && did.ended);
        // Whether each has a copy (four tries, one taken), and the block of
        // each that may have one (three tries, one taken).
        assert_eq!((did.tried, did.busy), (7, 2));
        let round = slices.last.as_ref().unwrap().0.clone();
        assert_eq!(round.busy, [t[2]]);
        let block = &round.blocks[&7];
        let moves = held_only();
        let mut movable = vec![(t[0], first, true)];
        if moves {
            movable.push((t[1], second.bytes, false));
        }
        movable.sort_unstable();
        let mut found = block.movable.clone();
        found.sort_unstable();
        assert_eq!(found, movable);
        assert_eq!(block.stuck, if moves { 0 } else { second.bytes });
        // The look notes the one left to it, waiting for its lock.
        let mut blocks = round.blocks.clone();
        assert!(drained_note(&mut blocks, &round.draining, t[2], of(t[2]), false, NOW, true));
        assert_eq!(blocks[&7].movable.len(), block.movable.len() + 1);
        // A block that begins to drain during a round is not noted in it.
        let mut slices = Slices::default();
        slice_step(&mut slices, &all, Vec::new(), false, NOW, 5, 2);
        let did = slice_step(&mut slices, &all, vec![7], false, NOW, 10, 8);
        assert!(!did.drains && did.ended && slices.last.as_ref().unwrap().0.blocks.is_empty());
        drop(second);
        for &at in &t {
            give(at, None);
        }
    }

    #[test]
    fn who_keeps_a_copy_is_read_from_its_holders() {
        use windows::core::Interface;
        assert_eq!(kept_of(&None), Kept::No);
        let made = Some(copy(1 << 20));
        assert_eq!(kept_of(&made), Kept::Alone);
        // A list holds the copy; a slot holds its texture.
        let list = made.as_ref().unwrap().0.clone();
        assert_eq!(kept_of(&made), Kept::Held);
        drop(list);
        let slot = made.as_ref().unwrap().0.texture.clone();
        assert_eq!(crate::host::references(&slot), 2);
        assert_eq!(kept_of(&made), Kept::Held);
        drop(slot);
        assert_eq!(kept_of(&made), Kept::Alone);
        assert!(!made.unwrap().0.texture.as_raw().is_null());
    }

    #[test]
    fn what_a_draining_block_asks_of_a_copy_is_read_from_the_texture_and_the_copy() {
        use std::sync::atomic::Ordering::Relaxed;
        let t = placed(3, LONG_AGO);
        let made = copy(1 << 20);
        let (at, r, host) = (t[0], of(t[0]), &made.0);
        let facts = drain_facts(at, r, host, false, NOW);
        assert!(!facts.fixed && facts.alone && facts.idle && facts.cold);
        assert_eq!(facts.remakable, held_only());
        assert_eq!(drain_of(facts), Drain::Go);
        // Held by a list: moved if it can be made again, else it stays.
        let list = host.clone();
        let held = drain_facts(at, r, host, false, NOW);
        assert!(!held.alone);
        assert_eq!(drain_of(held), if held_only() { Drain::Move } else { Drain::Stuck });
        drop(list);
        // Used a moment ago: not idle, not cold, unless the card is past
        // its line. Another texture at the address of the one a slice
        // noted (used at its making, long after the note) is such a one:
        // what the slice noted of the address is not acted on.
        r.host.used.store(NOW - 2, Relaxed);
        let lately = drain_facts(at, r, host, false, NOW);
        assert!(!lately.idle && !lately.cold && drain_facts(at, r, host, true, NOW).cold);
        assert_eq!(drain_of(lately), Drain::Wait);
        assert!(!drain_still(true, drain_of(lately)) && !drain_still(false, drain_of(lately)));
        r.host.used.store(LONG_AGO, Relaxed);
        // Made this second (`crate::pool::fresh`): it stays.
        let fresh = copy(1 << 20);
        crate::pool::test_fresh(&fresh.0.texture);
        assert!(drain_facts(at, r, &fresh.0, false, NOW).fixed);
        assert!(!drain_facts(at, r, host, false, NOW).fixed);
        // Never used: it stays.
        let (never, never_r) = (t[1], of(t[1]));
        never_r.host.used.store(0, Relaxed);
        assert!(drain_facts(never, never_r, host, false, NOW).fixed);
        // Written by the card since its slice: it stays, whatever was noted.
        let (wrote, wrote_r) = (t[2], of(t[2]));
        assert_eq!(drain_of(drain_facts(wrote, wrote_r, host, false, NOW)), Drain::Go);
        crate::texture::host_written(wrote as This);
        let now = drain_of(drain_facts(wrote, wrote_r, host, true, NOW));
        assert_eq!(now, Drain::Stuck);
        assert!(!drain_still(true, now) && !drain_still(false, now));
    }

    #[test]
    fn a_texture_is_cold_by_what_it_is_now_whatever_a_slice_noted_at_its_address() {
        use std::sync::atomic::Ordering::Relaxed;
        const IDLE: u64 = 60_000;
        let t = placed(2, LONG_AGO);
        let (at, r) = (t[0], of(t[0]));
        assert_eq!(cold_now(at, r, NOW, IDLE, true), Some((100, at)));
        // Not yet that long unused (ms, and frames).
        assert_eq!(cold_now(at, r, LONG_AGO + (1000 << 32) + 599, IDLE, true), None);
        assert_eq!(cold_now(at, r, LONG_AGO + ((SHRINK_IDLE_FRAMES - 1) << 32) + 9_000, IDLE, true), None);
        // A tail already; not placed; never used.
        r.host.tail.store(NOW - 50, Relaxed);
        assert_eq!(cold_now(at, r, NOW, IDLE, true), None);
        r.host.tail.store(0, Relaxed);
        r.host.placed.store(false, Relaxed);
        assert_eq!(cold_now(at, r, NOW, IDLE, true), None);
        r.host.placed.store(true, Relaxed);
        // No tail could be made of it at a look lately: passed by a round
        // (not by the walk of the table), and asked again after a while.
        pass_add(r, LONG_AGO, Pass::NO_TAIL, NOW - 10);
        assert_eq!(cold_now(at, r, NOW, IDLE, true), None);
        assert_eq!(cold_now(at, r, NOW, IDLE, false), Some((100, at)));
        assert_eq!(cold_now(at, r, NOW + PASS_AGAIN, IDLE, true), Some((100, at)));
        // The texture a slice noted cold was freed and another made at its
        // address, used at its making: the note says cold, the texture is
        // asked and is not; and nothing known of the freed one is the new
        // one's (a new texture has nothing known of it).
        let (other, other_r) = (t[1], of(t[1]));
        let note = SeenTexture { at: other, used: LONG_AGO, tail_free: true, pass: 0 };
        assert!(note.tail_free && before(NOW, note.used, IDLE, SHRINK_IDLE_FRAMES));
        other_r.host.used.store(NOW - 1, Relaxed);
        assert_eq!(cold_now(note.at, other_r, NOW, IDLE, true), None);
        assert_eq!(known(other), None);
        r.host.used.store(0, Relaxed);
        assert_eq!(cold_now(at, r, NOW, IDLE, true), None);
    }

    #[test]
    fn what_a_look_finds_is_added_to_what_was_found_lately_or_takes_its_place() {
        let t = placed(1, LONG_AGO);
        let r = of(t[0]);
        assert_eq!(known(t[0]), None);
        pass_held(r, LONG_AGO, NOW - 20);
        pass_add(r, LONG_AGO, Pass::NO_SHRINK, NOW - 10);
        // Beside the holding, with its time: both are asked again together.
        assert_eq!(known(t[0]), Some((Pass::HELD | Pass::NO_SHRINK, 20)));
        // Found held again lately: left as it is (the refusal stays).
        pass_held(r, LONG_AGO, NOW);
        assert_eq!(known(t[0]), Some((Pass::HELD | Pass::NO_SHRINK, 20)));
        // After a while: found anew, the refusal forgotten.
        pass_held(r, LONG_AGO, NOW - 20 + PASS_AGAIN);
        let then = NOW - 20 + PASS_AGAIN;
        assert_eq!(Pass(r.host.passed.load(std::sync::atomic::Ordering::Relaxed)).of(LONG_AGO, then), Some((Pass::HELD, 0)));
        pass_add(r, LONG_AGO, Pass::NO_TAIL, NOW + 2 * PASS_AGAIN);
        assert_eq!(Pass(r.host.passed.load(std::sync::atomic::Ordering::Relaxed)).of(LONG_AGO, NOW + 2 * PASS_AGAIN), Some((Pass::NO_TAIL, 0)));
        // Of another use: in its place.
        pass_add(r, LONG_AGO + 3, Pass::LATER, NOW);
        assert_eq!(known(t[0]), None);
    }

    /// What a slice costs on the CPU (run with `--nocapture` for the
    /// numbers): 8,192 idle textures, half of them with a copy. The first
    /// round tries each copy's lock once; the rounds after read only. (On
    /// textures this test has just made: the title's lie apart in memory
    /// and are not in the cache, so its slices cost more than these.)
    #[test]
    fn a_slice_of_8192_idle_textures_takes_no_lock_once_they_are_known() {
        const N: usize = 8192;
        let t = placed(N, LONG_AGO);
        for &at in t.iter().step_by(2) {
            give(at, Some(copy(1 << 20)));
        }
        let all: std::collections::BTreeSet<usize> = t.iter().copied().collect();
        let mut slices = Slices::default();
        let mut slice = |at_ms: u64| {
            let began = std::time::Instant::now();
            let did = slice_step(&mut slices, &all, Vec::new(), false, NOW, at_ms, N + 1);
            (began.elapsed().as_nanos() as u64, did)
        };
        let (first_ns, first) = slice(5);
        assert_eq!((first.tried, first.busy, first.ended), (N as u64, 0, true));
        let mut then_ns = u64::MAX;
        let mut worst_ns = 0;
        for round in 1..=20 {
            let (ns, did) = slice(5 + round);
            assert_eq!((did.tried, did.ended), (0, true));
            then_ns = then_ns.min(ns);
            worst_ns = worst_ns.max(ns);
        }
        eprintln!(
            "a slice of {N} idle textures: the first, with a try of each copy's lock, {} ns a texture ({:.3} ms the slice); \
             those after, with no lock, {} ns a texture ({:.3} ms the slice; the slowest of 20, {:.3} ms)",
            first_ns / N as u64,
            first_ns as f64 / 1e6,
            then_ns / N as u64,
            then_ns as f64 / 1e6,
            worst_ns as f64 / 1e6,
        );
        // Bounds far over what it should take (another test may hold the
        // processor): a lock waited for, or a call of the host's a copy,
        // would not stay under them at their best.
        assert!(first_ns < 20_000_000, "{first_ns} ns");
        assert!(then_ns < 2_000_000, "{then_ns} ns");
        for &at in t.iter().step_by(2) {
            give(at, None);
        }
    }

    #[test]
    fn a_copy_that_changed_between_its_slice_and_the_look_is_left() {
        let moving = DrainFacts { fixed: false, alone: false, idle: true, remakable: true, cold: true };
        let going = DrainFacts { alone: true, ..moving };
        assert_eq!((drain_of(moving), drain_of(going)), (Drain::Move, Drain::Go));
        assert!(drain_still(false, drain_of(moving)) && drain_still(true, drain_of(going)));
        // Written by the card, tiled, made this second or of another
        // texture at the address since: not moved, not let go, whatever
        // the card's state (`cold` with it past its line).
        assert_eq!(drain_of(DrainFacts { fixed: true, ..moving }), Drain::Stuck);
        assert!(!drain_still(false, drain_of(DrainFacts { fixed: true, ..moving })));
        assert!(!drain_still(true, drain_of(DrainFacts { fixed: true, ..going })));
        // Used since; no longer to be made again elsewhere; held now where
        // it was alone, and alone where it was held.
        assert!(!drain_still(false, drain_of(DrainFacts { cold: false, ..moving })));
        assert!(!drain_still(true, drain_of(DrainFacts { idle: false, ..going })));
        assert!(!drain_still(false, drain_of(DrainFacts { remakable: false, ..moving })));
        assert!(!drain_still(true, drain_of(moving)));
        assert!(!drain_still(false, drain_of(going)));
        // What the slices count against a block: fixed, or held with no
        // way to make it again.
        assert_eq!(drain_of(DrainFacts { remakable: false, ..moving }), Drain::Stuck);
        assert_eq!(drain_of(DrainFacts { idle: false, ..going }), Drain::Wait);
    }

    #[test]
    fn a_round_is_dropped_when_no_slice_ran_for_a_while() {
        let mut slices = Slices::default();
        let part = |slices: &mut Slices| {
            slices.from = 4096;
            slices.round.textures.push(seen(16, 1, None));
            slices.last = Some((std::sync::Arc::new(Seen::default()), 0));
        };
        // The first slice, and one a frame later: the round goes on.
        assert!(!slices.begin(10_000));
        part(&mut slices);
        assert!(!slices.begin(10_000 + SEEN_GAP_MS));
        assert_eq!((slices.from, slices.round.textures.len(), slices.last.is_some()), (4096, 1, true));
        // The switch was off for a phase: nothing of before it is kept, so
        // no round ends that is partly a phase old.
        assert!(slices.begin(12_000 + SEEN_GAP_MS));
        assert_eq!((slices.from, slices.round.textures.len(), slices.last.is_some()), (0, 0, false));
        assert_eq!(slices.stepped, Some(12_000 + SEEN_GAP_MS));
        assert!(!slices.begin(12_010 + SEEN_GAP_MS));
    }
}
