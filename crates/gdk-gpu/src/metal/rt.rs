//! Hardware ray tracing on Apple Silicon Metal (`MTLAccelerationStructure` +
//! `IRRaytracingAccelerationStructureGPUHeader` for `metal-shaderconverter`
//! DXIL `RayQuery`).

#![allow(dead_code)]

use std::sync::{OnceLock, RwLock};
use crate::fx::FxHashMap;

use super::bridge::{Call, RtBuildArgs, RtGeomDesc, RtPrebuildArgs};
use super::{Handle, Metal};

/// `MTLAccelerationStructureUserIDInstanceDescriptor` (68 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MetalInstanceDesc {
    /// 4 columns × 3 rows (column-major 3×4 affine transform).
    pub(crate) transform: [[f32; 3]; 4],
    pub(crate) options: u32,
    pub(crate) mask: u32,
    pub(crate) intersection_function_table_offset: u32,
    pub(crate) acceleration_structure_index: u32,
    pub(crate) user_id: u32,
}

impl MetalInstanceDesc {
    /// Converts a row-major D3D12 3×4 transform (`[[f32; 4]; 3]`) into Metal's
    /// column-major `MTLPackedFloat4x3` layout with 24-bit `InstanceID`.
    pub(crate) fn from_d3d12_row_major(
        m: [[f32; 4]; 3],
        mask: u8,
        blas_index: u32,
        d3d12_flags: u32,
        user_id: u32,
    ) -> Self {
        Self {
            transform: [
                [m[0][0], m[1][0], m[2][0]],
                [m[0][1], m[1][1], m[2][1]],
                [m[0][2], m[1][2], m[2][2]],
                [m[0][3], m[1][3], m[2][3]],
            ],
            // D3D12 instance flags bits 0..3 match Metal MTLAccelerationStructureInstanceOptions:
            // bit 0: DisableTriangleCulling, bit 1: FrontFacingCCW, bit 2: Opaque, bit 3: NonOpaque.
            options: d3d12_flags & 0xF,
            mask: u32::from(mask),
            intersection_function_table_offset: 0,
            acceleration_structure_index: blas_index,
            user_id: user_id & 0x00FF_FFFF,
        }
    }

    /// Bit-exact comparison (including float bit patterns) for static TLAS skip detection.
    #[inline]
    pub(crate) fn bits_eq(&self, other: &Self) -> bool {
        self.options == other.options
            && self.mask == other.mask
            && self.intersection_function_table_offset == other.intersection_function_table_offset
            && self.acceleration_structure_index == other.acceleration_structure_index
            && self.user_id == other.user_id
            && self.transform.iter().flatten().zip(other.transform.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Prebuild size query result from `[MTLDevice accelerationStructureSizesWithDescriptor:]`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RtPrebuild {
    pub(crate) as_size: u64,
    pub(crate) build_scratch: u64,
    pub(crate) update_scratch: u64,
}

/// A built Metal bottom-level acceleration structure (BLAS).
#[derive(Debug)]
pub(crate) struct Blas {
    pub(crate) handle: Handle,
    pub(crate) gpu_resource_id: u64,
    pub(crate) size: u64,
}

/// A built Metal top-level acceleration structure (TLAS) plus its 64-byte
/// `IRRaytracingAccelerationStructureGPUHeader` buffer for DXIL `RayQuery`.
#[derive(Debug)]
pub(crate) struct Tlas {
    pub(crate) handle: Handle,
    pub(crate) header_handle: Handle,
    pub(crate) header_gpu_va: u64,
    pub(crate) gpu_resource_id: u64,
    pub(crate) size: u64,
}

/// Registry mapping title virtual addresses of built TLAS/BLAS structures to
/// their Metal `IRRaytracingAccelerationStructureGPUHeader` GPU VA so
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` descriptor slots
/// bind directly to hardware acceleration structures.
static RTAS_HEADERS: OnceLock<RwLock<FxHashMap<u64, u64>>> = OnceLock::new();

fn rtas_map() -> &'static RwLock<FxHashMap<u64, u64>> {
    RTAS_HEADERS.get_or_init(|| RwLock::new(FxHashMap::default()))
}

pub(crate) fn register_tlas_header(title_va: u64, header_gpu_va: u64) {
    if title_va != 0 && header_gpu_va != 0 {
        rtas_map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(title_va, header_gpu_va);
    }
}

pub(crate) fn lookup_tlas_header(title_va: u64) -> Option<u64> {
    if title_va == 0 {
        return None;
    }
    rtas_map()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&title_va)
        .copied()
}

pub(crate) fn unregister_tlas_header(title_va: u64) {
    if title_va != 0 {
        rtas_map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&title_va);
    }
}

/// Returns the GPU VA of a valid 0-instance Metal TLAS header so unbound
/// dim-11 RTAS SRV slots miss cleanly in hardware `RayQuery` instead of
/// triggering `kIOGPUCommandBufferCallbackErrorInvalidResource`.
pub(crate) fn null_tlas_header_va() -> Option<u64> {
    static NULL_TLAS: OnceLock<Option<u64>> = OnceLock::new();
    *NULL_TLAS.get_or_init(|| {
        let m = crate::metal::metal()?;
        if !m.supports_raytracing() {
            return None;
        }
        let ibuf = m.new_buffer(128)?;
        let tlas = m.rt_build_tlas(ibuf.handle, 0, 0, &[], &[], true, false)?;
        let va = tlas.header_gpu_va;
        // Keep `tlas` + `ibuf` alive for process lifetime.
        std::mem::forget(tlas);
        let _ = ibuf;
        Some(va)
    })
}

impl Metal {
    /// Returns true if the host Metal device supports hardware ray tracing.
    pub(crate) fn supports_raytracing(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            let mut a = RtPrebuildArgs {
                kind: 1,
                count: 1,
                ..Default::default()
            };
            let _ = unsafe { self.bridge.call(Call::RtPrebuild, &mut a) };
            a.supported != 0
        })
    }

    pub(crate) fn rt_prebuild_blas(&self, geoms: &[RtGeomDesc], allow_refit: bool) -> Option<RtPrebuild> {
        let mut a = RtPrebuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: if allow_refit { 2 } else { 0 },
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtPrebuild, &mut a) } != 0 || a.ok == 0 {
            return None;
        }
        Some(RtPrebuild {
            as_size: a.as_size,
            build_scratch: a.build_scratch,
            update_scratch: a.update_scratch,
        })
    }

    pub(crate) fn rt_prebuild_tlas(&self, instance_count: u64, allow_refit: bool) -> Option<RtPrebuild> {
        let mut a = RtPrebuildArgs {
            kind: 1,
            count: instance_count,
            flags: if allow_refit { 2 } else { 0 },
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtPrebuild, &mut a) } != 0 || a.ok == 0 {
            return None;
        }
        Some(RtPrebuild {
            as_size: a.as_size,
            build_scratch: a.build_scratch,
            update_scratch: a.update_scratch,
        })
    }

    pub(crate) fn rt_build_blas(
        &self,
        geoms: &[RtGeomDesc],
        sync: bool,
        allow_refit: bool,
    ) -> Option<Blas> {
        let mut a = RtBuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: u64::from(sync) | (u64::from(allow_refit) << 1),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0 || a.ok == 0 || a.handle == 0 {
            return None;
        }
        Some(Blas {
            handle: a.handle,
            gpu_resource_id: a.gpu_resource_id,
            size: a.as_size,
        })
    }

    pub(crate) fn rt_refit_blas(
        &self,
        handle: u64,
        geoms: &[RtGeomDesc],
        sync: bool,
    ) -> bool {
        let mut a = RtBuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: u64::from(sync) | 2 | 4,
            handle,
            ..Default::default()
        };
        unsafe { self.bridge.call(Call::RtBuild, &mut a) == 0 && a.ok != 0 }
    }

    /// Compacts an existing static (non-refittable) BLAS on `rt_queue`, returning
    /// the smaller resident [`Blas`] when compaction saves at least 4 KiB.
    pub(crate) fn rt_compact_blas(&self, handle: Handle, sync: bool) -> Option<Blas> {
        let mut a = RtBuildArgs {
            kind: 2,
            handle,
            flags: u64::from(sync),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0 || a.ok == 0 || a.handle == 0 {
            return None;
        }
        Some(Blas {
            handle: a.handle,
            gpu_resource_id: a.gpu_resource_id,
            size: a.as_size,
        })
    }

    pub(crate) fn rt_build_tlas(
        &self,
        instance_buf: Handle,
        instance_offset: u64,
        instance_count: u64,
        blas_handles: &[u64],
        instance_contribs: &[u32],
        sync: bool,
        allow_refit: bool,
    ) -> Option<Tlas> {
        let contrib_ptr = if instance_contribs.len() as u64 == instance_count && instance_count > 0 {
            instance_contribs.as_ptr() as u64
        } else {
            0
        };
        let mut a = RtBuildArgs {
            kind: 1,
            count: instance_count,
            instance_buf,
            instance_offset,
            blas_handles_ptr: blas_handles.as_ptr() as u64,
            blas_count: blas_handles.len() as u64,
            contrib_ptr,
            flags: u64::from(sync) | (u64::from(allow_refit) << 1),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0
            || a.ok == 0
            || a.handle == 0
            || a.header_handle == 0
            || a.header_gpu_va == 0
        {
            return None;
        }
        Some(Tlas {
            handle: a.handle,
            header_handle: a.header_handle,
            header_gpu_va: a.header_gpu_va,
            gpu_resource_id: a.gpu_resource_id,
            size: a.as_size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_hardware_blas_tlas_build_and_gpu_header() {
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(
            m.supports_raytracing(),
            "Apple Silicon GPU must report supportsRaytracing"
        );

        // Single triangle in XY plane at z = 2.0.
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [-1.0, 3.0, 2.0]];
        let vbuf = m.new_buffer(64).expect("vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&verts),
            );
        }

        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            opaque: 1,
            ..Default::default()
        };

        let pb_blas = m
            .rt_prebuild_blas(&[geom], false)
            .expect("rt_prebuild_blas");
        assert!(pb_blas.as_size > 0);
        let blas = m
            .rt_build_blas(&[geom], true, false)
            .expect("rt_build_blas");
        assert!(blas.gpu_resource_id != 0);
        assert!(blas.size > 0);

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }

        let pb_tlas = m.rt_prebuild_tlas(1, false).expect("rt_prebuild_tlas");
        assert!(pb_tlas.as_size > 0);
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[0x12345], true, false)
            .expect("rt_build_tlas");
        assert!(tlas.gpu_resource_id != 0);
        assert!(tlas.header_gpu_va != 0);

        register_tlas_header(0x1234_0000, tlas.header_gpu_va);
        assert_eq!(lookup_tlas_header(0x1234_0000), Some(tlas.header_gpu_va));
        unregister_tlas_header(0x1234_0000);
        assert_eq!(lookup_tlas_header(0x1234_0000), None);

        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(vbuf.handle);
    }

    #[test]
    fn metal_blas_compaction_produces_valid_smaller_or_skipped_structure() {
        let Some(m) = crate::metal::metal() else { return };
        if !m.supports_raytracing() {
            return;
        }
        // Build a 1024-triangle grid so compaction has real BVH slack to reclaim.
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(1024 * 3);
        for i in 0..1024u32 {
            let x = (i & 31) as f32;
            let y = (i >> 5) as f32;
            verts.push([x, y, 2.0]);
            verts.push([x + 0.8, y, 2.0]);
            verts.push([x, y + 0.8, 2.0]);
        }
        let vbytes = verts.len() * std::mem::size_of::<[f32; 3]>();
        let vbuf = m.new_buffer(vbytes).expect("vertex buffer");
        // SAFETY: `vbuf.cpu` has at least `vbytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vbuf.cpu as *mut u8, vbytes);
        }
        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: verts.len() as u64,
            opaque: 1,
            ..Default::default()
        };
        let blas = m.rt_build_blas(&[geom], true, false).expect("static BLAS build");
        if let Some(compacted) = m.rt_compact_blas(blas.handle, true) {
            assert!(compacted.size < blas.size, "compacted BLAS must be smaller");
            assert_ne!(compacted.gpu_resource_id, 0);
            // Verify a TLAS referencing the compacted BLAS builds cleanly.
            let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
            let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
            let ibuf = m.new_buffer(128).expect("instance buffer");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const inst).cast::<u8>(),
                    ibuf.cpu as *mut u8,
                    std::mem::size_of::<MetalInstanceDesc>(),
                );
            }
            let tlas = m
                .rt_build_tlas(ibuf.handle, 0, 1, &[compacted.handle], &[0], true, false)
                .expect("TLAS with compacted BLAS");
            assert_ne!(tlas.header_gpu_va, 0);
            m.release(tlas.header_handle);
            m.release(tlas.handle);
            m.release(ibuf.handle);
            m.release(compacted.handle);
        }
        m.release(blas.handle);
        m.release(vbuf.handle);
    }

    #[cfg(macbox_dxc_metal)]
    #[test]
    fn metal_hardware_rayquery_hits_triangle() {
        const RAYQUERY_DXIL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-rayquery.dxil"));
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(m.supports_raytracing());

        // Single triangle in XY plane at z = 2.0 covering (0, 0).
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [-1.0, 3.0, 2.0]];
        let vbuf = m.new_buffer(64).expect("vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&verts),
            );
        }
        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            opaque: 1,
            ..Default::default()
        };
        let blas = m.rt_build_blas(&[geom], true, false).expect("blas");

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }
        const TEST_CONTRIB: u32 = 0x12345;
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[TEST_CONTRIB], true, false)
            .expect("tlas");

        // Output buffer (16 bytes) and 2-entry ResourceDescriptorHeap (48 bytes).
        let out_buf = m.new_buffer(64).expect("output buffer");
        let heap = m.new_buffer(64).expect("descriptor heap");
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Entry {
            gpu: u64,
            view: u64,
            metadata: u64,
        }
        let entries = [
            // Slot 0: IRDescriptorTableSetAccelerationStructure(entry, tlas.header_gpu_va)
            Entry {
                gpu: tlas.header_gpu_va,
                view: 0,
                metadata: 0,
            },
            // Slot 1: RWByteAddressBuffer (64 bytes)
            Entry {
                gpu: out_buf.gpu,
                view: 0,
                metadata: 64,
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                entries.as_ptr().cast::<u8>(),
                heap.cpu as *mut u8,
                std::mem::size_of_val(&entries),
            );
        }

        let pipe = m
            .compute_pipeline(RAYQUERY_DXIL, false)
            .expect("metal-shaderconverter must compile cs_6_6 RayQuery");
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipe.handle, [2, 1, 1], (heap.handle, 0), &[], [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit RayQuery");
        m.wait(serial, std::time::Duration::from_secs(5));

        let words = unsafe { std::slice::from_raw_parts(out_buf.cpu as *const u32, 8) };
        let hit0 = words[0];
        let t0 = f32::from_bits(words[1]);
        let contrib0 = words[2];
        let hit1 = words[4];
        assert_eq!(hit0, 1, "ray 0 at (0,0,0)->+Z must hit triangle at z=2");
        assert!((t0 - 2.0).abs() < 1e-4, "expected t=2.0, got {t0}");
        assert_eq!(
            contrib0, TEST_CONTRIB,
            "CommittedInstanceContributionToHitGroupIndex must read addressOfInstanceContributions"
        );
        assert_eq!(hit1, 0, "ray 1 at (10,10,0)->+Z must miss");

        m.release(pipe.handle);
        m.release(heap.handle);
        m.release(out_buf.handle);
        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(vbuf.handle);
    }
}
