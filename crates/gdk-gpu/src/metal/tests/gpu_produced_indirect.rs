use super::{COUNT, Duration, Memory, Stream, bridge, stream};
use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};

const PRODUCER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-indirect-producer.dxil"));
const SENTINEL: u32 = 0xcafe_beef;
const COUNT_WORD: usize = 0x100 / 4;
const OUTPUT_WORD: usize = 0x200 / 4;
const SEED_WORD: usize = 0x300 / 4;
const RECORDS: [[u32; 3]; 4] = [[3, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]];
// One counter per batch, so each batch is checked on its own (also across the
// command-buffer cuts of `MACBOX_METAL_INDIRECT_COMPUTE_CUT=1`).
const UNCOUNTED_OUTPUTS: [usize; 2] = [OUTPUT_WORD + 1, OUTPUT_WORD + 2];

#[test]
fn gpu_written_arguments_drive_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_arguments_drive_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let previous_errors = m.errors();

    for (count, expected_groups) in [(0, 0), (3, 7), (u32::MAX, 12), (2, 3)] {
        // Publish only the test input. The shader must write the three
        // indirect inputs (records, count and the consumer's counter).
        memory.words().fill(SENTINEL);
        memory.words()[SEED_WORD] = count;
        let mut list = Stream::default();
        list.dispatch(
            producer.handle,
            producer.threads,
            (0, 0),
            &wrapped.gpu.to_le_bytes(),
            [1, 1, 1],
        );
        list.barrier();
        let command = stream::Indirect::Dispatch {
            pipeline: consumer.handle,
            threads: consumer.threads,
            heaps: (0, 0),
            arguments: &output,
        };
        list.indirect(
            command,
            (wrapped.handle, 0),
            16,
            4,
            Some((wrapped.handle, 0x100)),
            1 << 20,
        );
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error");

        let mut expected = vec![SENTINEL; memory.len / 4];
        for (i, record) in RECORDS.iter().enumerate() {
            expected[4 * i..4 * i + 3].copy_from_slice(record);
        }
        expected[SEED_WORD] = count;
        expected[COUNT_WORD] = count;
        expected[OUTPUT_WORD] = expected_groups;
        for (i, (&actual, &want)) in memory.words().iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "count {count}, word {i}");
        }
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

#[test]
fn gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let previous_errors = m.errors();

    for iter in 0..64u32 {
        // Fill the indirect argument buffer with zero before each submission so
        // an unordered indirect fetch would run 0 groups instead of producer's
        // [3,1,1] + [2,2,1] + [5,1,1] = 12 groups.
        memory.words().fill(0);
        memory.words()[SEED_WORD] = 4;
        let mut list = Stream::default();
        for output_word in UNCOUNTED_OUTPUTS {
            let output = (wrapped.gpu + (output_word * 4) as u64).to_le_bytes();
            list.dispatch(
                producer.handle,
                producer.threads,
                (0, 0),
                &wrapped.gpu.to_le_bytes(),
                [1, 1, 1],
            );
            list.barrier();
            for off in [0u64, 32, 48] {
                let command = stream::Indirect::Dispatch {
                    pipeline: consumer.handle,
                    threads: consumer.threads,
                    heaps: (0, 0),
                    arguments: &output,
                };
                list.indirect(command, (wrapped.handle, off), 16, 1, None, 1 << 20);
            }
            list.barrier();
        }
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish on iter {iter}"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error on iter {iter}");
        for output_word in UNCOUNTED_OUTPUTS {
            assert_eq!(
                memory.words()[output_word],
                12,
                "iter {iter}, output word {output_word}: expected 3+4+5=12 groups from GPU-written single-record uncounted indirect dispatches"
            );
        }
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

#[test]
fn chunked_doubled_ring_owned_span_to_section_indirect_coherence() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};

    let name = "chunked_doubled_ring_owned_span_to_section_indirect_coherence";
    let Some(m) = bridge(name) else { return };
    if !crate::watch::wine_darwin() {
        println!("SKIPPED {name}: requires macOS Wine mach_vm_remap");
        return;
    }

    const CHUNK: usize = 32 << 20;
    const HALF: usize = 16 << 20;
    const TARGET_OFF_IN_H1: usize = 0x0fdc_d00; // 141 KiB before the 16 MiB wrap junction
    const RING_VA_OFF_1: usize = HALF + TARGET_OFF_IN_H1; // V + 32M - 0x23300
    const RING_VA_OFF_2: usize = 3 * HALF + TARGET_OFF_IN_H1; // V + 64M - 0x23300

    let h0 = crate::alias::MetalPhysicalHeap::new(CHUNK).expect("H0 32 MiB MetalPhysicalHeap");
    let h1 = crate::alias::MetalPhysicalHeap::new(CHUNK).expect("H1 32 MiB MetalPhysicalHeap");
    let ring = Memory::new(4 * HALF); // 64 MiB doubled ring
    let v = ring.at as usize;

    // Map doubled 32 MiB ring spanning H0[16M..32M] and H1[0..16M]:
    // [V+0M..V+16M)  <- H0[16M..32M]
    // [V+16M..V+32M) <- H1[0..16M]
    // [V+32M..V+48M) <- H0[16M..32M]
    // [V+48M..V+64M) <- H1[0..16M]
    let mappings = [
        (v, &h0, HALF, HALF),
        (v + HALF, &h1, 0, HALF),
        (v + 2 * HALF, &h0, HALF, HALF),
        (v + 3 * HALF, &h1, 0, HALF),
    ];
    for &(dst, heap, off, len) in &mappings {
        // SAFETY: committed 64 MiB ring VA owned by `ring`; heaps outlive the test.
        assert!(unsafe { heap.alias_view(dst, off, len) }, "alias_view failed at {dst:#x}");
        let (handle, base_off, gpu) = heap.slice(off);
        super::memory::wrap_slice(dst, len, handle, base_off, gpu);
    }

    // 1. Toggle PAGE_READONLY on the crossing region before calling translate() so
    //    `wrap_writable` + `lift_readonly` run (simulating Wine write-watch).
    let cross_va = v + 2 * HALF - (192 << 10); // V + 32M - 192K
    let cross_len: u64 = 256 << 10; // crosses V + 32M into H0[16M..]
    let mut old_prot = 0u32;
    let prot_ok = unsafe {
        VirtualProtect((v + HALF) as *const _, 2 * HALF, PAGE_READONLY, &mut old_prot)
    };
    assert_ne!(prot_ok, 0, "VirtualProtect(PAGE_READONLY) failed");

    let owned = super::memory::translate(cross_va as u64, cross_len)
        .expect("translate across chunk boundary must build an owned span");
    let sec = super::memory::translate((v + RING_VA_OFF_1) as u64, 12)
        .expect("translate 12B inside H1 must hit section wrap");

    // Restore PAGE_READWRITE for CPU writes.
    let mut tmp_prot = 0u32;
    unsafe {
        VirtualProtect((v + HALF) as *const _, 2 * HALF, PAGE_READWRITE, &mut tmp_prot);
    }

    println!(
        "PROBE_2A handles: owned_h={:#x} owned_gpu={:#x} owned_off={:#x} | sec_h={:#x} sec_gpu={:#x} sec_off={:#x}",
        owned.handle, owned.gpu, owned.offset, sec.handle, sec.gpu, sec.offset
    );
    let span_delta = (v + RING_VA_OFF_1) - cross_va;
    assert_eq!(sec.handle, owned.handle, "12B lookup inside owned span must resolve to canonical owned span handle");
    assert_eq!(sec.gpu, owned.gpu + span_delta as u64, "12B lookup must share owned span's canonical GPU VA");

    // 2. CPU / VA coherence check across title VA1, title VA2 (mirror), and H1.cpu_address().
    let va1_ptr = (v + RING_VA_OFF_1) as *mut u32;
    let va2_ptr = (v + RING_VA_OFF_2) as *mut u32;
    let h1_ptr = (h1.cpu_address() + TARGET_OFF_IN_H1) as *mut u32;
    unsafe {
        va1_ptr.write_volatile(0x1122_3344);
        va1_ptr.add(1).write_volatile(0x5566_7788);
    }
    let (got_va2, got_h1) = unsafe { (va2_ptr.read_volatile(), h1_ptr.read_volatile()) };
    println!(
        "PROBE_2A cpu_coherence_after_lift: va1=0x11223344 va2={got_va2:#x} h1={got_h1:#x}"
    );
    assert_eq!(got_va2, 0x1122_3344, "doubled ring mirror VA2 diverged from VA1 (COW split?)");
    assert_eq!(got_h1, 0x1122_3344, "H1 cpu_address diverged from VA1 (COW split?)");

    // 3. GPU producer (writes through S_owned.gpu) -> indirect compute consumer
    //    (reads through translate(va, 12), now canonical S_owned) across all barrier modes.
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let producer_gpu = owned.gpu + span_delta as u64;
    let previous_errors = m.errors();

    for mode in ["res_barrier_owned_only", "full_barrier", "control_same_owned_handle"] {
        let mut stale_iters = 0u32;
        for iter in 0..64u32 {
            // Seed with safe zeros (never 0xFFFFxxxx in direct mode) so a stale read
            // runs 0 threadgroups instead of wedging the GPU.
            unsafe {
                std::ptr::write_bytes(va1_ptr.cast::<u8>(), 0, 0x400);
                va1_ptr.add(SEED_WORD).write_volatile(4);
            }
            let output_gpu = producer_gpu + (OUTPUT_WORD * 4) as u64;
            let output = output_gpu.to_le_bytes();
            let mut list = Stream::default();
            list.dispatch(
                producer.handle,
                producer.threads,
                (0, 0),
                &producer_gpu.to_le_bytes(),
                [1, 1, 1],
            );
            match mode {
                "res_barrier_owned_only" => {
                    list.barrier_resources(Stream::BARRIER_SCOPE_BUF_ONLY_BIT, &[owned.handle]);
                }
                _ => {
                    list.barrier();
                }
            }
            let (ind_h, ind_base_off) = if mode == "control_same_owned_handle" {
                (owned.handle, owned.offset + span_delta as u64)
            } else {
                (sec.handle, sec.offset)
            };
            for off in [0u64, 32, 48] {
                let command = stream::Indirect::Dispatch {
                    pipeline: consumer.handle,
                    threads: consumer.threads,
                    heaps: (0, 0),
                    arguments: &output,
                };
                list.indirect(command, (ind_h, ind_base_off + off), 16, 1, None, 1 << 20);
            }
            let serial = m
                .submit(&mut list)
                .unwrap_or_else(|word| panic!("mode={mode} iter={iter}: stream rejected at word {word}"));
            assert!(
                m.wait(serial, Duration::from_secs(5)) >= serial,
                "mode={mode} iter={iter}: GPU did not finish"
            );
            assert_eq!(m.errors(), previous_errors, "mode={mode} iter={iter}: GPU error");
            let got_out = unsafe { va1_ptr.add(OUTPUT_WORD).read_volatile() };
            let got_h1_rec0 = unsafe { h1_ptr.read_volatile() };
            let got_va1_rec0 = unsafe { va1_ptr.read_volatile() };
            if got_out != 12 || got_h1_rec0 != 3 || got_va1_rec0 != 3 {
                if stale_iters < 3 {
                    println!(
                        "PROBE_2A MISMATCH mode={mode} iter={iter}: out={got_out} (want 12) va1_rec0={got_va1_rec0} h1_rec0={got_h1_rec0}"
                    );
                }
                stale_iters += 1;
            }
        }
        println!("PROBE_2A mode={mode}: stale_iters={stale_iters}/64");
        assert_eq!(stale_iters, 0, "mode={mode} must have 0 stale indirect iterations");
    }

    // 4. Overlapping owned-span merge: crossing V+16M (H0|H1) must merge with
    //    the existing [V+16M..V+48M) owned span into a single canonical [V+0M..V+48M) span.
    let cross_va_2 = v + HALF - (128 << 10);
    let merged = super::memory::translate(cross_va_2 as u64, 256 << 10)
        .expect("translate across V+16M must merge overlapping owned spans");
    let sec_after_merge = super::memory::translate((v + RING_VA_OFF_1) as u64, 12)
        .expect("12B lookup after merge must resolve to merged owned span");
    assert_eq!(sec_after_merge.handle, merged.handle, "merged owned span must be canonical for both boundaries");

    super::memory::unwrap(v, 4 * HALF);
    m.release(producer.handle);
    m.release(consumer.handle);
    drop(ring);
    drop(h1);
    drop(h0);
}

#[test]
fn reverse_order_owned_span_invalidates_recorded_segment_and_reresolves_indirect() {
    let name = "reverse_order_owned_span_invalidates_recorded_segment_and_reresolves_indirect";
    let Some(m) = bridge(name) else { return };
    if !crate::watch::wine_darwin() {
        println!("SKIPPED {name}: requires macOS Wine mach_vm_remap");
        return;
    }
    const PAGE: usize = 64 << 10;
    let h0 = crate::alias::MetalPhysicalHeap::new(2 * PAGE).expect("H0");
    let h1 = crate::alias::MetalPhysicalHeap::new(2 * PAGE).expect("H1");
    let mem = Memory::new(4 * PAGE);
    let v = mem.at as usize;
    unsafe {
        assert!(h0.alias_view(v, 0, 2 * PAGE));
        assert!(h1.alias_view(v + 2 * PAGE, 0, 2 * PAGE));
    }
    let (h0_h, h0_off, h0_gpu) = h0.slice(0);
    let (h1_h, h1_off, h1_gpu) = h1.slice(0);
    super::memory::wrap_slice(v, 2 * PAGE, h0_h, h0_off, h0_gpu);
    super::memory::wrap_slice(v + 2 * PAGE, 2 * PAGE, h1_h, h1_off, h1_gpu);

    // 1. Consumer translates 12B inside H0 BEFORE any owned span exists.
    let (ep_before, grow_before) = super::memory::epochs();
    let rec_va = (v + PAGE) as u64;
    let (p_before, pins) = super::memory::collecting(|| super::memory::translate(rec_va, 12).expect("H0 wrap"));
    assert_eq!(p_before.handle, h0_h, "before crossing, 12B lookup hits H0");
    assert!(super::memory::segment_valid(&pins, ep_before, grow_before));

    // 2. Producer translates across the H0|H1 boundary -> creates canonical owned span S_owned.
    let owned = super::memory::translate((v + PAGE) as u64, (2 * PAGE) as u64).expect("owned span");
    assert_ne!(owned.handle, h0_h);

    // 3. Previously recorded segment pinning H0 must be invalidated so queue::pump re-resolves it.
    assert!(
        !super::memory::segment_valid(&pins, ep_before, grow_before),
        "creating an owned span over H0 must invalidate segments pinning H0"
    );
    let p_after = super::memory::translate(rec_va, 12).expect("canonical S_owned");
    assert_eq!(p_after.handle, owned.handle, "re-resolution must bind canonical S_owned");
    assert_eq!(p_after.gpu, owned.gpu, "re-resolution must use canonical S_owned GPU VA");

    // 4. Partial unwrap of H1 removes S_owned and restores H0 cleanly.
    super::memory::unwrap(v + 2 * PAGE, 2 * PAGE);
    let p_restored = super::memory::translate(rec_va, 12).expect("restored H0");
    assert_eq!(p_restored.handle, h0_h, "unmapping H1 must restore surviving H0 wrap");

    super::memory::unwrap(v, 2 * PAGE);
    let _ = m;
    drop(pins);
    drop(mem);
    drop(h1);
    drop(h0);
}

#[test]
fn owned_span_page_table_coherence_and_intra_guard_wrap_cache_invalidation() {
    let name = "owned_span_page_table_coherence_and_intra_guard_wrap_cache_invalidation";
    let Some(m) = bridge(name) else { return };
    if !crate::watch::wine_darwin() {
        println!("SKIPPED {name}: requires macOS Wine mach_vm_remap");
        return;
    }
    const PAGE: usize = 64 << 10;
    let h0 = crate::alias::MetalPhysicalHeap::new(2 * PAGE).expect("H0");
    let h1 = crate::alias::MetalPhysicalHeap::new(2 * PAGE).expect("H1");
    let mem = Memory::new(4 * PAGE);
    let out = Memory::new(PAGE);
    let v = mem.at as usize;
    unsafe {
        assert!(h0.alias_view(v, 0, 2 * PAGE));
        assert!(h1.alias_view(v + 2 * PAGE, 0, 2 * PAGE));
    }
    let (h0_h, h0_off, h0_gpu) = h0.slice(0);
    let (h1_h, h1_off, h1_gpu) = h1.slice(0);
    super::memory::wrap_slice(v, 2 * PAGE, h0_h, h0_off, h0_gpu);
    super::memory::wrap_slice(v + 2 * PAGE, 2 * PAGE, h1_h, h1_off, h1_gpu);
    super::memory::wrap(out.at as usize, out.len);
    super::pages::name_buffer(v as u64, (4 * PAGE) as u64);
    super::pages::name_buffer(out.at as u64, out.len as u64);

    // 1. Intra-guard WrapCacheGuard invalidation: cache H0 while guard is active,
    //    then cross H0|H1 inside the SAME guard and verify immediate canonical S_owned.
    let rec_va = (v + PAGE) as u64;
    let owned = {
        let _guard = super::memory::WrapCacheGuard::enter();
        let before = super::memory::translate(rec_va, 12).expect("H0 wrap");
        assert_eq!(before.handle, h0_h);
        let owned = super::memory::translate(rec_va, (2 * PAGE) as u64).expect("S_owned");
        assert_ne!(owned.handle, h0_h);
        let after = super::memory::translate(rec_va, 12).expect("S_owned inside same guard");
        assert_eq!(after.handle, owned.handle, "active WrapCacheGuard must observe S_owned immediately");
        assert_eq!(after.gpu, owned.gpu);
        owned
    };

    // 2. GPU page-table coherence: producer writes via S_owned.gpu, pages-test.hlsl
    //    reads rec_va via the GPU page table in the same submission.
    let prod_layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let producer = m
        .compute_pipeline(&with_root_signature(PRODUCER, &prod_layout).expect("prod container"), false)
        .expect("producer pipeline");

    let pages_layout = RootLayout {
        params: vec![
            Param {
                kind: ParamKind::Constants { dwords: 4 },
                register: 0,
                space: 0,
                visibility: Visibility::All,
            },
            Param {
                kind: ParamKind::Srv,
                register: 0,
                space: 2,
                visibility: Visibility::All,
            },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    }
    .serialize();
    let pages_pipe = m
        .compute_pipeline(&with_root_signature(super::PAGES, &pages_layout).expect("pages container"), false)
        .expect("pages pipeline");

    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("view heap");
    let (table, _) = heap.memory().expect("page table");
    let mut pages_args = Vec::new();
    for val in [rec_va as u32, (rec_va >> 32) as u32, out.at as u32, ((out.at as u64) >> 32) as u32] {
        pages_args.extend(val.to_le_bytes());
    }
    pages_args.extend(table.to_le_bytes());

    let previous_errors = m.errors();
    let va_ptr = rec_va as *mut u32;
    for iter in 0..16u32 {
        unsafe {
            std::ptr::write_bytes(va_ptr.cast::<u8>(), 0, 0x400);
            va_ptr.add(SEED_WORD).write_volatile(4);
        }
        out.words()[..64].fill(0);
        let mut s = Stream::default();
        s.dispatch(producer.handle, producer.threads, (0, 0), &owned.gpu.to_le_bytes(), [1, 1, 1]);
        s.barrier();
        s.dispatch(pages_pipe.handle, pages_pipe.threads, (heap.handle(), 0), &pages_args, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "iter {iter}: GPU timeout");
        assert_eq!(m.errors(), previous_errors, "iter {iter}: GPU error");
        assert_eq!(out.words()[0], 4, "iter {iter}: page table must read producer's [3,1,1] + 1 via S_owned");
    }

    // 3. Partial unwrap of H1 restores H0 cleanly.
    super::memory::unwrap(v + 2 * PAGE, 2 * PAGE);
    let restored = super::memory::translate(rec_va, 12).expect("restored H0");
    assert_eq!(restored.handle, h0_h, "unmapping H1 must restore surviving H0 wrap");

    super::pages::buffer_released(v as u64, (4 * PAGE) as u64);
    super::pages::buffer_released(out.at as u64, out.len as u64);
    super::memory::unwrap(v, 2 * PAGE);
    super::memory::unwrap(out.at as usize, out.len);
    m.release(producer.handle);
    m.release(pages_pipe.handle);
    drop(heap);
    drop(out);
    drop(mem);
    drop(h1);
    drop(h0);
}
