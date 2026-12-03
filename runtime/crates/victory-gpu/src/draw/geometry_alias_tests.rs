use super::*;
use crate::host::draw_inputs::{DrawInputScope, Kind};
use crate::shadow::Shadow;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

const ARG: u64 = 32;
const COUNT: u64 = 64;
const INDEX: u64 = 68;
const VERTEX: u64 = 80;
const BYTES: u64 = 112;
const STRIDE: u32 = 16;
const DISPATCH: u32 = 2;

const PAYLOAD: &str = r#"
cbuffer Data : register(b0) { uint base; };
RWByteAddressBuffer target : register(u0);
[RootSignature("RootConstants(num32BitConstants=1, b0), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    target.Store3(base, uint3(3, 1, 1));
    target.Store3(base + 16, uint3(5, 1, 1));
    target.Store(base + 32, 2);
    target.Store(base + 36, 1);
    target.Store4(base + 48, uint4(21, 0, 0, 0));
    target.Store4(base + 64, uint4(22, 0, 0, 0));
}
"#;

const ROOT_ONLY: &str = r#"
RWByteAddressBuffer target : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(1, 1, 1)]
void main() { target.Store(0, 50); }
"#;

struct Overlap {
    root: u64,
    outer: Arc<Shadow>,
    inner: Arc<Shadow>,
    _registered: [Registered; 2],
}

impl Overlap {
    fn new() -> Result<Self> {
        let outer = title_memory(LEN, false)? as u64;
        let inner = outer + (64 << 10);
        for (start, width) in [(outer, LEN), (inner, LEN / 2)] {
            crate::shadow::register(start as usize, start, width as u64);
        }
        let registered = [Registered(outer as usize), Registered(inner as usize)];
        let root = inner - ARG;
        let outer = crate::shadow::find(root, 1).context("outer producer backing")?;
        let inner =
            crate::shadow::find_any(inner, BYTES - ARG).context("default consumer backing")?;
        ensure!(
            outer.id() != inner.id() && outer.carded() && inner.carded(),
            "need distinct device-local copies"
        );
        seed_old(root);
        Ok(Self {
            root,
            outer,
            inner,
            _registered: registered,
        })
    }
}

fn seed_old(root: u64) {
    let mut words = [0u32; BYTES as usize / 4];
    words[8..11].fill(1);
    words[12..15].fill(1);
    words[16] = 1;
    words[20] = 11;
    words[24] = 12;
    // SAFETY: the fixture supplies mapped title memory of at least BYTES.
    unsafe { (root as *mut u32).copy_from_nonoverlapping(words.as_ptr(), words.len()) };
}

fn gpu_write(
    list: &HostList,
    copy: &Arc<Shadow>,
    at: u64,
    len: u64,
    pipe: &Pipe,
    base: Option<u32>,
) {
    copy.refresh(list, at, len);
    copy.gpu_writes(list, at, len);
    // SAFETY: an open list; copy is retained by its refresh and the pipe
    // lives through execution. Restore COMMON before the next list/use.
    unsafe {
        let l = &list.list;
        l.ResourceBarrier(&[transition(
            &copy.buffer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        l.SetComputeRootSignature(&pipe.0);
        l.SetPipelineState(&pipe.1);
        if let Some(base) = base {
            l.SetComputeRoot32BitConstant(0, base, 0);
        }
        l.SetComputeRootUnorderedAccessView(u32::from(base.is_some()), copy.gpu(at));
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&[transition(
            &copy.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
}

fn counted(
    list: &HostList,
    worker: &Pipe,
    root: u64,
    [args, count]: [&Arc<Shadow>; 2],
    hits: &ID3D12Resource,
) -> Result<()> {
    args.refresh(list, root + ARG, 2 * u64::from(STRIDE));
    count.refresh(list, root + COUNT, 4);
    let count_at = count.offset(root + COUNT);
    let bounded = crate::indirect::bound(
        list,
        (&args.buffer, args.offset(root + ARG)),
        Some((&count.buffer, count_at)),
        (DISPATCH, STRIDE, 2),
    )
    .context("clamp the two records")?;
    let signature = host_signature(DISPATCH, STRIDE).context("counted dispatch signature")?;
    list.keep(hits);
    // SAFETY: an open list and live inputs. The clamp left its scratch
    // readable as arguments. Hits is the fixture's distinct UAV.
    unsafe {
        let l = &list.list;
        l.ResourceBarrier(&[transition(
            hits,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        l.SetComputeRootSignature(&worker.0);
        l.SetPipelineState(&worker.1);
        l.SetComputeRootUnorderedAccessView(0, hits.GetGPUVirtualAddress());
        l.ExecuteIndirect(&signature, 2, &bounded, 0, Some(&count.buffer), count_at);
        l.ResourceBarrier(&[transition(
            hits,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
    Ok(())
}

fn resolve(
    list: &HostList,
    writer: &DrawInputScope,
    at: u64,
    len: u64,
    kind: Kind,
    expected: bool,
) -> Result<Arc<Shadow>> {
    let (copy, routed) = list
        .draw_input(writer, at, len, kind)
        .context("resolve input")?;
    ensure!(
        routed == expected,
        "expected route {expected} for binding {}",
        kind as usize
    );
    Ok(copy)
}

fn no_debug_errors(gpu: &Host) -> Result<()> {
    let _ = gpu.log_messages();
    let notes = std::mem::take(&mut *crate::host::TEST_D3D12_MESSAGES.lock().unwrap());
    let errors: Vec<_> = notes
        .into_iter()
        .filter(|(severity, _)| *severity <= D3D12_MESSAGE_SEVERITY_ERROR.0)
        .collect();
    ensure!(errors.is_empty(), "D3D12 debug errors: {errors:?}");
    Ok(())
}

fn incoming_writer(gpu: &Host, payload: &Pipe, worker: &Pipe, enabled: bool) -> Result<()> {
    let x = Overlap::new()?;
    let first = gpu.new_list()?;
    let second = gpu.new_list()?;
    let root_only = pipe(gpu, ROOT_ONLY)?;
    let (old_hits, old_cpu) = gpu.shared_buffer(256).context("legacy-route hits")?;
    let (hits, cpu) = gpu.shared_buffer(256).context("default-route hits")?;
    gpu_write(
        &first,
        &x.inner,
        x.root + ARG,
        BYTES - ARG,
        payload,
        Some(0),
    );
    // This root UAV declares everything it reaches. Its actual store is
    // below the alias. Only the earlier list modifies the indirect bytes.
    gpu_write(
        &second,
        &x.outer,
        x.root,
        x.outer.left(x.root),
        &root_only,
        None,
    );
    second.begin_draw_input_trace();
    let candidate = second.draw_input_writer(|| enabled);
    let argument = resolve(
        &second,
        &candidate,
        x.root + ARG,
        32,
        Kind::Argument,
        false,
    )?;
    let count = resolve(
        &second,
        &candidate,
        x.root + COUNT,
        4,
        Kind::Count,
        false,
    )?;
    ensure!(argument.id() == x.inner.id() && count.id() == x.inner.id());
    counted(&second, worker, x.root, [&argument, &count], &hits)?;
    second.finish_draw_input_trace(false);
    // Exercise the first cut's choice in the same submission, with its
    // outer binding and the same indirect operation.
    counted(&second, worker, x.root, [&x.outer, &x.outer], &old_hits)?;
    first.close();
    second.close();
    // SAFETY: mapped hit counters, before and after the synchronous execute.
    let (old, got) = unsafe {
        old_cpu.cast::<u32>().write_volatile(0);
        cpu.cast::<u32>().write_volatile(0);
        gpu.execute(&[&first, &second]);
        (
            old_cpu.cast::<u32>().read_volatile(),
            cpu.cast::<u32>().read_volatile(),
        )
    };
    no_debug_errors(gpu)?;
    eprintln!(
        "C2 debug fixture earlier-list writer: switch={}, first-cut route {old}, selected/default {got} groups",
        u8::from(enabled)
    );
    ensure!(
        (old, got) == (1, 8),
        "earlier-list writer: first cut {old}, selected {got}"
    );
    Ok(())
}

fn full_copy(gpu: &Host, payload: &Pipe, worker: &Pipe, enabled: bool) -> Result<()> {
    let x = Overlap::new()?;
    let (source, _registered, src) = title_buffer(false)?;
    let source = source as u64;
    let list = gpu.new_list()?;
    let (hits, cpu) = gpu.shared_buffer(256).context("exact-copy hits")?;
    let vertex = gpu.uav_buffer(16).context("IA observation")?;
    let back = gpu.read_back_buffer(16).context("IA readback")?;
    gpu_write(&list, &src, source, BYTES, payload, Some(ARG as u32));
    ensure!(
        list.place_copy(x.root as usize, source as usize, BYTES as usize),
        "the ordered copy is required"
    );

    list.begin_draw_input_trace();
    let candidate = list.draw_input_writer(|| enabled);
    let argument = resolve(
        &list,
        &candidate,
        x.root + ARG,
        32,
        Kind::Argument,
        enabled,
    )?;
    let count = resolve(
        &list,
        &candidate,
        x.root + COUNT,
        4,
        Kind::Count,
        enabled,
    )?;
    counted(&list, worker, x.root, [&argument, &count], &hits)?;
    list.finish_draw_input_trace(false);

    list.begin_draw_input_trace();
    let index = resolve(
        &list,
        &candidate,
        x.root + INDEX,
        4,
        Kind::Index,
        enabled,
    )?;
    let vertices = resolve(
        &list,
        &candidate,
        x.root + VERTEX,
        32,
        Kind::Vertex,
        enabled,
    )?;
    index.refresh(&list, x.root + INDEX, 4);
    vertices.refresh(&list, x.root + VERTEX, 32);
    crate::host::record_indexed_input_probe(
        gpu,
        &list,
        D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: vertices.gpu(x.root + VERTEX),
            SizeInBytes: 32,
            StrideInBytes: 16,
        },
        D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: index.gpu(x.root + INDEX),
            SizeInBytes: 4,
            Format: DXGI_FORMAT_R32_UINT,
        },
        &vertex,
        &back,
    )?;
    list.finish_draw_input_trace(true);
    list.defer(|| {});
    ensure!(
        list.draw_input_writer(|| enabled).is_none(),
        "invalidate on intervening title write"
    );
    list.close();

    for submission in 1..=2 {
        seed_old(x.root);
        seed_old(source);
        let before = crate::host::draw_inputs::test_difference();
        // SAFETY: mapped counter; this execution and any replay are synchronous.
        let groups = unsafe {
            cpu.cast::<u32>().write_volatile(0);
            gpu.execute(&[&list]);
            cpu.cast::<u32>().read_volatile()
        };
        let observed = read_words::<4>(&back)?[0];
        no_debug_errors(gpu)?;
        let after = crate::host::draw_inputs::test_difference();
        let difference: [u64; 4] = std::array::from_fn(|i| after[i] - before[i]);
        eprintln!(
            "C2 debug fixture exact copy: switch={}, replay {submission}, groups {groups}, indexed vertex {observed}, differing argument/count/index/vertex {difference:?}",
            u8::from(enabled)
        );
        ensure!((groups, observed) == if enabled { (8, 22) } else { (1, 11) });
        ensure!(
            difference == [u64::from(enabled); 4],
            "incorrect sample counts: {difference:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "isolated RX 9070 XT, debug layer, VICTORY_DRAW_INPUT_SAMPLE_EVERY=1"]
fn exact_draw_input_aliases_on_rx9070() -> Result<()> {
    let gpu = crate::host::host().context("D3D12 host")?;
    let adapter = gpu.test_adapter().context("host adapter")?;
    // SAFETY: a live adapter of the host.
    let desc = unsafe { adapter.GetDesc2()? };
    let name = String::from_utf16_lossy(&desc.Description);
    ensure!(
        name.contains("9070 XT") && gpu.test_has_debug_queue(),
        "need RX 9070 XT and live debug layer"
    );
    ensure!(crate::host::geomtrace::on());
    let enabled = crate::host::draw_inputs::on();
    let payload = pipe(gpu, PAYLOAD)?;
    let worker = pipe(gpu, WORKER)?;
    incoming_writer(gpu, &payload, &worker, enabled)?;
    full_copy(gpu, &payload, &worker, enabled)
}
