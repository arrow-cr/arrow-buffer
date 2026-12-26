# arrow-buffer

Off-GC, 64-byte aligned columnar memory management, slab-cached allocation pools, bit-packed validity bitmaps, low-level byte utilities, cooperative cancellation, and core Arrow error types for Crystal.

## Features

- **Off-GC 64-Byte Aligned Buffers (`Arrow::AlignedBuffer`, `Arrow::BufferBuilder`, `Arrow::TypedBufferBuilder`, `Arrow::AlignedBufferIO`):** Allocates columnar payloads outside Boehm GC to avoid stop-the-world scanning pauses, with zero-copy slicing, reference-counted sharing (`retain`/`release`), typed `Pointer(T)`/`Slice(T)` access for SIMD/LLVM auto-vectorization, and write-only off-GC `IO` serialization.
- **Slab-Cached Memory Pool (`Arrow::MemoryPool`, `Arrow::MemoryReservation`):** Thread-safe atomic byte accounting (`used_bytes`, `peak_bytes`, `live_allocations`, `cached_bytes`), optional hard memory limits (`Arrow::MemoryLimitError`), power-of-two size-class slab caching (64 B–8 MiB), direct `mmap`/`munmap` for large buffers (>= 16 KiB), a separate cache for released buffers above 8 MiB, and explicit cache trimming (`trim_cache`, `trim_cache_to`).
- **Bit-Packed Validity Bitmaps (`Arrow::ValidityBitmap`, `Arrow::ValidityBitmapBuilder`):** Arrow-compatible LSB-first validity bitmaps (`1` = valid, `0` = null) with arbitrary bit-offset zero-copy slicing, hardware `UInt64#popcount` lazy null counting, word-wise `bitwise_and`/`bitwise_or`/`bitwise_not`, word-accelerated `scatter_dense_in_place`/`scatter_dense_from`/`gather_with_validity`, and lazy zero-overhead all-valid building.
- **Fast Raw Byte Utilities (`Arrow::BytesUtil`):** Zero-allocation unsigned lexicographic comparison (`compare_raw_bytes`), word-wise equality (`bytes_equal_fast?`), and non-zero wyhash 64-bit hashing (`fast_hash_bytes`).
- **Cooperative Cancellation (`Arrow::CancellationToken`):** Lock-free, thread-safe cancellation and optional timeouts measured by the monotonic clock (`check!`, `cancel`, `cancelled?`, `timed_out?`). Whichever comes first, an explicit cancel or the deadline, is what the token reports from then on.
- **Core Error Hierarchy (`Arrow::Error`):** Structured exceptions including `MemoryLimitError`, `TypeError`, `SchemaError`, `ValidationError`, `CastError`, `ArithmeticError`, `IndexOutOfBoundsError`, `UnsupportedError`, `ReleasedError`, `CancelledError`, and `TimeoutError`.
- **Checked Release:** Reading, slicing or retaining a buffer after its `release` raises `Arrow::ReleasedError` instead of returning memory that another buffer may use by then. The check is part of `data_ptr` (and `as_ptr`, `to_slice`), so a loop over a pointer pays nothing.

## Memory kept by a pool

Released buffers stay in the pool for reuse, which saves the page faults of fresh memory. By default a pool keeps up to 64 MiB of buffers of at most 8 MiB, and up to 256 MiB of larger ones. This memory is counted in `cached_bytes`, is part of a `limit_bytes` budget, and is given up before an allocation fails with `MemoryLimitError`.

```crystal
# Both budgets can be chosen. Giving only max_cache_bytes turns the cache of large buffers off.
pool = Arrow::MemoryPool.new(max_cache_bytes: 16_i64 << 20, max_large_cache_bytes: 0_i64)
Arrow::MemoryPool.default.trim_cache # give everything back to the operating system
```

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-buffer:
    github: arrow-cr/arrow-buffer
    version: ~> 1.0.0
```

## Quick Example

```crystal
require "arrow-buffer"

pool = Arrow::MemoryPool.new(limit_bytes: 64_i64 * 1024 * 1024)

# Build a typed 64-byte aligned buffer off-GC
builder = Arrow::TypedBufferBuilder(Int64).new(4, pool: pool)
builder << 10_i64 << 20_i64 << 30_i64 << 40_i64
buffer = builder.finish

# Zero-copy typed slice view
values = buffer.as_slice(Int64)
puts "Sum: #{values.sum} (used=#{pool.used_bytes} bytes)"

# Build a bit-packed validity bitmap (lazy until the first null)
bm_builder = Arrow::ValidityBitmapBuilder.new(4, pool: pool)
bm_builder.append(true)
bm_builder.append(false)
bm_builder.append_valid_run(2)
bitmap = bm_builder.finish.not_nil!
puts "Valid: #{bitmap.valid_count}, Nulls: #{bitmap.null_count}"

# Always release buffers deterministically so memory recycles into the pool
bitmap.release
buffer.release
pool.trim_cache
```

## Working with raw pointers

Buffers that are not released are freed by a finalizer, and a raw pointer does not count as a reference to its buffer. An optimised build forgets a variable after its last use, so a garbage collection can free memory that a kernel is still reading. The method that takes a pointer (or `Slice`) from a buffer or an array has to keep that object alive until it is done with the pointer:

```crystal
def sum(array : Arrow::Int64Array) : Int64
  pointer = array.values_ptr
  total = 0_i64
  array.length.times { |i| total &+= pointer[i] }
  total
ensure
  Arrow.keep_alive(array)
end
```

`Arrow.keep_alive` costs nothing, but does not belong inside of a hot loop, which it would keep from being vectorised. The documentation of the method has the complete rule. Two tools find violations; both need `--release`, since unoptimised builds hardly ever forget a variable:

- `require "arrow-buffer/arrow/eager_gc"` in a spec, and call the kernel within `Arrow::EagerGC.run`, with arguments that nothing else refers to. The garbage collector then runs before every allocation of a buffer, and the memory of collected buffers is overwritten.
- `-Darrow_gc_stress` for any program or its specs. The garbage collector runs before every allocation of a buffer, and at every `ARROW_GC_STRESS_EVERY`th allocation on the GC heap (211 if not set, 0 for never). The memory of collected buffers can not be accessed any more: each use is reported with a backtrace on standard error, and the process ends with a status other than 0. This is slow and needs a lot of memory.

With `-Dexecution_context` or `-Dpreview_mt`, buffers that were not released are freed at the second garbage collection that finds them unused, and count as memory of their pool until then.

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
crystal spec --release
crystal spec --release -Darrow_gc_stress
```

## License

MIT
