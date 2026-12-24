# arrow-buffer

Off-GC, 64-byte aligned columnar memory management, slab-cached allocation pools, bit-packed validity bitmaps, low-level byte utilities, cooperative cancellation, and core Arrow error types for Crystal.

## Features

- **Off-GC 64-Byte Aligned Buffers (`Arrow::AlignedBuffer`, `Arrow::BufferBuilder`, `Arrow::TypedBufferBuilder`, `Arrow::AlignedBufferIO`):** Allocates columnar payloads outside Boehm GC to avoid stop-the-world scanning pauses, with zero-copy slicing, reference-counted sharing (`retain`/`release`), typed `Pointer(T)`/`Slice(T)` access for SIMD/LLVM auto-vectorization, and write-only off-GC `IO` serialization.
- **Slab-Cached Memory Pool (`Arrow::MemoryPool`, `Arrow::MemoryReservation`):** Thread-safe atomic byte accounting (`used_bytes`, `peak_bytes`, `live_allocations`, `cached_bytes`), optional hard memory limits (`Arrow::MemoryLimitError`), power-of-two size-class slab caching (64 B–8 MiB), direct `mmap`/`munmap` for large buffers (>= 16 KiB), and explicit cache trimming (`trim_cache`, `trim_cache_to`).
- **Bit-Packed Validity Bitmaps (`Arrow::ValidityBitmap`, `Arrow::ValidityBitmapBuilder`):** Arrow-compatible LSB-first validity bitmaps (`1` = valid, `0` = null) with arbitrary bit-offset zero-copy slicing, hardware `UInt64#popcount` lazy null counting, word-wise `bitwise_and`/`bitwise_or`/`bitwise_not`, word-accelerated `scatter_dense_in_place`/`scatter_dense_from`/`gather_with_validity`, and lazy zero-overhead all-valid building.
- **Fast Raw Byte Utilities (`Arrow::BytesUtil`):** Zero-allocation unsigned lexicographic comparison (`compare_raw_bytes`), word-wise equality (`bytes_equal_fast?`), and non-zero wyhash 64-bit hashing (`fast_hash_bytes`).
- **Cooperative Cancellation (`Arrow::CancellationToken`):** Lock-free, thread-safe cancellation and optional wall-clock timeout deadlines (`check!`, `cancel`, `cancelled?`, `timed_out?`).
- **Core Error Hierarchy (`Arrow::Error`):** Structured exceptions including `MemoryLimitError`, `TypeError`, `SchemaError`, `CastError`, `ArithmeticError`, `IndexOutOfBoundsError`, `UnsupportedError`, `CancelledError`, and `TimeoutError`.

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

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
```

## License

MIT
