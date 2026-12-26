require "./arrow/errors"
require "./arrow/keep_alive"
require "./arrow/cancellation_token"
require "./arrow/memory_pool"
require "./arrow/aligned_buffer"
require "./arrow/validity_bitmap"
require "./arrow/bytes_util"
{% if flag?(:arrow_gc_stress) %}
  require "./arrow/gc_stress"
{% end %}

# Root namespace for the `arrow-cr` Apache Arrow columnar ecosystem in Crystal.
#
# Provides 64-byte aligned off-GC memory management (`MemoryPool`, `AlignedBuffer`),
# bit-packed validity bitmaps (`ValidityBitmap`), schemas, columnar arrays, compute
# kernels, predicates, statistics, file interfaces, row encoding, and C Data FFI.
#
# ```
# pool = Arrow::MemoryPool.new
# buf = Arrow::AlignedBuffer.from_bytes("arrow".to_slice, pool: pool)
# String.new(buf.to_slice) # => "arrow"
# buf.release
# ```
module Arrow
end
