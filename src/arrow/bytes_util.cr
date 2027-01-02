require "./memory_pool"

module Arrow
  # Shared low-level byte comparison, equality, and fast hashing primitives
  # operating directly on raw `Pointer(UInt8)` without GC allocations.
  #
  # ```
  # a = "alpha".to_slice
  # b = "beta".to_slice
  # Arrow::BytesUtil.compare_raw_bytes(a.to_unsafe, a.size, b.to_unsafe, b.size) # => -1
  # Arrow::BytesUtil.fast_hash_bytes(a.to_unsafe, a.size) != 0_u64               # => true
  # ```
  module BytesUtil
    extend self

    # First wyhash mixing secret constant.
    private WY_S0 = 0xa0761d6478bd642f_u64
    # Second wyhash mixing secret constant.
    private WY_S1 = 0xe7037ed1a0b428db_u64
    # Third wyhash mixing secret constant.
    private WY_S2 = 0x8ebc6af09c88c6e3_u64

    # Loads an unaligned `UInt32` from `ptr`.
    @[AlwaysInline]
    private def load_u32(ptr : Pointer(UInt8)) : UInt32
      v = 0_u32
      Intrinsics.memcpy(pointerof(v).as(Void*), ptr.as(Void*), 4_u64, false)
      v
    end

    # Loads an unaligned `UInt64` from `ptr`.
    @[AlwaysInline]
    private def load_u64(ptr : Pointer(UInt8)) : UInt64
      v = 0_u64
      Intrinsics.memcpy(pointerof(v).as(Void*), ptr.as(Void*), 8_u64, false)
      v
    end

    # 128-bit multiply-and-XOR mixing step from wyhash.
    @[AlwaysInline]
    private def wymix(a : UInt64, b : UInt64) : UInt64
      r = a.to_u128 &* b.to_u128
      (r & 0xFFFF_FFFF_FFFF_FFFF_u128).to_u64 ^ (r >> 64).to_u64
    end

    # Unsigned lexicographic comparison of two raw byte spans.
    # Returns `-1` if `a < b`, `0` if `a == b`, or `1` if `a > b`.
    @[AlwaysInline]
    def compare_raw_bytes(ap : Pointer(UInt8), alen : Int32, bp : Pointer(UInt8), blen : Int32) : Int32
      min_len = alen < blen ? alen : blen
      if min_len > 0
        b1 = ap[0]
        b2 = bp[0]
        return b1 < b2 ? -1 : 1 if b1 != b2
        if min_len > 1
          {% unless flag?(:big_endian) %}
            if min_len <= 64
              i = 0
              while i + 8 <= min_len
                w1 = load_u64(ap + i)
                w2 = load_u64(bp + i)
                if w1 != w2
                  return Intrinsics.bswap64(w1) < Intrinsics.bswap64(w2) ? -1 : 1
                end
                i &+= 8
              end
              while i < min_len
                c1 = ap[i]
                c2 = bp[i]
                return c1 < c2 ? -1 : 1 if c1 != c2
                i &+= 1
              end
              return alen <=> blen
            end
          {% end %}
          c = AlignedLibC.memcmp((ap + 1).as(Void*), (bp + 1).as(Void*), (min_len - 1).to_u64)
          return c < 0 ? -1 : 1 if c != 0
        end
      end
      alen <=> blen
    end

    # Fast word-wise equality check for two equal-length raw byte spans.
    @[AlwaysInline]
    def bytes_equal_fast?(ap : Pointer(UInt8), bp : Pointer(UInt8), len : Int32) : Bool
      if len <= 0
        true
      elsif len <= 3
        ap[0] == bp[0] && ap[len >> 1] == bp[len >> 1] && ap[len - 1] == bp[len - 1]
      elsif len <= 8
        load_u32(ap) == load_u32(bp) &&
          load_u32(ap + len - 4) == load_u32(bp + len - 4)
      elsif len <= 16
        load_u64(ap) == load_u64(bp) &&
          load_u64(ap + len - 8) == load_u64(bp + len - 8)
      else
        i = 0
        while i + 8 <= len
          return false unless load_u64(ap + i) == load_u64(bp + i)
          i &+= 8
        end
        load_u64(ap + len - 8) == load_u64(bp + len - 8)
      end
    end

    # Hashes two 64-bit words (e.g. the 16 bytes of an inline `StringView` slot).
    # Every input bit reaches the low output bits, so callers may mask the result
    # directly into a power-of-two table. Always returns a non-zero `UInt64`.
    @[AlwaysInline]
    def fast_hash_words(w0 : UInt64, w1 : UInt64) : UInt64
      h = wymix(w0 ^ WY_S0, w1 ^ WY_S1)
      h == 0_u64 ? 1_u64 : h
    end

    # Fast wyhash-based 64-bit hash over a raw byte span.
    # Always returns a non-zero `UInt64` so `0_u64` can be used as an empty-slot sentinel.
    @[AlwaysInline]
    def fast_hash_bytes(ptr : Pointer(UInt8), len : Int32) : UInt64
      n = len
      h = if n <= 0
            wymix(WY_S0, WY_S1)
          elsif n <= 3
            a = (ptr[0].to_u64 << 16) | (ptr[n >> 1].to_u64 << 8) | ptr[n - 1].to_u64
            wymix(a ^ WY_S0, WY_S1 ^ n.to_u64)
          elsif n <= 8
            a = load_u32(ptr).to_u64
            b = load_u32(ptr + n - 4).to_u64
            wymix(a ^ WY_S0, b ^ WY_S1 ^ n.to_u64)
          elsif n <= 16
            a = load_u64(ptr)
            b = load_u64(ptr + n - 8)
            wymix(a ^ WY_S0, b ^ WY_S1 ^ n.to_u64)
          else
            seed = WY_S0 ^ n.to_u64
            i = 0
            while i + 16 < n
              a = load_u64(ptr + i)
              b = load_u64(ptr + i + 8)
              seed = wymix(a ^ WY_S1, b ^ seed)
              i &+= 16
            end
            a = load_u64(ptr + n - 16)
            b = load_u64(ptr + n - 8)
            wymix(a ^ WY_S2, b ^ seed)
          end
      h = wymix(h ^ n.to_u64, WY_S2)
      h == 0_u64 ? 1_u64 : h
    end
  end
end
