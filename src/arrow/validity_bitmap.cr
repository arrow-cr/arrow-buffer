require "./aligned_buffer"

module Arrow
  # Arrow-compatible LSB-first bit-packed validity bitmap (`1` = valid, `0` = null).
  #
  # Supports zero-copy slicing at arbitrary bit offsets, thread-safe lazy popcount,
  # and word-wise (`UInt64`) bitwise combination, scatter/gather, & hardware popcount.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # bm = Arrow::ValidityBitmap.from_bools([true, false, true, true], pool: pool)
  # bm.valid?(0)  # => true
  # bm.null?(1)   # => true
  # bm.null_count # => 1
  # bm.release
  # ```
  class ValidityBitmap
    # Backing 64-byte aligned buffer holding the bit-packed validity bits.
    getter buffer : AlignedBuffer
    # Starting bit offset within `#buffer`.
    getter bit_offset : Int32
    # Number of logical bits represented by this bitmap.
    getter length : Int32

    @null_count : Atomic(Int32)

    # Returns the minimum number of bytes required to store `bit_count` bits.
    def self.bytes_for_bits(bit_count : Int32) : Int32
      ((bit_count.to_i64 + 7_i64) >> 3).to_i32
    end

    # Returns the minimum number of 64-bit words required to store `bit_count` bits.
    def self.words_for_bits(bit_count : Int32) : Int32
      ((bit_count.to_i64 + 63_i64) >> 6).to_i32
    end

    # Safely reads up to 64 bits starting at `bit_pos` from `ptr[0...byte_len]`
    # without ever reading at or past `byte_len`. Bits past `byte_len` are 0.
    @[AlwaysInline]
    def self.read_word_at(ptr : Pointer(UInt8), byte_len : Int64, bit_pos : Int64) : UInt64
      byte_pos = bit_pos >> 3
      return 0_u64 if byte_pos >= byte_len

      bit_shift = (bit_pos & 7_i64).to_i32
      if bit_shift == 0
        if byte_pos + 8_i64 <= byte_len
          word = 0_u64
          Intrinsics.memcpy(pointerof(word).as(Void*), (ptr + byte_pos).as(Void*), 8_u64, false)
          word
        else
          avail = (byte_len - byte_pos).to_i32
          word = 0_u64
          avail.times do |i|
            word |= ptr[byte_pos + i].to_u64 << (i << 3)
          end
          word
        end
      else
        if byte_pos + 9_i64 <= byte_len
          lo = 0_u64
          Intrinsics.memcpy(pointerof(lo).as(Void*), (ptr + byte_pos).as(Void*), 8_u64, false)
          hi = ptr[byte_pos + 8_i64].to_u64
          (lo >> bit_shift) | (hi << (64 - bit_shift))
        else
          avail = (byte_len - byte_pos).to_i32
          lo = 0_u64
          lo_bytes = avail < 8 ? avail : 8
          lo_bytes.times do |i|
            lo |= ptr[byte_pos + i].to_u64 << (i << 3)
          end
          hi = avail >= 9 ? ptr[byte_pos + 8_i64].to_u64 : 0_u64
          (lo >> bit_shift) | (hi << (64 - bit_shift))
        end
      end
    end

    # Allocates a bitmap with all bits set (`1` = valid) or unset (`0` = null).
    def self.new_filled(
      length : Int32,
      valid : Bool,
      pool : MemoryPool = MemoryPool.default,
    ) : ValidityBitmap
      raise ArgumentError.new("Negative ValidityBitmap length: #{length}") if length < 0
      # Allocate in 8-byte (UInt64) multiples so word-wise loops never read out of bounds.
      byte_len = words_for_bits(length).to_i64 * 8_i64
      buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: !valid)
      if valid && byte_len > 0
        AlignedLibC.memset(buf.data_ptr.as(Void*), 0xFF, byte_len.to_u64)
        # Mask trailing bits past `length` to 0 so popcount is exact.
        rem = length & 63
        if rem > 0
          last_word_idx = (length >> 6)
          mask = (1_u64 << rem) - 1_u64
          buf.as_ptr(UInt64)[last_word_idx] = mask
        end
      end
      new(buf, 0, length, valid ? 0 : length)
    end

    # Pages backing `.all_null`. Private to it and never written, so its accounting stays
    # out of every user-visible pool.
    private ALL_NULL_POOL = MemoryPool.new(max_cache_bytes: 0_i64)
    @@all_null_buffer = Atomic(AlignedBuffer?).new(nil)

    # Returns an all-null bitmap of `length` bits without allocating per bitmap: every one
    # shares a process-wide read-only zero region, which grows on demand to the longest
    # bitmap requested and belongs to no `MemoryPool` of the caller. Never write to its buffer.
    def self.all_null(length : Int32) : ValidityBitmap
      raise ArgumentError.new("Negative ValidityBitmap length: #{length}") if length < 0
      needed = words_for_bits(length).to_i64 * 8_i64
      buffer = @@all_null_buffer.get(:acquire)
      unless buffer && buffer.byte_length >= needed
        # Superseded regions are not released: another thread may be retaining one right now.
        # They are freed by the garbage collector once no bitmap refers to them.
        byte_length = Math.max(needed, buffer ? buffer.byte_length * 2_i64 : 65_536_i64)
        buffer = AlignedBuffer.allocate(byte_length, pool: ALL_NULL_POOL, zero: true)
        @@all_null_buffer.set(buffer, :release)
      end
      new(buffer.retain, 0, length, length)
    end

    # Builds a `ValidityBitmap` from an enumerable of booleans (`true` = valid, `false` = null).
    def self.from_bools(
      values : Enumerable(Bool),
      pool : MemoryPool = MemoryPool.default,
    ) : ValidityBitmap
      arr = values.is_a?(Array(Bool)) ? values : values.to_a
      length = arr.size
      byte_len = words_for_bits(length).to_i64 * 8_i64
      buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      ptr = buf.data_ptr
      valid_count = 0
      arr.each_with_index do |v, i|
        if v
          ptr[i >> 3] |= (1_u8 << (i & 7))
          valid_count += 1
        end
      end
      new(buf, 0, length, length - valid_count)
    end

    # Wraps `buffer` as a validity bitmap of `length` bits starting at `bit_offset`.
    # If `null_count` is omitted, it is computed lazily on first access.
    def initialize(
      @buffer : AlignedBuffer,
      @bit_offset : Int32,
      @length : Int32,
      null_count : Int32? = nil,
    )
      raise ArgumentError.new("Negative ValidityBitmap bit_offset: #{@bit_offset}") if @bit_offset < 0
      raise ArgumentError.new("Negative ValidityBitmap length: #{@length}") if @length < 0
      needed_bytes = (@bit_offset.to_i64 + @length.to_i64 + 7_i64) >> 3
      if needed_bytes > @buffer.byte_length
        raise IndexOutOfBoundsError.new(
          "ValidityBitmap requires #{needed_bytes} bytes (bit_offset=#{@bit_offset}, length=#{@length}), " \
          "but buffer has #{@buffer.byte_length} bytes"
        )
      end
      if nc = null_count
        if nc < 0 || nc > @length
          raise ArgumentError.new("Invalid ValidityBitmap null_count #{nc} for length #{@length}")
        end
        @null_count = Atomic(Int32).new(nc)
      else
        @null_count = Atomic(Int32).new(-1)
      end
    end

    # Returns `true` if the bit at `index` is set (valid).
    @[AlwaysInline]
    def valid?(index : Int32) : Bool
      bit_idx = @bit_offset.to_i64 + index.to_i64
      ((@buffer.data_ptr[bit_idx >> 3] >> (bit_idx & 7_i64)) & 1_u8) != 0_u8
    end

    # Returns `true` if the bit at `index` is unset (null).
    @[AlwaysInline]
    def null?(index : Int32) : Bool
      !valid?(index)
    end

    # Counts set (`1`) bits using hardware `UInt64#popcount`.
    def valid_count : Int32
      @length - null_count
    end

    # Thread-safe lazy null count computation.
    def null_count : Int32
      cached = @null_count.get(:relaxed)
      return cached if cached >= 0
      nc = @length - count_set_bits(@buffer.data_ptr, @buffer.byte_length, @bit_offset, @length)
      @null_count.set(nc, :relaxed)
      nc
    ensure
      Arrow.keep_alive(self)
    end

    # Raises `ValidationError` unless the null count given at construction (e.g. one read
    # from a file) matches the bits.
    def validate! : Nil
      claimed = null_count
      actual = @length - count_set_bits(@buffer.data_ptr, @buffer.byte_length, @bit_offset, @length)
      return if claimed == actual
      raise ValidationError.new("ValidityBitmap claims #{claimed} nulls but has #{actual}")
    ensure
      Arrow.keep_alive(self)
    end

    # Returns `true` if every bit in this bitmap is valid (zero nulls).
    def all_valid? : Bool
      null_count == 0
    end

    # Returns `true` if every bit in this bitmap is null.
    def all_null? : Bool
      null_count == @length
    end

    # Zero-copy bit-level slice.
    def slice(offset : Int32, len : Int32) : ValidityBitmap
      if offset < 0 || len < 0 || offset.to_i64 + len.to_i64 > @length.to_i64
        raise IndexOutOfBoundsError.new(
          "ValidityBitmap slice [#{offset}, #{offset.to_i64 + len.to_i64}) out of bounds for length #{@length}"
        )
      end
      new_bit_offset = @bit_offset.to_i64 + offset.to_i64
      if new_bit_offset > Int32::MAX
        raise OverflowError.new("ValidityBitmap bit_offset #{new_bit_offset} exceeds Int32::MAX")
      end
      ret_buf = @buffer.retain
      begin
        ValidityBitmap.new(ret_buf, new_bit_offset.to_i32, len)
      rescue ex
        ret_buf.release
        raise ex
      end
    end

    # Retains the underlying buffer and returns a new `ValidityBitmap` handle.
    def retain : ValidityBitmap
      cached = @null_count.get(:relaxed)
      ret_buf = @buffer.retain
      begin
        ValidityBitmap.new(ret_buf, @bit_offset, @length, cached >= 0 ? cached : nil)
      rescue ex
        ret_buf.release
        raise ex
      end
    end

    # Releases this bitmap's reference to its backing `AlignedBuffer`.
    def release : Nil
      @buffer.release
    end

    # Word-wise bitwise AND of two equal-length bitmaps (word-accelerated for any bit_offset).
    def bitwise_and(other : ValidityBitmap, pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      raise ArgumentError.new("Bitmap length mismatch: #{@length} vs #{other.length}") unless @length == other.length

      words = ValidityBitmap.words_for_bits(@length)
      a_ptr = @buffer.data_ptr
      b_ptr = other.buffer.data_ptr
      out_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: false)
      out_words = out_buf.as_ptr(UInt64)

      if words > 0
        a_len = @buffer.byte_length
        b_len = other.buffer.byte_length
        full_words = @length >> 6

        if @bit_offset == 0 && other.bit_offset == 0 &&
           a_len >= full_words.to_i64 * 8_i64 && b_len >= full_words.to_i64 * 8_i64 &&
           (a_ptr.address & 7_u64) == 0_u64 && (b_ptr.address & 7_u64) == 0_u64
          a_words = @buffer.as_ptr(UInt64)
          b_words = other.buffer.as_ptr(UInt64)
          w = 0
          while w < full_words
            out_words[w] = a_words[w] & b_words[w]
            w &+= 1
          end
          if full_words < words
            bit_pos = full_words.to_i64 << 6
            out_words[full_words] = ValidityBitmap.read_word_at(a_ptr, a_len, bit_pos) &
                                    ValidityBitmap.read_word_at(b_ptr, b_len, bit_pos)
          end
        else
          a_off = @bit_offset.to_i64
          b_off = other.bit_offset.to_i64
          w = 0
          while w < words
            bit_off = w.to_i64 << 6
            out_words[w] = ValidityBitmap.read_word_at(a_ptr, a_len, a_off + bit_off) &
                           ValidityBitmap.read_word_at(b_ptr, b_len, b_off + bit_off)
            w &+= 1
          end
        end
        mask_trailing_bits(out_words, @length)
      end

      ValidityBitmap.new(out_buf, 0, @length)
    ensure
      Arrow.keep_alive(self, other)
    end

    # Word-wise bitwise OR of two equal-length bitmaps (word-accelerated for any bit_offset).
    def bitwise_or(other : ValidityBitmap, pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      raise ArgumentError.new("Bitmap length mismatch: #{@length} vs #{other.length}") unless @length == other.length

      words = ValidityBitmap.words_for_bits(@length)
      a_ptr = @buffer.data_ptr
      b_ptr = other.buffer.data_ptr
      out_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: false)
      out_words = out_buf.as_ptr(UInt64)

      if words > 0
        a_len = @buffer.byte_length
        b_len = other.buffer.byte_length
        full_words = @length >> 6

        if @bit_offset == 0 && other.bit_offset == 0 &&
           a_len >= full_words.to_i64 * 8_i64 && b_len >= full_words.to_i64 * 8_i64 &&
           (a_ptr.address & 7_u64) == 0_u64 && (b_ptr.address & 7_u64) == 0_u64
          a_words = @buffer.as_ptr(UInt64)
          b_words = other.buffer.as_ptr(UInt64)
          w = 0
          while w < full_words
            out_words[w] = a_words[w] | b_words[w]
            w &+= 1
          end
          if full_words < words
            bit_pos = full_words.to_i64 << 6
            out_words[full_words] = ValidityBitmap.read_word_at(a_ptr, a_len, bit_pos) |
                                    ValidityBitmap.read_word_at(b_ptr, b_len, bit_pos)
          end
        else
          a_off = @bit_offset.to_i64
          b_off = other.bit_offset.to_i64
          w = 0
          while w < words
            bit_off = w.to_i64 << 6
            out_words[w] = ValidityBitmap.read_word_at(a_ptr, a_len, a_off + bit_off) |
                           ValidityBitmap.read_word_at(b_ptr, b_len, b_off + bit_off)
            w &+= 1
          end
        end
        mask_trailing_bits(out_words, @length)
      end

      ValidityBitmap.new(out_buf, 0, @length)
    ensure
      Arrow.keep_alive(self, other)
    end

    # Word-wise bitwise NOT of this bitmap (word-accelerated for any bit_offset).
    def bitwise_not(pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      words = ValidityBitmap.words_for_bits(@length)
      a_ptr = @buffer.data_ptr
      out_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: false)
      out_words = out_buf.as_ptr(UInt64)

      if words > 0
        a_len = @buffer.byte_length
        full_words = @length >> 6

        if @bit_offset == 0 && a_len >= full_words.to_i64 * 8_i64 && (a_ptr.address & 7_u64) == 0_u64
          a_words = @buffer.as_ptr(UInt64)
          w = 0
          while w < full_words
            out_words[w] = ~a_words[w]
            w &+= 1
          end
          if full_words < words
            bit_pos = full_words.to_i64 << 6
            out_words[full_words] = ~ValidityBitmap.read_word_at(a_ptr, a_len, bit_pos)
          end
        else
          a_off = @bit_offset.to_i64
          w = 0
          while w < words
            bit_off = w.to_i64 << 6
            out_words[w] = ~ValidityBitmap.read_word_at(a_ptr, a_len, a_off + bit_off)
            w &+= 1
          end
        end
        mask_trailing_bits(out_words, @length)
      end

      ValidityBitmap.new(out_buf, 0, @length)
    ensure
      Arrow.keep_alive(self)
    end

    # Combines two optional validity bitmaps (nil means "all valid").
    def self.combine(
      a : ValidityBitmap?,
      b : ValidityBitmap?,
      pool : MemoryPool = MemoryPool.default,
    ) : ValidityBitmap?
      if a && b
        a.bitwise_and(b, pool)
      elsif a
        a.retain
      elsif b
        b.retain
      else
        nil
      end
    end

    # Scatters `non_null_count` dense values at `ptr[0, non_null_count]` backwards
    # in-place into `ptr[0, length]` according to set bits in `self`, filling null
    # slots with `zero_val`.
    def scatter_dense_in_place(
      ptr : Pointer(T),
      length : Int32,
      non_null_count : Int32,
      zero_val : T = T.zero,
    ) : Nil forall T
      if length < 0 || length > @length
        raise IndexOutOfBoundsError.new(
          "scatter_dense_in_place length #{length} out of bounds for ValidityBitmap length #{@length}"
        )
      end
      if non_null_count < 0 || non_null_count > length
        raise ArgumentError.new(
          "scatter_dense_in_place non_null_count #{non_null_count} out of range 0..#{length}"
        )
      end
      return if length == 0

      # Values are moved by walking backwards from `non_null_count`: a wrong count would
      # read outside the dense prefix, so it is checked against the bits themselves.
      set_bits = count_set_bits(@buffer.data_ptr, @buffer.byte_length, @bit_offset, length)
      if set_bits != non_null_count
        raise ArgumentError.new(
          "scatter_dense_in_place non_null_count #{non_null_count} does not match #{set_bits} set bits"
        )
      end

      if non_null_count == 0
        fill_range(ptr, 0, length, zero_val)
        return
      end
      return if non_null_count == length

      full_words = length >> 6
      rem = length & 63
      v_ptr = @buffer.data_ptr
      v_byte_len = @buffer.byte_length
      bit_off = @bit_offset.to_i64
      src = non_null_count

      if rem > 0
        base = full_words << 6
        word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + base.to_i64)
        mask = (1_u64 << rem) - 1_u64
        word &= mask
        if word == 0_u64
          fill_range(ptr, base, rem, zero_val)
        elsif word == mask
          src &-= rem
          if base != src
            Intrinsics.memmove((ptr + base).as(Void*), (ptr + src).as(Void*), (rem.to_i64 * sizeof(T).to_i64).to_u64, false)
          end
        else
          b = rem - 1
          while b >= 0
            if ((word >> b) & 1_u64) != 0_u64
              src &-= 1
              ptr[base + b] = ptr[src]
            else
              ptr[base + b] = zero_val
            end
            b &-= 1
          end
        end
      end

      return if full_words == 0

      if @bit_offset == 0 && v_byte_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
        v_words = @buffer.as_ptr(UInt64)
        w = full_words - 1
        while w >= 0
          base = w << 6
          word = v_words[w]
          if word == UInt64::MAX
            src &-= 64
            if base != src
              Intrinsics.memmove((ptr + base).as(Void*), (ptr + src).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64, false)
            end
          elsif word == 0_u64
            fill_range(ptr, base, 64, zero_val)
          else
            b = 63
            while b >= 0
              if ((word >> b) & 1_u64) != 0_u64
                src &-= 1
                ptr[base + b] = ptr[src]
              else
                ptr[base + b] = zero_val
              end
              b &-= 1
            end
          end
          w &-= 1
        end
      else
        w = full_words - 1
        while w >= 0
          base = w << 6
          word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + base.to_i64)
          if word == UInt64::MAX
            src &-= 64
            if base != src
              Intrinsics.memmove((ptr + base).as(Void*), (ptr + src).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64, false)
            end
          elsif word == 0_u64
            fill_range(ptr, base, 64, zero_val)
          else
            b = 63
            while b >= 0
              if ((word >> b) & 1_u64) != 0_u64
                src &-= 1
                ptr[base + b] = ptr[src]
              else
                ptr[base + b] = zero_val
              end
              b &-= 1
            end
          end
          w &-= 1
        end
      end
    ensure
      Arrow.keep_alive(self)
    end

    # Scatters dense values from `src` forward into `dst[0, length]` according to
    # set bits in `self`, filling null slots with `zero_val`.
    def scatter_dense_from(
      dst : Pointer(T),
      src : Pointer(T),
      length : Int32,
      zero_val : T = T.zero,
    ) : Nil forall T
      if length < 0 || length > @length
        raise IndexOutOfBoundsError.new(
          "scatter_dense_from length #{length} out of bounds for ValidityBitmap length #{@length}"
        )
      end
      return if length == 0

      full_words = length >> 6
      rem = length & 63
      v_ptr = @buffer.data_ptr
      v_byte_len = @buffer.byte_length
      bit_off = @bit_offset.to_i64
      src_idx = 0
      row = 0

      if full_words > 0
        if @bit_offset == 0 && v_byte_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
          v_words = @buffer.as_ptr(UInt64)
          w = 0
          while w < full_words
            word = v_words[w]
            if word == UInt64::MAX
              Intrinsics.memcpy((dst + row).as(Void*), (src + src_idx).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64, false)
              src_idx &+= 64
              row &+= 64
            elsif word == 0_u64
              fill_range(dst, row, 64, zero_val)
              row &+= 64
            else
              64.times do
                if (word & 1_u64) != 0_u64
                  dst[row] = src[src_idx]
                  src_idx &+= 1
                else
                  dst[row] = zero_val
                end
                word >>= 1
                row &+= 1
              end
            end
            w &+= 1
          end
        else
          w = 0
          while w < full_words
            word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + (w.to_i64 << 6))
            if word == UInt64::MAX
              Intrinsics.memcpy((dst + row).as(Void*), (src + src_idx).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64, false)
              src_idx &+= 64
              row &+= 64
            elsif word == 0_u64
              fill_range(dst, row, 64, zero_val)
              row &+= 64
            else
              64.times do
                if (word & 1_u64) != 0_u64
                  dst[row] = src[src_idx]
                  src_idx &+= 1
                else
                  dst[row] = zero_val
                end
                word >>= 1
                row &+= 1
              end
            end
            w &+= 1
          end
        end
      end

      if rem > 0
        word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + (full_words.to_i64 << 6))
        mask = (1_u64 << rem) - 1_u64
        word &= mask
        if word == mask
          Intrinsics.memcpy((dst + row).as(Void*), (src + src_idx).as(Void*), (rem.to_i64 * sizeof(T).to_i64).to_u64, false)
        elsif word == 0_u64
          fill_range(dst, row, rem, zero_val)
        else
          rem.times do
            if (word & 1_u64) != 0_u64
              dst[row] = src[src_idx]
              src_idx &+= 1
            else
              dst[row] = zero_val
            end
            word >>= 1
            row &+= 1
          end
        end
      end
    ensure
      Arrow.keep_alive(self)
    end

    # Gathers dictionary entries `dict[indices[k]]` into `dst[0, length]` according
    # to set bits in `self` (where `indices` holds one dense index per valid slot),
    # filling null slots with `zero_val`.
    def gather_with_validity(
      dst : Pointer(T),
      dict : Pointer(T),
      indices : Pointer(UInt32) | Pointer(Int32),
      length : Int32,
      zero_val : T = T.zero,
    ) : Nil forall T
      if length < 0 || length > @length
        raise IndexOutOfBoundsError.new(
          "gather_with_validity length #{length} out of bounds for ValidityBitmap length #{@length}"
        )
      end
      return if length == 0

      case indices
      when Pointer(UInt32)
        gather_with_validity_typed(dst, dict, indices, length, zero_val)
      when Pointer(Int32)
        gather_with_validity_typed(dst, dict, indices, length, zero_val)
      end
    end

    # Typed implementation of `#gather_with_validity` parameterized over the index type `I`.
    private def gather_with_validity_typed(
      dst : Pointer(T),
      dict : Pointer(T),
      indices : Pointer(I),
      length : Int32,
      zero_val : T,
    ) : Nil forall T, I
      full_words = length >> 6
      rem = length & 63
      v_ptr = @buffer.data_ptr
      v_byte_len = @buffer.byte_length
      bit_off = @bit_offset.to_i64
      idx_pos = 0
      row = 0

      if full_words > 0
        if (@bit_offset & 7) == 0
          base_ptr = v_ptr + (@bit_offset >> 3)
          word_aligned = (base_ptr.address & 7_u64) == 0_u64
          w = 0
          while w < full_words
            word = if word_aligned
                     base_ptr.as(Pointer(UInt64))[w]
                   else
                     tmp = 0_u64
                     Intrinsics.memcpy(pointerof(tmp).as(Void*), (base_ptr + (w.to_i64 << 3)).as(Void*), 8_u64, false)
                     tmp
                   end
            if word == UInt64::MAX
              k = 0
              while k < 64
                dst[row + k] = dict[indices[idx_pos + k]]
                k &+= 1
              end
              idx_pos &+= 64
              row &+= 64
            elsif word == 0_u64
              fill_range(dst, row, 64, zero_val)
              row &+= 64
            else
              64.times do
                if (word & 1_u64) != 0_u64
                  dst[row] = dict[indices[idx_pos]]
                  idx_pos &+= 1
                else
                  dst[row] = zero_val
                end
                word >>= 1
                row &+= 1
              end
            end
            w &+= 1
          end
        else
          w = 0
          while w < full_words
            word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + (w.to_i64 << 6))
            if word == UInt64::MAX
              k = 0
              while k < 64
                dst[row + k] = dict[indices[idx_pos + k]]
                k &+= 1
              end
              idx_pos &+= 64
              row &+= 64
            elsif word == 0_u64
              fill_range(dst, row, 64, zero_val)
              row &+= 64
            else
              64.times do
                if (word & 1_u64) != 0_u64
                  dst[row] = dict[indices[idx_pos]]
                  idx_pos &+= 1
                else
                  dst[row] = zero_val
                end
                word >>= 1
                row &+= 1
              end
            end
            w &+= 1
          end
        end
      end

      if rem > 0
        word = ValidityBitmap.read_word_at(v_ptr, v_byte_len, bit_off + (full_words.to_i64 << 6))
        mask = (1_u64 << rem) - 1_u64
        word &= mask
        if word == mask
          k = 0
          while k < rem
            dst[row + k] = dict[indices[idx_pos + k]]
            k &+= 1
          end
        elsif word == 0_u64
          fill_range(dst, row, rem, zero_val)
        else
          rem.times do
            if (word & 1_u64) != 0_u64
              dst[row] = dict[indices[idx_pos]]
              idx_pos &+= 1
            else
              dst[row] = zero_val
            end
            word >>= 1
            row &+= 1
          end
        end
      end
    ensure
      Arrow.keep_alive(self)
    end

    # Fills `ptr[start_idx, count]` with `val`.
    @[AlwaysInline]
    private def fill_range(ptr : Pointer(T), start_idx : Int32, count : Int32, val : T) : Nil forall T
      i = 0
      while i < count
        ptr[start_idx + i] = val
        i &+= 1
      end
    end

    # Zeroes padding bits beyond `length` in the final 64-bit word of `words`.
    private def mask_trailing_bits(words : Pointer(UInt64), length : Int32) : Nil
      rem = length & 63
      if rem > 0
        last_idx = length >> 6
        words[last_idx] &= (1_u64 << rem) - 1_u64
      end
    end

    # Counts set (`1`) bits in `ptr[0...byte_len]` over `[bit_offset, bit_offset + length)`.
    private def count_set_bits(ptr : Pointer(UInt8), byte_len : Int64, bit_offset : Int32, length : Int32) : Int32
      return 0 if length == 0

      if (bit_offset & 63) == 0 && (ptr.address & 7_u64) == 0_u64
        base_byte = (bit_offset >> 3).to_i64
        word_ptr = (ptr + base_byte).as(Pointer(UInt64))
        full_words = length >> 6
        rem = length & 63
        total = 0_u64
        w = 0
        while w < full_words
          total &+= word_ptr[w].popcount
          w &+= 1
        end
        if rem > 0
          mask = (1_u64 << rem) - 1_u64
          tail_word = if base_byte + (full_words.to_i64 + 1_i64) * 8_i64 <= byte_len
                        word_ptr[full_words]
                      else
                        ValidityBitmap.read_word_at(ptr, byte_len, bit_offset.to_i64 + (full_words.to_i64 << 6))
                      end
          total &+= (tail_word & mask).popcount
        end
        total.to_i32
      else
        # Unaligned start: handle leading bits, then aligned UInt64 words, then trailing bits
        total = 0_u64
        pos = bit_offset.to_i64
        end_pos = bit_offset.to_i64 + length.to_i64

        while pos < end_pos && (pos & 63_i64) != 0_i64
          total &+= 1_u64 if ((ptr[pos >> 3] >> (pos & 7_i64)) & 1_u8) != 0_u8
          pos &+= 1_i64
        end

        remaining = end_pos - pos
        if remaining >= 64_i64
          full_words = (remaining >> 6).to_i32
          if ((ptr + (pos >> 3)).address & 7_u64) == 0_u64
            word_ptr = (ptr + (pos >> 3)).as(Pointer(UInt64))
            w = 0
            while w < full_words
              total &+= word_ptr[w].popcount
              w &+= 1
            end
          else
            w = 0
            while w < full_words
              total &+= ValidityBitmap.read_word_at(ptr, byte_len, pos + (w.to_i64 << 6)).popcount
              w &+= 1
            end
          end
          pos &+= full_words.to_i64 << 6
        end

        while pos < end_pos
          total &+= 1_u64 if ((ptr[pos >> 3] >> (pos & 7_i64)) & 1_u8) != 0_u8
          pos &+= 1_i64
        end
        total.to_i32
      end
    end
  end

  # Mutable builder for bit-packed validity bitmaps.
  # Stays lazy (allocates nothing) until the first null is appended, so
  # all-valid columns pay zero bitmap overhead.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # builder = Arrow::ValidityBitmapBuilder.new(4, pool: pool)
  # builder.append(true)
  # builder.append(false)
  # builder.append(true)
  # bm = builder.finish.not_nil!
  # bm.null_count # => 1
  # bm.release
  # ```
  class ValidityBitmapBuilder
    # Total number of bits appended so far.
    getter length : Int32 = 0
    # Number of null (`0`) bits appended so far.
    getter null_count : Int32 = 0
    # Backing `MemoryPool` used once a bitmap buffer is materialized.
    getter pool : MemoryPool

    @buffer : AlignedBuffer? = nil
    @ptr : Pointer(UInt8) = Pointer(UInt8).null
    @capacity_bits : Int64 = 0_i64

    # Creates a new `ValidityBitmapBuilder` with an optional `initial_capacity` hint in bits.
    def initialize(initial_capacity : Int32 = 0, @pool : MemoryPool = MemoryPool.default)
      raise ArgumentError.new("Negative ValidityBitmapBuilder initial_capacity: #{initial_capacity}") if initial_capacity < 0
      @capacity_bits = initial_capacity.to_i64
    end

    # Appends a single validity bit (`true` = valid, `false` = null).
    @[AlwaysInline]
    def append(valid : Bool) : Nil
      len = @length
      if valid
        unless @ptr.null?
          grow_bits(len.to_i64 + 1_i64) if len.to_i64 >= @capacity_bits
          @ptr[len >> 3] |= (1_u8 << (len & 7))
        end
        @length = len + 1
      else
        if @ptr.null?
          materialize_bitmap_if_needed(len.to_i64 + 1_i64)
        elsif len.to_i64 >= @capacity_bits
          grow_bits(len.to_i64 + 1_i64)
        end
        # Bit is already 0 from zero-initialization
        @length = len + 1
        @null_count &+= 1
      end
    end

    # Appends `count` consecutive valid (`1`) bits.
    # O(1) zero-allocation when no nulls have been appended; inline word fill / `memset(0xFF)` otherwise.
    def append_valid_run(count : Int32) : Nil
      raise ArgumentError.new("Negative count: #{count}") if count < 0
      return if count == 0

      new_len = @length.to_i64 + count.to_i64
      raise OverflowError.new("ValidityBitmapBuilder length #{new_len} exceeds Int32::MAX") if new_len > Int32::MAX

      unless @ptr.null?
        grow_bits(new_len) if new_len > @capacity_bits
        set_bits_range(@ptr, @length, count)
      end
      @length = new_len.to_i32
    end

    # Appends `count` consecutive null (`0`) bits.
    def append_null_run(count : Int32) : Nil
      raise ArgumentError.new("Negative count: #{count}") if count < 0
      return if count == 0

      new_len = @length.to_i64 + count.to_i64
      raise OverflowError.new("ValidityBitmapBuilder length #{new_len} exceeds Int32::MAX") if new_len > Int32::MAX

      if @ptr.null?
        materialize_bitmap_if_needed(new_len)
      elsif new_len > @capacity_bits
        grow_bits(new_len)
      end
      # Newly allocated bytes are already zero-initialized.
      @length = new_len.to_i32
      @null_count += count
    end

    # Appends all bits from an existing `ValidityBitmap` using 64-bit word blitting
    # (or O(1) / `memset` fast paths for all-valid / all-null bitmaps).
    def append_bitmap(bm : ValidityBitmap) : Nil
      count = bm.length
      return if count == 0

      bm_nulls = bm.null_count
      if bm_nulls == 0
        append_valid_run(count)
        return
      elsif bm_nulls == count
        append_null_run(count)
        return
      end

      new_len = @length.to_i64 + count.to_i64
      raise OverflowError.new("ValidityBitmapBuilder length #{new_len} exceeds Int32::MAX") if new_len > Int32::MAX

      materialize_bitmap_if_needed(new_len)
      ensure_capacity(new_len)

      dst_buf = @buffer.not_nil!
      dst_ptr = dst_buf.data_ptr
      dst_byte_len = dst_buf.byte_length
      src_ptr = bm.buffer.data_ptr
      src_byte_len = bm.buffer.byte_length

      dst_bit = @length.to_i64
      src_bit = bm.bit_offset.to_i64
      remaining = count

      while remaining > 0
        take = remaining < 64 ? remaining : 64
        word = ValidityBitmap.read_word_at(src_ptr, src_byte_len, src_bit)
        word &= (1_u64 << take) - 1_u64 if take < 64

        dst_byte = dst_bit >> 3
        dst_shift = (dst_bit & 7_i64).to_i32

        if dst_shift == 0 && dst_byte + 8_i64 <= dst_byte_len
          cur = 0_u64
          Intrinsics.memcpy(pointerof(cur).as(Void*), (dst_ptr + dst_byte).as(Void*), 8_u64, false)
          cur |= word
          Intrinsics.memcpy((dst_ptr + dst_byte).as(Void*), pointerof(cur).as(Void*), 8_u64, false)
        elsif dst_shift != 0 && dst_byte + 9_i64 <= dst_byte_len
          cur = 0_u64
          Intrinsics.memcpy(pointerof(cur).as(Void*), (dst_ptr + dst_byte).as(Void*), 8_u64, false)
          cur |= (word << dst_shift)
          Intrinsics.memcpy((dst_ptr + dst_byte).as(Void*), pointerof(cur).as(Void*), 8_u64, false)
          dst_ptr[dst_byte + 8_i64] |= (word >> (64 - dst_shift)).to_u8
        else
          lo_shifted = word << dst_shift
          hi_shifted = dst_shift == 0 ? 0_u64 : (word >> (64 - dst_shift))
          bytes_to_write = (dst_shift + take + 7) >> 3
          bytes_to_write.times do |bi|
            byte_val = bi < 8 ? ((lo_shifted >> (bi << 3)) & 0xFF_u64).to_u8 : (hi_shifted & 0xFF_u64).to_u8
            dst_ptr[dst_byte + bi] |= byte_val
          end
        end

        dst_bit += take.to_i64
        src_bit += take.to_i64
        remaining -= take
      end

      @length = new_len.to_i32
      @null_count += bm_nulls
    ensure
      Arrow.keep_alive(bm)
    end

    # Returns `nil` when all appended rows were valid (zero overhead!).
    def finish : ValidityBitmap?
      buf = @buffer
      len = @length
      nc = @null_count
      @buffer = nil
      @ptr = Pointer(UInt8).null
      @length = 0
      @null_count = 0
      @capacity_bits = 0_i64

      return nil unless buf
      if nc == 0
        buf.release
        return nil
      end
      begin
        ValidityBitmap.new(buf, 0, len, nc)
      rescue ex
        buf.release
        raise ex
      end
    end

    # Releases any allocated bitmap buffer and resets this builder to empty.
    def release : Nil
      if buf = @buffer
        @buffer = nil
        buf.release
      end
      @ptr = Pointer(UInt8).null
      @length = 0
      @null_count = 0
      @capacity_bits = 0_i64
    end

    # Sets `count` consecutive bits starting at `start_bit` in `ptr` to `1`.
    @[AlwaysInline]
    private def set_bits_range(ptr : Pointer(UInt8), start_bit : Int32, count : Int32) : Nil
      return if count <= 0
      start_i = start_bit.to_i64
      end_i = start_i + count.to_i64
      first_byte = start_i >> 3
      last_byte = (end_i - 1_i64) >> 3

      if first_byte == last_byte
        mask = (((1_u32 << count) - 1_u32) << (start_i & 7_i64)).to_u8
        ptr[first_byte] |= mask
        return
      end

      lead_shift = (start_i & 7_i64).to_i32
      mid_start = first_byte
      if lead_shift != 0
        ptr[first_byte] |= (0xFF_u32 << lead_shift).to_u8!
        mid_start += 1_i64
      end

      trail_bits = (end_i & 7_i64).to_i32
      mid_end = trail_bits == 0 ? last_byte + 1_i64 : last_byte

      mid_len = mid_end - mid_start
      if mid_len > 0
        if mid_len <= 64
          p = ptr + mid_start
          all_ones = 0xFFFF_FFFF_FFFF_FFFF_u64
          if mid_len >= 8
            end_p = p + mid_len
            while p <= end_p - 8
              Intrinsics.memcpy(p.as(Void*), pointerof(all_ones).as(Void*), 8_u64, false)
              p += 8
            end
            Intrinsics.memcpy((end_p - 8).as(Void*), pointerof(all_ones).as(Void*), 8_u64, false)
          elsif mid_len >= 4
            ones32 = 0xFFFF_FFFF_u32
            Intrinsics.memcpy(p.as(Void*), pointerof(ones32).as(Void*), 4_u64, false)
            Intrinsics.memcpy((p + mid_len - 4).as(Void*), pointerof(ones32).as(Void*), 4_u64, false)
          else
            i = 0_i64
            while i < mid_len
              p[i] = 0xFF_u8
              i &+= 1
            end
          end
        else
          AlignedLibC.memset((ptr + mid_start).as(Void*), 0xFF, mid_len.to_u64)
        end
      end

      if trail_bits != 0
        ptr[last_byte] |= ((1_u8 << trail_bits) - 1_u8)
      end
    end

    # Lazily allocates the backing bitmap buffer on the first null and backfills prior bits as valid (`1`).
    @[NoInline]
    private def materialize_bitmap_if_needed(target_bits : Int64) : Nil
      return unless @ptr.null?

      cap_bits = Math.max(Math.max(@capacity_bits, target_bits), 64_i64)
      words = (cap_bits + 63_i64) >> 6
      byte_len = words * 8_i64
      buf = AlignedBuffer.allocate(byte_len, pool: @pool, zero: true)
      p = buf.data_ptr
      # Mark all previously appended bits (0...@length) as valid (1)
      if @length > 0
        full_bytes = @length >> 3
        AlignedLibC.memset(p.as(Void*), 0xFF, full_bytes.to_u64) if full_bytes > 0
        rem = @length & 7
        p[full_bytes] = ((1_u8 << rem) - 1_u8) if rem > 0
      end
      @buffer = buf
      @ptr = p
      @capacity_bits = byte_len * 8_i64
    end

    # Reallocates the backing bitmap buffer to hold at least `needed_bits` bits.
    @[NoInline]
    private def grow_bits(needed_bits : Int64) : Nil
      new_bits = Math.max(Math.max(@capacity_bits * 2_i64, needed_bits), 64_i64)
      new_words = (new_bits + 63_i64) >> 6
      new_bytes = new_words * 8_i64
      new_buf = AlignedBuffer.allocate(new_bytes, pool: @pool, zero: true)
      new_ptr = new_buf.data_ptr
      if old = @buffer
        old_bytes = (@length.to_i64 + 7_i64) >> 3
        if old_bytes > 0
          AlignedLibC.memcpy(new_ptr.as(Void*), old.data_ptr.as(Void*), old_bytes.to_u64)
        end
        old.release
      end
      @buffer = new_buf
      @ptr = new_ptr
      @capacity_bits = new_bytes * 8_i64
    end

    # Ensures the materialized bitmap buffer can store at least `needed_bits` bits.
    private def ensure_capacity(needed_bits : Int64) : Nil
      grow_bits(needed_bits) if needed_bits > @capacity_bits
    end
  end
end
