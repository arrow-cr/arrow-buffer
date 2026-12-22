require "./aligned_buffer"

module Arrow
  # Arrow-compatible LSB-first bit-packed validity bitmap (`1` = valid, `0` = null).
  #
  # Supports zero-copy slicing at arbitrary bit offsets and word-wise (`UInt64`)
  # bitwise combination & hardware popcount.
  class ValidityBitmap
    getter buffer : AlignedBuffer
    getter bit_offset : Int32
    getter length : Int32

    @null_count : Int32?

    def self.bytes_for_bits(bit_count : Int32) : Int32
      (bit_count + 7) >> 3
    end

    def self.words_for_bits(bit_count : Int32) : Int32
      (bit_count + 63) >> 6
    end

    # Allocates a bitmap with all bits set (`1` = valid) or unset (`0` = null).
    def self.new_filled(
      length : Int32,
      valid : Bool,
      pool : MemoryPool = MemoryPool.default,
    ) : ValidityBitmap
      # Allocate in 8-byte (UInt64) multiples so word-wise loops never read out of bounds.
      byte_len = words_for_bits(length) * 8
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

    def self.from_bools(
      values : Enumerable(Bool),
      pool : MemoryPool = MemoryPool.default,
    ) : ValidityBitmap
      arr = values.is_a?(Array(Bool)) ? values : values.to_a
      length = arr.size
      byte_len = words_for_bits(length) * 8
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

    def initialize(
      @buffer : AlignedBuffer,
      @bit_offset : Int32,
      @length : Int32,
      @null_count : Int32? = nil,
    )
    end

    @[AlwaysInline]
    def valid?(index : Int32) : Bool
      bit_idx = @bit_offset + index
      ((@buffer.data_ptr[bit_idx >> 3] >> (bit_idx & 7)) & 1_u8) != 0_u8
    end

    @[AlwaysInline]
    def null?(index : Int32) : Bool
      !valid?(index)
    end

    # Counts set (`1`) bits using hardware `UInt64#popcount`.
    def valid_count : Int32
      if nc = @null_count
        return @length - nc
      end
      count = count_set_bits(@buffer.data_ptr, @bit_offset, @length)
      @null_count = @length - count
      count
    end

    def null_count : Int32
      @null_count ||= (@length - count_set_bits(@buffer.data_ptr, @bit_offset, @length))
    end

    def all_valid? : Bool
      null_count == 0
    end

    def all_null? : Bool
      null_count == @length
    end

    # Zero-copy bit-level slice.
    def slice(offset : Int32, len : Int32) : ValidityBitmap
      if offset < 0 || len < 0 || offset + len > @length
        raise IndexOutOfBoundsError.new(
          "ValidityBitmap slice [#{offset}, #{offset + len}) out of bounds for length #{@length}"
        )
      end
      ValidityBitmap.new(@buffer.retain, @bit_offset + offset, len)
    end

    def retain : ValidityBitmap
      ValidityBitmap.new(@buffer.retain, @bit_offset, @length, @null_count)
    end

    def release : Nil
      @buffer.release
    end

    # Word-wise bitwise AND of two equal-length bitmaps.
    def bitwise_and(other : ValidityBitmap, pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      raise ArgumentError.new("Bitmap length mismatch: #{@length} vs #{other.length}") unless @length == other.length

      words = ValidityBitmap.words_for_bits(@length)
      out_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
      out_words = out_buf.as_ptr(UInt64)

      if @bit_offset == 0 && other.bit_offset == 0
        a_words = @buffer.as_ptr(UInt64)
        b_words = other.buffer.as_ptr(UInt64)
        words.times do |w|
          out_words[w] = a_words[w] & b_words[w]
        end
        mask_trailing_bits(out_words, @length)
      else
        @length.times do |i|
          if valid?(i) && other.valid?(i)
            out_buf.data_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      end

      ValidityBitmap.new(out_buf, 0, @length)
    end

    # Word-wise bitwise OR of two equal-length bitmaps.
    def bitwise_or(other : ValidityBitmap, pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      raise ArgumentError.new("Bitmap length mismatch: #{@length} vs #{other.length}") unless @length == other.length

      words = ValidityBitmap.words_for_bits(@length)
      out_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
      out_words = out_buf.as_ptr(UInt64)

      if @bit_offset == 0 && other.bit_offset == 0
        a_words = @buffer.as_ptr(UInt64)
        b_words = other.buffer.as_ptr(UInt64)
        words.times do |w|
          out_words[w] = a_words[w] | b_words[w]
        end
        mask_trailing_bits(out_words, @length)
      else
        @length.times do |i|
          if valid?(i) || other.valid?(i)
            out_buf.data_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      end

      ValidityBitmap.new(out_buf, 0, @length)
    end

    # Word-wise bitwise NOT of this bitmap.
    def bitwise_not(pool : MemoryPool = MemoryPool.default) : ValidityBitmap
      words = ValidityBitmap.words_for_bits(@length)
      out_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
      out_words = out_buf.as_ptr(UInt64)

      if @bit_offset == 0
        a_words = @buffer.as_ptr(UInt64)
        words.times do |w|
          out_words[w] = ~a_words[w]
        end
        mask_trailing_bits(out_words, @length)
      else
        @length.times do |i|
          unless valid?(i)
            out_buf.data_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      end

      ValidityBitmap.new(out_buf, 0, @length)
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

    private def mask_trailing_bits(words : Pointer(UInt64), length : Int32) : Nil
      rem = length & 63
      if rem > 0
        last_idx = length >> 6
        words[last_idx] &= (1_u64 << rem) - 1_u64
      end
    end

    private def count_set_bits(ptr : Pointer(UInt8), bit_offset : Int32, length : Int32) : Int32
      return 0 if length == 0

      if (bit_offset & 63) == 0
        word_ptr = (ptr + (bit_offset >> 3)).as(Pointer(UInt64))
        full_words = length >> 6
        rem = length & 63
        total = 0
        full_words.times do |w|
          total += word_ptr[w].popcount.to_i32
        end
        if rem > 0
          mask = (1_u64 << rem) - 1_u64
          total += (word_ptr[full_words] & mask).popcount.to_i32
        end
        total
      else
        # Unaligned start: handle leading bits, then aligned UInt64 words, then trailing bits
        total = 0
        pos = bit_offset
        end_pos = bit_offset + length

        while pos < end_pos && (pos & 63) != 0
          total += 1 if ((ptr[pos >> 3] >> (pos & 7)) & 1_u8) != 0_u8
          pos += 1
        end

        remaining = end_pos - pos
        if remaining >= 64
          word_ptr = (ptr + (pos >> 3)).as(Pointer(UInt64))
          full_words = remaining >> 6
          full_words.times do |w|
            total += word_ptr[w].popcount.to_i32
          end
          pos += full_words << 6
        end

        while pos < end_pos
          total += 1 if ((ptr[pos >> 3] >> (pos & 7)) & 1_u8) != 0_u8
          pos += 1
        end
        total
      end
    end
  end

  # Mutable builder for bit-packed validity bitmaps.
  # Stays lazy (allocates nothing) until the first null is appended, so
  # all-valid columns pay zero bitmap overhead.
  class ValidityBitmapBuilder
    getter length : Int32 = 0
    getter null_count : Int32 = 0
    getter pool : MemoryPool

    @buffer : AlignedBuffer?
    @capacity_bits : Int32 = 0

    def initialize(initial_capacity : Int32 = 0, @pool : MemoryPool = MemoryPool.default)
      @capacity_bits = initial_capacity
    end

    @[AlwaysInline]
    def append(valid : Bool) : Nil
      if valid
        if buf = @buffer
          ensure_capacity(@length + 1)
          buf = @buffer.not_nil!
          buf.data_ptr[@length >> 3] |= (1_u8 << (@length & 7))
        end
        @length += 1
      else
        materialize_bitmap_if_needed(@length + 1)
        ensure_capacity(@length + 1)
        # Bit is already 0 from zero-initialization
        @length += 1
        @null_count += 1
      end
    end

    # Returns `nil` when all appended rows were valid (zero overhead!).
    def finish : ValidityBitmap?
      buf = @buffer
      len = @length
      nc = @null_count
      @buffer = nil
      @length = 0
      @null_count = 0
      @capacity_bits = 0

      return nil unless buf
      if nc == 0
        buf.release
        return nil
      end
      ValidityBitmap.new(buf, 0, len, nc)
    end

    def release : Nil
      if buf = @buffer
        @buffer = nil
        buf.release
      end
    end

    private def materialize_bitmap_if_needed(target_bits : Int32) : Nil
      return if @buffer

      cap_bits = Math.max(Math.max(@capacity_bits, target_bits), 64)
      byte_len = ValidityBitmap.words_for_bits(cap_bits) * 8
      buf = AlignedBuffer.allocate(byte_len, pool: @pool, zero: true)
      # Mark all previously appended bits (0...@length) as valid (1)
      if @length > 0
        full_bytes = @length >> 3
        AlignedLibC.memset(buf.data_ptr.as(Void*), 0xFF, full_bytes.to_u64) if full_bytes > 0
        rem = @length & 7
        buf.data_ptr[full_bytes] = ((1_u8 << rem) - 1_u8) if rem > 0
      end
      @buffer = buf
      @capacity_bits = byte_len * 8
    end

    private def ensure_capacity(needed_bits : Int32) : Nil
      return if needed_bits <= @capacity_bits

      new_bits = Math.max(@capacity_bits * 2, needed_bits)
      new_bytes = ValidityBitmap.words_for_bits(new_bits) * 8
      new_buf = AlignedBuffer.allocate(new_bytes, pool: @pool, zero: true)
      if old = @buffer
        old_bytes = ValidityBitmap.bytes_for_bits(@length)
        if old_bytes > 0
          AlignedLibC.memcpy(new_buf.data_ptr.as(Void*), old.data_ptr.as(Void*), old_bytes.to_u64)
        end
        old.release
      end
      @buffer = new_buf
      @capacity_bits = new_bytes * 8
    end
  end
end
