require "./spec_helper"

private def oracle_bits(rng : Random, size : Int32) : Array(Bool)
  density = [0.0, 0.05, 0.5, 0.95, 1.0].sample(rng)
  Array(Bool).new(size) { rng.rand < density }
end

# Bitmap over a buffer that is byte-unaligned, exactly sized, and surrounded by random noise bits.
private def noisy_bitmap(rng : Random, bits : Array(Bool), pool : Arrow::MemoryPool) : Arrow::ValidityBitmap
  bit_off = rng.rand(130)
  byte_off = rng.rand(9)
  buf = Arrow::AlignedBuffer.allocate(byte_off + (bit_off + bits.size + 7) // 8, pool: pool)
  buf.byte_length.times { |i| buf.data_ptr[i] = rng.rand(256).to_u8 }
  view = buf.slice(byte_off, buf.byte_length - byte_off)
  buf.release
  bits.each_with_index do |bit, i|
    pos = bit_off + i
    mask = 1_u8 << (pos & 7)
    view.data_ptr[pos >> 3] = bit ? view.data_ptr[pos >> 3] | mask : view.data_ptr[pos >> 3] & ~mask
  end
  Arrow::ValidityBitmap.new(view, bit_off, bits.size)
end

private def expect_bits(bm : Arrow::ValidityBitmap, expected : Array(Bool)) : Nil
  Array(Bool).new(bm.length) { |i| bm.valid?(i) }.should eq(expected)
  bm.null_count.should eq(expected.count(false))
end

describe Arrow::AlignedBuffer do
  it "raises IndexOutOfBoundsError instead of OverflowError for ranges whose end overflows Int64" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.allocate(100, pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { buf.slice(5, Int64::MAX) }
      expect_raises(Arrow::IndexOutOfBoundsError) { Arrow::AlignedBuffer.new(buf.allocation, 5, Int64::MAX) }
      buf.release
    end
  end
end

describe "self-aliasing appends" do
  it "TypedBufferBuilder#append_slice copies its own elements correctly when growth reallocates" do
    # No slab cache, so the outgrown allocation really is returned to the OS.
    pool = Arrow::MemoryPool.new(max_cache_bytes: 0_i64)
    builder = Arrow::TypedBufferBuilder(Int64).new(8, pool: pool)
    8.times { |i| builder << i.to_i64 }
    builder.append_slice(builder.as_slice[2, 6])
    builder.as_slice.to_a.should eq((0_i64..7_i64).to_a + (2_i64..7_i64).to_a)
    builder.release
    pool.used_bytes.should eq(0_i64)
  end

  it "BufferBuilder#append copies its own bytes correctly when growth reallocates" do
    pool = Arrow::MemoryPool.new(max_cache_bytes: 0_i64)
    builder = Arrow::BufferBuilder.new(64, pool: pool)
    builder.append(Bytes.new(64) { |i| i.to_u8 })
    builder.append(Bytes.new(builder.data_ptr + 10, 54))
    Bytes.new(builder.data_ptr, builder.size).to_a.should eq((0_u8..63_u8).to_a + (10_u8..63_u8).to_a)
    builder.release
    pool.used_bytes.should eq(0_i64)
  end
end

describe Arrow::ValidityBitmap do
  it "matches a naive oracle for and/or/not/slice/append_bitmap at random offsets and noisy buffers" do
    rng = Random.new(20_251_225)
    with_checked_pool do |pool|
      [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200, 517].each do |size|
        8.times do
          a = oracle_bits(rng, size)
          b = oracle_bits(rng, size)
          bm_a = noisy_bitmap(rng, a, pool)
          bm_b = noisy_bitmap(rng, b, pool)
          expect_bits(bm_a, a)

          both = bm_a.bitwise_and(bm_b, pool)
          expect_bits(both, a.zip(b).map { |x, y| x && y })
          either = bm_a.bitwise_or(bm_b, pool)
          expect_bits(either, a.zip(b).map { |x, y| x || y })
          inverted = bm_a.bitwise_not(pool)
          expect_bits(inverted, a.map { |x| !x })

          off = rng.rand(size + 1)
          len = rng.rand(size - off + 1)
          part = bm_a.slice(off, len)
          expect_bits(part, a[off, len])

          builder = Arrow::ValidityBitmapBuilder.new(0, pool: pool)
          lead = rng.rand(70)
          builder.append_valid_run(lead)
          builder.append_bitmap(bm_a)
          builder.append(false)
          builder.append_bitmap(part)
          joined = builder.finish.not_nil!
          expect_bits(joined, Array.new(lead, true) + a + [false] + a[off, len])

          {bm_a, bm_b, both, either, inverted, part, joined}.each(&.release)
        end
      end
    end
  end

  it "raises OverflowError instead of wrapping ValidityBitmapBuilder#length past Int32::MAX" do
    builder = Arrow::ValidityBitmapBuilder.new
    builder.append_valid_run(Int32::MAX)
    expect_raises(OverflowError) { builder.append(true) }
    builder.length.should eq(Int32::MAX)
    builder.release
  end
end

describe Arrow::BytesUtil do
  it "spreads low hash bits for inline string views differing only in trailing bytes" do
    # 4096 keys into 4096 buckets: Poisson(1), so a bucket of 16+ means structural clustering.
    {"%04d", "%08d", "user%08d"}.each do |format|
      buckets = Array(Int32).new(4096, 0)
      4096.times do |i|
        slot = StaticArray(UInt8, 16).new(0_u8)
        text = format % i
        slot.to_unsafe.as(Pointer(Int32)).value = text.bytesize
        (slot.to_unsafe + 4).copy_from(text.to_unsafe, text.bytesize)
        words = slot.to_unsafe.as(Pointer(UInt64))
        hash = Arrow::BytesUtil.fast_hash_words(words[0], words[1])
        hash.should_not eq(0_u64)
        buckets[hash & 4095] += 1
      end
      buckets.max.should be < 16
    end
  end
end
