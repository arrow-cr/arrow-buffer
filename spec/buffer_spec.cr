require "./spec_helper"

describe Arrow::MemoryPool do
  it "allocates 64-byte aligned buffers and tracks exact usage" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.allocate(100, pool: pool)
      (buf.data_ptr.address % 64).should eq(0)
      buf.byte_length.should eq(100)
      buf.capacity.should eq(128_i64) # rounded to power-of-2 slab
      pool.used_bytes.should eq(128_i64)
      pool.peak_bytes.should eq(128_i64)
      pool.live_allocations.should eq(1_i64)

      buf.release
      pool.used_bytes.should eq(0_i64)
      pool.live_allocations.should eq(0_i64)
      pool.cached_bytes.should eq(128_i64)
    end
  end

  it "recycles released buffers via slab cache on repeated allocations" do
    with_checked_pool do |pool|
      first = Arrow::AlignedBuffer.allocate(4096, pool: pool)
      first_addr = first.data_ptr.address
      first.release

      second = Arrow::AlignedBuffer.allocate(4096, pool: pool)
      second.data_ptr.address.should eq(first_addr)
      pool.slab_hits.should eq(1_i64)
      second.release
    end
  end

  it "enforces hard memory limits and raises MemoryLimitError" do
    with_checked_pool(limit_bytes: 256_i64) do |pool|
      buf = Arrow::AlignedBuffer.allocate(200, pool: pool) # 256 bytes
      expect_raises(Arrow::MemoryLimitError) do
        Arrow::AlignedBuffer.allocate(64, pool: pool)
      end
      pool.used_bytes.should eq(256_i64)
      buf.release
    end
  end

  it "shares underlying allocation across zero-copy slices until last release" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.from_bytes("abcdefgh".to_slice, pool: pool)
      sub = buf.slice(2, 4)

      buf.allocation.refcount.should eq(2)
      String.new(sub.to_slice).should eq("cdef")
      pool.live_allocations.should eq(1_i64)

      buf.release
      pool.live_allocations.should eq(1_i64)
      String.new(sub.to_slice).should eq("cdef")

      sub.release
      pool.live_allocations.should eq(0_i64)
    end
  end

  it "supports concurrent allocations across ExecutionContext::Parallel fibers" do
    with_checked_pool do |pool|
      ctx = Fiber::ExecutionContext::Parallel.new("test-pool", maximum: 4)
      done = Channel(Nil).new(4)

      4.times do
        ctx.spawn do
          200.times do
            b = Arrow::AlignedBuffer.allocate(1024, pool: pool)
            b.data_ptr[0] = 42_u8
            b.release
          end
          done.send(nil)
        end
      end

      4.times { done.receive }
      pool.slab_hits.should be > 0_i64
    end
  end

  it "strictly enforces limit_bytes across live and slab-cached bytes and trims cache before OOM" do
    with_checked_pool(limit_bytes: 1024_i64) do |pool|
      b512 = Arrow::AlignedBuffer.allocate(512, pool: pool)
      pool.used_bytes.should eq(512_i64)
      pool.cached_bytes.should eq(0_i64)
      pool.total_allocated_bytes.should eq(512_i64)
      b512.release
      pool.used_bytes.should eq(0_i64)
      pool.cached_bytes.should eq(512_i64)
      pool.total_allocated_bytes.should eq(512_i64)

      b512_hit = Arrow::AlignedBuffer.allocate(512, pool: pool)
      pool.slab_hits.should eq(1_i64)
      pool.total_allocated_bytes.should eq(512_i64)
      b512_hit.release
      pool.cached_bytes.should eq(512_i64)

      b1024 = Arrow::AlignedBuffer.allocate(1024, pool: pool)
      pool.used_bytes.should eq(1024_i64)
      pool.cached_bytes.should eq(0_i64)
      pool.total_allocated_bytes.should eq(1024_i64)
      b1024.release
      pool.trim_cache

      live = Arrow::AlignedBuffer.allocate(512, pool: pool)
      temp = Arrow::AlignedBuffer.allocate(256, pool: pool)
      temp.release
      pool.used_bytes.should eq(512_i64)
      pool.cached_bytes.should eq(256_i64)
      pool.total_allocated_bytes.should eq(768_i64)

      expect_raises(Arrow::MemoryLimitError) do
        Arrow::AlignedBuffer.allocate(1024, pool: pool)
      end
      pool.cached_bytes.should eq(0_i64)
      pool.used_bytes.should eq(512_i64)
      pool.total_allocated_bytes.should eq(512_i64)
      live.release
    end
  end

  it "makes concurrent AlignedBuffer#release safe via atomic release flag" do
    with_checked_pool do |pool|
      ctx = Fiber::ExecutionContext::Parallel.new("test-atomic-release", maximum: 4)
      100.times do
        buf = Arrow::AlignedBuffer.allocate(256, pool: pool)
        done = Channel(Nil).new(4)
        4.times do
          ctx.spawn do
            buf.release
            done.send(nil)
          end
        end
        4.times { done.receive }
        buf.released?.should be_true
        pool.live_allocations.should eq(0_i64)
        pool.used_bytes.should eq(0_i64)
      end
    end
  end

  it "exposes Int64 byte_length and Int32 size on BufferBuilder" do
    with_checked_pool do |pool|
      bb = Arrow::BufferBuilder.new(64, pool: pool)
      bb.byte_length.should be_a(Int64)
      bb.byte_length.should eq(0_i64)
      bb.size.should eq(0)

      bb.append("hello world".to_slice)
      bb.byte_length.should eq(11_i64)
      bb.size.should eq(11)

      bb.truncate(5_i64)
      bb.byte_length.should eq(5_i64)

      buf = bb.finish
      String.new(buf.to_slice).should eq("hello")
      buf.release
    end
  end
end

describe Arrow::ValidityBitmap do
  it "counts bits accurately across aligned and unaligned slices" do
    with_checked_pool do |pool|
      bools = Array(Bool).new(200) { |i| i % 3 != 0 }
      bm = Arrow::ValidityBitmap.from_bools(bools, pool: pool)
      bm.valid_count.should eq(bools.count(true))
      bm.null_count.should eq(bools.count(false))

      sliced = bm.slice(5, 130)
      expected = bools[5, 130]
      sliced.valid_count.should eq(expected.count(true))
      sliced.null_count.should eq(expected.count(false))
      expected.each_with_index { |v, i| sliced.valid?(i).should eq(v) }

      sliced.release
      bm.release
    end
  end

  it "allocates zero bytes in ValidityBitmapBuilder when no nulls are appended" do
    with_checked_pool do |pool|
      builder = Arrow::ValidityBitmapBuilder.new(1000, pool: pool)
      1000.times { builder.append(true) }
      result = builder.finish
      result.should be_nil
      pool.peak_bytes.should eq(0_i64)
    end
  end

  it "validates constructor invariants and rejects out-of-bounds bitmaps" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.allocate(2, pool: pool, zero: true)
      begin
        expect_raises(ArgumentError) { Arrow::ValidityBitmap.new(buf, -1, 8) }
        expect_raises(ArgumentError) { Arrow::ValidityBitmap.new(buf, 0, -1) }
        expect_raises(Arrow::IndexOutOfBoundsError) { Arrow::ValidityBitmap.new(buf, 0, 17) }
        expect_raises(Arrow::IndexOutOfBoundsError) { Arrow::ValidityBitmap.new(buf, 9, 8) }

        # Exact-fit non-8-byte-multiple buffer (2 bytes = 16 bits): safe word reads
        buf.data_ptr[0] = 0b1010_1100_u8
        buf.data_ptr[1] = 0b0011_0101_u8
        bm = Arrow::ValidityBitmap.new(buf.retain, 0, 16)
        bm.valid_count.should eq(8)
        bm.null_count.should eq(8)

        inv = bm.bitwise_not(pool)
        inv.valid_count.should eq(8)
        16.times { |i| inv.valid?(i).should eq(!bm.valid?(i)) }

        and_bm = bm.bitwise_and(inv, pool)
        and_bm.valid_count.should eq(0)

        or_bm = bm.bitwise_or(inv, pool)
        or_bm.valid_count.should eq(16)

        or_bm.release
        and_bm.release
        inv.release
        bm.release
      ensure
        buf.release
      end
    end
  end

  it "computes bitwise ops accurately for unaligned non-zero bit offsets across word boundaries" do
    with_checked_pool do |pool|
      bools_a = Array(Bool).new(260) { |i| (i * 7 + 1) % 3 != 0 }
      bools_b = Array(Bool).new(260) { |i| (i * 5 + 2) % 4 != 0 }
      bm_a = Arrow::ValidityBitmap.from_bools(bools_a, pool: pool)
      bm_b = Arrow::ValidityBitmap.from_bools(bools_b, pool: pool)

      # Different non-zero bit offsets crossing multiple 64-bit boundaries
      s_a = bm_a.slice(5, 195)
      s_b = bm_b.slice(13, 195)

      and_bm = s_a.bitwise_and(s_b, pool)
      or_bm = s_a.bitwise_or(s_b, pool)
      not_bm = s_a.bitwise_not(pool)

      195.times do |i|
        a = bools_a[5 + i]
        b = bools_b[13 + i]
        and_bm.valid?(i).should eq(a && b)
        or_bm.valid?(i).should eq(a || b)
        not_bm.valid?(i).should eq(!a)
      end

      not_bm.release
      or_bm.release
      and_bm.release
      s_b.release
      s_a.release
      bm_b.release
      bm_a.release
    end
  end

  it "supports concurrent ValidityBitmap#null_count without data races" do
    with_checked_pool do |pool|
      bools = Array(Bool).new(1024) { |i| i % 5 != 0 }
      bm = Arrow::ValidityBitmap.from_bools(bools, pool: pool)
      sliced = bm.slice(3, 900)
      expected_nulls = bools[3, 900].count(false)

      ctx = Fiber::ExecutionContext::Parallel.new("test-null-count", maximum: 4)
      done = Channel(Int32).new(8)
      8.times do
        ctx.spawn do
          done.send(sliced.null_count)
        end
      end
      8.times { done.receive.should eq(expected_nulls) }

      sliced.release
      bm.release
    end
  end

  it "supports append_valid_run, append_null_run, and append_bitmap on ValidityBitmapBuilder" do
    with_checked_pool do |pool|
      # All-valid run stays lazy (0 bytes allocated)
      lazy = Arrow::ValidityBitmapBuilder.new(0, pool: pool)
      lazy.append_valid_run(200)
      lazy.finish.should be_nil
      pool.peak_bytes.should eq(0_i64)

      # Mixed runs + sliced bitmap blitting at unaligned offsets
      src_bools = Array(Bool).new(150) { |i| i % 4 != 1 }
      src_bm = Arrow::ValidityBitmap.from_bools(src_bools, pool: pool)
      src_slice = src_bm.slice(7, 130)

      all_valid_src = Arrow::ValidityBitmap.new_filled(33, true, pool: pool)
      all_null_src = Arrow::ValidityBitmap.new_filled(19, false, pool: pool)

      b = Arrow::ValidityBitmapBuilder.new(0, pool: pool)
      expected = [] of Bool

      b.append_valid_run(11)
      11.times { expected << true }

      b.append_null_run(5)
      5.times { expected << false }

      b.append_valid_run(73)
      73.times { expected << true }

      b.append_bitmap(src_slice)
      130.times { |i| expected << src_bools[7 + i] }

      b.append_bitmap(all_valid_src)
      33.times { expected << true }

      b.append_bitmap(all_null_src)
      19.times { expected << false }

      b.append_valid_run(3)
      3.times { expected << true }

      out = b.finish.not_nil!
      out.length.should eq(expected.size)
      out.null_count.should eq(expected.count(false))
      expected.each_with_index { |v, i| out.valid?(i).should eq(v) }

      out.release
      all_null_src.release
      all_valid_src.release
      src_slice.release
      src_bm.release
    end
  end
end

describe "MemoryPool, AlignedBuffer & TypedBufferBuilder regressions" do
  it "uses zero-cost 64-byte aligned sentinel for 0-byte buffers" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.allocate(0, pool: pool)
      (buf.data_ptr.address % 64).should eq(0)
      buf.byte_length.should eq(0_i64)
      buf.capacity.should eq(0_i64)
      pool.used_bytes.should eq(0_i64)
      pool.live_allocations.should eq(0_i64)
      pool.peak_bytes.should eq(0_i64)

      sub = buf.slice(0, 0)
      ret = buf.retain
      sub.release
      ret.release
      buf.release
    end
  end

  it "guards aligned_capacity against Int64 overflow" do
    with_checked_pool do |pool|
      expect_raises(OverflowError) do
        pool.allocate_raw(Int64::MAX)
      end
      expect_raises(OverflowError) do
        pool.allocate_raw(Int64::MAX - 10_i64)
      end
    end
  end

  it "enforces max_cache_bytes strictly under concurrent cross-bucket releases" do
    pool = Arrow::MemoryPool.new(limit_bytes: nil, max_cache_bytes: 4096_i64)
    begin
      ctx = Fiber::ExecutionContext::Parallel.new("test-cache-cap", maximum: 4)
      done = Channel(Nil).new(4)
      sizes = [128_i64, 256_i64, 512_i64, 1024_i64]

      4.times do |worker|
        ctx.spawn do
          sz = sizes[worker]
          100.times do
            b = Arrow::AlignedBuffer.allocate(sz, pool: pool)
            b.release
            pool.cached_bytes.should be <= 4096_i64
          end
          done.send(nil)
        end
      end
      4.times { done.receive }
      pool.cached_bytes.should be <= 4096_i64
      pool.used_bytes.should eq(0_i64)
      pool.live_allocations.should eq(0_i64)
    ensure
      pool.trim_cache
    end
  end

  it "makes MemoryReservation thread-safe across concurrent fibers" do
    with_checked_pool do |pool|
      res = Arrow::MemoryReservation.new(pool)
      ctx = Fiber::ExecutionContext::Parallel.new("test-res", maximum: 4)
      done = Channel(Nil).new(4)

      4.times do
        ctx.spawn do
          100.times do
            res.grow(64_i64)
            res.shrink(32_i64)
          end
          done.send(nil)
        end
      end
      4.times { done.receive }
      res.bytes.should eq(4_i64 * 100_i64 * 32_i64)
      pool.used_bytes.should eq(res.bytes)
      res.release
      res.bytes.should eq(0_i64)
    end
  end

  it "rejects slice and retain on released AlignedBuffer and validates as_slice alignment & bounds" do
    with_checked_pool do |pool|
      buf = Arrow::AlignedBuffer.allocate(32, pool: pool, zero: true)
      buf.as_ptr(Int64)[0] = 11_i64
      buf.as_ptr(Int64)[1] = 22_i64

      s = buf.as_slice(Int64)
      s.size.should eq(4)
      s[0].should eq(11_i64)
      s[1].should eq(22_i64)

      s2 = buf.as_slice(Int64, 2)
      s2.size.should eq(2)
      s2[1].should eq(22_i64)

      expect_raises(Arrow::IndexOutOfBoundsError) { buf.as_slice(Int64, 5) }

      # Unaligned slice (offset 1) must fail alignment check for Int64
      unaligned = buf.slice(1, 16)
      expect_raises(ArgumentError) { unaligned.as_slice(Int64) }
      unaligned.release

      buf.release
      expect_raises(Arrow::Error) { buf.slice(0, 8) }
      expect_raises(Arrow::Error) { buf.retain }
    end
  end

  it "supports TypedBufferBuilder(T) with single-branch append, append_slice, indexing, and truncate" do
    with_checked_pool do |pool|
      tb = Arrow::TypedBufferBuilder(Int64).new(4, pool: pool)
      100.times { |i| tb.append(i.to_i64 * 10_i64) }
      tb.size.should eq(100)
      tb.byte_length.should eq(800_i64)
      tb[5].should eq(50_i64)
      tb[5] = 555_i64
      tb[5].should eq(555_i64)
      tb[-1].should eq(990_i64)
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[-101] }
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[100] }

      extra = Slice[1000_i64, 2000_i64, 3000_i64]
      tb.append_slice(extra)
      tb.size.should eq(103)
      tb.as_slice[102].should eq(3000_i64)

      tb.truncate(10)
      tb.size.should eq(10)

      buf = tb.finish
      buf.as_slice(Int64).to_a.should eq([0_i64, 10_i64, 20_i64, 30_i64, 40_i64, 555_i64, 60_i64, 70_i64, 80_i64, 90_i64])
      buf.release
    end
  end

  it "supports Indexable::Mutable(T) ergonomics and safe reference hash on TypedBufferBuilder(T)" do
    with_checked_pool do |pool|
      tb = Arrow::TypedBufferBuilder(Int64).new(4, pool: pool)
      [30_i64, 10_i64, 50_i64, 20_i64, 40_i64].each { |v| tb << v }

      tb.should be_a(Indexable::Mutable(Int64))
      tb.size.should eq(5)

      seen = [] of Int64
      tb.each { |v| seen << v }
      seen.should eq([30_i64, 10_i64, 50_i64, 20_i64, 40_i64])

      tb.map { |v| v * 2_i64 }.should eq([60_i64, 20_i64, 100_i64, 40_i64, 80_i64])

      # Positive, negative, Int64, and safe []? indexing
      tb[0].should eq(30_i64)
      tb[-1].should eq(40_i64)
      tb[-5].should eq(30_i64)
      tb[2_i64].should eq(50_i64)
      tb[-2_i64].should eq(20_i64)
      tb[1]?.should eq(10_i64)
      tb[-1]?.should eq(40_i64)
      tb[5]?.should be_nil
      tb[-6]?.should be_nil
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[5] }
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[-6] }
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[5_i64] }

      # Negative and Int64 indexed mutation via []=
      tb[-1] = 45_i64
      tb[0_i64] = 35_i64
      tb.to_a.should eq([35_i64, 10_i64, 50_i64, 20_i64, 45_i64])
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[5] = 0_i64 }
      expect_raises(Arrow::IndexOutOfBoundsError) { tb[-6] = 0_i64 }

      # In-place sort! and fill from Indexable::Mutable
      tb.sort!
      tb.to_a.should eq([10_i64, 20_i64, 35_i64, 45_i64, 50_i64])

      tb.fill(7_i64, 1, 3)
      tb.to_a.should eq([10_i64, 7_i64, 7_i64, 7_i64, 50_i64])

      tb.fill(99_i64)
      tb.to_a.should eq([99_i64, 99_i64, 99_i64, 99_i64, 99_i64])

      # Reference-identity hash stays stable across mutation and after release
      h_before = tb.hash
      tb.release
      tb.hash.should eq(h_before)
    end
  end
end
