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
end
