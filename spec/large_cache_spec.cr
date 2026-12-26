require "./spec_helper"

private MIB = 1_i64 << 20

describe "Arrow::MemoryPool large-buffer cache" do
  it "reuses buffers above 8 MiB and counts them in cached_bytes" do
    pool = Arrow::MemoryPool.new
    buf = Arrow::AlignedBuffer.allocate(20 * MIB, pool: pool)
    address = buf.data_ptr.address
    buf.release
    pool.used_bytes.should eq(0)
    pool.cached_bytes.should eq(20 * MIB)
    pool.total_allocated_bytes.should eq(20 * MIB)

    # A slightly smaller request takes the same buffer, which then counts in full.
    again = Arrow::AlignedBuffer.allocate(17 * MIB, pool: pool)
    again.data_ptr.address.should eq(address)
    again.byte_length.should eq(17 * MIB)
    pool.slab_hits.should eq(1)
    pool.used_bytes.should eq(20 * MIB)
    pool.cached_bytes.should eq(0)
    again.release

    # A much smaller or a bigger one does not.
    Arrow::AlignedBuffer.allocate(12 * MIB, pool: pool).release
    Arrow::AlignedBuffer.allocate(21 * MIB, pool: pool).release
    pool.slab_hits.should eq(1)
    pool.trim_cache.should eq(53 * MIB)
    pool.total_allocated_bytes.should eq(0)
  end

  it "zero-fills a recycled buffer on request" do
    pool = Arrow::MemoryPool.new
    buf = Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool)
    buf.as_ptr(UInt8)[9 * MIB - 1] = 7_u8
    buf.release
    ptr, capacity = pool.allocate_raw(9 * MIB, zero: true)
    pool.slab_hits.should eq(1)
    ptr[9 * MIB - 1].should eq(0)
    pool.deallocate_raw(ptr, capacity)
    pool.cached_bytes.should eq(9 * MIB)
    pool.trim_cache
  end

  it "bounds the cache by evicting the oldest large buffers, not the slabs" do
    pool = Arrow::MemoryPool.new(max_cache_bytes: MIB, max_large_cache_bytes: 30 * MIB)
    Arrow::AlignedBuffer.allocate(4096, pool: pool).release
    buffers = [9, 14, 19].map { |n| Arrow::AlignedBuffer.allocate(n * MIB, pool: pool) }
    buffers[0].release
    buffers[1].release
    pool.cached_bytes.should eq(23 * MIB + 4096)
    buffers[2].release # needs 19 MiB: drops 9, then 14
    pool.cached_bytes.should eq(19 * MIB + 4096)

    Arrow::AlignedBuffer.allocate(31 * MIB, pool: pool).release # bigger than the whole budget
    pool.cached_bytes.should eq(19 * MIB + 4096)
    pool.trim_cache_to(4096).should eq(19 * MIB)
    pool.cached_bytes.should eq(4096)
    pool.trim_cache
  end

  it "treats an explicit max_cache_bytes alone as the bound of the whole cache" do
    pool = Arrow::MemoryPool.new(max_cache_bytes: 512 * MIB)
    pool.max_large_cache_bytes.should eq(0)
    Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool).release
    pool.cached_bytes.should eq(0)

    default = Arrow::MemoryPool.new
    default.max_cache_bytes.should eq(64 * MIB)
    default.max_large_cache_bytes.should eq(256 * MIB)
  end

  it "honours limit_bytes across live, slab and large cached bytes" do
    pool = Arrow::MemoryPool.new(limit_bytes: 24 * MIB)
    Arrow::AlignedBuffer.allocate(11 * MIB, pool: pool).release
    pool.cached_bytes.should eq(11 * MIB)
    held = Arrow::AlignedBuffer.allocate(14 * MIB, pool: pool) # 14 + 11 > 24
    pool.cached_bytes.should eq(0)
    held.release

    # 14 MiB cached would fit a 12 MiB request, but not beside 11 MiB live.
    held = Arrow::AlignedBuffer.allocate(10 * MIB + 1, pool: pool)
    pool.trim_cache
    other = Arrow::AlignedBuffer.allocate(12 * MIB, pool: pool)
    (pool.used_bytes + pool.cached_bytes).should be <= 24 * MIB
    expect_raises(Arrow::MemoryLimitError) { Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool) }
    held.release
    other.release
    pool.used_bytes.should eq(0)
    pool.live_allocations.should eq(0)
    pool.trim_cache
  end

  it "falls back to the exact size when the best fit would break the limit" do
    pool = Arrow::MemoryPool.new(limit_bytes: 22 * MIB)
    pair = {Arrow::AlignedBuffer.allocate(11 * MIB, pool: pool), Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool)}
    pair[0].release # cached: 11
    ten = Arrow::AlignedBuffer.allocate(10 * MIB, pool: pool)
    pool.used_bytes.should eq(20 * MIB) # 9 + 11 (recycled)
    ten.release
    small = Arrow::AlignedBuffer.allocate(2 * MIB, pool: pool)
    ten = Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool) # 9 + 2 + 11 = 22 still fits
    pool.used_bytes.should eq(22 * MIB)
    ten.release
    small.release
    extra = Arrow::AlignedBuffer.allocate(4 * MIB, pool: pool) # 9 + 4 + 11 > 22
    ten = Arrow::AlignedBuffer.allocate(9 * MIB, pool: pool)
    pool.used_bytes.should eq(22 * MIB)
    {ten, extra, pair[1]}.each(&.release)
    pool.used_bytes.should eq(0)
    pool.trim_cache
    pool.total_allocated_bytes.should eq(0)
  end

  it "keeps accounting exact under concurrent large and small traffic" do
    limit = 96 * MIB
    pool = Arrow::MemoryPool.new(limit_bytes: limit, max_large_cache_bytes: 40 * MIB, max_cache_bytes: 8 * MIB)
    done = Channel(Exception?).new
    6.times do |f|
      spawn do
        random = Random.new(f)
        60.times do |i|
          size = random.rand(3) == 0 ? random.rand(4096) + 1 : (8 * MIB + random.rand(6 * MIB))
          begin
            buf = Arrow::AlignedBuffer.allocate(size, pool: pool)
            buf.data_ptr[0] = f.to_u8
            buf.data_ptr[size - 1] = i.to_u8
            Fiber.yield
            raise "shared buffer" unless buf.data_ptr[size - 1] == i.to_u8 && (size == 1 || buf.data_ptr[0] == f.to_u8)
            buf.release
          rescue Arrow::MemoryLimitError
          end
          raise "over budget" if pool.cached_bytes > 48 * MIB
        end
        done.send(nil)
      rescue ex
        done.send(ex)
      end
    end
    6.times { done.receive.try { |ex| raise ex } }
    pool.used_bytes.should eq(0)
    pool.live_allocations.should eq(0)
    pool.trim_cache
    pool.cached_bytes.should eq(0)
  end
end
