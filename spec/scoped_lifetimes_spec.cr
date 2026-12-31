require "./spec_helper"

describe "Scoped buffer and pool lifetimes" do
  it "opens a MemoryPool and trims cached slabs on block exit" do
    captured : Arrow::MemoryPool? = nil
    result = Arrow::MemoryPool.open(limit_bytes: 1_i64 * 1024 * 1024) do |pool|
      captured = pool
      Arrow::AlignedBuffer.allocate(1024, pool: pool, zero: true) do |buf|
        pool.used_bytes.should be >= 1024
        buf.size
      end
    end
    result.should eq(1024)
    pool = captured.not_nil!
    pool.used_bytes.should eq(0)
    pool.cached_bytes.should eq(0)
  end

  it "releases AlignedBuffer on normal exit and exception" do
    Arrow::MemoryPool.open do |pool|
      len = Arrow::AlignedBuffer.from_bytes("hello".to_slice, pool: pool) do |buf|
        buf.to_slice.should eq("hello".to_slice)
        buf.size
      end
      len.should eq(5)
      pool.used_bytes.should eq(0)

      expect_raises(Exception, "boom") do
        Arrow::AlignedBuffer.allocate(256, pool: pool) do |_buf|
          raise "boom"
        end
      end
      pool.used_bytes.should eq(0)

      buf = Arrow::AlignedBuffer.allocate(128, pool: pool)
      buf.use { |b| b.size }.should eq(128)
      buf.released?.should be_true
      pool.used_bytes.should eq(0)
    end
  end

  it "releases unfinished BufferBuilder allocations in BufferBuilder.open" do
    Arrow::MemoryPool.open do |pool|
      Arrow::BufferBuilder.open(128, pool: pool) do |builder|
        builder.append("abc".to_slice)
        pool.used_bytes.should be > 0
      end
      pool.used_bytes.should eq(0)
    end
  end
end
