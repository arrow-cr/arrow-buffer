require "./spec_helper"
require "../src/arrow/eager_gc"

# Inlined, it could leave the address in a register that is saved on the stack.
@[NoInline]
private def numbers(pool : Arrow::MemoryPool) : Arrow::AlignedBuffer
  buffer = Arrow::AlignedBuffer.allocate(800, pool: pool)
  100.times { |i| buffer.as_ptr(Int64)[i] = i.to_i64 }
  buffer
end

private record Owner, buffer : Arrow::AlignedBuffer, name : String

# Each reads from its argument after an allocation that runs the garbage collector.
private module Reading
  @[NoInline]
  def self.sum(pointer : Pointer(Int64), count : Int32) : Int64
    (0...count).sum { |i| pointer[i] }
  end

  @[NoInline]
  def self.reference(buffer : Arrow::AlignedBuffer, pool : Arrow::MemoryPool) : Int64
    pointer = buffer.as_ptr(Int64)
    Arrow::AlignedBuffer.allocate(64, pool: pool).release
    sum(pointer, 100)
  ensure
    Arrow.keep_alive(buffer)
  end

  @[NoInline]
  def self.nilable(buffer : Arrow::AlignedBuffer?, pool : Arrow::MemoryPool) : Int64
    pointer = buffer ? buffer.as_ptr(Int64) : return 0_i64
    Arrow::AlignedBuffer.allocate(64, pool: pool).release
    sum(pointer, 100)
  ensure
    Arrow.keep_alive(buffer)
  end

  @[NoInline]
  def self.union(owner : Arrow::AlignedBuffer | Owner | Int32, pool : Arrow::MemoryPool) : Int64
    pointer = case owner
              in Arrow::AlignedBuffer then owner.as_ptr(Int64)
              in Owner                then owner.buffer.as_ptr(Int64)
              in Int32                then return owner.to_i64
              end
    Arrow::AlignedBuffer.allocate(64, pool: pool).release
    sum(pointer, 100)
  ensure
    Arrow.keep_alive(owner)
  end

  @[NoInline]
  def self.many(buffers : Array(Arrow::AlignedBuffer), pair : {Arrow::AlignedBuffer, Int32}, pool : Arrow::MemoryPool) : Int64
    pointers = buffers.map(&.as_ptr(Int64))
    last = pair[0].as_ptr(Int64)
    Arrow::AlignedBuffer.allocate(64, pool: pool).release
    pointers.sum { |pointer| sum(pointer, 100) } + sum(last, 100)
  ensure
    Arrow.keep_alive(buffers, pair)
  end

  @[NoInline]
  def self.rescued(buffer : Arrow::AlignedBuffer, pool : Arrow::MemoryPool) : Int64
    pointer = buffer.as_ptr(Int64)
    begin
      Arrow::AlignedBuffer.allocate(-1, pool: pool)
    rescue ArgumentError
      Arrow::AlignedBuffer.allocate(64, pool: pool).release
    end
    sum(pointer, 100)
  ensure
    Arrow.keep_alive(buffer)
  end
end

describe "Arrow.keep_alive" do
  it "keeps the memory of objects that are not mentioned any more" do
    pool = Arrow::MemoryPool.new
    Arrow::EagerGC.run do
      Reading.reference(numbers(pool), pool).should eq(4950)
      Reading.nilable(numbers(pool).as(Arrow::AlignedBuffer?), pool).should eq(4950)
      Reading.nilable(nil, pool).should eq(0)
      Reading.union(numbers(pool), pool).should eq(4950)
      Reading.union(Owner.new(numbers(pool), "numbers"), pool).should eq(4950)
      Reading.union(7, pool).should eq(7)
      Reading.many([numbers(pool), numbers(pool)], {numbers(pool), 1}, pool).should eq(3 * 4950)
      Reading.rescued(numbers(pool), pool).should eq(4950)
    end
  end

  it "does not keep them afterwards" do
    pool = Arrow::MemoryPool.new
    # The stack may still hold a few of the addresses.
    Arrow::EagerGC.run { 100.times { Reading.reference(numbers(pool), pool) } }
    pool.live_allocations.should be < 50
  end
end

describe Arrow::RawAllocation do
  # The memory of these belongs to nobody after the call.
  leak = ->(pool : Arrow::MemoryPool) { 200.times { numbers(pool) } }

  it "returns the memory of abandoned buffers and stops accounting for it" do
    pool = Arrow::MemoryPool.new(max_cache_bytes: 0_i64)
    leak.call(pool)
    {% unless flag?(:arrow_gc_stress) %}
      pool.live_allocations.should eq(200)
    {% end %}
    {% if (flag?(:execution_context) || flag?(:preview_mt)) && !flag?(:arrow_gc_stress) %}
      # Another thread may have been about to read from them.
      GC.collect
      pool.live_allocations.should eq(200)
      pool.used_bytes.should eq(200 * 1024)
    {% end %}
    2.times { GC.collect }
    pool.live_allocations.should be < 100
    pool.used_bytes.should eq(pool.live_allocations * 1024)
  end
end
