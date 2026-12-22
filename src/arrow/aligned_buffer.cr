require "./memory_pool"

module Arrow
  # Internal reference-counted owner of a single 64-byte aligned off-GC
  # allocation. Multiple `AlignedBuffer` views (slices) may share one
  # `RawAllocation` with zero copies.
  #
  # When all views are released, the underlying pointer is immediately
  # recycled into the `MemoryPool`'s slab cache (or freed directly if
  # triggered from a GC finalizer).
  class RawAllocation
    getter pointer : Pointer(UInt8)
    getter capacity : Int64
    getter pool : MemoryPool

    @refcount : Atomic(Int32)

    def initialize(@pointer : Pointer(UInt8), @capacity : Int64, @pool : MemoryPool)
      @refcount = Atomic(Int32).new(1)
    end

    @[AlwaysInline]
    def refcount : Int32
      @refcount.get
    end

    @[AlwaysInline]
    def retain : Nil
      prev = @refcount.add(1)
      raise Error.new("Attempted to retain a freed RawAllocation") if prev <= 0
    end

    @[AlwaysInline]
    def release : Nil
      prev = @refcount.sub(1)
      if prev == 1
        ptr = @pointer
        @pointer = Pointer(UInt8).null
        {% unless flag?(:gc_none) %}
          LibGC.register_finalizer_ignore_self(
            self.as(Void*),
            LibGC::Finalizer.new(Pointer(Void).null, Pointer(Void).null),
            nil, nil, nil
          )
        {% end %}
        @pool.deallocate_raw(ptr, @capacity)
      elsif prev <= 0
        raise Error.new("Double release detected on RawAllocation")
      end
    end

    # Finalizer-safe release path: avoids taking the slab mutex.
    @[AlwaysInline]
    def release_from_finalizer : Nil
      ptr = @pointer
      return if ptr.null?
      @pointer = Pointer(UInt8).null
      @pool.deallocate_raw_from_finalizer(ptr, @capacity)
    end

    def finalize
      release_from_finalizer
    end
  end

  # Immutable/mutable view over a 64-byte aligned, off-GC memory region.
  #
  # Supports:
  # - Zero-copy slicing (`slice(byte_offset, byte_length)`)
  # - Typed pointer access (`as_ptr(T)`) for LLVM auto-vectorized loops
  # - Deterministic `release` for immediate slab recycling + GC finalizer safety net
  class AlignedBuffer
    getter allocation : RawAllocation
    getter byte_offset : Int64
    getter byte_length : Int64

    @released = Atomic(Bool).new(false)

    def self.allocate(
      byte_length : Int,
      pool : MemoryPool = MemoryPool.default,
      zero : Bool = false,
    ) : AlignedBuffer
      len = byte_length.to_i64
      raise ArgumentError.new("Negative buffer length: #{len}") if len < 0

      ptr, cap = pool.allocate_raw(len, zero: zero)
      alloc = RawAllocation.new(ptr, cap, pool)
      new(alloc, 0_i64, len)
    end

    def self.from_bytes(bytes : Bytes, pool : MemoryPool = MemoryPool.default) : AlignedBuffer
      buf = allocate(bytes.size, pool: pool, zero: false)
      if bytes.size > 0
        AlignedLibC.memcpy(buf.data_ptr.as(Void*), bytes.to_unsafe.as(Void*), bytes.size.to_u64)
      end
      buf
    end

    def initialize(@allocation : RawAllocation, byte_offset : Int, byte_length : Int)
      @byte_offset = byte_offset.to_i64
      @byte_length = byte_length.to_i64
    end

    def size : Int32
      @byte_length.to_i32
    end

    def released? : Bool
      @released.get
    end

    def pool : MemoryPool
      @allocation.pool
    end

    def capacity : Int64
      @allocation.capacity
    end

    # Pointer to the start of this view's bytes.
    @[AlwaysInline]
    def data_ptr : Pointer(UInt8)
      @allocation.pointer + @byte_offset
    end

    # Typed pointer to the start of this view's elements.
    @[AlwaysInline]
    def as_ptr(type : T.class) : Pointer(T) forall T
      data_ptr.as(Pointer(T))
    end

    # Returns a Crystal `Bytes` slice viewing this buffer (no copy).
    # Valid only while this `AlignedBuffer` remains live.
    @[AlwaysInline]
    def to_slice : Bytes
      Bytes.new(data_ptr, @byte_length.to_i32)
    end

    # Zero-copy sub-view sharing the same `RawAllocation`.
    def slice(offset : Int, length : Int) : AlignedBuffer
      off = offset.to_i64
      len = length.to_i64
      if off < 0 || len < 0 || off + len > @byte_length
        raise IndexOutOfBoundsError.new(
          "Buffer slice [#{off}, #{off + len}) out of bounds for length #{@byte_length}"
        )
      end

      @allocation.retain
      AlignedBuffer.new(@allocation, @byte_offset + off, len)
    end

    # Returns a new `AlignedBuffer` handle referencing the exact same range.
    def retain : AlignedBuffer
      @allocation.retain
      AlignedBuffer.new(@allocation, @byte_offset, @byte_length)
    end

    # Explicitly releases this handle, immediately recycling the underlying
    # memory into the `MemoryPool` when the last handle drops.
    def release : Nil
      return if @released.swap(true)
      @allocation.release
    end
  end

  # Growable off-GC byte builder backed by `MemoryPool`.
  # Amortized O(1) appends; converts to an `AlignedBuffer` with zero extra copy
  # via `#finish`.
  class BufferBuilder
    getter pool : MemoryPool
    getter byte_length : Int64 = 0_i64

    @allocation : RawAllocation?
    @capacity : Int64 = 0_i64

    def initialize(initial_capacity : Int = 64, @pool : MemoryPool = MemoryPool.default)
      cap_req = initial_capacity.to_i64
      if cap_req > 0
        ptr, cap = @pool.allocate_raw(cap_req, zero: false)
        @allocation = RawAllocation.new(ptr, cap, @pool)
        @capacity = cap
      end
    end

    def size : Int32
      @byte_length.to_i32
    end

    @[AlwaysInline]
    def data_ptr : Pointer(UInt8)
      if alloc = @allocation
        alloc.pointer
      else
        Pointer(UInt8).null
      end
    end

    @[AlwaysInline]
    def ensure_capacity(additional : Int) : Nil
      needed = @byte_length + additional.to_i64
      return if needed <= @capacity

      new_cap = @capacity == 0 ? 64_i64 : @capacity * 2
      new_cap = needed if new_cap < needed

      ptr, actual_cap = @pool.allocate_raw(new_cap, zero: false)
      if old = @allocation
        if @byte_length > 0
          AlignedLibC.memcpy(ptr.as(Void*), old.pointer.as(Void*), @byte_length.to_u64)
        end
        old.release
      end
      @allocation = RawAllocation.new(ptr, actual_cap, @pool)
      @capacity = actual_cap
    end

    @[AlwaysInline]
    def append_bytes(src : Pointer(UInt8), count : Int32) : Nil
      return if count <= 0
      ensure_capacity(count)
      AlignedLibC.memcpy((data_ptr + @byte_length).as(Void*), src.as(Void*), count.to_u64)
      @byte_length += count.to_i64
    end

    @[AlwaysInline]
    def append(bytes : Bytes) : Nil
      append_bytes(bytes.to_unsafe, bytes.size)
    end

    @[AlwaysInline]
    def append_value(value : T) : Nil forall T
      sz = sizeof(T)
      ensure_capacity(sz)
      v = value
      Intrinsics.memcpy((data_ptr + @byte_length).as(Void*), pointerof(v).as(Void*), sz.to_u64, false)
      @byte_length += sz.to_i64
    end

    @[AlwaysInline]
    def advance(count : Int) : Nil
      @byte_length += count.to_i64
    end

    # Rewinds `byte_length` to a prior offset (used for atomic rollback on exception paths).
    def truncate(new_length : Int) : Nil
      nl = new_length.to_i64
      raise ArgumentError.new("Invalid truncate length #{nl} for byte_length #{@byte_length}") if nl < 0 || nl > @byte_length
      @byte_length = nl
    end

    # Transfers ownership of the backing allocation into an `AlignedBuffer`.
    def finish : AlignedBuffer
      alloc = @allocation
      len = @byte_length
      @allocation = nil
      @byte_length = 0_i64
      @capacity = 0_i64

      if alloc
        AlignedBuffer.new(alloc, 0_i64, len)
      else
        AlignedBuffer.allocate(0_i64, pool: @pool)
      end
    end

    def release : Nil
      if alloc = @allocation
        @allocation = nil
        @byte_length = 0_i64
        @capacity = 0_i64
        alloc.release
      end
    end
  end

  # Write-only off-GC `IO` backed by `BufferBuilder` (from a `MemoryPool`).
  # Ideal for serializing large Parquet/Vortex/Arrow artifacts without inflating
  # the Boehm GC heap via doubling `IO::Memory` buffers.
  class AlignedBufferIO < IO
    @builder : BufferBuilder

    def initialize(initial_capacity : Int = 65_536, pool : MemoryPool = MemoryPool.default)
      @builder = BufferBuilder.new(initial_capacity, pool: pool)
    end

    def read(slice : Bytes) : Int32
      raise IO::Error.new("AlignedBufferIO is write-only")
    end

    def write(slice : Bytes) : Nil
      @builder.append(slice)
    end

    @[AlwaysInline]
    def write_byte(byte : UInt8) : Nil
      @builder.append_value(byte)
    end

    def pos : Int64
      @builder.byte_length
    end

    def size : Int64
      @builder.byte_length
    end

    def to_slice : Bytes
      Bytes.new(@builder.data_ptr, @builder.size)
    end

    def finish : AlignedBuffer
      @builder.finish
    end

    def release : Nil
      @builder.release
    end
  end
end
