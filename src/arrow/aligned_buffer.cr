require "./memory_pool"

module Arrow
  # :nodoc:
  class RawAllocation
    getter pointer : Pointer(UInt8)
    getter capacity : Int64

    @pool : MemoryPool?
    @refcount : Atomic(Int32)

    def self.empty(pool : MemoryPool = MemoryPool.default) : RawAllocation
      new(EMPTY_BUFFER_PTR, 0_i64, pool)
    end

    protected def self.new_cached(pointer : Pointer(UInt8), capacity : Int64) : RawAllocation
      new(pointer, capacity, nil, initial_refcount: 0)
    end

    def initialize(@pointer : Pointer(UInt8), @capacity : Int64, @pool : MemoryPool?, initial_refcount : Int32 = 1)
      @refcount = Atomic(Int32).new(initial_refcount)
    end

    @[AlwaysInline]
    def pool : MemoryPool
      @pool || MemoryPool.default
    end

    @[AlwaysInline]
    protected def reactivate(pool : MemoryPool) : Nil
      @pool = pool
      @refcount.set(1, :relaxed)
    end

    @[AlwaysInline]
    protected def deactivate_into_slab : Nil
      @pool = nil
    end

    @[AlwaysInline]
    protected def detach_pointer : Pointer(UInt8)
      ptr = @pointer
      @pointer = Pointer(UInt8).null
      @pool = nil
      ptr
    end

    @[AlwaysInline]
    def refcount : Int32
      @refcount.get(:relaxed)
    end

    @[AlwaysInline]
    def retain : Nil
      return if @capacity == 0
      prev = @refcount.add(1, :relaxed)
      raise Error.new("Attempted to retain a freed RawAllocation") if prev <= 0
    end

    @[AlwaysInline]
    def release : Nil
      return if @capacity == 0
      prev = @refcount.sub(1, :acquire_release)
      if prev == 1
        if (p = @pool) && !@pointer.null? && @capacity > 0
          p.recycle_or_free_allocation(self)
        end
      elsif prev <= 0
        raise Error.new("Double release detected on RawAllocation")
      end
    end

    # Finalizer-safe release path: avoids taking the slab mutex.
    # Handles both leaked live allocations (refcount > 0) and slab-cached
    # allocations whose owning `MemoryPool` was garbage collected (refcount == 0).
    @[AlwaysInline]
    def release_from_finalizer : Nil
      return if @capacity == 0
      ptr = @pointer
      return if ptr.null?
      @pointer = Pointer(UInt8).null
      if @refcount.get(:relaxed) > 0 && (p = @pool)
        p.deallocate_raw_from_finalizer(ptr, @capacity)
      else
        MemoryPool.os_free_raw(ptr, @capacity)
      end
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
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # buf = Arrow::AlignedBuffer.from_bytes("hello arrow".to_slice, pool: pool)
  # sub = buf.slice(6, 5)
  # String.new(sub.to_slice) # => "arrow"
  # sub.release
  # buf.release
  # ```
  class AlignedBuffer
    # :nodoc:
    getter allocation : RawAllocation
    # Starting byte offset of this view within the underlying allocation.
    getter byte_offset : Int64
    # Length of this view in bytes.
    getter byte_length : Int64

    @released = Atomic(Bool).new(false)

    # Allocates a new 64-byte aligned buffer of `byte_length` bytes from `pool`.
    # When `zero` is `true`, all bytes are guaranteed zero-initialized.
    def self.allocate(
      byte_length : Int,
      pool : MemoryPool = MemoryPool.default,
      zero : Bool = false,
    ) : AlignedBuffer
      len = byte_length.to_i64
      raise ArgumentError.new("Negative buffer length: #{len}") if len < 0
      return new(unchecked_allocation: RawAllocation.empty(pool), byte_offset: 0_i64, byte_length: 0_i64) if len == 0

      alloc = pool.allocate_allocation(len, zero: zero)
      new(unchecked_allocation: alloc, byte_offset: 0_i64, byte_length: len)
    end

    # Copies `bytes` into a newly allocated 64-byte aligned buffer from `pool`.
    def self.from_bytes(bytes : Bytes, pool : MemoryPool = MemoryPool.default) : AlignedBuffer
      buf = allocate(bytes.size, pool: pool, zero: false)
      if bytes.size > 0
        AlignedLibC.memcpy(buf.data_ptr.as(Void*), bytes.to_unsafe.as(Void*), bytes.size.to_u64)
      end
      buf
    end

    # Creates a bounded view over an existing allocation starting at `byte_offset`
    # with length `byte_length`. Raises `ArgumentError` or `IndexOutOfBoundsError`
    # if the range is invalid.
    def initialize(@allocation : RawAllocation, byte_offset : Int, byte_length : Int)
      @byte_offset = byte_offset.to_i64
      @byte_length = byte_length.to_i64
      if @byte_offset < 0 || @byte_length < 0
        raise ArgumentError.new("Negative buffer offset/length: offset=#{@byte_offset}, length=#{@byte_length}")
      end
      if @byte_offset > @allocation.capacity || @byte_length > @allocation.capacity - @byte_offset
        raise IndexOutOfBoundsError.new(
          "Buffer view [#{@byte_offset}, #{@byte_offset + @byte_length}) exceeds allocation capacity #{@allocation.capacity}"
        )
      end
    end

    protected def initialize(*, unchecked_allocation @allocation : RawAllocation, @byte_offset : Int64, @byte_length : Int64)
    end

    # Returns `byte_length` as `Int32`, raising `OverflowError` if it exceeds `Int32::MAX`.
    def size : Int32
      if @byte_length > Int32::MAX
        raise OverflowError.new("AlignedBuffer byte_length #{@byte_length} exceeds Int32::MAX")
      end
      @byte_length.to_i32
    end

    # Returns `true` if `#release` has already been called on this handle.
    @[AlwaysInline]
    def released? : Bool
      @released.get(:relaxed)
    end

    # Returns the `MemoryPool` that owns this buffer's underlying allocation.
    def pool : MemoryPool
      @allocation.pool
    end

    # Returns the total allocated capacity in bytes of the backing allocation.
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

    # Returns a typed Crystal `Slice(T)` viewing this buffer (no copy).
    # Verifies pointer alignment for `T` and byte-length bounds.
    # Valid only while this `AlignedBuffer` remains live.
    @[AlwaysInline]
    def as_slice(type : T.class, count : Int32? = nil) : Slice(T) forall T
      ptr = data_ptr
      align = alignof(T).to_u64
      if align > 1_u64 && (ptr.address & (align - 1_u64)) != 0_u64
        raise ArgumentError.new(
          "AlignedBuffer pointer 0x#{ptr.address.to_s(16)} is not aligned to #{align} bytes for #{T}"
        )
      end

      elem_size = sizeof(T).to_i64
      if c = count
        raise ArgumentError.new("Negative slice count: #{c}") if c < 0
        needed = c.to_i64 * elem_size
        if needed > @byte_length
          raise IndexOutOfBoundsError.new(
            "Requested #{c} elements (#{needed} bytes) exceeds buffer byte_length #{@byte_length}"
          )
        end
        Slice(T).new(ptr.as(Pointer(T)), c)
      else
        if elem_size == 0
          raise ArgumentError.new("Cannot create slice of zero-sized type #{T}")
        end
        if (@byte_length % elem_size) != 0
          raise ArgumentError.new(
            "AlignedBuffer byte_length #{@byte_length} is not a multiple of sizeof(#{T}) (#{elem_size})"
          )
        end
        elem_count = @byte_length // elem_size
        if elem_count > Int32::MAX
          raise OverflowError.new("Element count #{elem_count} exceeds Int32::MAX")
        end
        Slice(T).new(ptr.as(Pointer(T)), elem_count.to_i32)
      end
    end

    # Returns a Crystal `Bytes` slice viewing this buffer (no copy).
    # Valid only while this `AlignedBuffer` remains live.
    @[AlwaysInline]
    def to_slice : Bytes
      Bytes.new(data_ptr, size)
    end

    # Zero-copy sub-view sharing the same `RawAllocation`.
    def slice(offset : Int, length : Int) : AlignedBuffer
      raise Error.new("Cannot slice a released AlignedBuffer") if @released.get(:relaxed)
      off = offset.to_i64
      len = length.to_i64
      if off < 0 || len < 0 || off > @byte_length || len > @byte_length - off
        raise IndexOutOfBoundsError.new(
          "Buffer slice [#{off}, #{off + len}) out of bounds for length #{@byte_length}"
        )
      end

      @allocation.retain
      AlignedBuffer.new(unchecked_allocation: @allocation, byte_offset: @byte_offset + off, byte_length: len)
    end

    # Returns a new `AlignedBuffer` handle referencing the exact same range.
    def retain : AlignedBuffer
      raise Error.new("Cannot retain a released AlignedBuffer") if @released.get(:relaxed)
      @allocation.retain
      AlignedBuffer.new(unchecked_allocation: @allocation, byte_offset: @byte_offset, byte_length: @byte_length)
    end

    # Explicitly releases this handle, immediately recycling the underlying
    # memory into the `MemoryPool` when the last handle drops.
    @[AlwaysInline]
    def release : Nil
      return if @released.swap(true, :relaxed)
      @allocation.release
    end
  end

  # Growable off-GC byte builder backed by `MemoryPool`.
  # Amortized O(1) appends; converts to an `AlignedBuffer` with zero extra copy
  # via `#finish`.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # builder = Arrow::BufferBuilder.new(16, pool: pool)
  # builder.append("hi".to_slice)
  # builder.append_value(42_u16)
  # buf = builder.finish
  # buf.size # => 4
  # buf.release
  # ```
  class BufferBuilder
    # Backing `MemoryPool` used for buffer allocations.
    getter pool : MemoryPool
    # Number of bytes currently written into this builder.
    getter byte_length : Int64 = 0_i64

    @allocation : RawAllocation?
    @capacity : Int64 = 0_i64

    # Creates a new `BufferBuilder` pre-allocating at least `initial_capacity` bytes from `pool`.
    def initialize(initial_capacity : Int = 64, @pool : MemoryPool = MemoryPool.default)
      cap_req = initial_capacity.to_i64
      raise ArgumentError.new("Negative BufferBuilder initial_capacity: #{cap_req}") if cap_req < 0
      if cap_req > 0
        alloc = @pool.allocate_allocation(cap_req, zero: false)
        @allocation = alloc
        @capacity = alloc.capacity
      end
    end

    # Returns `#byte_length` as `Int32`, raising `OverflowError` if it exceeds `Int32::MAX`.
    def size : Int32
      if @byte_length > Int32::MAX
        raise OverflowError.new("BufferBuilder byte_length #{@byte_length} exceeds Int32::MAX")
      end
      @byte_length.to_i32
    end

    # Returns a raw pointer to the start of the builder's backing memory.
    @[AlwaysInline]
    def data_ptr : Pointer(UInt8)
      if alloc = @allocation
        alloc.pointer
      else
        EMPTY_BUFFER_PTR
      end
    end

    # Ensures there is capacity for at least `additional` more bytes without reallocating.
    @[AlwaysInline]
    def ensure_capacity(additional : Int) : Nil
      add_i64 = additional.to_i64
      return if add_i64 <= 0
      if add_i64 > Int64::MAX - @byte_length
        raise OverflowError.new("BufferBuilder capacity overflow: #{@byte_length} + #{add_i64}")
      end
      needed = @byte_length + add_i64
      return if needed <= @capacity

      new_cap = if @capacity == 0
                  64_i64
                elsif @capacity > Int64::MAX // 2
                  needed
                else
                  @capacity * 2
                end
      new_cap = needed if new_cap < needed

      alloc = @pool.allocate_allocation(new_cap, zero: false)
      if old = @allocation
        if @byte_length > 0
          AlignedLibC.memcpy(alloc.pointer.as(Void*), old.pointer.as(Void*), @byte_length.to_u64)
        end
        old.release
      end
      @allocation = alloc
      @capacity = alloc.capacity
    end

    # Copies `count` bytes from `src` to the end of the builder.
    @[AlwaysInline]
    def append_bytes(src : Pointer(UInt8), count : Int32) : Nil
      return if count <= 0
      ensure_capacity(count)
      AlignedLibC.memcpy((data_ptr + @byte_length).as(Void*), src.as(Void*), count.to_u64)
      @byte_length += count.to_i64
    end

    # Appends all bytes from `bytes` to the builder.
    @[AlwaysInline]
    def append(bytes : Bytes) : Nil
      append_bytes(bytes.to_unsafe, bytes.size)
    end

    # Appends the raw in-memory byte representation of `value` to the builder.
    @[AlwaysInline]
    def append_value(value : T) : Nil forall T
      sz = sizeof(T)
      ensure_capacity(sz)
      v = value
      Intrinsics.memcpy((data_ptr + @byte_length).as(Void*), pointerof(v).as(Void*), sz.to_u64, false)
      @byte_length += sz.to_i64
    end

    # Advances `#byte_length` by `count` bytes after writing directly via `#data_ptr`.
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
        if len == 0
          alloc.release
          AlignedBuffer.allocate(0_i64, pool: @pool)
        else
          AlignedBuffer.new(unchecked_allocation: alloc, byte_offset: 0_i64, byte_length: len)
        end
      else
        AlignedBuffer.allocate(0_i64, pool: @pool)
      end
    end

    # Releases the backing allocation and resets this builder to empty.
    def release : Nil
      if alloc = @allocation
        @allocation = nil
        @byte_length = 0_i64
        @capacity = 0_i64
        alloc.release
      end
    end
  end

  # Growable, typed off-GC element builder backed by a 64-byte aligned `RawAllocation`.
  #
  # Eliminates untyped byte offset bookkeeping and `memcpy` overhead on hot append
  # paths via a direct typed `Pointer(T)` and single-branch `grow` check.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # builder = Arrow::TypedBufferBuilder(Int32).new(4, pool: pool)
  # builder << 1 << 2 << 3
  # buf = builder.finish
  # buf.as_slice(Int32).to_a # => [1, 2, 3]
  # buf.release
  # ```
  class TypedBufferBuilder(T)
    include Indexable::Mutable(T)

    # Backing `MemoryPool` used for allocations.
    getter pool : MemoryPool

    @allocation : RawAllocation? = nil
    @ptr : Pointer(T) = Pointer(T).null
    @length : Int32 = 0
    @capacity : Int32 = 0

    # Creates a new `TypedBufferBuilder(T)` pre-allocating space for `initial_capacity` elements.
    def initialize(initial_capacity : Int32 = 64, @pool : MemoryPool = MemoryPool.default)
      raise ArgumentError.new("Negative TypedBufferBuilder initial_capacity: #{initial_capacity}") if initial_capacity < 0
      if initial_capacity > 0
        elem_size = sizeof(T).to_i64
        byte_req = initial_capacity.to_i64 * elem_size
        alloc = @pool.allocate_allocation(byte_req, zero: false)
        @allocation = alloc
        @ptr = alloc.pointer.as(Pointer(T))
        @capacity = Math.min(alloc.capacity // elem_size, Int32::MAX.to_i64).to_i32
      end
    end

    @[AlwaysInline]
    def size : Int32
      @length
    end

    # Number of elements currently written into this builder.
    @[AlwaysInline]
    def length : Int32
      @length
    end

    # Current element capacity before the next reallocation.
    @[AlwaysInline]
    def capacity : Int32
      @capacity
    end

    @[AlwaysInline]
    def empty? : Bool
      @length == 0
    end

    # Total number of bytes currently occupied by written elements.
    @[AlwaysInline]
    def byte_length : Int64
      @length.to_i64 * sizeof(T).to_i64
    end

    # Typed pointer to the start of the element buffer.
    @[AlwaysInline]
    def data_ptr : Pointer(T)
      @ptr.null? ? EMPTY_BUFFER_PTR.as(Pointer(T)) : @ptr
    end

    # Appends a single `value` of type `T`, growing the backing buffer if needed.
    @[AlwaysInline]
    def append(value : T) : Nil
      len = @length
      grow(len.to_i64 + 1_i64) if len == @capacity
      @ptr[len] = value
      @length = len &+ 1
    end

    # Appends `value` and returns `self` for chaining.
    @[AlwaysInline]
    def <<(value : T) : self
      append(value)
      self
    end

    # Bulk-appends all elements from `slice` using `memcpy`.
    def append_slice(slice : Slice(T)) : Nil
      count = slice.size
      return if count == 0
      needed = @length.to_i64 + count.to_i64
      grow(needed) if needed > @capacity.to_i64
      AlignedLibC.memcpy(
        (@ptr + @length).as(Void*),
        slice.to_unsafe.as(Void*),
        (count.to_i64 * sizeof(T).to_i64).to_u64
      )
      @length = needed.to_i32
    end

    # Ensures capacity for at least `additional` more elements without reallocating.
    def ensure_capacity(additional : Int32) : Nil
      return if additional <= 0
      needed = @length.to_i64 + additional.to_i64
      grow(needed) if needed > @capacity.to_i64
    end

    @[AlwaysInline]
    def unsafe_fetch(index : Int) : T
      @ptr[index]
    end

    @[AlwaysInline]
    def unsafe_put(index : Int, value : T)
      @ptr[index] = value
    end

    @[AlwaysInline]
    def [](index : Int) : T
      fetch(index) { raise IndexOutOfBoundsError.new("TypedBufferBuilder index #{index} out of bounds for size #{@length}") }
    end

    @[AlwaysInline]
    def []=(index : Int, value : T) : T
      idx = check_index_out_of_bounds(index) do
        raise IndexOutOfBoundsError.new("TypedBufferBuilder index #{index} out of bounds for size #{@length}")
      end
      unsafe_put(idx, value)
      value
    end

    def hash(hasher)
      hasher.reference(self)
    end

    # Returns a live `Slice(T)` view over the elements currently written.
    @[AlwaysInline]
    def as_slice : Slice(T)
      Slice(T).new(data_ptr, @length)
    end

    # Shortens the builder to `new_length` elements without reallocating.
    def truncate(new_length : Int32) : Nil
      if new_length < 0 || new_length > @length
        raise ArgumentError.new("Invalid truncate length #{new_length} for size #{@length}")
      end
      @length = new_length
    end

    # Transfers ownership of the backing allocation into an `AlignedBuffer`.
    def finish : AlignedBuffer
      alloc = @allocation
      blen = byte_length
      @allocation = nil
      @ptr = Pointer(T).null
      @length = 0
      @capacity = 0

      if alloc
        if blen == 0
          alloc.release
          AlignedBuffer.allocate(0_i64, pool: @pool)
        else
          AlignedBuffer.new(unchecked_allocation: alloc, byte_offset: 0_i64, byte_length: blen)
        end
      else
        AlignedBuffer.allocate(0_i64, pool: @pool)
      end
    end

    # Releases the backing allocation and resets this builder to empty.
    def release : Nil
      if alloc = @allocation
        @allocation = nil
        @ptr = Pointer(T).null
        @length = 0
        @capacity = 0
        alloc.release
      end
    end

    @[NoInline]
    private def grow(needed : Int64) : Nil
      if needed > Int32::MAX
        raise OverflowError.new("TypedBufferBuilder length #{needed} exceeds Int32::MAX")
      end
      elem_size = sizeof(T).to_i64
      min_elems = Math.max(64_i64 // elem_size, 1_i64)
      doubled = @capacity == 0 ? min_elems : @capacity.to_i64 * 2_i64
      new_cap_elems = Math.max(doubled, needed)
      new_cap_elems = Int32::MAX.to_i64 if new_cap_elems > Int32::MAX.to_i64

      if new_cap_elems > Int64::MAX // elem_size
        raise OverflowError.new("TypedBufferBuilder byte capacity overflow for #{new_cap_elems} elements of size #{elem_size}")
      end
      byte_req = new_cap_elems * elem_size
      alloc = @pool.allocate_allocation(byte_req, zero: false)
      raw = alloc.pointer
      if old = @allocation
        if @length > 0
          AlignedLibC.memcpy(raw.as(Void*), old.pointer.as(Void*), (@length.to_i64 * elem_size).to_u64)
        end
        old.release
      end
      @allocation = alloc
      @ptr = raw.as(Pointer(T))
      @capacity = Math.min(alloc.capacity // elem_size, Int32::MAX.to_i64).to_i32
    end
  end

  # Write-only off-GC `IO` backed by `BufferBuilder` (from a `MemoryPool`).
  # Ideal for serializing large Parquet/Vortex/Arrow artifacts without inflating
  # the Boehm GC heap via doubling `IO::Memory` buffers.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # io = Arrow::AlignedBufferIO.new(128, pool: pool)
  # io << "arrow-ipc"
  # buf = io.finish
  # String.new(buf.to_slice) # => "arrow-ipc"
  # buf.release
  # ```
  class AlignedBufferIO < IO
    @builder : BufferBuilder

    # Creates a new `AlignedBufferIO` pre-allocating `initial_capacity` bytes from `pool`.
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

    # Returns the total number of bytes written so far.
    def size : Int64
      @builder.byte_length
    end

    # Returns a zero-copy `Bytes` view over all bytes written so far.
    def to_slice : Bytes
      Bytes.new(@builder.data_ptr, @builder.size)
    end

    # Transfers ownership of the written bytes into an `AlignedBuffer` and resets this IO.
    def finish : AlignedBuffer
      @builder.finish
    end

    # Releases the underlying buffer memory without producing an `AlignedBuffer`.
    def release : Nil
      @builder.release
    end
  end
end
