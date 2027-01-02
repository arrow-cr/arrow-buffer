require "../arrow-buffer"

module Arrow
  # For the specs of code that works with raw pointers. Not part of `require "arrow-buffer"`,
  # because it changes `MemoryPool`.
  #
  # Within `.run`, the garbage collector runs before each allocation of a buffer, and the
  # memory of a buffer that is freed by its finalizer is filled with `0xDD` and never used
  # again. A kernel that uses a pointer after the last use of its owner, see
  # `Arrow.keep_alive`, then returns wrong values or raises.
  #
  # It only finds that in optimised builds (`crystal spec --release`), and only if nothing
  # else refers to the arguments of the kernel:
  #
  # ```
  # require "arrow-buffer/arrow/eager_gc"
  #
  # kept = numbers # returns a new array
  # expected = Kernels.double(kept).to_a
  # Arrow::EagerGC.run { Kernels.double(numbers).to_a }.should eq(expected)
  # ```
  module EagerGC
    # :nodoc:
    class_getter? running = false
    @@finalized = Atomic(Int64).new(0_i64)

    # Runs `block` with eager garbage collection and finalizer poisoning enabled.
    def self.run(& : -> T) : T forall T
      @@running = true
      begin
        yield
      ensure
        @@running = false
      end
    end

    # Number of buffers whose memory was freed by their finalizer within `.run`.
    def self.finalized : Int64
      @@finalized.get
    end

    # Runs the garbage collector if called within `.run`, as every allocation of a buffer
    # does. For blocks passed to methods that allocate no buffers themselves.
    def self.collect : Nil
      return unless @@running
      clear_stack
      # Builds with several threads free memory at the second collection.
      2.times { GC.collect }
    end

    # Overwrites addresses that calls which returned left behind on the stack, as the
    # collector's own calls have gaps there.
    @[NoInline]
    private def self.clear_stack : Nil
      unused = uninitialized StaticArray(UInt8, 16384)
      Intrinsics.memset(unused.to_unsafe.as(Void*), 0_u8, 16384, true)
    end

    # :nodoc:
    def self.poison(pointer : Pointer(UInt8), capacity : Int64) : Nil
      @@finalized.add(1_i64, :relaxed)
      Slice.new(pointer, capacity).fill(0xDD_u8)
    end
  end

  # Reopens `MemoryPool` to trigger `EagerGC.collect` before allocations and poison
  # finalized buffers while `EagerGC.running?` is `true`.
  class MemoryPool
    # Runs `EagerGC.collect` before delegating to the standard allocation path.
    protected def allocate_allocation(min_bytes : Int64, zero : Bool = false) : RawAllocation
      EagerGC.collect
      previous_def
    end

    # Runs `EagerGC.collect` before delegating to the standard raw allocation path.
    def allocate_raw(min_bytes : Int64, zero : Bool = false) : {Pointer(UInt8), Int64}
      EagerGC.collect
      previous_def
    end

    # :nodoc:
    def deallocate_raw_from_finalizer(ptr : Pointer(UInt8), capacity : Int64) : Nil
      return previous_def unless EagerGC.running?
      return if ptr.null? || capacity <= 0 || ptr == EMPTY_BUFFER_PTR
      @live_allocations.sub(1_i64, :relaxed)
      unreserve(capacity)
      EagerGC.poison(ptr, capacity)
    end
  end
end
