require "c/signal"
require "./memory_pool"
require "./aligned_buffer"

# A build in which the use of a buffer that was garbage-collected too early cannot go
# unnoticed. Any shard that uses arrow-buffer gets it with
#
# ```console
# $ crystal spec --release -Darrow_gc_stress
# $ crystal spec --release -Darrow_gc_stress -Dexecution_context
# ```
#
# - The garbage collector runs before each buffer allocation, and before one in
#   `ARROW_GC_STRESS_EVERY` allocations on the GC heap (default 211; 0 turns that off).
#   With `-Dexecution_context` a thread also collects without a pause.
# - The finalizer of a buffer makes its pages inaccessible instead of unmapping them. Code
#   that still uses them is reported with a backtrace and goes on with the old contents, so
#   that one run finds every such place. The specs fail in the end.
#
# Only optimised builds are of interest: without `--release` variables stay on the stack.
# Each buffer takes at least a page, so this is not for production.
{% unless flag?(:unix) %}
  {% raise "-Darrow_gc_stress needs a Unix system" %}
{% end %}

# C bindings for `mprotect` used to quarantine finalized buffer pages under `-Darrow_gc_stress`.
lib LibC
  # Changes memory protection on `[addr, addr + len)` to `prot`.
  fun arrow_mprotect = mprotect(addr : Void*, len : SizeT, prot : Int) : Int
end

module Arrow
  # :nodoc:
  # Quarantine and signal-handling harness for `-Darrow_gc_stress`.
  module GCStress
    # Finalized buffers kept inaccessible. Older ones are unmapped to limit the memory
    # and the number of mappings, of which Linux allows a process 65,530.
    QUARANTINE = 4096
    # Backtraces printed at most.
    REPORTS = 200

    # {address, capacity} of the finalized buffers, outside of the GC heap as finalizers write it.
    @@quarantine : Pointer({UInt64, Int64}) = begin
      list = LibC.malloc(QUARANTINE * sizeof({UInt64, Int64})).as({UInt64, Int64}*)
      list.clear(QUARANTINE)
      list
    end
    @@finalized = Atomic(Int64).new(0_i64)
    @@faults = Atomic(Int32).new(0)
    # Literals, as the very first allocation reads them. Threads may miscount.
    @@enabled = false
    @@every = 0_i64
    @@countdown = 0_i64
    @@previous_segv = LibC::Sigaction.new
    @@previous_bus = LibC::Sigaction.new

    # Number of times a finalized buffer was used.
    def self.faults : Int32
      @@faults.get
    end

    # Number of buffers whose memory was freed by the garbage collector.
    def self.finalized : Int64
      @@finalized.get
    end

    # Installs `SIGSEGV`/`SIGBUS` handlers and activates GC stress mode.
    def self.start : Nil
      action = LibC::Sigaction.new
      action.sa_flags = LibC::SA_ONSTACK | LibC::SA_SIGINFO
      action.sa_sigaction = LibC::SigactionHandlerT.new { |signal, info, data| handle(signal, info, data) }
      LibC.sigemptyset(pointerof(action.@sa_mask))
      LibC.sigaction(LibC::SIGSEGV, pointerof(action), pointerof(@@previous_segv))
      LibC.sigaction(LibC::SIGBUS, pointerof(action), pointerof(@@previous_bus))
      @@every = (ENV["ARROW_GC_STRESS_EVERY"]? || "211").to_i64
      @@countdown = @@every
      @@enabled = true
      {% if flag?(:execution_context) %}
        Thread.new(name: "gc-stress") { loop { GC.collect } }
      {% end %}
    end

    # Clears residual stack pointers and triggers a garbage collection when enabled.
    def self.collect : Nil
      return unless @@enabled
      clear_stack
      GC.collect
    end

    # Overwrites addresses that calls which returned left behind on the stack, as the
    # collector's own calls have gaps there.
    @[NoInline]
    private def self.clear_stack : Nil
      unused = uninitialized StaticArray(UInt8, 4096)
      Intrinsics.memset(unused.to_unsafe.as(Void*), 0_u8, 4096, true)
    end

    # Counts GC heap allocations and triggers a collection every `@@every` allocations.
    def self.heap_allocation : Nil
      return if @@every == 0
      @@countdown &-= 1
      return if @@countdown > 0
      @@countdown = @@every
      GC.collect
    end

    # Called by finalizers: takes no lock and does not allocate.
    def self.quarantine(pointer : Pointer(UInt8), capacity : Int64) : Nil
      slot = @@quarantine + (@@finalized.add(1_i64) % QUARANTINE)
      old = slot.value
      slot.value = {pointer.address, capacity}
      LibC.arrow_mprotect(pointer.as(Void*), capacity, LibC::PROT_NONE)
      LibC.munmap(Pointer(Void).new(old[0]), old[1]) unless old[0] == 0
    end

    # Signal handler for `SIGSEGV`/`SIGBUS` that reports accesses to quarantined buffers
    # and restores read/write permissions so execution can continue.
    private def self.handle(signal, info, data) : Nil
      address = info.value.si_addr.address
      QUARANTINE.times do |i|
        start, capacity = @@quarantine[i]
        next unless start <= address < start &+ capacity.to_u64
        count = @@faults.add(1)
        if count < REPORTS
          Crystal::System.print_error "A buffer of %lld bytes was used after its owner was garbage-collected (byte %lld):\n",
            capacity, (address - start).to_i64
          Exception::CallStack.print_backtrace
        end
        LibC.arrow_mprotect(Pointer(Void).new(start), capacity, LibC::PROT_READ | LibC::PROT_WRITE)
        return
      end
      (signal == LibC::SIGBUS ? @@previous_bus : @@previous_segv).sa_sigaction.call(signal, info, data)
    end
  end

  # Reopens `RawAllocation` to quarantine finalized pages instead of unmapping them.
  class RawAllocation
    # Detaches the buffer pointer and marks its pages inaccessible via `GCStress.quarantine`.
    def release_from_finalizer : Nil
      return if @capacity == 0 || @pointer.null?
      pointer = @pointer
      @pointer = Pointer(UInt8).null
      if @refcount.get(:relaxed) > 0 && (pool = @pool)
        pool.forget_from_finalizer(@capacity)
      end
      GCStress.quarantine(pointer, @capacity)
    end
  end

  # Reopens `MemoryPool` to force page-isolated `mmap` allocations and eager GC under `-Darrow_gc_stress`.
  class MemoryPool
    # Runs `GCStress.collect` before delegating to the standard allocation path.
    protected def allocate_allocation(min_bytes : Int64, zero : Bool = false) : RawAllocation
      GCStress.collect
      previous_def
    end

    # Runs `GCStress.collect` before delegating to the standard raw allocation path.
    def allocate_raw(min_bytes : Int64, zero : Bool = false) : {Pointer(UInt8), Int64}
      GCStress.collect
      previous_def
    end

    # Decrements live allocation count and reserved bytes for a finalized buffer without freeing its pages.
    protected def forget_from_finalizer(capacity : Int64) : Nil
      @live_allocations.sub(1_i64, :relaxed)
      unreserve(capacity)
    end

    # Each buffer gets its own pages.
    private def os_alloc(capacity : Int64) : {Pointer(Void), Bool}
      pages = LibC.mmap(
        Pointer(Void).null, capacity, LibC::PROT_READ | LibC::PROT_WRITE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0,
      )
      pages == LibC::MAP_FAILED ? {Pointer(Void).null, false} : {pages, true}
    end

    # Unmaps a page-isolated allocation back to the OS.
    protected def self.os_free_raw(ptr : Pointer(UInt8), capacity : Int64) : Nil
      LibC.munmap(ptr.as(Void*), capacity)
    end
  end
end

# Reopens `GC` to hook heap allocations when `-Darrow_gc_stress` is enabled.
module GC
  # :nodoc:
  def self.malloc(size : LibC::SizeT) : Void*
    Arrow::GCStress.heap_allocation
    previous_def
  end

  # :nodoc:
  def self.malloc_atomic(size : LibC::SizeT) : Void*
    Arrow::GCStress.heap_allocation
    previous_def
  end
end

Arrow::GCStress.start

{% if @top_level.has_constant?("Spec") %}
  Spec.after_suite do
    STDERR.puts "GC stress: #{Arrow::GCStress.finalized} buffers finalized, #{Arrow::GCStress.faults} used afterwards"
    abort "Buffers were used after their owner was garbage-collected" if Arrow::GCStress.faults > 0
  end
{% else %}
  at_exit do |status|
    STDERR.puts "GC stress: #{Arrow::GCStress.finalized} buffers finalized, #{Arrow::GCStress.faults} used afterwards"
    LibC._exit(1) if status == 0 && Arrow::GCStress.faults > 0
  end
{% end %}
