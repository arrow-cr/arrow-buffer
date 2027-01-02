require "sync"
require "./errors"

module Arrow
  # :nodoc:
  lib AlignedLibC
    {% if flag?(:win32) %}
      fun aligned_malloc = _aligned_malloc(size : LibC::SizeT, alignment : LibC::SizeT) : Void*
      fun aligned_free = _aligned_free(ptr : Void*) : Void
    {% else %}
      fun posix_memalign(memptr : Void**, alignment : LibC::SizeT, size : LibC::SizeT) : LibC::Int
    {% end %}
    fun free(ptr : Void*) : Void
    fun memset(ptr : Void*, c : LibC::Int, n : LibC::SizeT) : Void*
    fun memcpy(dst : Void*, src : Void*, n : LibC::SizeT) : Void*
    fun memcmp(s1 : Void*, s2 : Void*, n : LibC::SizeT) : LibC::Int
    {% if flag?(:darwin) %}
      fun malloc_zone_pressure_relief(zone : Void*, goal : LibC::SizeT) : LibC::SizeT
    {% end %}
  end

  # Arrow and SIMD (NEON/AVX2/AVX-512) alignment in bytes.
  ALIGNMENT = 64_i64

  # Shared 64-byte aligned, zero-initialized sentinel allocation for 0-byte buffers.
  # Never freed; avoids OS allocator and slab mutex overhead for empty buffers.
  EMPTY_BUFFER_PTR = begin
    raw = Pointer(Void).null
    {% if flag?(:win32) %}
      raw = AlignedLibC.aligned_malloc(ALIGNMENT.to_u64, ALIGNMENT.to_u64)
      if raw.null?
        raise MemoryLimitError.new(ALIGNMENT, 0_i64, 0_i64, "Failed to allocate empty buffer sentinel")
      end
    {% else %}
      rc = AlignedLibC.posix_memalign(pointerof(raw), ALIGNMENT.to_u64, ALIGNMENT.to_u64)
      if rc != 0 || raw.null?
        raise MemoryLimitError.new(ALIGNMENT, 0_i64, 0_i64, "Failed to allocate empty buffer sentinel")
      end
    {% end %}
    AlignedLibC.memset(raw, 0, ALIGNMENT.to_u64)
    raw.as(Pointer(UInt8))
  end

  # Tracks and bounds off-GC columnar memory allocations.
  #
  # Supports:
  # - Exact atomic byte accounting (`used_bytes`, `peak_bytes`, `live_allocations`)
  # - Optional hard memory limit (`limit_bytes`) raising `Arrow::MemoryLimitError`
  # - Power-of-two size-class slab caching on explicit release so hot streaming
  #   micro-batches recycle memory without calling into the OS allocator.
  # - A second, separately bounded cache for buffers above 8 MiB, so repeated large
  #   kernel outputs reuse mapped pages instead of page-faulting every time.
  #
  # Thread-safe across `Fiber::ExecutionContext::Parallel` workers.
  #
  # ```
  # pool = Arrow::MemoryPool.new(limit_bytes: 16_i64 * 1024 * 1024)
  # buf = Arrow::AlignedBuffer.allocate(1024, pool: pool, zero: true)
  # pool.used_bytes # => 1024
  # buf.release
  # pool.used_bytes # => 0
  # pool.trim_cache
  # ```
  class MemoryPool
    # Power-of-two shift for the smallest slab bucket (`1 << 6` = 64 bytes).
    MIN_SLAB_SHIFT = 6
    # Power-of-two shift for the largest slab bucket (`1 << 23` = 8 MiB).
    MAX_SLAB_SHIFT = 23
    # Total number of power-of-two slab buckets managed by the pool.
    SLAB_BUCKETS = MAX_SLAB_SHIFT - MIN_SLAB_SHIFT + 1
    # Allocations >= 16 KiB (1 ARM64 macOS page / 4 x86_64 pages) use direct
    # anonymous mmap/munmap on slab miss & eviction so large transient columnar
    # buffers return physical pages immediately to the OS instead of staying
    # pinned in libmalloc's MALLOC_SMALL/MALLOC_LARGE empty-page caches.
    MMAP_THRESHOLD = 16_384_i64

    # Default `#max_cache_bytes` (64 MiB).
    DEFAULT_MAX_CACHE_BYTES = 64_i64 * 1024 * 1024
    # Default `#max_large_cache_bytes` (256 MiB) when no cache budget is given explicitly.
    DEFAULT_MAX_LARGE_CACHE_BYTES = 256_i64 * 1024 * 1024
    # Largest buffer kept in a power-of-two slab bucket; bigger ones use the large-buffer cache.
    private MAX_SLAB_BYTES = 1_i64 << MAX_SLAB_SHIFT

    # Optional hard byte limit enforced across live allocations and reservations (`nil` = unbounded).
    getter limit_bytes : Int64?
    # Maximum number of bytes retained in the slab cache for fast reuse of buffers up to 8 MiB.
    getter max_cache_bytes : Int64
    # Maximum number of bytes retained in the cache of buffers above 8 MiB.
    getter max_large_cache_bytes : Int64

    @used_bytes = Atomic(Int64).new(0_i64)
    @peak_bytes = Atomic(Int64).new(0_i64)
    @live_allocations = Atomic(Int64).new(0_i64)
    # Bytes in the slab buckets; `@large_cached_bytes` counts the large-buffer cache.
    @cached_bytes = Atomic(Int64).new(0_i64)
    @large_cached_bytes = Atomic(Int64).new(0_i64)
    @slab_hits = Atomic(Int64).new(0_i64)
    @slab_misses = Atomic(Int64).new(0_i64)

    # Lightweight per-bucket spinlock for nanosecond-scale slab push/pop.
    # Yields to the Crystal scheduler if contended so ExecutionContext::Parallel
    # never livelocks even when fiber count exceeds core count.
    private class SlabLock
      @state = Atomic(UInt8).new(0_u8)

      # Acquires the spinlock, falling back to `#lock_slow` on contention.
      @[AlwaysInline]
      def lock : Nil
        return if @state.swap(1_u8, :acquire) == 0_u8
        lock_slow
      end

      # Spins briefly with `Intrinsics.pause` and yields to the scheduler until the lock is acquired.
      @[NoInline]
      private def lock_slow : Nil
        spins = 0
        loop do
          while @state.get(:relaxed) != 0_u8
            spins &+= 1
            if spins > 64
              Fiber.yield
              spins = 0
            else
              Intrinsics.pause
            end
          end
          return if @state.swap(1_u8, :acquire) == 0_u8
        end
      end

      # Releases the spinlock.
      @[AlwaysInline]
      def unlock : Nil
        @state.set(0_u8, :release)
      end
    end

    @slab_locks : Array(SlabLock)
    @slabs : Array(Array(RawAllocation))
    # Cached buffers above 8 MiB, oldest first. Never longer than `max_large_cache_bytes / 8 MiB`.
    @large : Array(RawAllocation)
    @large_lock = SlabLock.new

    # Process-wide default unbounded pool (convenience for callers that don't
    # pass an explicit session pool).
    class_getter default : MemoryPool = MemoryPool.new

    # Creates a new `MemoryPool` with an optional hard `limit_bytes` cap.
    #
    # `max_cache_bytes` bounds the cache of buffers up to 8 MiB (default 64 MiB) and
    # `max_large_cache_bytes` the cache of bigger ones (default 256 MiB). Giving only
    # `max_cache_bytes` makes it the bound of the whole cache: the large-buffer cache
    # then stays off unless it is given a budget too.
    def initialize(
      @limit_bytes : Int64? = nil,
      max_cache_bytes : Int64? = nil,
      max_large_cache_bytes : Int64? = nil,
    )
      @max_cache_bytes = max_cache_bytes || DEFAULT_MAX_CACHE_BYTES
      @max_large_cache_bytes = max_large_cache_bytes || (max_cache_bytes ? 0_i64 : DEFAULT_MAX_LARGE_CACHE_BYTES)
      @slab_locks = Array(SlabLock).new(SLAB_BUCKETS) { SlabLock.new }
      @slabs = Array(Array(RawAllocation)).new(SLAB_BUCKETS) { [] of RawAllocation }
      @large = [] of RawAllocation
    end

    # Opens a scoped `MemoryPool`, yields it to the block, and trims all cached slabs
    # back to the OS in an `ensure` block when the scope exits.
    #
    # ```
    # Arrow::MemoryPool.open(limit_bytes: 16_i64 * 1024 * 1024) do |pool|
    #   Arrow::AlignedBuffer.allocate(1024, pool: pool, zero: true) do |buf|
    #     buf.size # => 1024
    #   end
    # end
    # ```
    def self.open(
      limit_bytes : Int64? = nil,
      max_cache_bytes : Int64? = nil,
      max_large_cache_bytes : Int64? = nil,
      & : MemoryPool -> U
    ) : U forall U
      pool = new(
        limit_bytes: limit_bytes,
        max_cache_bytes: max_cache_bytes,
        max_large_cache_bytes: max_large_cache_bytes,
      )
      begin
        yield pool
      ensure
        pool.trim_cache
      end
    end

    # Current bytes held by live allocations and manual reservations.
    def used_bytes : Int64
      @used_bytes.get
    end

    # High-water mark of `used_bytes` observed over the lifetime of this pool.
    def peak_bytes : Int64
      @peak_bytes.get(:relaxed)
    end

    # Number of currently live (unreleased) off-GC buffer allocations.
    def live_allocations : Int64
      @live_allocations.get(:relaxed)
    end

    # Bytes currently retained in the pool's caches (slabs and large buffers) for fast reuse.
    @[AlwaysInline]
    def cached_bytes : Int64
      @cached_bytes.get + @large_cached_bytes.get
    end

    # Combined live and slab-cached bytes (`used_bytes + cached_bytes`).
    def total_allocated_bytes : Int64
      @used_bytes.get + cached_bytes
    end

    # Total allocations satisfied from the slab cache without hitting the OS allocator.
    def slab_hits : Int64
      @slab_hits.get(:relaxed)
    end

    # Total allocations that missed the slab cache and called into the OS allocator.
    def slab_misses : Int64
      @slab_misses.get(:relaxed)
    end

    # Reserves `bytes` against this pool's accounting & optional limit.
    def reserve(bytes : Int64) : Nil
      reserve_internal(bytes, trim_excess_cache: true)
    end

    # Releases previously reserved `bytes` from accounting.
    # Safe to call from GC finalizers (pure lock-free atomic).
    @[AlwaysInline]
    def unreserve(bytes : Int64) : Nil
      return if bytes <= 0
      @used_bytes.sub(bytes, :relaxed)
    end

    # Allocates (or recycles from cache) a `RawAllocation` with capacity >= `min_bytes`.
    # Recycling `RawAllocation` objects avoids per-buffer Boehm GC finalizer registration overhead.
    protected def allocate_allocation(min_bytes : Int64, zero : Bool = false) : RawAllocation
      raise ArgumentError.new("Cannot allocate negative size: #{min_bytes}") if min_bytes < 0
      return RawAllocation.empty(self) if min_bytes == 0

      capacity = aligned_capacity(min_bytes)
      if alloc = take_cached(capacity)
        alloc.reactivate(self)
        @slab_hits.add(1_i64, :relaxed)
        AlignedLibC.memset(alloc.pointer.as(Void*), 0, alloc.capacity.to_u64) if zero
        @live_allocations.add(1_i64, :relaxed)
        alloc
      else
        RawAllocation.new(allocate_fresh(capacity, zero), capacity, self)
      end
    end

    # Recycles a live `RawAllocation` (whose refcount just hit 0) into a cache
    # without registering a new Boehm GC finalizer, or frees it back to the OS.
    protected def recycle_or_free_allocation(alloc : RawAllocation) : Nil
      capacity = alloc.capacity
      ptr = alloc.pointer
      return if ptr.null? || capacity <= 0 || ptr == EMPTY_BUFFER_PTR

      @live_allocations.sub(1_i64, :relaxed)
      unreserve(capacity)

      if reserve_cache(capacity)
        alloc.deactivate_into_slab
        push_cached(alloc)
      else
        freed_ptr = alloc.detach_pointer
        os_free(freed_ptr, capacity) unless freed_ptr.null?
      end
    end

    # Allocates a 64-byte aligned off-GC buffer with capacity >= `min_bytes`.
    # Returns `{pointer, actual_capacity}`.
    def allocate_raw(min_bytes : Int64, zero : Bool = false) : {Pointer(UInt8), Int64}
      raise ArgumentError.new("Cannot allocate negative size: #{min_bytes}") if min_bytes < 0
      return {EMPTY_BUFFER_PTR, 0_i64} if min_bytes == 0

      capacity = aligned_capacity(min_bytes)
      if alloc = take_cached(capacity)
        capacity = alloc.capacity
        ptr = alloc.detach_pointer
        @slab_hits.add(1_i64, :relaxed)
        AlignedLibC.memset(ptr.as(Void*), 0, capacity.to_u64) if zero
        @live_allocations.add(1_i64, :relaxed)
        {ptr, capacity}
      else
        {allocate_fresh(capacity, zero), capacity}
      end
    end

    # Returns an allocation explicitly from application/operator code.
    # Recycles into a cache when eligible.
    def deallocate_raw(ptr : Pointer(UInt8), capacity : Int64) : Nil
      return if ptr.null? || capacity <= 0 || ptr == EMPTY_BUFFER_PTR

      @live_allocations.sub(1_i64, :relaxed)
      unreserve(capacity)

      if reserve_cache(capacity)
        push_cached(RawAllocation.new_cached(ptr, capacity))
      else
        os_free(ptr, capacity)
      end
    end

    # Reserves `capacity` bytes and pops a cached buffer for them, or returns `nil`
    # on a cache miss with the `capacity` bytes still reserved for `#allocate_fresh`.
    @[AlwaysInline]
    private def take_cached(capacity : Int64) : RawAllocation?
      if capacity > MAX_SLAB_BYTES
        return take_cached_large(capacity)
      end

      reserve_internal(capacity, trim_excess_cache: false)
      bucket = slab_bucket_for(capacity)
      return nil unless bucket && @max_cache_bytes > 0

      lock = @slab_locks.unsafe_fetch(bucket)
      lock.lock
      list = @slabs.unsafe_fetch(bucket)
      alloc = list.pop?
      lock.unlock
      @cached_bytes.sub(capacity, :relaxed) if alloc
      alloc
    end

    # Best fit among cached large buffers: at most a quarter bigger than requested,
    # because the whole buffer counts as used while it is live.
    private def take_cached_large(capacity : Int64) : RawAllocation?
      alloc : RawAllocation? = nil
      if @large_cached_bytes.get(:relaxed) >= capacity
        max_capacity = capacity + (capacity >> 2)
        @large_lock.lock
        best = -1
        best_capacity = Int64::MAX
        i = @large.size - 1
        while i >= 0
          candidate = @large.unsafe_fetch(i).capacity
          if candidate >= capacity && candidate <= max_capacity && candidate < best_capacity
            best = i
            best_capacity = candidate
          end
          i -= 1
        end
        alloc = @large.delete_at(best) if best >= 0
        @large_lock.unlock
      end

      unless alloc
        reserve_internal(capacity, trim_excess_cache: false)
        return nil
      end

      @large_cached_bytes.sub(alloc.capacity, :relaxed)
      begin
        reserve_internal(alloc.capacity, trim_excess_cache: false)
        alloc
      rescue MemoryLimitError
        # The exact size may still fit where the slightly bigger buffer does not.
        os_free(alloc.detach_pointer, alloc.capacity)
        reserve_internal(capacity, trim_excess_cache: false)
        nil
      end
    end

    # Maps `capacity` already reserved bytes from the OS, releasing the reservation on failure.
    private def allocate_fresh(capacity : Int64, zero : Bool) : Pointer(UInt8)
      @slab_misses.add(1_i64, :relaxed)
      # Strictly enforce `limit_bytes` across live + cached OS memory before
      # asking the OS allocator for fresh bytes.
      if limit = @limit_bytes
        used_now = @used_bytes.get
        trim_cache_to(limit - used_now) if used_now + cached_bytes > limit
      end

      raw, fresh_mmap = os_alloc(capacity)
      if raw.null? && cached_bytes > 0
        trim_cache
        raw, fresh_mmap = os_alloc(capacity)
      end
      if raw.null?
        unreserve(capacity)
        raise MemoryLimitError.new(
          capacity, used_bytes, @limit_bytes || Int64::MAX,
          "off-GC allocation failed for #{capacity} bytes"
        )
      end
      # Fresh anonymous mmap pages are guaranteed zero-filled by the OS kernel.
      AlignedLibC.memset(raw, 0, capacity.to_u64) if zero && !fresh_mmap
      @live_allocations.add(1_i64, :relaxed)
      raw.as(Pointer(UInt8))
    end

    # Claims cache budget for a buffer of `capacity` bytes, returning `false` when it
    # does not belong in a cache. Large buffers push out older large ones; slabs do not evict.
    private def reserve_cache(capacity : Int64) : Bool
      if capacity > MAX_SLAB_BYTES
        return false if capacity > @max_large_cache_bytes
        evict_large_to(@max_large_cache_bytes - capacity)
        reserve_cache_bytes(capacity, @large_cached_bytes, @max_large_cache_bytes)
      else
        return false if capacity > @max_cache_bytes || slab_bucket_for(capacity).nil?
        reserve_cache_bytes(capacity, @cached_bytes, @max_cache_bytes)
      end
    end

    # Atomically reserves `capacity` bytes in `counter` up to `budget` and `@limit_bytes`.
    private macro reserve_cache_bytes(capacity, counter, budget)
      loop do
        cur_cached = {{counter}}.get(:relaxed)
        next_cached = cur_cached + {{capacity}}
        break false if next_cached > {{budget}}
        limit = @limit_bytes
        break false if limit && @used_bytes.get + cached_bytes + {{capacity}} > limit
        _, swapped = {{counter}}.compare_and_set(cur_cached, next_cached)
        next unless swapped
        # Another thread may have claimed the same headroom through the other counter.
        if limit && @used_bytes.get + cached_bytes > limit
          {{counter}}.sub({{capacity}})
          break false
        end
        break true
      end
    end

    # Pushes a detached `RawAllocation` into either its slab bucket or the large-buffer cache.
    @[AlwaysInline]
    private def push_cached(alloc : RawAllocation) : Nil
      if bucket = slab_bucket_for(alloc.capacity)
        lock = @slab_locks.unsafe_fetch(bucket)
        lock.lock
        @slabs.unsafe_fetch(bucket) << alloc
        lock.unlock
      else
        @large_lock.lock
        @large << alloc
        @large_lock.unlock
      end
    end

    # Frees the oldest large buffers until at most `target` bytes of them stay cached.
    private def evict_large_to(target : Int64) : Int64
      freed = 0_i64
      while @large_cached_bytes.get > target
        @large_lock.lock
        alloc = @large.shift?
        @large_lock.unlock
        break unless alloc
        capacity = alloc.capacity
        os_free(alloc.detach_pointer, capacity)
        @large_cached_bytes.sub(capacity, :relaxed)
        freed += capacity
      end
      freed
    end

    # Finalizer-safe deallocation path: NEVER acquires a mutex (avoids Boehm GC
    # finalizer deadlocks). Always frees directly to OS/libc and updates atomics.
    def deallocate_raw_from_finalizer(ptr : Pointer(UInt8), capacity : Int64) : Nil
      return if ptr.null? || capacity <= 0 || ptr == EMPTY_BUFFER_PTR

      @live_allocations.sub(1_i64, :relaxed)
      unreserve(capacity)
      os_free(ptr, capacity)
    end

    # Frees all cached buffers back to the OS and returns the number of bytes freed.
    def trim_cache : Int64
      freed = evict_large_to(0_i64)
      SLAB_BUCKETS.times do |idx|
        cap = 1_i64 << (MIN_SLAB_SHIFT + idx)
        lock = @slab_locks.unsafe_fetch(idx)
        lock.lock
        begin
          list = @slabs[idx]
          until list.empty?
            alloc = list.pop
            ptr = alloc.detach_pointer
            os_free(ptr, cap) unless ptr.null?
            @cached_bytes.sub(cap, :relaxed)
            freed += cap
          end
        ensure
          lock.unlock
        end
      end
      {% if flag?(:darwin) %}
        AlignedLibC.malloc_zone_pressure_relief(Pointer(Void).null, 0_u64) if freed > 0_i64
      {% end %}
      freed
    end

    # Evicts cached buffers (large ones first, then the largest slab buckets) until
    # `cached_bytes <= max_cached`. Returns the number of bytes freed.
    def trim_cache_to(max_cached : Int64) : Int64
      target = max_cached < 0_i64 ? 0_i64 : max_cached
      return 0_i64 if cached_bytes <= target

      freed = evict_large_to(Math.max(target - @cached_bytes.get, 0_i64))
      (SLAB_BUCKETS - 1).downto(0) do |idx|
        break if cached_bytes <= target
        cap = 1_i64 << (MIN_SLAB_SHIFT + idx)
        lock = @slab_locks.unsafe_fetch(idx)
        lock.lock
        begin
          list = @slabs[idx]
          until list.empty? || cached_bytes <= target
            alloc = list.pop
            ptr = alloc.detach_pointer
            os_free(ptr, cap) unless ptr.null?
            @cached_bytes.sub(cap, :relaxed)
            freed += cap
          end
        ensure
          lock.unlock
        end
      end
      {% if flag?(:darwin) %}
        AlignedLibC.malloc_zone_pressure_relief(Pointer(Void).null, 0_u64) if freed > 0_i64
      {% end %}
      freed
    end

    # Allocates `capacity` bytes from the OS via anonymous `mmap` (for >= `MMAP_THRESHOLD`) or `posix_memalign`.
    # Returns `{pointer, is_fresh_mmap}`.
    @[AlwaysInline]
    private def os_alloc(capacity : Int64) : {Pointer(Void), Bool}
      {% if flag?(:unix) %}
        if capacity >= MMAP_THRESHOLD
          mapped = LibC.mmap(
            Pointer(Void).null,
            capacity.to_u64,
            LibC::PROT_READ | LibC::PROT_WRITE,
            LibC::MAP_PRIVATE | LibC::MAP_ANON,
            -1,
            0,
          )
          if mapped == LibC::MAP_FAILED
            return {Pointer(Void).null, false}
          end
          return {mapped, true}
        end
      {% end %}
      {% if flag?(:win32) %}
        raw = AlignedLibC.aligned_malloc(capacity.to_u64, ALIGNMENT.to_u64)
        {raw, false}
      {% else %}
        raw = Pointer(Void).null
        rc = AlignedLibC.posix_memalign(pointerof(raw), ALIGNMENT.to_u64, capacity.to_u64)
        rc == 0 ? {raw, false} : {Pointer(Void).null, false}
      {% end %}
    end

    # Frees an OS allocation of `capacity` bytes via `munmap` (for >= `MMAP_THRESHOLD`) or `free`.
    @[AlwaysInline]
    protected def self.os_free_raw(ptr : Pointer(UInt8), capacity : Int64) : Nil
      {% if flag?(:unix) %}
        if capacity >= MMAP_THRESHOLD
          LibC.munmap(ptr.as(Void*), capacity.to_u64)
          return
        end
      {% end %}
      {% if flag?(:win32) %}
        AlignedLibC.aligned_free(ptr.as(Void*))
      {% else %}
        AlignedLibC.free(ptr.as(Void*))
      {% end %}
    end

    # Instance wrapper delegating to `.os_free_raw`.
    @[AlwaysInline]
    private def os_free(ptr : Pointer(UInt8), capacity : Int64) : Nil
      MemoryPool.os_free_raw(ptr, capacity)
    end

    # Atomically reserves `bytes` against `@used_bytes`, enforcing `@limit_bytes` and optionally trimming cache.
    private def reserve_internal(bytes : Int64, trim_excess_cache : Bool) : Nil
      return if bytes <= 0

      if limit = @limit_bytes
        trimmed_on_pressure = false
        loop do
          current = @used_bytes.get
          if bytes > limit || current > limit - bytes
            if !trimmed_on_pressure && cached_bytes > 0
              trimmed_on_pressure = true
              trim_cache
              next
            end
            raise MemoryLimitError.new(bytes, current, limit)
          end
          next_val = current + bytes
          _, swapped = @used_bytes.compare_and_set(current, next_val)
          if swapped
            update_peak(next_val)
            if trim_excess_cache && (next_val + cached_bytes) > limit
              trim_cache_to(limit - next_val)
            end
            break
          end
        end
      else
        next_val = @used_bytes.add(bytes, :relaxed) + bytes
        update_peak(next_val)
      end
    end

    # Atomically updates `@peak_bytes` if `current` exceeds the recorded high-water mark.
    private def update_peak(current : Int64) : Nil
      loop do
        peak = @peak_bytes.get(:relaxed)
        break if current <= peak
        _, swapped = @peak_bytes.compare_and_set(peak, current, :relaxed, :relaxed)
        break if swapped
      end
    end

    # Rounds requested byte size up to power-of-two slab size (up to 8 MiB,
    # unless rounding would exceed `limit_bytes` for >1 MiB allocations)
    # or next 64-byte multiple above that. Minimum non-zero allocation is 64 bytes.
    @[AlwaysInline]
    private def aligned_capacity(min_bytes : Int64) : Int64
      return 0_i64 if min_bytes == 0
      return ALIGNMENT if min_bytes <= ALIGNMENT
      if min_bytes > Int64::MAX - ALIGNMENT + 1
        raise OverflowError.new("Requested allocation size #{min_bytes} overflows 64-byte aligned Int64 capacity")
      end

      if min_bytes <= MAX_SLAB_BYTES
        # Next power of two >= min_bytes
        v = (min_bytes - 1).to_u64
        v |= v >> 1
        v |= v >> 2
        v |= v >> 4
        v |= v >> 8
        v |= v >> 16
        v |= v >> 32
        pow2 = (v + 1).to_i64
        if (limit = @limit_bytes) && pow2 > limit && min_bytes > (1_i64 << 20)
          (min_bytes + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
        else
          pow2
        end
      else
        # Align to 64-byte boundary
        (min_bytes + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
      end
    end

    # Returns the slab bucket index for a power-of-two `capacity` in `[64, MAX_SLAB_BYTES]`, or `nil`.
    @[AlwaysInline]
    private def slab_bucket_for(capacity : Int64) : Int32?
      return nil if capacity < ALIGNMENT || capacity > MAX_SLAB_BYTES
      return nil unless (capacity & (capacity - 1)) == 0 # must be power of 2

      shift = capacity.trailing_zeros_count.to_i32
      shift - MIN_SLAB_SHIFT
    end
  end

  # Scoped manual reservation for non-buffer operator structures (e.g., hash
  # table metadata or spill staging). Thread-safe via atomic byte accounting.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # res = Arrow::MemoryReservation.new(pool)
  # res.grow(4096_i64)
  # res.bytes       # => 4096
  # pool.used_bytes # => 4096
  # res.release
  # ```
  class MemoryReservation
    # Backing `MemoryPool` against which bytes are reserved.
    getter pool : MemoryPool

    @bytes = Atomic(Int64).new(0_i64)

    # Creates an empty reservation attached to `pool`.
    def initialize(@pool : MemoryPool)
    end

    # Returns the number of bytes currently held by this reservation.
    def bytes : Int64
      @bytes.get
    end

    # Reserves an additional `delta` bytes from the backing `MemoryPool`.
    def grow(delta : Int64) : Nil
      return if delta <= 0
      @pool.reserve(delta)
      @bytes.add(delta)
    end

    # Releases up to `delta` bytes back to the backing `MemoryPool`.
    def shrink(delta : Int64) : Nil
      return if delta <= 0
      loop do
        cur = @bytes.get
        return if cur <= 0
        actual = delta > cur ? cur : delta
        _, swapped = @bytes.compare_and_set(cur, cur - actual)
        if swapped
          @pool.unreserve(actual)
          return
        end
      end
    end

    # Releases all bytes held by this reservation back to the backing `MemoryPool`.
    def release : Nil
      prev = @bytes.swap(0_i64)
      @pool.unreserve(prev) if prev > 0
    end

    # Releases any remaining reserved bytes when garbage collected.
    def finalize
      prev = @bytes.swap(0_i64)
      @pool.unreserve(prev) if prev > 0
    end
  end
end
