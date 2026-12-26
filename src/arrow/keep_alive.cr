module Arrow
  # Keeps `objects`, and everything they refer to, alive up to this point of the program.
  #
  # The memory of an `AlignedBuffer` is outside of the GC heap and freed once nothing refers
  # to the buffer any more, by `AlignedBuffer#release` or by a finalizer. A raw pointer into
  # it does not count as a reference. An optimised build forgets a variable after its last
  # use, so in
  #
  # ```
  # pointer = array.values_ptr
  # size = array.length
  # size.times { |i| sum &+= pointer[i] } # `array` may be collected while this runs
  # ```
  #
  # any garbage collection, by an allocation in the loop or by another thread, can free the
  # memory that is being read. Mentioning the owner after the last use of the pointer
  # prevents that:
  #
  # ```
  # size.times { |i| sum &+= pointer[i] }
  # Arrow.keep_alive(array)
  # ```
  #
  # The rule for code that works with raw pointers, or `Slice`s made from them:
  #
  # - The method that takes a pointer from an object (`data_ptr`, `as_slice`, `values_ptr`,
  #   `raw_bytes`, `to_slice`, ...) keeps this object alive until it is done with the pointer,
  #   whether it is an argument, `self`, or made by the method. `ensure Arrow.keep_alive(a, b)`
  #   at the end of the method covers every `return` as well.
  # - A method that is given a pointer leaves that to its caller. One that returns a pointer,
  #   or an object that stores it, says so or stores the owner too.
  # - Releasing, returning or storing an object after the last use of the pointer keeps it
  #   alive as well. Merely mentioning it does not: a method call on it may be optimised away.
  # - Reading or comparing a single value (`array[i]`, `array.values_ptr[i]`) needs nothing.
  #   Nothing is allocated meanwhile, and a collection by another thread does not free the
  #   memory yet, see `RawAllocation#finalize`.
  # - Do not call it inside of a hot loop. It is free, but the compiler does not vectorise
  #   a loop that contains it.
  #
  # `EagerGC` finds violations in specs: it makes the garbage collector run whenever a kernel
  # allocates a buffer. So does compiling with `-Darrow_gc_stress`, for whole programs.
  #
  # It accepts references, `nil`, unions, and structs and tuples that contain references. An
  # `Array` keeps its elements alive. No instruction is emitted for a reference, apart from
  # bringing it back to a register if it was spilled.
  @[AlwaysInline]
  def self.keep_alive(*objects : *T) : Nil forall T
    {% for i in 0...T.size %}
      keep_alive_until_here(objects[{{ i }}])
    {% end %}
  end

  # :nodoc:
  @[AlwaysInline]
  def self.keep_alive_until_here(object : Reference?) : Nil
    {% unless flag?(:interpreted) %}
      # The assembly is empty, but has to be given the reference in a register. Being volatile
      # it is neither removed nor moved, and memory accesses are not moved past it.
      asm("" :: "r"(object.as(Void*)) :: "volatile")
    {% end %}
  end

  # :nodoc:
  @[AlwaysInline]
  def self.keep_alive_until_here(object) : Nil
    {% unless flag?(:interpreted) %}
      # The value has to be in memory here, along with the references in it.
      asm("" :: "r"(pointerof(object).as(Void*)) : "memory" : "volatile")
    {% end %}
  end
end
