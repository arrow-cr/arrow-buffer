module Arrow
  class Error < Exception
  end

  class MemoryLimitError < Error
    getter requested : Int64
    getter used : Int64
    getter limit : Int64

    def initialize(@requested : Int64, @used : Int64, @limit : Int64, message : String? = nil)
      super(message || "Memory limit exceeded: requested #{@requested} bytes, used #{@used}/#{@limit} bytes")
    end
  end

  class TypeError < Error
  end

  class SchemaError < Error
  end

  class CastError < Error
  end

  class ArithmeticError < Error
  end

  class IndexOutOfBoundsError < Error
  end

  class UnsupportedError < Error
  end

  # Raised when an operation is cooperatively cancelled via `CancellationToken`.
  class CancelledError < Error
  end

  # Raised when an operation exceeds its configured timeout deadline.
  class TimeoutError < CancelledError
  end
end
