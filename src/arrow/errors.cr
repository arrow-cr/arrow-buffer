module Arrow
  # Base exception class for all Arrow-related runtime errors.
  class Error < Exception
  end

  # Raised when an allocation or reservation would exceed a `MemoryPool`'s
  # configured `limit_bytes` or when the underlying OS allocator fails.
  class MemoryLimitError < Error
    # Number of bytes requested by the failing allocation or reservation.
    getter requested : Int64
    # Bytes currently accounted as in-use by the pool at the time of failure.
    getter used : Int64
    # Configured byte limit on the pool (or `Int64::MAX` on OS allocation failure).
    getter limit : Int64

    # Creates a new `MemoryLimitError` recording the `requested`, `used`, and `limit` byte counts.
    def initialize(@requested : Int64, @used : Int64, @limit : Int64, message : String? = nil)
      super(message || "Memory limit exceeded: requested #{@requested} bytes, used #{@used}/#{@limit} bytes")
    end
  end

  # Raised when an operation receives an incompatible or unexpected `DataType` or array type.
  class TypeError < Error
  end

  # Raised when a schema validation, column lookup, or schema compatibility check fails.
  class SchemaError < Error
  end

  # Raised when a strict type cast fails due to overflow, precision loss, or invalid input.
  class CastError < Error
  end

  # Raised on checked arithmetic errors such as integer overflow or division by zero.
  class ArithmeticError < Error
  end

  # Raised when an element, bit, byte, or field index falls outside valid bounds.
  class IndexOutOfBoundsError < Error
  end

  # Raised when buffers do not form a valid Arrow array: offsets, views, keys, run ends,
  # type ids, or null counts that contradict the data they describe.
  class ValidationError < Error
  end

  # Raised when a buffer, or an array over it, is read, sliced or retained after its release.
  class ReleasedError < Error
  end

  # Raised when an operation, encoding, or data type is not supported by the requested code path.
  class UnsupportedError < Error
  end

  # Raised when an operation is cooperatively cancelled via `CancellationToken`.
  class CancelledError < Error
  end

  # Raised when an operation exceeds its configured timeout deadline.
  class TimeoutError < CancelledError
  end
end
