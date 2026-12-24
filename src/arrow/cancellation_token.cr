require "./errors"

module Arrow
  # Lock-free, thread-safe cooperative cancellation token shared across
  # streaming pipelines and RPC handlers, supporting optional wall-clock
  # timeout deadlines.
  #
  # ```
  # token = Arrow::CancellationToken.new(timeout: 5.seconds)
  # token.check! # ok while active
  # token.cancel("client disconnected")
  # token.cancelled? # => true
  # ```
  class CancellationToken
    private class Deadline
      getter timeout : Time::Span
      getter deadline_utc : Time

      def initialize(@timeout : Time::Span, @deadline_utc : Time)
      end
    end

    @cancelled = Atomic(Bool).new(false)
    @reason = Atomic(String?).new(nil)
    @deadline = Atomic(Deadline?).new(nil)

    # Creates a new token with an optional wall-clock `timeout`.
    def initialize(timeout : Time::Span? = nil)
      if t = timeout
        @deadline.set(Deadline.new(t, Time.utc + t), :release)
      end
    end

    # Returns the configured timeout duration, if any.
    def timeout : Time::Span?
      @deadline.get(:acquire).try(&.timeout)
    end

    # Returns the absolute UTC deadline computed from `timeout`, if any.
    def deadline_utc : Time?
      @deadline.get(:acquire).try(&.deadline_utc)
    end

    # Attaches a wall-clock timeout if one has not already been configured.
    def apply_timeout!(timeout : Time::Span) : Nil
      return if @deadline.get(:acquire)
      @deadline.compare_and_set(nil, Deadline.new(timeout, Time.utc + timeout), :release, :relaxed)
    end

    # Marks this token as cancelled with an optional diagnostic `reason`.
    @[AlwaysInline]
    def cancel(reason : String? = nil) : Nil
      if reason
        @reason.compare_and_set(nil, reason, :release, :relaxed)
      end
      @cancelled.set(true, :release)
    end

    # Returns the cancellation reason supplied to `#cancel`, if any.
    def reason : String?
      @reason.get(:acquire)
    end

    # Returns `true` if a timeout deadline is configured and has elapsed.
    @[AlwaysInline]
    def timed_out? : Bool
      if dl = @deadline.get(:acquire)
        Time.utc >= dl.deadline_utc
      else
        false
      end
    end

    # Returns `true` if explicitly cancelled or timed out.
    @[AlwaysInline]
    def cancelled? : Bool
      @cancelled.get(:acquire) || timed_out?
    end

    # Raises `TimeoutError` if the deadline elapsed or `CancelledError`
    # if cooperatively cancelled. Safe to call in hot loops.
    @[AlwaysInline]
    def check! : Nil
      if dl = @deadline.get(:acquire)
        if Time.utc >= dl.deadline_utc
          @cancelled.set(true, :release)
          raise TimeoutError.new("Operation timed out after #{dl.timeout}")
        end
      end
      if @cancelled.get(:acquire)
        r = @reason.get(:acquire)
        raise CancelledError.new(r ? "Operation cancelled: #{r}" : "Operation cancelled")
      end
    end
  end
end
