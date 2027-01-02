require "./errors"

module Arrow
  # Lock-free, thread-safe cooperative cancellation token shared across
  # streaming pipelines and RPC handlers, supporting optional timeout deadlines.
  #
  # Deadlines run on the monotonic clock, so system clock changes do not move them.
  # Whichever happens first, `#cancel` or the deadline, decides the outcome for good:
  # a token cancelled in time keeps raising `CancelledError` with its reason after the
  # deadline passes, and a token that timed out keeps raising `TimeoutError`.
  #
  # ```
  # token = Arrow::CancellationToken.new(timeout: 5.seconds)
  # token.check! # ok while active
  # token.cancel("client disconnected")
  # token.cancelled? # => true
  # ```
  class CancellationToken
    # Immutable monotonic/wall-clock deadline attached to a `CancellationToken`.
    private class Deadline
      # Configured duration from creation until expiry.
      getter timeout : Time::Span
      # Estimated wall-clock UTC time at expiry (informational).
      getter deadline_utc : Time
      # Monotonic clock instant used to test expiry.
      getter instant : Time::Instant

      # Captures the current wall-clock and monotonic instants plus `timeout`.
      def initialize(@timeout : Time::Span)
        @deadline_utc = Time.utc + @timeout
        @instant = Time.instant + @timeout
      end

      # Returns `true` if the monotonic clock has reached or passed `#instant`.
      @[AlwaysInline]
      def passed? : Bool
        Time.instant >= @instant
      end
    end

    # Lifecycle state of a `CancellationToken`.
    private enum State : UInt8
      # Token has not been cancelled and has not timed out.
      Active
      # Token was explicitly cancelled via `#cancel`.
      Cancelled
      # Token's monotonic deadline elapsed before cancellation.
      TimedOut
    end

    @state = Atomic(State).new(State::Active)
    @reason = Atomic(String?).new(nil)
    @deadline = Atomic(Deadline?).new(nil)

    # Creates a new token with an optional `timeout` starting now.
    def initialize(timeout : Time::Span? = nil)
      if t = timeout
        @deadline.set(Deadline.new(t), :release)
      end
    end

    # Returns the configured timeout duration, if any.
    def timeout : Time::Span?
      @deadline.get(:acquire).try(&.timeout)
    end

    # Returns the wall-clock time of the deadline as estimated when the timeout was set, if any.
    # Informational only: expiry is decided by the monotonic clock.
    def deadline_utc : Time?
      @deadline.get(:acquire).try(&.deadline_utc)
    end

    # Attaches a timeout starting now if one has not already been configured.
    def apply_timeout!(timeout : Time::Span) : Nil
      return if @deadline.get(:acquire)
      @deadline.compare_and_set(nil, Deadline.new(timeout), :release, :relaxed)
    end

    # Marks this token as cancelled with an optional diagnostic `reason`.
    # The first reason given is kept. Has no effect on the outcome once the deadline passed.
    def cancel(reason : String? = nil) : Nil
      if reason
        @reason.compare_and_set(nil, reason, :release, :relaxed)
      end
      return if timed_out?
      @state.compare_and_set(State::Active, State::Cancelled, :acquire_release, :acquire)
    end

    # Returns the cancellation reason supplied to `#cancel`, if any.
    def reason : String?
      @reason.get(:acquire)
    end

    # Returns `true` if the timeout deadline elapsed before any explicit `#cancel`.
    @[AlwaysInline]
    def timed_out? : Bool
      current_state.timed_out?
    end

    # Returns `true` if explicitly cancelled or timed out.
    @[AlwaysInline]
    def cancelled? : Bool
      !current_state.active?
    end

    # Raises `TimeoutError` if the deadline elapsed or `CancelledError`
    # if cooperatively cancelled. Safe to call in hot loops.
    @[AlwaysInline]
    def check! : Nil
      state = current_state
      raise_stopped(state) unless state.active?
    end

    # Reads the current token state, transitioning `Active` to `TimedOut` if the deadline elapsed.
    @[AlwaysInline]
    private def current_state : State
      state = @state.get(:acquire)
      return state unless state.active?
      deadline = @deadline.get(:acquire)
      return state unless deadline && deadline.passed?
      previous, swapped = @state.compare_and_set(State::Active, State::TimedOut, :acquire_release, :acquire)
      swapped ? State::TimedOut : previous
    end

    # Raises `TimeoutError` or `CancelledError` corresponding to the non-active `state`.
    @[NoInline]
    private def raise_stopped(state : State) : NoReturn
      if state.timed_out?
        raise TimeoutError.new("Operation timed out after #{timeout}")
      end
      r = reason
      raise CancelledError.new(r ? "Operation cancelled: #{r}" : "Operation cancelled")
    end
  end
end
