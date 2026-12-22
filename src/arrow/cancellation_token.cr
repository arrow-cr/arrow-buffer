require "sync"
require "./errors"

module Arrow
  # Thread-safe cooperative cancellation token shared across streaming pipelines
  # and RPC handlers, supporting optional wall-clock timeout deadlines.
  class CancellationToken
    getter timeout : Time::Span?
    getter deadline_utc : Time?

    @cancelled = Atomic(Bool).new(false)
    @reason : String? = nil
    @mutex = Sync::Mutex.new

    def initialize(@timeout : Time::Span? = nil)
      if t = @timeout
        @deadline_utc = Time.utc + t
      end
    end

    def apply_timeout!(timeout : Time::Span) : Nil
      @mutex.synchronize do
        if @deadline_utc.nil?
          @timeout = timeout
          @deadline_utc = Time.utc + timeout
        end
      end
    end

    @[AlwaysInline]
    def cancel(reason : String? = nil) : Nil
      if reason
        @mutex.synchronize { @reason ||= reason }
      end
      @cancelled.set(true)
    end

    def reason : String?
      @mutex.synchronize { @reason }
    end

    @[AlwaysInline]
    def timed_out? : Bool
      if dl = @deadline_utc
        Time.utc >= dl
      else
        false
      end
    end

    @[AlwaysInline]
    def cancelled? : Bool
      @cancelled.get || timed_out?
    end

    # Raises `TimeoutError` if the deadline elapsed or `CancelledError`
    # if cooperatively cancelled. Safe to call in hot loops.
    @[AlwaysInline]
    def check! : Nil
      if timed_out?
        @cancelled.set(true)
        raise TimeoutError.new("Operation timed out after #{@timeout}")
      end
      if @cancelled.get
        r = reason
        raise CancelledError.new(r ? "Operation cancelled: #{r}" : "Operation cancelled")
      end
    end
  end
end
