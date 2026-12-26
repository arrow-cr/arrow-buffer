require "./spec_helper"

describe Arrow::CancellationToken do
  it "supports cooperative cancellation with reason" do
    tok = Arrow::CancellationToken.new
    tok.cancelled?.should be_false
    tok.timed_out?.should be_false
    tok.reason.should be_nil
    tok.check!

    tok.cancel("client disconnected")
    tok.cancelled?.should be_true
    tok.reason.should eq("client disconnected")
    # First reason is preserved
    tok.cancel("second reason")
    tok.reason.should eq("client disconnected")

    expect_raises(Arrow::CancelledError, /client disconnected/) do
      tok.check!
    end
  end

  it "enforces timeout deadlines via constructor and apply_timeout!" do
    tok = Arrow::CancellationToken.new(10.milliseconds)
    tok.timeout.should eq(10.milliseconds)
    tok.deadline_utc.should_not be_nil
    sleep 20.milliseconds
    tok.timed_out?.should be_true
    tok.cancelled?.should be_true
    expect_raises(Arrow::TimeoutError, /timed out/) do
      tok.check!
    end

    tok2 = Arrow::CancellationToken.new
    tok2.apply_timeout!(10.milliseconds)
    tok2.apply_timeout!(10.seconds) # first timeout wins
    tok2.timeout.should eq(10.milliseconds)
    sleep 20.milliseconds
    expect_raises(Arrow::TimeoutError) do
      tok2.check!
    end
  end
end

describe "Arrow::CancellationToken ordering" do
  it "keeps an explicit reason after the deadline passes" do
    timeout = 15.milliseconds
    tok = Arrow::CancellationToken.new(timeout)
    tok.cancel("user pressed stop")
    # On a stalled machine the deadline may pass before the cancellation.
    while tok.timed_out?
      timeout *= 2
      tok = Arrow::CancellationToken.new(timeout)
      tok.cancel("user pressed stop")
    end
    sleep timeout + 10.milliseconds
    tok.timed_out?.should be_false
    tok.cancelled?.should be_true
    error = expect_raises(Arrow::CancelledError, /user pressed stop/) { tok.check! }
    error.should_not be_a(Arrow::TimeoutError)
  end

  it "stays timed out when cancelled after the deadline" do
    tok = Arrow::CancellationToken.new(1.millisecond)
    sleep 5.milliseconds
    tok.cancel("cleanup")
    tok.timed_out?.should be_true
    expect_raises(Arrow::TimeoutError) { tok.check! }
  end

  it "expires at once for a zero or negative timeout" do
    expect_raises(Arrow::TimeoutError) { Arrow::CancellationToken.new(Time::Span.zero).check! }
    expect_raises(Arrow::TimeoutError) { Arrow::CancellationToken.new(-1.second).check! }
  end
end
