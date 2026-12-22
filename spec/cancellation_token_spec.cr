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
