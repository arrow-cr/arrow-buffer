require "./spec_helper"

describe "reading a released AlignedBuffer" do
  it "raises instead of returning memory that may belong to another buffer" do
    pool = Arrow::MemoryPool.new
    buffer = Arrow::AlignedBuffer.from_bytes(Bytes.new(64, 7_u8), pool: pool)
    part = buffer.slice(8, 16)
    buffer.release
    recycled = Arrow::AlignedBuffer.from_bytes(Bytes.new(64, 9_u8), pool: pool)

    expect_raises(Arrow::ReleasedError, "after its release") { buffer.data_ptr }
    expect_raises(Arrow::ReleasedError) { buffer.as_ptr(Int64) }
    expect_raises(Arrow::ReleasedError) { buffer.as_slice(Int64) }
    expect_raises(Arrow::ReleasedError) { buffer.to_slice }
    expect_raises(Arrow::ReleasedError) { buffer.slice(0, 8) }
    expect_raises(Arrow::ReleasedError) { buffer.retain }

    # Other handles on the same memory are unaffected.
    part.to_slice.should eq(Bytes.new(16, 7_u8))
    part.release
    recycled.release
    recycled.release # idempotent
    pool.used_bytes.should eq(0)
  end

  it "raises for zero-length buffers too" do
    buffer = Arrow::AlignedBuffer.allocate(0)
    buffer.to_slice.size.should eq(0)
    buffer.release
    expect_raises(Arrow::ReleasedError) { buffer.to_slice }
  end

  it "keeps a null pointer readable when the allocation was imported empty" do
    buffer = Arrow::AlignedBuffer.new(Arrow::RawAllocation.new(Pointer(UInt8).null, 0_i64, nil), 0, 0)
    buffer.data_ptr.null?.should be_true
    buffer.to_slice.size.should eq(0)
  end

  it "covers validity bitmaps" do
    bitmap = Arrow::ValidityBitmap.from_bools([true, false, true])
    bitmap.release
    expect_raises(Arrow::ReleasedError) { bitmap.valid?(0) }
    expect_raises(Arrow::ReleasedError) { bitmap.bitwise_not }
    expect_raises(Arrow::ReleasedError) { bitmap.slice(0, 1) }
  end
end
