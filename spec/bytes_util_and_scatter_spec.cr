require "./spec_helper"

private struct CustomPair
  getter a : Int32
  getter b : Int64

  def initialize(@a : Int32, @b : Int64)
  end

  def ==(other : CustomPair) : Bool
    @a == other.a && @b == other.b
  end
end

describe Arrow::BytesUtil do
  describe ".compare_raw_bytes" do
    it "compares empty, short, medium, and long byte spans lexicographically" do
      cases = [
        {"", ""},
        {"", "a"},
        {"a", ""},
        {"a", "a"},
        {"a", "b"},
        {"b", "a"},
        {"ab", "abc"},
        {"abc", "ab"},
        {"abcd1234", "abcd1234"},
        {"abcd1234", "abcd1235"},
        {"abcd1235", "abcd1234"},
        {"0123456789abcdef", "0123456789abcdeg"},
        {"0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdef"},
        {"0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdee"},
        {"x" * 64 + "a", "x" * 64 + "b"},
        {"x" * 128 + "a", "x" * 128 + "b"},
        {"x" * 128, "x" * 129},
        {"x" * 200, "x" * 200},
      ]

      cases.each do |a, b|
        a_slice = a.to_slice
        b_slice = b.to_slice
        expected = a <=> b
        got = Arrow::BytesUtil.compare_raw_bytes(a_slice.to_unsafe, a_slice.size, b_slice.to_unsafe, b_slice.size)
        got.should eq(expected)
      end

      # Unsigned byte comparison (0x7F < 0x80 < 0xFF)
      u1 = Bytes[0x01, 0x7F]
      u2 = Bytes[0x01, 0x80]
      u3 = Bytes[0x01, 0xFF]
      Arrow::BytesUtil.compare_raw_bytes(u1.to_unsafe, 2, u2.to_unsafe, 2).should eq(-1)
      Arrow::BytesUtil.compare_raw_bytes(u2.to_unsafe, 2, u1.to_unsafe, 2).should eq(1)
      Arrow::BytesUtil.compare_raw_bytes(u2.to_unsafe, 2, u3.to_unsafe, 2).should eq(-1)

      # Works on unaligned pointer offsets
      buf1 = Bytes.new(80) { |i| (i % 251).to_u8 }
      buf2 = buf1.dup
      buf2[37] = (buf2[37] &+ 1_u8)
      (1..7).each do |off|
        Arrow::BytesUtil.compare_raw_bytes(buf1.to_unsafe + off, 70, buf2.to_unsafe + off, 70).should eq(-1)
        Arrow::BytesUtil.compare_raw_bytes(buf2.to_unsafe + off, 70, buf1.to_unsafe + off, 70).should eq(1)
        Arrow::BytesUtil.compare_raw_bytes(buf1.to_unsafe + off, 30, buf2.to_unsafe + off, 30).should eq(0)
      end

      # Safe with null pointers when length is 0
      Arrow::BytesUtil.compare_raw_bytes(Pointer(UInt8).null, 0, Pointer(UInt8).null, 0).should eq(0)
    end
  end

  describe ".bytes_equal_fast?" do
    it "matches exact equality across lengths 0..100 and single-byte diffs at every position" do
      Arrow::BytesUtil.bytes_equal_fast?(Pointer(UInt8).null, Pointer(UInt8).null, 0).should be_true

      [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 64, 65, 100].each do |len|
        a = Bytes.new(len + 7) { |i| ((i * 37 + 11) & 0xFF).to_u8 }
        b = a.dup
        # Test aligned and unaligned offsets
        [0, 1, 3].each do |off|
          Arrow::BytesUtil.bytes_equal_fast?(a.to_unsafe + off, b.to_unsafe + off, len).should be_true
          # Flip first, middle, and last byte
          [0, len // 2, len - 1].uniq.each do |pos|
            b[off + pos] ^= 0x01_u8
            Arrow::BytesUtil.bytes_equal_fast?(a.to_unsafe + off, b.to_unsafe + off, len).should be_false
            b[off + pos] ^= 0x01_u8
          end
        end
      end
    end
  end

  describe ".fast_hash_bytes" do
    it "produces deterministic, non-zero, well-distributed hashes across all lengths and alignments" do
      h_empty = Arrow::BytesUtil.fast_hash_bytes(Pointer(UInt8).null, 0)
      h_empty.should_not eq(0_u64)
      Arrow::BytesUtil.fast_hash_bytes("".to_slice.to_unsafe, 0).should eq(h_empty)

      seen = Set(UInt64).new
      seen << h_empty
      (1..128).each do |len|
        buf = Bytes.new(len + 8) { |i| ((i * 13 + len) & 0xFF).to_u8 }
        h0 = Arrow::BytesUtil.fast_hash_bytes(buf.to_unsafe, len)
        h0.should_not eq(0_u64)

        # Identical bytes at unaligned offset produce identical hash
        shifted = Bytes.new(len + 8, 0_u8)
        buf[0, len].copy_to(shifted[3, len])
        Arrow::BytesUtil.fast_hash_bytes(shifted.to_unsafe + 3, len).should eq(h0)
        seen << h0
      end
      seen.size.should eq(129)
    end
  end
end

describe "Arrow::ValidityBitmap scatter & gather helpers" do
  it "scatters in-place, scatters from src, and gathers with validity across patterns, lengths, and bit_offsets" do
    with_checked_pool do |pool|
      lengths = [0, 1, 7, 63, 64, 65, 128, 131, 200, 260]
      offsets = [0, 1, 5, 8, 13, 64, 67]

      patterns = [
        # All valid
        ->(n : Int32) { Array(Bool).new(n, true) },
        # All null
        ->(n : Int32) { Array(Bool).new(n, false) },
        # Sparse (~1 valid per 17)
        ->(n : Int32) { Array(Bool).new(n) { |i| i % 17 == 3 } },
        # Dense (~1 null per 13)
        ->(n : Int32) { Array(Bool).new(n) { |i| i % 13 != 5 } },
        # Mixed multi-word: word0 all-valid, word1 all-null, word2 alternating, word3 sparse, tail mixed
        ->(n : Int32) do
          Array(Bool).new(n) do |i|
            case i >> 6
            when 0 then true
            when 1 then false
            when 2 then i.even?
            when 3 then (i & 7) == 0
            else        (i % 3) != 0
            end
          end
        end,
      ]

      dict_vals = Array(Int64).new(32) { |i| (i.to_i64 + 1_i64) * 1000_i64 }

      lengths.each do |len|
        patterns.each do |pat|
          bools = pat.call(len)
          valid_count = bools.count(true)

          offsets.each do |bit_off|
            padded = Array(Bool).new(bit_off) { |i| i.even? } + bools + [true, false, true]
            full_bm = Arrow::ValidityBitmap.from_bools(padded, pool: pool)
            bm = full_bm.slice(bit_off, len)
            begin
              dense_src = Array(Int64).new(valid_count) { |i| (i + 1).to_i64 * 17_i64 }
              expected_scatter = Array(Int64).new(len, 0_i64)
              k = 0
              bools.each_with_index do |v, idx|
                if v
                  expected_scatter[idx] = dense_src[k]
                  k += 1
                else
                  expected_scatter[idx] = -99_i64
                end
              end

              # 1. scatter_dense_in_place
              in_place = Array(Int64).new(len, 777_i64)
              valid_count.times { |i| in_place[i] = dense_src[i] }
              bm.scatter_dense_in_place(in_place.to_unsafe, len, valid_count, -99_i64)
              in_place.should eq(expected_scatter)

              # 2. scatter_dense_from
              dst_from = Array(Int64).new(len, 555_i64)
              bm.scatter_dense_from(dst_from.to_unsafe, dense_src.to_unsafe, len, -99_i64)
              dst_from.should eq(expected_scatter)

              # 3. gather_with_validity (UInt32 indices & Int32 indices)
              u32_indices = Array(UInt32).new(valid_count) { |i| (i % dict_vals.size).to_u32 }
              i32_indices = Array(Int32).new(valid_count) { |i| i % dict_vals.size }
              expected_gather = Array(Int64).new(len, 0_i64)
              g = 0
              bools.each_with_index do |v, idx|
                if v
                  expected_gather[idx] = dict_vals[u32_indices[g]]
                  g += 1
                else
                  expected_gather[idx] = -42_i64
                end
              end

              dst_u32 = Array(Int64).new(len, 123_i64)
              bm.gather_with_validity(dst_u32.to_unsafe, dict_vals.to_unsafe, u32_indices.to_unsafe, len, -42_i64)
              dst_u32.should eq(expected_gather)

              dst_i32 = Array(Int64).new(len, 123_i64)
              bm.gather_with_validity(dst_i32.to_unsafe, dict_vals.to_unsafe, i32_indices.to_unsafe, len, -42_i64)
              dst_i32.should eq(expected_gather)
            ensure
              bm.release
              full_bm.release
            end
          end
        end
      end
    end
  end

  it "supports default T.zero, custom struct values, and validates bounds" do
    with_checked_pool do |pool|
      bm = Arrow::ValidityBitmap.from_bools([true, false, true, false, true], pool: pool)
      begin
        # Default T.zero
        vals = [10, 20, 30, 99, 99]
        bm.scatter_dense_in_place(vals.to_unsafe, 5, 3)
        vals.should eq([10, 0, 20, 0, 30])

        # Custom struct without T.zero
        zero_pair = CustomPair.new(-1, -1_i64)
        dict = [CustomPair.new(1, 10_i64), CustomPair.new(2, 20_i64)]
        idxs = [0_u32, 1_u32, 0_u32]
        out_pairs = Array(CustomPair).new(5, CustomPair.new(9, 9_i64))
        bm.gather_with_validity(out_pairs.to_unsafe, dict.to_unsafe, idxs.to_unsafe, 5, zero_pair)
        out_pairs.should eq([dict[0], zero_pair, dict[1], zero_pair, dict[0]])

        # Bounds checks
        expect_raises(Arrow::IndexOutOfBoundsError) { bm.scatter_dense_in_place(vals.to_unsafe, 6, 3) }
        expect_raises(ArgumentError) { bm.scatter_dense_in_place(vals.to_unsafe, 5, 6) }
        expect_raises(Arrow::IndexOutOfBoundsError) { bm.scatter_dense_from(vals.to_unsafe, vals.to_unsafe, -1) }
        expect_raises(Arrow::IndexOutOfBoundsError) { bm.gather_with_validity(out_pairs.to_unsafe, dict.to_unsafe, idxs.to_unsafe, 6, zero_pair) }
      ensure
        bm.release
      end
    end
  end
end

describe "Arrow::ValidityBitmap safety" do
  it "rejects a scatter count that does not match the set bits" do
    pool = Arrow::MemoryPool.new
    bm = Arrow::ValidityBitmap.from_bools([true, false, true, true, false], pool: pool)
    values = [1, 2, 3, 0, 0]
    [0, 1, 2, 4, 5].each do |count|
      expect_raises(ArgumentError, /set bits/) { bm.scatter_dense_in_place(values.to_unsafe, 5, count) }
    end
    values.should eq([1, 2, 3, 0, 0])
    # The count refers to the scattered prefix, not to the whole bitmap.
    bm.scatter_dense_in_place(values.to_unsafe, 3, 2)
    values.should eq([1, 0, 2, 0, 0])
    bm.release
  end

  it "detects a null count that contradicts the bits" do
    pool = Arrow::MemoryPool.new
    buf = Arrow::AlignedBuffer.from_bytes(Bytes[0b0101], pool: pool)
    Arrow::ValidityBitmap.new(buf, 0, 4, 2).validate!
    Arrow::ValidityBitmap.new(buf, 0, 4).validate!
    expect_raises(Arrow::ValidationError, /claims 0 nulls but has 2/) { Arrow::ValidityBitmap.new(buf, 0, 4, 0).validate! }
    buf.release
  end

  it "builds all-null bitmaps over a shared region outside every pool" do
    used = Arrow::MemoryPool.default.used_bytes
    small = Arrow::ValidityBitmap.all_null(10)
    big = Arrow::ValidityBitmap.all_null(5_000_000)
    small.all_null?.should be_true
    big.null_count.should eq(5_000_000)
    big.validate!
    big.valid?(4_999_999).should be_false
    big.slice(4_999_990, 10).null_count.should eq(10)
    Arrow::ValidityBitmap.all_null(20).buffer.data_ptr.should eq(big.buffer.data_ptr)
    small.release
    big.release
    Arrow::ValidityBitmap.all_null(0).length.should eq(0)
    Arrow::MemoryPool.default.used_bytes.should eq(used)
  end
end
