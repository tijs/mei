import Foundation
import MLX

/// All offsets refer to the checksum-pinned Majorana 1 bundle.
struct MajoranaWeights {
  let data: Data
  let directory: Directory
  let lut: MLXArray

  init(_ data: Data, native: Bool = false) throws {
    self.data = data
    directory = try native ? Directory(safetensors: data) : Directory(data)
    lut = try Self.read("output.trellis_lut", directory, data)
  }

  func read(_ key: String) throws -> MLXArray { try Self.read(key, directory, data) }

  private static func read(_ key: String, _ d: Directory, _ data: Data) throws -> MLXArray {
    guard let t = d.tensors[key] else { throw Invalid("Missing " + key) }
    let bytes = data[(d.base + t.bytes.lowerBound)..<(d.base + t.bytes.upperBound)]
    let a: MLXArray
    switch t.type {
    case 0: a = MLXArray(bytes, type: Float.self)
    case 1: a = MLXArray(bytes, type: Float16.self)
    case 24: a = MLXArray(bytes, type: UInt8.self)
    case 25: a = MLXArray(bytes, type: UInt16.self)
    case 26: a = MLXArray(bytes, type: UInt32.self)
    case 30: a = MLXArray(bytes, type: UInt16.self).view(dtype: .bfloat16).asType(.float32)
    default: throw Invalid("Unsupported " + key)
    }
    return a.reshaped(Array(t.shape.reversed()))
  }
}

/// A SIMD group handles one or four adjacent rows of the same matrix.
/// A routed slot indexes its own expert on device.
/// The gate and up halves have independent descriptors and sign vectors.
struct MajoranaProjection {
  private let rotationInputs, matrix: [MLXArray]
  private let n, m, parts, used, inputBlock, outputBlock: Int
  private let indexed, hasRaw, canBridge: Bool
  private let headBits: Int
  private let shareInput: Bool

  // Gate and up see the same token before routing. Their input rotations
  // can be shared only when every expert uses the same input signs.
  static func commonGateInput(_ signs: [UInt8], width: Int, height: Int) -> Bool {
    let input = width / 8, stride = (width + height) / 8
    guard signs.count == 256 * stride else { return false }
    let first = signs.prefix(input)
    return (1..<256).allSatisfy { i in
      let start = i * stride
      return signs[start..<(start + input)].elementsEqual(first)
    }
  }
  private let empty = MLXArray([UInt32(0), 0])

  init(
    _ weights: MajoranaWeights, _ name: String, bank: Int? = nil, expandIndices: Bool = true
  ) throws {
    let suffix = bank.map { "_\($0)" } ?? ""
    func component(_ key: String) -> String { name + ".trellis_" + key + suffix }
    func read(_ key: String) throws -> MLXArray { try weights.read(component(key)) }
    let kind = name.split(separator: ".").last!
    let (width, height, ri, ro): (Int, Int, Int, Int)
    switch kind {
    case "attn_q", "attn_gate": (width, height, ri, ro) = (2304, 3072, 768, 3072)
    case "attn_output": (width, height, ri, ro) = (3072, 2304, 3072, 768)
    case "attn_k", "attn_v": (width, height, ri, ro) = (2304, 1024, 768, 1024)
    case "attn_rel": (width, height, ri, ro) = (2304, 384, 768, 384)
    case "attn_k_conv_proj", "attn_v_conv_proj": (width, height, ri, ro) = (2304, 32, 768, 32)
    case "ffn_gate_up_exps": (width, height, ri, ro) = (2304, 1152, 768, 384)
    case "ffn_down_exps": (width, height, ri, ro) = (1152, 2304, 384, 768)
    case "output":
      guard let bank, (0..<3).contains(bank) else { throw Invalid("Invalid head bank") }
      (width, height, ri, ro) = (2304, [138224, 32544, 29232][bank], 256, 1)
    default: throw Invalid("Unknown projection " + name)
    }
    n = width
    m = height
    inputBlock = ri
    outputBlock = ro
    parts = kind == "ffn_gate_up_exps" ? 2 : 1
    used = kind.hasSuffix("_exps") ? 8 : 1
    let desc = try read("desc")
    // Expert banks mix codecs. Only omit the raw path if every descriptor allows it.
    let descriptors = desc.asArray(UInt32.self)
    let containsRaw = stride(from: 0, to: descriptors.count, by: 8).contains { descriptors[$0] == 2 }
    hasRaw = containsRaw
    headBits = bank != nil && descriptors[0] == 0 ? Int(descriptors[1]) : 0
    let signs = try read("signs")
    let scales = try read("scale")
    let scale = scales.size == 1 ? concatenated([scales, scales]) : scales
    let io = try weights.directory.tensors[component("io_scale")].map { _ in try read("io_scale") }
    canBridge = kind.hasSuffix("_exps") && io == nil && !containsRaw
    shareInput = kind == "ffn_gate_up_exps" && io == nil
      && !containsRaw
      && Self.commonGateInput(signs.asArray(UInt8.self), width: width, height: height)
    let dummy = MLXArray([Float(0), 0])
    let rbs = try bank.map { _ in try read("rbs") }
    let cfg = MLXArray([n, m, parts, used, io == nil ? 0 : 1].map(UInt32.init))
    rotationInputs = [desc, signs, scale, io ?? dummy, cfg]
    // Attention and vocabulary matrices are read for every token.
    // Replace their packed stream with one lookup index per weight.
    // Expert banks and raw FP4 stay packed.
    var codes = try read("codes")
    indexed = expandIndices && used == 1 && height >= 384 && descriptors[0] != 2
    if indexed {
      codes = Self.expand(
        [desc, codes, cfg], grid: (width * height / 4, 1, 1), threadGroup: (128, 1, 1),
        outputShapes: [[width * height / 4]], outputDTypes: [.uint32])[0].view(dtype: .uint16)
      MLX.eval(codes)
    }
    matrix = try [desc, codes, read("gamma"), weights.lut, rbs ?? dummy]
  }

  /// Keep the original reduction through the first two loop passes. Changing
  /// early expert outputs can alter routing on every subsequent visit.
  /// The third pass starts after six initial layers and two sets of twelve.
  static func expertRunWidth(tokens: Int, visitIndex: Int) -> Int {
    if visitIndex >= 30 && tokens >= 128 { return tokens == 512 ? 24 : 16 }
    return tokens == 512 ? 8 : 7
  }

  /// Each row holds one metadata word followed by slot indices. Each of the
  /// 128 experts contributes at most one partial run, regardless of width.
  static func expertRuns(_ ids: MLXArray, visitIndex: Int = 0) -> MLXArray? {
    guard ids.ndim == 2, ids.dim(1) == 8, (32...512).contains(ids.dim(0)) else { return nil }
    let runWidth = expertRunWidth(tokens: ids.dim(0), visitIndex: visitIndex)
    return pack(
      [ids, MLXArray([UInt32(ids.size)])], template: [("Run", runWidth)],
      grid: (128, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [[ids.size / runWidth + 128, runWidth + 1]], outputDTypes: [.uint32])[0]
  }

  func callAsFunction(
    _ x: MLXArray, _ ids: MLXArray? = nil, runs: MLXArray? = nil, activatePair: Bool = false
  ) -> MLXArray {
    project(x, ids, runs: runs, activatePair: activatePair, skipPre: false, skipPost: false)
  }

  private func project(
    _ x: MLXArray, _ ids: MLXArray?, runs: MLXArray?, activatePair: Bool,
    skipPre: Bool, skipPost: Bool
  ) -> MLXArray {
    if activatePair {
      precondition(used == 8 && parts == 1 && x.shape == [x.dim(0), used, 2 * n])
    }
    let count = x.dim(0) * used * parts
    let selection = ids ?? empty
    func rotate(_ input: MLXArray, post: Bool) -> MLXArray {
      let block = post ? outputBlock : inputBlock
      let width = post ? m : n
      // Decode has fewer independent groups. A wider group lets the
      // 768-element transform run one value per thread.
      let size = block == 1 ? 128 : min(block, x.dim(0) == 1 ? 768 : 512)
      let groups = block == 1 ? (width + 127) / 128 : width / block
      let shared = shareInput && !post
      let rotations = shared ? x.dim(0) : count
      return Self.rotation(
        rotationInputs + [selection, input],
        template: [("Block", block), ("Post", post), ("Activate", activatePair && !post),
                   ("SharedInput", shared)],
        grid: (groups * size, rotations, 1),
        threadGroup: (size, 1, 1), outputShapes: [[rotations, width]], outputDTypes: [.float32])[0]
    }
    let xr = skipPre ? x : rotate(x.asType(.float32), post: false)
    // Group equal expert IDs only during prefill. Each SIMD group decodes
    // weights once for multiple inputs and writes the original slot order.
    let grouped = x.dim(0) >= 8
    let kernel: MLXFast.MLXFastKernel
    let rows: Int
    let order: MLXArray
    var rowTile = 1
    if let runs, used == 8 {
      let useMatrix = runs.dim(1) - 1 >= 16
      kernel = useMatrix ? Self.routedMatrix : Self.routed
      rowTile = useMatrix ? 8 : Self.tileRows
      rows = runs.dim(0) * parts
      order = runs
    } else if grouped && used == 1 && count % 8 == 0 {
      // Eight inputs share each weight. Reuse those inputs across four
      // output rows without changing the order of the column reduction.
      kernel = Self.dense
      rowTile = Self.tileRows
      rows = count / 8
      order = empty
    } else {
      kernel = grouped ? Self.prefill : Self.product
      // Decode can share a rotated input across four expert output rows.
      // Two rows per SIMD group suit the indexed vocabulary banks.
      if used == 8 && x.dim(0) == 1 { rowTile = Self.tileRows }
      if indexed && outputBlock == 1 && count == 1 { rowTile = 2 }
      rows = count
      order = grouped && used > 1 ? argSort(selection.flattened()).asType(.uint32) : empty
    }
    let z = kernel(
      matrix + [selection, xr, order],
      template: [("N", n), ("M", m), ("Parts", parts), ("Used", used), ("Indexed", indexed),
                 ("HasRaw", hasRaw), ("HeadBits", headBits), ("SharedInput", shareInput), ("Tile", rowTile),
                 ("RunWidth", (runs?.dim(1) ?? 2) - 1)],
      grid: (m / rowTile * 32, rows, 1),
      threadGroup: (128, 1, 1), outputShapes: [[count, m]], outputDTypes: [.float32])[0]
    if skipPost { return z }
    return rotate(z, post: true).reshaped(used == 1 ? [-1, m] : [-1, used, parts * m])
  }

  private static let pack = MLXFast.metalKernel(
    name: "mei_majorana_pack",
    inputNames: ["ids", "sizeIn"], outputNames: ["runs"],
    source: """
      // The first 64 workers own contiguous stripes. Each writes only
      // its own histogram. The extra column avoids a power-of-two stride.
      uint e=thread_position_in_grid.x, size=sizeIn[0];
      threadgroup ushort ranks[64][129];
      threadgroup uint counts[128], starts[128], totals[128];
      uint span=(size+63)/64, begin=e*span, end=min(begin+span,size);
      if(e<64) {
        for(uint j=0;j<128;j++) ranks[e][j]=0;
        for(uint k=begin;k<end;k++) {
          uint expert=ids[k];
          if(expert<128) ranks[e][expert]++;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // One worker per expert converts counts into exclusive stripe
      // offsets. Even an all-identical input has at most 4096 slots.
      uint hits=0;
      for(uint j=0;j<64;j++) {
        uint n=ranks[j][e];
        ranks[j][e]=ushort(hits);
        hits+=n;
      }
      counts[e]=(hits+Run-1)/Run;
      totals[e]=hits;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint start=0;
      for(uint j=0;j<e;j++) start+=counts[j];
      starts[e]=start;
      if(e==127) {
        for(uint i=start+counts[e];i<size/Run+128;i++) runs[i*(Run+1)]=0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Restore stripe ownership. Each slot gets the same rank it had
      // in the serial scan, including runs crossing stripe boundaries.
      if(e<64) {
        for(uint k=begin;k<end;k++) {
          uint expert=ids[k];
          if(expert>=128) continue;
          uint offset=ranks[e][expert]++;
          uint base=(starts[expert]+offset/Run)*(Run+1);
          if(offset%Run==0) runs[base]=(expert<<8)|min(uint(Run),totals[expert]-offset);
          runs[base+1+offset%Run]=k;
        }
      }
      """)

  // Down projection consumes the adjacent gate and up vectors. Apply
  // the activation before input scaling, including on raw experts.
  // Match MLX sigmoid's two branches and the original FP32 operations.
  // Fuse the two matching 384-element transforms and the gate activation.
  // Leave raw experts, extra scaling and unknown layouts on the original path.
  func expertPair(
    _ x: MLXArray, ids: MLXArray, runs: MLXArray?, down: MajoranaProjection
  ) -> MLXArray {
    guard canBridge, down.canBridge, parts == 2, down.parts == 1,
          n == 2304, m == 1152, down.n == 1152, down.m == 2304,
          outputBlock == 384, down.inputBlock == 384, ids.size == x.dim(0) * 8 else {
      let pair = self(x, ids, runs: runs)
      return down(pair, ids, runs: runs, activatePair: true)
    }
    let raw = project(x, ids, runs: runs, activatePair: false, skipPre: false, skipPost: true)
    let rotated = bridge(raw, ids, down: down)
    return down.project(rotated, ids, runs: runs, activatePair: false, skipPre: true, skipPost: false)
  }

  private func bridge(_ x: MLXArray, _ ids: MLXArray, down: MajoranaProjection) -> MLXArray {
    Self.expertBridge(
      [rotationInputs[1], rotationInputs[2], down.rotationInputs[1], ids, x],
      grid: (1152, ids.size, 1), threadGroup: (384, 1, 1),
      outputShapes: [[ids.size / 8, 8, 1152]], outputDTypes: [.float32])[0]
  }

  // Each group handles one of three 384-wide blocks for the same expert.
  // Keep the 32-way butterfly and the 12-term sum in the original order.
  private static let expertBridge = MLXFast.metalKernel(
    name: "mei_majorana_expert_bridge",
    inputNames: ["gs", "sc", "ds", "ids", "x"], outputNames: ["result"],
    source: """
      uint slot=threadgroup_position_in_grid.y, expert=ids[slot];
      uint j=thread_position_in_threadgroup.x, i=thread_position_in_grid.x;
      uint p=slot*2304+i;
      float2 v=float2(x[p],x[p+1152]);
      threadgroup float2 tile[384];
      threadgroup float tmp[384];
      const uint H[12]={0xffd,0x554,0xc37,0x691,0x0df,0xa45,0x373,0x919,0xdc3,0x469,0x70f,0x1a5};
      uint mask=H[j/32], lane=j%32, bit=128u>>(i%8);
      for(uint h=1;h<32;h*=2) {
        float2 peer=simd_shuffle_xor(v,ushort(h));
        v=(j&h) ? peer-v : v+peer;
      }
      tile[j]=v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      v=0;
      for(uint k=0;k<12;k++) {
        float2 a=tile[k*32+lane];
        v+=((mask>>k)&1) ? a : -a;
      }
      v*=rsqrt(float(384));
      // Each sign row packs (2304 + 1152) bits into 432 bytes.
      // Gate and up each skip 288 bytes of input signs.
      uint sb=expert*864+288+i/8;
      if(!(gs[sb]&bit)) v.x=-v.x;
      if(!(gs[sb+432]&bit)) v.y=-v.y;
      float g=v.x*sc[2*expert], u=v.y*sc[2*expert+1];
      float y=1.0f/(1.0f+metal::precise::exp(metal::abs(g)));
      float a=4.0f*metal::precise::tanh(g/4.0f);
      float b=25.0f*metal::precise::tanh(u/25.0f);
      float z=(a*(g<0 ? y : 1.0f-y))*b;
      if(!(ds[expert*432+i/8]&bit)) z=-z;
      for(uint h=1;h<32;h*=2) {
        float peer=simd_shuffle_xor(z,ushort(h));
        z=(j&h) ? peer-z : z+peer;
      }
      tmp[j]=z;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      z=0;
      for(uint k=0;k<12;k++) {
        float t=tmp[k*32+lane];
        z+=((mask>>k)&1) ? t : -t;
      }
      result[slot*1152+i]=z*rsqrt(float(384));
      """)

  private static let rotationLoad = """
    float v;
    if(Activate) {
      uint pos=src*2*width+i;
      float g=x[pos], u=x[pos+width];
      float y=1.0f/(1.0f+metal::precise::exp(metal::abs(g)));
      float a=4.0f*metal::precise::tanh(g/4.0f);
      float b=25.0f*metal::precise::tanh(u/25.0f);
      v=(a*(g<0 ? y : 1.0f-y))*b;
    } else v=x[src*width+i];
    """

  private static let rotation = MLXFast.metalKernel(
    name: "mei_majorana_rotation",
    inputNames: ["desc", "signs", "scales", "io", "cfg", "ids", "x"], outputNames: ["result"],
    source: """
      uint n=cfg[0], m=cfg[1], parts=cfg[2], used=cfg[3];
      constexpr uint block=Block;
      constexpr bool post=Post;
      uint slot=threadgroup_position_in_grid.y, p=slot%parts;
      uint im=SharedInput ? 0 : (used==1 ? 0 : ids[slot/parts])*parts+p;
      uint width=post ? m : n;
      uint tid=thread_position_in_threadgroup.x, stride=threads_per_threadgroup.x;
      uint base=threadgroup_position_in_grid.x*(block==1 ? stride : block);
      uint src=(post || SharedInput) ? slot : (parts==2 ? slot/(parts*used) : slot);
      bool raw=desc[8*im]==2;
      uint sb=im*((m+n)/8)+(post ? n/8 : 0);
      uint ib=(im/parts)*(n+parts*m)+(post ? n+p*m : 0);
      threadgroup float tile[block];
      if(block==1 || raw) {
        for(uint j=tid;j<(block==1 ? stride : block);j+=stride) {
          uint i=base+j;
          if(i>=width) continue;
          \(rotationLoad)
          if(!raw && !(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
          if(post) v*=scales[im];
          if(cfg[4]) v*=io[ib+i];
          result[slot*width+i]=v;
        }
        return;
      }
      for(uint j=tid;j<block;j+=stride) {
        uint i=base+j;
        \(rotationLoad)
        if(!post && cfg[4]) v*=io[ib+i];
        if(!post && !(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
        // Each transform spans a multiple of 32 values. Its first five
        // stages stay within a SIMD group, even for the 12-way transform.
        for(uint h=1;h<32;h*=2) {
          float peer=simd_shuffle_xor(v,ushort(h));
          v=(j&h) ? peer-v : v+peer;
        }
        tile[j]=v;
      }
      uint radix=block%12==0 ? 12 : 1, len=block/radix;
      for(uint h=32;h<len;h*=2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=tid;j<block/2;j+=stride) {
          uint a=j+(j/h)*h;
          float u=tile[a], v=tile[a+h];
          tile[a]=u+v;
          tile[a+h]=u-v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint H[12]={0xffd,0x554,0xc37,0x691,0x0df,0xa45,0x373,0x919,0xdc3,0x469,0x70f,0x1a5};
      for(uint j=tid;j<block;j+=stride) {
        uint i=base+j;
        float v=tile[j];
        if(radix==12) {
          v=0;
          uint mask=H[j/len];
          for(uint k=0;k<12;k++) {
            float t=tile[k*len+j%len];
            v+=((mask>>k)&1) ? t : -t;
          }
        }
        v*=rsqrt(float(block));
        if(post) {
          if(!(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
          v*=scales[im];
          if(cfg[4]) v*=io[ib+i];
        }
        result[slot*width+i]=v;
      }
      """)

  // Keep unpacking inline in the product kernel. Materializing a byte
  // vector before each expert lookup slows down single-token generation.
  private static func unpack(indicesOnly: Bool) -> String {
    func store(_ index: String) -> String {
      indicesOnly ? "indices[k]=uchar(\(index))" : "weights[k]=float(lut[table+(\(index))])"
    }
    return """
      uint start=offset+(a*nb+b)*words;
      uint pos=((r%16)*16+c%16)/v*bits, w=pos/16;
      // Each tile has at least four words. The next two reads can
      // cross the tile boundary only once. Avoid integer division in
      // the inner loop while preserving the original bit stream.
      uint w1=w+1 < words ? w+1 : 0;
      uint pair=(uint(codes[start+w])<<16)|uint(codes[start+w1]);
      uint a0=desc[d+4], a1=desc[d+5], table=desc[d+3];
      if(kind==3) {
        uint state=(pair>>(16-pos%16))&65535u;
        uint hash=((state*a0)>>16)|((state*a1)&0xffff0000u);
        for(uint k=0;k<4;k++) \(store("(hash>>(8*k))&255"));
      } else {
        uint shift=pos%16;
        uint w2=w+2 < words ? w+2 : w+2-words;
        uint next=codes[start+w2];
        uint stream=(pair<<shift)|(next>>(16-shift));
        for(uint k=0;k<4;k++) {
          uint state=stream>>(16-k*bits);
          \(store("((state*a0>>10)&63)+((state*a1>>10)&63)"));
        }
      }
      """
  }

  private static let expand = MLXFast.metalKernel(
    name: "mei_majorana_expand",
    inputNames: ["desc", "codes", "cfg"], outputNames: ["result"],
    source: """
      uint i=thread_position_in_grid.x, n=cfg[0], nb=n/16, r=i*4/n, c=i*4%n;
      uint d=0, kind=desc[0], bits=desc[1], offset=desc[2];
      uint a=r/16, b=c/16, v=kind==3 ? 4 : 1, words=16*bits/v;
      uchar4 indices;
      \(unpack(indicesOnly: true))
      result[i]=as_type<uint>(indices);
      """)

  private static let product = makeProduct(false)
  private static let prefill = makeProduct(true)

  // Adjacent rows in a 16-row tile share the same input and gain index.
  private static let tileRows = 4
  private static let routed = makeProduct(true, routed: true)
  private static let dense = makeProduct(true, dense: true)

  private static func makeProduct(
    _ grouped: Bool, dense: Bool = false, routed: Bool = false
  ) -> MLXFast.MLXFastKernel {
    // A group reads one descriptor. Select its codec once for routed runs and decode
    // so the compiler can specialize the unpacking and the tile stride.
    let columns = """
          uint v=kind==3 ? 4 : 1, words=16*bits/v;
          // All supported widths are multiples of 128. Four adjacent
          // weights share a tile, scale and at most three packed words.
          for(uint c=lane*4;c<n;c+=128) {
            uint b=c/16, diagonal=a+b;
            uint gi=desc[d+6]==1 ? b : mb+nb-1-diagonal-uint(diagonal>=nb);
            // Keep the four decoded rows live and stream one input
            // at a time. Each accumulator still visits columns in order.
            float4 tile[rows];
            #pragma clang loop unroll(full)
            for(uint row=0;row<rows;row++) {
              uint r=baseRow+row;
              float gain=float(gains[im*(mb+nb)+gi]);
              // Vocabulary rows still need their per-block scale after expansion.
              if(HeadBits>0) gain*=rbs[r*9+c/256];
              float4 weights;
              if(Indexed) {
                uchar4 ix=reinterpret_cast<const device uchar4 *>(codes)[(r*n+c)/4];
                for(uint k=0;k<4;k++) weights[k]=float(lut[desc[d+3]+ix[k]]);
              } else {
                \(unpack(indicesOnly: false))
              }
              if(routed) {
                tile[row]=weights*gain;
              } else {
                weights*=gain;
                #pragma clang loop unroll(full)
                for(uint j=0;j<batch;j++) if(j<length) {
                  uint i=(SharedInput ? slots[j]/(parts*used) : slots[j])*n+c;
                  float4 input=reinterpret_cast<const device float4 *>(x)[i/4];
                  sums[row][j]+=dot(weights,input);
                }
              }
            }
            if(routed) {
              #pragma clang loop unroll(full)
              for(uint j=0;j<batch;j++) {
                uint i=(SharedInput ? slots[j]/(parts*used) : slots[j])*n+c;
                float4 input=reinterpret_cast<const device float4 *>(x)[i/4];
                #pragma clang loop unroll(full)
                for(uint row=0;row<rows;row++) sums[row][j]+=dot(tile[row],input);
              }
            }
          }
          """
    let productLoop = grouped && !routed ? columns : """
      if(!Indexed && HeadBits>0) {
        constexpr uint kind=0, bits=HeadBits;
        \(columns)
      } else if(!Indexed && kind==3) {
        constexpr uint kind=3;
        \(columns)
      } else {
        constexpr uint kind=0;
        \(columns)
      }
      """
    return MLXFast.metalKernel(
      name: routed ? "mei_majorana_routed" : dense ? "mei_majorana_dense"
        : grouped ? "mei_majorana_prefill" : "mei_majorana_product",
      inputNames: ["desc", "codes", "gains", "lut", "rbs", "ids", "x", "order"],
      outputNames: ["result"],
      source: """
        constexpr uint batch=\(routed ? "RunWidth" : grouped ? "8" : "1");
        constexpr uint n=N, m=M, parts=Parts, used=Used;
        constexpr uint rows=Tile;
        uint slot=thread_position_in_grid.y, baseRow=thread_position_in_grid.x/32*rows;
        uint lane=thread_position_in_grid.x%32;
        constexpr bool dense=\(dense ? "true" : "false");
        uint first=slot/parts, part=slot%parts;
        // Routed runs use a fixed capacity. A constant loop bound lets
        // Metal keep their accumulators in registers even for partial runs.
        uint slots[batch];
        uint im=0, length=batch;
        constexpr bool routed=\(routed ? "true" : "false");
        if(routed) {
          uint meta=order[first*(batch+1)];
          length=meta&255;
          if(length==0) return;
          im=(meta>>8)*parts+part;
          // Pad with the last valid input to avoid a branch per dot product.
          // Only the original slots are written back below.
          #pragma clang loop unroll(full)
          for(uint j=0;j<batch;j++) slots[j]=order[first*(batch+1)+1+min(j,length-1)]*parts+part;
        } else if(dense) {
          for(uint j=0;j<batch;j++) slots[j]=slot*batch+j;
        } else {
          slots[0]=(batch==1 || used==1) ? slot : order[first]*parts+part;
          uint expert=used==1 ? 0 : ids[slots[0]/parts];
          im=expert*parts+part;
          length=1;
          if(batch>1) {
            if(first%batch!=0 && (used==1 || ids[order[first-1]]==expert)) return;
            for(uint k=1;k<batch && (first+k)%batch!=0 && (first+k)*parts<threads_per_grid.y;k++) {
              uint next=used==1 ? first+k : order[first+k];
              if(used!=1 && ids[next]!=expert) break;
              slots[length++]=next*parts+part;
            }
          }
        }
        uint d=8*im, kind=desc[d], bits=desc[d+1], offset=desc[d+2];
        uint nb=n/16, mb=m/16, a=baseRow/16;
        float sums[rows][batch]={};
        if(!Indexed && HasRaw && kind==2) {
          const float fp[8]={0,0.5f,1,1.5f,2,3,4,6};
          for(uint c=lane;c<n;c+=32) {
            #pragma clang loop unroll(full)
            for(uint row=0;row<rows;row++) {
              uint r=baseRow+row;
              uint i=r*n+c;
              uint nib=(codes[offset+i/4]>>(4*(i%4)))&15;
              uint b=(codes[offset+m*n/4+i/32]>>(8*((i/16)%2)))&255;
              uint e=(b>>3)&15, f=b&7;
              float s=e ? as_type<float>(((e+120)<<23)|(f<<20)) : float(f)/512;
              float w=fp[nib&7]*s;
              if((nib>>3)^(b>>7)) w=-w;
              #pragma clang loop unroll(full)
              for(uint j=0;j<batch;j++) if(routed || j<length) sums[row][j]+=w*x[(SharedInput ? slots[j]/(parts*used) : slots[j])*n+c];
            }
          }
        } else {
          // All lanes in a routed group have the same length. Short runs
          // need at most three accumulators per row, even with padding.
          if(routed && length<=3) {
            constexpr uint batch=3;
            \(productLoop)
          } else {
            \(productLoop)
          }
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<batch;j++) if(j<length) {
          #pragma clang loop unroll(full)
          for(uint row=0;row<rows;row++) {
            uint r=baseRow+row;
            float total=simd_sum(sums[row][j]);
            if(lane==0) result[slots[j]*m+r]=total;
          }
        }
        """)
  }

  // Each SIMD group reuses eight decoded rows for up to three groups of
  // eight inputs. Reduce in 16-column pieces, then 128-column blocks to
  // bound rounding error. Padded lanes never write an output.
  private static let routedMatrix = MLXFast.metalKernel(
    name: "mei_majorana_routed_matrix",
    inputNames: ["desc", "codes", "gains", "lut", "rbs", "ids", "x", "order"],
    outputNames: ["result"],
    source: """
      constexpr uint n=N,m=M,parts=Parts;
      uint slot=thread_position_in_grid.y, first=slot/parts, part=slot%parts;
      uint meta=order[first*(RunWidth+1)], length=meta&255;
      if(length==0) return;
      uint im=(meta>>8)*parts+part;
      uint d=8*im, kind=desc[d], bits=desc[d+1], offset=desc[d+2];
      uint lane=thread_position_in_grid.x%32;
      uint fm=((lane/4)&4)+((lane/2)%4), fn=((lane/4)&2)*2+(lane%2)*2;
      uint r=thread_position_in_grid.x/32*8+fm;
      uint nb=n/16,mb=m/16,a=r/16;
      uint v=kind==3 ? 4 : 1, words=16*bits/v;
      uint s0=order[first*(RunWidth+1)+1+min(fn,length-1)]*parts+part;
      uint s1=order[first*(RunWidth+1)+1+min(fn+1,length-1)]*parts+part;
      float2 sum=0;

      uint t1x=s0,t1y=s1;
      if(RunWidth>=16) {
        t1x=order[first*(RunWidth+1)+1+min(fn+8,length-1)]*parts+part;
        t1y=order[first*(RunWidth+1)+1+min(fn+9,length-1)]*parts+part;
      }
      float2 sumB1=0;

      uint t2x=s0,t2y=s1;
      if(RunWidth>=24) {
        t2x=order[first*(RunWidth+1)+1+min(fn+16,length-1)]*parts+part;
        t2y=order[first*(RunWidth+1)+1+min(fn+17,length-1)]*parts+part;
      }
      float2 sumB2=0;

      for(uint start=0;start<n;start+=128) {
        float2 partialsum=0;
        float2 partialsumB1=0;
        float2 partialsumB2=0;
        for(uint group=start; group<start+128; group+=16) {
          simdgroup_float8x8 local0=make_filled_simdgroup_matrix<float,8,8>(0.f);
          simdgroup_float8x8 local1=make_filled_simdgroup_matrix<float,8,8>(0.f);
          simdgroup_float8x8 local2=make_filled_simdgroup_matrix<float,8,8>(0.f);
          #pragma clang loop unroll(disable)
          for(uint k0=group;k0<group+16;k0+=16) {
            uint c=k0+(fn&4)+(lane%2)*8;
            uint b=c/16, diagonal=a+b;
            uint gi=desc[d+6]==1 ? b : mb+nb-1-diagonal-uint(diagonal>=nb);
            float4 weights;
            if(kind==2) {
              const float fp[8]={0,0.5f,1,1.5f,2,3,4,6};
              for(uint z=0;z<4;z++) {
                uint i=r*n+c+z;
                uint nib=(codes[offset+i/4]>>(4*(i%4)))&15;
                uint b=(codes[offset+m*n/4+i/32]>>(8*((i/16)%2)))&255;
                uint e=(b>>3)&15, f=b&7;
                float s=e ? as_type<float>(((e+120)<<23)|(f<<20)) : float(f)/512;
                float w=fp[nib&7]*s;
                weights[z]=((nib>>3)^(b>>7)) ? -w : w;
              }
            } else {
              float gain=float(gains[im*(mb+nb)+gi]);
              \(unpack(indicesOnly: false))
              weights*=gain;
            }
            float2 other=simd_shuffle_xor((lane&1) ? weights.xy : weights.zw,ushort(1));
            float2 wa=(lane&1) ? other : weights.xy;
            float2 wb=(lane&1) ? weights.zw : other;
            simdgroup_float8x8 a0,a1,b0,b1;
            a0.thread_elements()[0]=wa.x;
            a0.thread_elements()[1]=wa.y;
            a1.thread_elements()[0]=wb.x;
            a1.thread_elements()[1]=wb.y;
            b0.thread_elements()[0]=x[(SharedInput ? s0/(parts*Used) : s0)*n+k0+fm];
            b0.thread_elements()[1]=x[(SharedInput ? s1/(parts*Used) : s1)*n+k0+fm];
            b1.thread_elements()[0]=x[(SharedInput ? s0/(parts*Used) : s0)*n+k0+fm+8];
            b1.thread_elements()[1]=x[(SharedInput ? s1/(parts*Used) : s1)*n+k0+fm+8];
            simdgroup_multiply_accumulate(local0,a0,b0,local0);
            simdgroup_multiply_accumulate(local0,a1,b1,local0);
            if(RunWidth>=16 && length>8) {
              b0.thread_elements()[0]=x[(SharedInput ? t1x/(parts*Used) : t1x)*n+k0+fm];
              b0.thread_elements()[1]=x[(SharedInput ? t1y/(parts*Used) : t1y)*n+k0+fm];
              b1.thread_elements()[0]=x[(SharedInput ? t1x/(parts*Used) : t1x)*n+k0+fm+8];
              b1.thread_elements()[1]=x[(SharedInput ? t1y/(parts*Used) : t1y)*n+k0+fm+8];
              simdgroup_multiply_accumulate(local1,a0,b0,local1);
              simdgroup_multiply_accumulate(local1,a1,b1,local1);
            }
            if(RunWidth>=24 && length>16) {
              b0.thread_elements()[0]=x[(SharedInput ? t2x/(parts*Used) : t2x)*n+k0+fm];
              b0.thread_elements()[1]=x[(SharedInput ? t2y/(parts*Used) : t2y)*n+k0+fm];
              b1.thread_elements()[0]=x[(SharedInput ? t2x/(parts*Used) : t2x)*n+k0+fm+8];
              b1.thread_elements()[1]=x[(SharedInput ? t2y/(parts*Used) : t2y)*n+k0+fm+8];
              simdgroup_multiply_accumulate(local2,a0,b0,local2);
              simdgroup_multiply_accumulate(local2,a1,b1,local2);
            }
          }
          partialsum+=float2(local0.thread_elements()[0],local0.thread_elements()[1]);
          partialsumB1+=float2(local1.thread_elements()[0],local1.thread_elements()[1]);
          partialsumB2+=float2(local2.thread_elements()[0],local2.thread_elements()[1]);
        }
        sum+=partialsum;
        sumB1+=partialsumB1;
        sumB2+=partialsumB2;
      }
      if(fn+8<length) result[t1x*m+r]=sumB1[0];
      if(fn+9<length) result[t1y*m+r]=sumB1[1];
      if(fn+16<length) result[t2x*m+r]=sumB2[0];
      if(fn+17<length) result[t2y*m+r]=sumB2[1];
      if(fn<length) result[s0*m+r]=sum[0];
      if(fn+1<length) result[s1*m+r]=sum[1];
      """)
}
